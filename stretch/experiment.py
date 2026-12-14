"""Luồng đánh giá dùng chung cho ST1 và ST2."""
from __future__ import annotations

import numpy as np

from lib.model import train_detector_head
from run import ALPHAS, MAX_DAY_DROP
from starter import audit, curation, label_trust, mixing, sim_adapt


def honest_split(pack):
    real = pack.real
    val = real["honest_val_mask"].astype(bool)
    return (real["emb"][~val], real["label"][~val], real["emb"][val],
            real["label"][val], real["slice_id"][val])


def curated_pool(pack, val_X, min_iou=0.60, min_score=0.55):
    gen = pack.gen
    trusted, _ = label_trust.filter_label_trust(gen, min_iou, min_score)
    kept, _ = curation.dedup_and_decontaminate(gen["emb"], trusted, val_X)
    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(pack.sim["emb"], pack.sim["label"])
    gap = sim_adapt.estimate_real_gap(sim_X, pack.real["unlabeled_night_rain_emb"])
    adapted = sim_adapt.apply_targeted_dr(sim_X, gap, seed=12)
    return np.vstack((gen["emb"][kept], adapted)), np.concatenate((gen["label"][kept], sim_y))


def sweep_mix(split, synth_X, synth_y):
    train_X, train_y, val_X, val_y, val_slices = split
    rows, heads = [], {}
    for alpha in ALPHAS:
        batch = mixing.make_same_budget_mix(train_X, train_y, synth_X, synth_y, alpha)
        head = train_detector_head(*batch)
        heads[alpha] = head
        scores = audit.slice_metrics(val_y, head.predict_proba(val_X), val_slices)["per_slice"]
        rows.append({
            "alpha": alpha,
            "night_rain_recall": scores["night_rain"]["recall"],
            "day_clear_recall": scores["day_clear"]["recall"],
            "day_clear_f1": scores["day_clear"]["f1"],
        })
    choice = mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)
    probs = heads[choice["selected_alpha"]].predict_proba(val_X)
    calibrated = mixing.calibrate_decision_threshold(val_y, probs, val_slices)
    return {"sweep": rows, "selection": choice, "calibration": calibrated}
