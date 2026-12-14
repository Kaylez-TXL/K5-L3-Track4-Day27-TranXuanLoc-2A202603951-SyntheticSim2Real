"""ST1 · Chạy bằng python -m stretch.tune_trust."""
import argparse
import json
from pathlib import Path

import numpy as np

from lib.io import load_pack
from starter import label_trust
from stretch.experiment import curated_pool, honest_split, sweep_mix


def tune_thresholds(gen_pack):
    audit_mask = gen_pack["audit_mask"].astype(bool)
    audit_fields = ("prompt_boxes", "verifier_boxes", "verifier_scores", "ghost_count")
    audited = {key: gen_pack[key][audit_mask] for key in audit_fields}
    audit_subset = np.ones(int(audit_mask.sum()), dtype=bool)
    best = None
    for iou_pct in range(10, 96, 5):
        for score_pct in range(10, 96, 5):
            iou, score = iou_pct / 100, score_pct / 100
            keep, _ = label_trust.filter_label_trust(audited, iou, score)
            quality = label_trust.audit_filter_quality(keep, audit_subset, gen_pack["audit_is_clean"])
            if quality["clean_precision_kept"] < 0.98:
                continue
            rank = (quality["kept_in_audit"], quality["clean_precision_kept"],
                    -abs(iou_pct - 60) - abs(score_pct - 55), iou_pct, score_pct)
            if best is None or rank > best[0]:
                best = rank, iou, score
    if best is None:
        raise ValueError("Không có ngưỡng nào giữ được mẫu với clean precision ≥ 98% trên tập kiểm tay.")
    return best[1], best[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/my_data"))
    args = parser.parse_args()
    pack = load_pack(args.data)
    gen = pack.gen
    split = honest_split(pack)
    iou, score = tune_thresholds(gen)
    results = {}
    for label, (min_iou, min_score) in {"default": (0.60, 0.55), "tuned": (iou, score)}.items():
        keep, report = label_trust.filter_label_trust(gen, min_iou, min_score)
        synth_X, synth_y = curated_pool(pack, split[2], min_iou, min_score)
        results[label] = {
            "min_iou": min_iou,
            "min_score": min_score,
            "kept_before_dedup": report["kept"],
            "curated_pool_size": len(synth_y),
            "audit_quality": label_trust.audit_filter_quality(keep, gen["audit_mask"], gen["audit_is_clean"]),
            **sweep_mix(split, synth_X, synth_y),
        }
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
