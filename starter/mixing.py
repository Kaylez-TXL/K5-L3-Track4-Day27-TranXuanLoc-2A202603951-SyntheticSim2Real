"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np
from lib.model import DetectorHead, train_detector_head
from starter import audit, curation, label_trust, sim_adapt


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(m.sum())
        if count:
            ece += (count / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return ece


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha phải nằm trong [0.0, 0.95]")
    budget = len(real_y)
    if alpha == 0 or not len(synth_y):
        return real_X.copy(), real_y.copy(), np.ones(budget, dtype=float)
    weights = np.concatenate((
        np.full(budget, 1.0 - alpha),
        np.full(len(synth_y), alpha * budget / len(synth_y)),
    ))
    return np.vstack((real_X, synth_X)), np.concatenate((real_y, synth_y)), weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def guard(row):
        return row.get("day_clear_f1", row["day_clear_recall"])

    ordered = sorted(sweep_rows, key=lambda row: row["alpha"])
    baseline = ordered[0]
    min_f1 = guard(baseline) - max_day_drop
    min_recall = baseline["day_clear_recall"] - max_day_drop
    eligible, rejected = [], []
    for row in ordered:
        if guard(row) + 1e-12 >= min_f1 and row["day_clear_recall"] + 1e-12 >= min_recall:
            eligible.append(row)
        else:
            rejected.append(row["alpha"])
    best_recall = max(row["night_rain_recall"] for row in eligible)
    best = next(row for row in eligible if best_recall - row["night_rain_recall"] <= 1e-9)
    return {
        "selected_alpha": best["alpha"],
        "baseline_day_clear_f1": guard(baseline),
        "min_allowed_day_clear_f1": min_f1,
        "selected_night_rain_recall": best["night_rain_recall"],
        "selected_day_clear_f1": guard(best),
        "selected_day_clear_recall": best["day_clear_recall"],
        "eligible_alphas": [row["alpha"] for row in eligible],
        "rejected_alphas": rejected,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    night = slice_ids == 3
    day_neg = (slice_ids == 0) & (y_true == 0)
    day_probs = y_prob[day_neg]
    night_y, night_probs = y_true[night], y_prob[night]
    rows = []
    for pct in range(15, 86, 5):
        threshold = pct / 100
        metrics = audit._binary_prf(night_y, night_probs >= threshold)
        fpr = float(np.mean(day_probs >= threshold)) if len(day_probs) else 0.0
        rows.append({
            "threshold": threshold,
            "night_rain_f1": metrics["f1"],
            "night_rain_recall": metrics["recall"],
            "day_clear_fpr": fpr,
        })
    eligible = [row for row in rows if row["day_clear_fpr"] <= max_day_fpr]
    if not eligible:
        min_fpr = min(row["day_clear_fpr"] for row in rows)
        eligible = [row for row in rows if row["day_clear_fpr"] == min_fpr]
    best_f1 = max(row["night_rain_f1"] for row in eligible)
    tied = [row for row in eligible if best_f1 - row["night_rain_f1"] <= 1e-9]
    return min(tied, key=lambda row: abs(round(row["threshold"] * 100) - 50))


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    base = train_detector_head(real_train_X, real_train_y)
    if not len(real_val_y):
        return {"w": base.w, "b": base.b, "threshold": 0.5}

    gen_keep, _ = label_trust.filter_label_trust(gen_pack)
    gen_keep &= np.isfinite(gen_pack["emb"]).all(axis=1)
    gen_keep, _ = curation.dedup_and_decontaminate(gen_pack["emb"], gen_keep, real_val_X)
    gen_X, gen_y = gen_pack["emb"][gen_keep], gen_pack["label"][gen_keep]

    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    if len(sim_X) and len(real_unlabeled_nr):
        valid_log = real_unlabeled_nr[np.isfinite(real_unlabeled_nr).all(axis=1)]
        if len(valid_log):
            gap = sim_adapt.estimate_real_gap(sim_X, valid_log)
            sim_X = np.vstack([sim_adapt.apply_targeted_dr(sim_X, gap, seed=seed) for seed in (11, 29, 47)])
            sim_y = np.tile(sim_y, 3)
        else:
            sim_X, sim_y = sim_X[:0], sim_y[:0]
    else:
        sim_X, sim_y = sim_X[:0], sim_y[:0]

    day_mask, rain_mask = real_val_slices == 0, real_val_slices == 3
    day_y, rain_y = real_val_y[day_mask], real_val_y[rain_mask]
    base_day_f1 = audit._binary_prf(day_y, base.predict(real_val_X[day_mask]))["f1"]
    thresholds = np.arange(20, 81, 3) / 100.0
    best_score = -np.inf
    best = {"w": base.w, "b": base.b, "threshold": 0.5}

    def consider(head: DetectorHead) -> None:
        nonlocal best, best_score
        logits = np.clip(real_val_X @ head.w + head.b, -35.0, 35.0)
        probs = head.predict_proba(real_val_X)
        ece = expected_calibration_error(real_val_y, probs)
        calibrated = head
        slope, intercept = 1.0, 0.0
        if len(np.unique(real_val_y)) == 2:
            fit = train_detector_head(logits[:, None], real_val_y)
            # Shrink the calibration towards the identity on a small validation set.
            candidate_slope = 0.5 + 0.5 * float(np.clip(fit.w[0], 0.5, 2.0))
            candidate_intercept = 0.5 * float(np.clip(fit.b, -1.5, 1.5))
            candidate = DetectorHead(
                head.w * candidate_slope, head.b * candidate_slope + candidate_intercept,
            )
            candidate_ece = expected_calibration_error(real_val_y, candidate.predict_proba(real_val_X))
            if candidate_ece < ece:
                calibrated, ece = candidate, candidate_ece
                slope, intercept = candidate_slope, candidate_intercept

        for threshold in thresholds:
            # Use adjacent operating points to reduce selection on isolated validation wins.
            rain_f1, day_f1 = [], []
            for delta in (-0.03, 0.0, 0.03):
                operating_point = threshold + delta
                day_f1.append(audit._binary_prf(day_y, probs[day_mask] >= operating_point)["f1"])
                rain_f1.append(audit._binary_prf(rain_y, probs[rain_mask] >= operating_point)["f1"])
            day_drop = max(0.0, base_day_f1 - 0.015 - min(day_f1))
            score = (0.65 * rain_f1[1] + 0.35 * min(rain_f1)
                     - 8.0 * day_drop - 0.3 * ece - 0.01 * abs(threshold - 0.5))
            if score > best_score:
                best_score = score
                threshold_logit = np.log(threshold / (1.0 - threshold))
                mapped_threshold = 1.0 / (1.0 + np.exp(-(slope * threshold_logit + intercept)))
                best = {"w": calibrated.w, "b": calibrated.b, "threshold": float(mapped_threshold)}

    consider(base)
    if not len(rain_y) or not np.any(rain_y == 1):
        return {"w": base.w, "b": base.b, "threshold": 0.5}

    synth_X = np.vstack((gen_X, sim_X))
    synth_y = np.concatenate((gen_y, sim_y))
    if not len(synth_y):
        return best

    # Limit class reweighting so that a handful of minority rows cannot dominate a source.
    def source_weights(labels):
        if not len(labels):
            return np.empty(0)
        counts = np.bincount(labels.astype(int), minlength=2)
        weights = np.clip(len(labels) / (2.0 * counts[labels.astype(int)]), 0.5, 2.0)
        return weights / weights.sum()

    gen_weights, sim_weights = source_weights(gen_y), source_weights(sim_y)
    mix_X = np.vstack((real_train_X, synth_X))
    mix_y = np.concatenate((real_train_y, synth_y))
    gen_shares = (0.0, 0.35, 0.70, 1.0) if len(gen_y) and len(sim_y) else (float(bool(len(gen_y))),)
    for alpha in (0.10, 0.20, 0.35, 0.50, 0.65):
        for gen_share in gen_shares:
            weights = np.concatenate((
                np.full(len(real_train_y), 1.0 - alpha),
                alpha * len(real_train_y) * gen_share * gen_weights,
                alpha * len(real_train_y) * (1.0 - gen_share) * sim_weights,
            ))
            consider(train_detector_head(mix_X, mix_y, weights))
    return best
