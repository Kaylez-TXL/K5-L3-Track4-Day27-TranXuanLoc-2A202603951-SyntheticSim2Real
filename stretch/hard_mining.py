"""ST2 · Chạy bằng python -m stretch.hard_mining."""
import argparse
import json
from pathlib import Path

import numpy as np

from lib.io import load_pack
from lib.model import train_detector_head
from stretch.experiment import curated_pool, honest_split, sweep_mix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/my_data"))
    parser.add_argument("--plot", type=Path, help="Lưu biểu đồ so sánh dạng PNG")
    args = parser.parse_args()
    pack = load_pack(args.data)
    split = honest_split(pack)
    synth_X, synth_y = curated_pool(pack, split[2])
    budget = len(synth_y) // 2
    if budget == 0:
        raise ValueError("Cần ít nhất hai mẫu tổng hợp đã làm sạch.")

    base = train_detector_head(*split[:2])
    distance = np.abs(base.predict_proba(synth_X) - 0.5)
    hard = np.argsort(distance, kind="stable")[:budget]
    hard_result = sweep_mix(split, synth_X[hard], synth_y[hard])

    seeds = range(10)
    random_runs = []
    for seed in seeds:
        sample = np.random.default_rng(seed).choice(len(synth_y), budget, replace=False)
        random_runs.append(sweep_mix(split, synth_X[sample], synth_y[sample]))

    comparisons = []
    for hard_row, random_rows in zip(hard_result["sweep"], zip(*(row["sweep"] for row in random_runs))):
        comparisons.append({
            "alpha": hard_row["alpha"],
            **{
                metric: {
                    "hard": hard_row[metric],
                    "random_mean": float(np.mean([row[metric] for row in random_rows])),
                    "random_std": float(np.std([row[metric] for row in random_rows])),
                }
                for metric in ("night_rain_recall", "day_clear_f1")
            },
        })
    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        alphas = [row["alpha"] for row in comparisons]
        for ax, (metric, title) in zip(axes, (
            ("night_rain_recall", "Recall đêm mưa"), ("day_clear_f1", "F1 ban ngày"),
        )):
            random_mean = np.array([row[metric]["random_mean"] for row in comparisons])
            random_std = np.array([row[metric]["random_std"] for row in comparisons])
            ax.plot(alphas, [row[metric]["hard"] for row in comparisons], "o-", label="Hard mining")
            ax.plot(alphas, random_mean, "s-", label="Ngẫu nhiên")
            ax.fill_between(alphas, random_mean - random_std, random_mean + random_std, alpha=0.2)
            ax.set(xlabel="Tỷ lệ trộn α", title=title)
            ax.grid(alpha=0.25)
            ax.legend()
        fig.savefig(args.plot, dpi=150)
        plt.close(fig)
    print(json.dumps({
        "pool_size": len(synth_y),
        "kept_per_arm": budget,
        "training_weight_per_arm": len(split[1]),
        "hard_positive_ratio": float(np.mean(synth_y[hard])),
        "random_seeds": list(seeds),
        "hard_selection": hard_result["selection"],
        "hard_calibration": hard_result["calibration"],
        "random_selected_alphas": [row["selection"]["selected_alpha"] for row in random_runs],
        "comparison": comparisons,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
