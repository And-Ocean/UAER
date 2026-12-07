from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cflaua.metrics import compute_regression_metrics
from cflaua.utils import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize router seeds and ensemble their UAER predictions.")
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--dataset_name", choices=["MOSI", "MOSEI", "SIMS", "SIMSV2"], required=True)
    args = parser.parse_args()
    root = Path(args.run_root)
    seed_dirs = sorted(path for path in root.glob("seed_*") if (path / "metrics.json").exists())
    if len(seed_dirs) < 2:
        raise ValueError(f"Need at least two completed router seeds under {root}")
    metrics, predictions, labels, indices = [], [], [], []
    for directory in seed_dirs:
        with (directory / "metrics.json").open("r", encoding="utf-8") as handle:
            metrics.append(json.load(handle))
        with (directory / "samples_test.csv").open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        current_indices = [int(row["index"]) for row in rows]
        current_labels = [float(row["label"]) for row in rows]
        if indices and (indices != current_indices or not np.allclose(labels, current_labels)):
            raise ValueError(f"Router seed predictions are misaligned: {directory}")
        indices, labels = current_indices, current_labels
        predictions.append([float(row["cflaua"]) for row in rows])
    ensemble = np.mean(np.asarray(predictions), axis=0)
    per_seed_mae = [item["test_predictions"]["cflaua"]["MAE"] for item in metrics]
    summary = {
        "num_router_seeds": len(seed_dirs),
        "seed_dirs": [str(path) for path in seed_dirs],
        "cflaua_seed_mae_mean": round(float(np.mean(per_seed_mae)), 6),
        "cflaua_seed_mae_std": round(float(np.std(per_seed_mae)), 6),
        "router_ensemble": compute_regression_metrics(ensemble, labels, args.dataset_name),
    }
    save_json(root / "ensemble_metrics.json", summary)
    with (root / "ensemble_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "label", "prediction"])
        writer.writerows(zip(indices, labels, ensemble.tolist()))
    print(summary)


if __name__ == "__main__":
    main()
