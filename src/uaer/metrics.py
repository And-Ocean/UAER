from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def _rounded_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.round(pred) == np.round(truth)))


def _interval_accuracy(pred: np.ndarray, truth: np.ndarray, bounds: list[float]) -> float:
    # MMSA defines SIMS bins as (lower, upper], so a boundary belongs to the
    # lower class (in particular, label 0 is non-positive).
    pred_bins = np.digitize(pred, bounds[1:-1], right=True)
    truth_bins = np.digitize(truth, bounds[1:-1], right=True)
    return float(np.mean(pred_bins == truth_bins))


def compute_regression_metrics(prediction, target, dataset_name: str) -> dict[str, float]:
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(target, dtype=np.float64).reshape(-1)
    if len(pred) == 0 or len(pred) != len(truth):
        raise ValueError("Predictions and targets must be non-empty and aligned")
    key = dataset_name.upper()
    if key in {"SIMS", "SIMSV2"}:
        pred, truth = np.clip(pred, -1, 1), np.clip(truth, -1, 1)
        mae = float(np.mean(np.abs(pred - truth)))
        corr = float(np.corrcoef(pred, truth)[0, 1]) if len(pred) > 1 else 0.0
        if not np.isfinite(corr):
            corr = 0.0
        pred_sign, truth_sign = pred > 0, truth > 0
        return {
            "Mult_acc_2": round(_interval_accuracy(pred, truth, [-1.01, 0, 1.01]), 4),
            "Mult_acc_3": round(_interval_accuracy(pred, truth, [-1.01, -0.1, 0.1, 1.01]), 4),
            "Mult_acc_5": round(_interval_accuracy(pred, truth, [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]), 4),
            "F1_score": round(float(f1_score(truth_sign, pred_sign, average="weighted")), 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4),
        }
    if key not in {"MOSI", "MOSEI"}:
        raise ValueError(f"Unsupported dataset={dataset_name!r}")
    mae = float(np.mean(np.abs(pred - truth)))
    corr = float(np.corrcoef(pred, truth)[0, 1]) if len(pred) > 1 else 0.0
    if not np.isfinite(corr):
        corr = 0.0
    nonzero = truth != 0
    return {
        "Has0_acc_2": round(float(accuracy_score(truth >= 0, pred >= 0)), 4),
        "Has0_F1_score": round(float(f1_score(truth >= 0, pred >= 0, average="weighted")), 4),
        "Non0_acc_2": round(float(accuracy_score(truth[nonzero] > 0, pred[nonzero] > 0)), 4) if nonzero.any() else 0.0,
        "Non0_F1_score": round(float(f1_score(truth[nonzero] > 0, pred[nonzero] > 0, average="weighted")), 4) if nonzero.any() else 0.0,
        "Mult_acc_5": round(_rounded_accuracy(np.clip(pred, -2, 2), np.clip(truth, -2, 2)), 4),
        "Mult_acc_7": round(_rounded_accuracy(np.clip(pred, -3, 3), np.clip(truth, -3, 3)), 4),
        "MAE": round(mae, 4),
        "Corr": round(corr, 4),
    }
