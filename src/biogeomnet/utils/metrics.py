"""Regression metrics, computed on the real pK scale (after de-standardising)."""

from __future__ import annotations

import numpy as np


def regression_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).ravel()
    true = np.asarray(true, dtype=np.float64).ravel()
    if pred.size == 0 or pred.shape != true.shape:
        raise ValueError("Prediction and target arrays must be non-empty and have equal length")
    err = pred - true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))

    if pred.std() < 1e-8 or true.std() < 1e-8:
        pearson = 0.0
    else:
        pearson = float(np.corrcoef(pred, true)[0, 1])

    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"rmse": rmse, "mae": mae, "pearson": pearson, "r2": r2}
