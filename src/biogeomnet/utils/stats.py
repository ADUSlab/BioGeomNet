"""Statistical procedures for paired model predictions.

Includes percentile bootstrap intervals, a permutation test for Pearson
correlation, paired bootstrap comparisons and DeLong's test for correlated
ROC-AUC estimates.
"""

from __future__ import annotations

import numpy as np


def pearson(pred, true):
    if np.std(pred) < 1e-12 or np.std(true) < 1e-12:
        return 0.0
    return float(np.corrcoef(pred, true)[0, 1])


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def r2(pred, true):
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def bootstrap_ci(pred, true, metric_fn, n_boot=10000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    m = len(true)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, m, m)
        vals[b] = metric_fn(pred[idx], true[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"point": metric_fn(pred, true), "lo": float(lo), "hi": float(hi)}


def permutation_corr(pred, true, n_perm=10000, seed=0):
    """One-sided permutation test: is Pearson r greater than under no relation?"""
    rng = np.random.default_rng(seed)
    obs = pearson(pred, true)
    count = 0
    p = pred.copy()
    for _ in range(n_perm):
        rng.shuffle(p)
        if pearson(p, true) >= obs:
            count += 1
    return {"r": obs, "p_value": (count + 1) / (n_perm + 1)}


def paired_bootstrap_diff(pred_a, pred_b, true, metric_fn, higher_is_better=True,
                          n_boot=10000, seed=0, alpha=0.05):
    """Difference in a metric between model A and B on the same complexes.

    Returns the observed difference (A - B), its 95% CI, and a one-sided p-value
    for 'A is better than B'.
    """
    rng = np.random.default_rng(seed)
    m = len(true)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, m, m)
        diffs[b] = metric_fn(pred_a[idx], true[idx]) - metric_fn(pred_b[idx], true[idx])
    obs = metric_fn(pred_a, true) - metric_fn(pred_b, true)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    if higher_is_better:
        count = int(np.count_nonzero(diffs <= 0))
    else:
        count = int(np.count_nonzero(diffs >= 0))
    p = (count + 1) / (n_boot + 1)
    return {"diff": float(obs), "lo": float(lo), "hi": float(hi), "p_value": p}


def _compute_midrank(x):
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def _fast_delong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive = predictions_sorted_transposed[:, :m]
    negative = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r, :] = _compute_midrank(positive[r, :])
        ty[r, :] = _compute_midrank(negative[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(scores_a, scores_b, labels):
    """Two-sided DeLong test comparing AUC of two score vectors on same labels.

    labels: binary array (1 = positive). Returns AUCs and p-value.
    """
    from scipy import stats

    labels = np.asarray(labels).astype(int)
    order = (-labels).argsort(kind="mergesort")  # positives first
    label_1_count = int(labels.sum())
    preds = np.vstack([scores_a, scores_b])[:, order]
    aucs, cov = _fast_delong(preds, label_1_count)
    l = np.array([[1, -1]])
    var = l @ cov @ l.T
    if var[0, 0] <= 0:
        z, p = 0.0, 1.0
    else:
        z = float((aucs[0] - aucs[1]) / np.sqrt(var[0, 0]))
        p = float(2 * (1 - stats.norm.cdf(abs(z))))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": z, "p_value": p}
