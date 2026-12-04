"""
core/forecasting/conformal.py
WP16: Non-Exchangeable Weighted Conformal Prediction Intervals (Baranwal/Tibshirani style)
for individual units and portfolio sums using normalized walk-forward residuals.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(v) == 0:
        return 0.0
    order = np.argsort(v)
    v_s = v[order]
    w_s = np.maximum(0.0, w[order])
    w_sum = float(np.sum(w_s))
    if w_sum <= 0:
        return float(np.quantile(v_s, q))
    cdf = np.cumsum(w_s) / w_sum
    idx = int(np.searchsorted(cdf, float(q), side="left"))
    idx = min(max(0, idx), len(v_s) - 1)
    return float(v_s[idx])


def compute_unit_conformal_intervals(
    y_true_hist: np.ndarray,
    y_pred_hist: np.ndarray,
    y_pred_next: np.ndarray,
    exam_weights: np.ndarray,
    unit_ids: List[str],
) -> List[Dict[str, Any]]:
    """
    y_true_hist, y_pred_hist: shape (F, U) walk-forward out-of-sample folds.
    Returns conformal_pi80 and conformal_pi90 per unit.
    """
    yt = np.asarray(y_true_hist, dtype=float)
    yp = np.asarray(y_pred_hist, dtype=float)
    yn = np.asarray(y_pred_next, dtype=float)
    w = np.asarray(exam_weights, dtype=float)

    _, U = yt.shape
    out: List[Dict[str, Any]] = []
    for ui, uid in enumerate(unit_ids):
        denom = np.sqrt(np.maximum(0.0, yp[:, ui]) + 0.5)
        scores = np.abs(yt[:, ui] - yp[:, ui]) / denom
        q80 = weighted_quantile(scores, w, 0.80)
        q90 = weighted_quantile(scores, w, 0.90)
        scale_next = float(np.sqrt(max(0.0, yn[ui]) + 0.5))
        mu = float(yn[ui])
        out.append({
            "unit_id": uid,
            "conformal_q80_norm": round(q80, 4),
            "conformal_q90_norm": round(q90, 4),
            "conformal_pi80": [round(max(0.0, mu - q80 * scale_next), 2), round(mu + q80 * scale_next, 2)],
            "conformal_pi90": [round(max(0.0, mu - q90 * scale_next), 2), round(mu + q90 * scale_next, 2)],
        })
    return out


def compute_portfolio_conformal_bands(
    sum_residuals_by_k: Dict[int, np.ndarray],
    fold_weights: np.ndarray,
    expected_by_k: Dict[int, float],
) -> Dict[int, Dict[str, Any]]:
    w = np.asarray(fold_weights, dtype=float)
    out: Dict[int, Dict[str, Any]] = {}
    for k, res_arr in sum_residuals_by_k.items():
        r = np.abs(np.asarray(res_arr, dtype=float))
        mu = float(expected_by_k.get(k, 0.0))
        q80 = weighted_quantile(r, w, 0.80)
        q90 = weighted_quantile(r, w, 0.90)
        out[int(k)] = {
            "conformal_pi80": [round(max(0.0, mu - q80), 2), round(min(150.0, mu + q80), 2)],
            "conformal_pi90": [round(max(0.0, mu - q90), 2), round(min(150.0, mu + q90), 2)],
            "half_width_80": round(q80, 2),
            "half_width_90": round(q90, 2),
        }
    return out
