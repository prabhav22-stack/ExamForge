"""
core/forecasting/conformal.py
WP16 + WP25.4 + WP28.2: Non-Exchangeable Weighted Conformal Prediction Intervals
(Barber et al., 2023) with rho=0.92 finite-sample feasibility and explicit parametric fallback logging.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _effective_conformal_cap(weights: np.ndarray) -> float:
    w = np.maximum(0.0, np.asarray(weights, dtype=float))
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return 0.0
    w_inf = float(np.max(w))
    return float(w_sum / (w_sum + w_inf))


def weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    q: float,
    finite_sample_plus_one: bool = True,
) -> float:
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
    denom = w_sum + (float(np.max(w_s)) if finite_sample_plus_one else 0.0)
    cdf = np.cumsum(w_s) / max(1e-12, denom)
    idx = int(np.searchsorted(cdf, float(q), side="left"))
    idx = min(max(0, idx), len(v_s) - 1)
    return float(v_s[idx])


def compute_unit_conformal_intervals(
    y_true_hist: np.ndarray,
    y_pred_hist: np.ndarray,
    y_pred_next: np.ndarray,
    exam_weights: np.ndarray,
    unit_ids: List[str],
    recency_rho: float = 0.92,
    parametric_pi80: Optional[List[Tuple[float, float]]] = None,
) -> List[Dict[str, Any]]:
    """
    y_true_hist, y_pred_hist: shape (F, U) walk-forward out-of-sample folds.
    Applies Barber et al. (2023) exponential recency weights rho^(F - 1 - i) (default rho=0.92).
    When sum(w)/(sum(w)+w_inf) < q (e.g. q=0.90 at F < 16 or q=0.80 at F < 5), automatically blends/falls
    back to analytic posterior-predictive intervals and logs `conformal_fallback_used: True`.
    """
    yt = np.asarray(y_true_hist, dtype=float)
    yp = np.asarray(y_pred_hist, dtype=float)
    yn = np.asarray(y_pred_next, dtype=float)
    w_in = np.asarray(exam_weights, dtype=float)

    F, _ = yt.shape
    rho = float(min(0.999, max(0.1, recency_rho)))
    rec_w = np.array([rho ** (F - 1 - i) for i in range(F)], dtype=float)
    w = np.maximum(0.0, w_in) * rec_w if len(w_in) == F else rec_w
    max_att_q = _effective_conformal_cap(w)
    fallback_q80 = bool(max_att_q < 0.80 or F < 6)
    fallback_q90 = bool(max_att_q < 0.90 or F < 6)
    blend_alpha_80 = 0.0 if max_att_q < 0.80 else min(1.0, float(F) / 6.0)
    blend_alpha_90 = 0.0 if max_att_q < 0.90 else min(1.0, float(F) / 6.0)

    out: List[Dict[str, Any]] = []
    for ui, uid in enumerate(unit_ids):
        denom = np.sqrt(np.maximum(0.0, yp[:, ui]) + 0.5)
        scores = np.abs(yt[:, ui] - yp[:, ui]) / denom
        q80 = weighted_quantile(scores, w, 0.80, finite_sample_plus_one=True)
        q90 = weighted_quantile(scores, w, 0.90, finite_sample_plus_one=True)
        scale_next = float(np.sqrt(max(0.0, yn[ui]) + 0.5))
        mu = float(max(0.0, yn[ui]))

        lo_c80 = max(0.0, mu - q80 * scale_next)
        hi_c80 = max(mu, mu + q80 * scale_next)
        lo_c90 = max(0.0, mu - q90 * scale_next)
        hi_c90 = max(mu, mu + q90 * scale_next)

        if parametric_pi80 is not None and ui < len(parametric_pi80):
            p_lo80, p_hi80 = float(parametric_pi80[ui][0]), float(parametric_pi80[ui][1])
        else:
            p_sd80 = 1.2816 * float(np.sqrt(max(0.25, mu)))
            p_lo80, p_hi80 = max(0.0, mu - p_sd80), mu + p_sd80

        p_sd90 = 1.6449 * float(np.sqrt(max(0.25, mu)))
        p_lo90, p_hi90 = max(0.0, mu - p_sd90), mu + p_sd90

        lo_80 = max(0.0, min(mu, blend_alpha_80 * lo_c80 + (1.0 - blend_alpha_80) * p_lo80))
        hi_80 = max(mu, blend_alpha_80 * hi_c80 + (1.0 - blend_alpha_80) * p_hi80)
        lo_90 = max(0.0, min(lo_80, blend_alpha_90 * lo_c90 + (1.0 - blend_alpha_90) * p_lo90))
        hi_90 = max(hi_80, blend_alpha_90 * hi_c90 + (1.0 - blend_alpha_90) * p_hi90)

        out.append({
            "unit_id": uid,
            "conformal_q80_norm": round(q80, 4),
            "conformal_q90_norm": round(q90, 4),
            "conformal_pi80": [round(lo_80, 2), round(hi_80, 2)],
            "conformal_pi90": [round(lo_90, 2), round(hi_90, 2)],
            "small_t_blend_alpha": round(blend_alpha_80, 4),
            "conformal_max_attainable_q": round(max_att_q, 4),
            "conformal_fallback_used": bool(fallback_q80 or fallback_q90),
            "conformal_fallback_q80": fallback_q80,
            "conformal_fallback_q90": fallback_q90,
        })
    return out


def compute_portfolio_conformal_bands(
    sum_residuals_by_k: Dict[int, np.ndarray],
    fold_weights: np.ndarray,
    expected_by_k: Dict[int, float],
    recency_rho: float = 0.92,
) -> Dict[int, Dict[str, Any]]:
    w_in = np.asarray(fold_weights, dtype=float)
    rho = float(min(0.999, max(0.1, recency_rho)))
    out: Dict[int, Dict[str, Any]] = {}
    for k, res_arr in sum_residuals_by_k.items():
        r = np.abs(np.asarray(res_arr, dtype=float))
        n = len(r)
        rec_w = np.array([rho ** (n - 1 - i) for i in range(n)], dtype=float)
        w = np.maximum(0.0, w_in) * rec_w if len(w_in) == n else rec_w
        max_att_q = _effective_conformal_cap(w)
        mu = float(expected_by_k.get(k, 0.0))
        q80 = weighted_quantile(r, w, 0.80, finite_sample_plus_one=True)
        q90 = weighted_quantile(r, w, 0.90, finite_sample_plus_one=True)
        out[int(k)] = {
            "conformal_pi80": [round(max(0.0, mu - q80), 2), round(min(150.0, mu + q80), 2)],
            "conformal_pi90": [round(max(0.0, mu - q90), 2), round(min(150.0, mu + q90), 2)],
            "half_width_80": round(q80, 2),
            "half_width_90": round(q90, 2),
            "conformal_max_attainable_q": round(max_att_q, 4),
            "conformal_fallback_used": bool(max_att_q < 0.80 or max_att_q < 0.90),
        }
    return out
