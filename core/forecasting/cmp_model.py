"""
core/forecasting/cmp_model.py
WP15: Conway-Maxwell-Poisson (CMP) Unified Under-/Over-Dispersion Count Model.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp


_LOG_FACT_CACHE: Dict[int, np.ndarray] = {}


def _get_log_fact(k_max: int) -> np.ndarray:
    if k_max not in _LOG_FACT_CACHE:
        k = np.arange(0, k_max + 1, dtype=float)
        _LOG_FACT_CACHE[k_max] = gammaln(k + 1.0)
    return _LOG_FACT_CACHE[k_max]


def cmp_log_z(lam: float, nu: float, k_max: int = 60) -> float:
    k = np.arange(0, k_max + 1, dtype=float)
    log_terms = k * np.log(max(1e-12, float(lam))) - float(nu) * _get_log_fact(k_max)
    return float(logsumexp(log_terms))


def cmp_pmf(k_arr: np.ndarray, lam: float, nu: float, k_max: int = 60) -> np.ndarray:
    k_vals = np.asarray(k_arr, dtype=float)
    lz = cmp_log_z(lam, nu, k_max=k_max)
    log_p = k_vals * np.log(max(1e-12, float(lam))) - float(nu) * gammaln(k_vals + 1.0) - lz
    return np.exp(np.clip(log_p, -50.0, 0.0))


def cmp_moments(lam: float, nu: float, k_max: int = 60) -> Tuple[float, float]:
    k = np.arange(0, k_max + 1, dtype=float)
    probs = cmp_pmf(k, lam, nu, k_max=k_max)
    probs = probs / max(1e-12, float(np.sum(probs)))
    mean = float(np.sum(k * probs))
    var = float(np.sum(((k - mean) ** 2) * probs))
    return mean, var


def fit_cmp_units(
    counts_matrix: np.ndarray,
    exam_weights: np.ndarray,
    unit_ids: List[str],
    tau_reg: float = 2.0,
    k_max: int = 60,
) -> Dict[str, Any]:
    """
    Fits penalized profile MLE for (log_lam, log_nu) per unit with Poisson shrinkage (log_nu -> 0).
    """
    Q = np.asarray(counts_matrix, dtype=float)
    w = np.asarray(exam_weights, dtype=float)
    w = w / max(1e-9, float(np.mean(w)))
    _, U = Q.shape

    units_out: List[Dict[str, Any]] = []
    for ui, uid in enumerate(unit_ids):
        y = np.maximum(0.0, Q[:, ui])
        mu0 = max(0.05, float(np.sum(w * y) / max(1e-9, np.sum(w))))

        def _neg_obj(params: np.ndarray) -> float:
            log_lam, log_nu = float(params[0]), float(params[1])
            lam = float(np.exp(np.clip(log_lam, -6.0, 5.0)))
            nu = float(np.exp(np.clip(log_nu, -1.5, 1.5)))
            lz = cmp_log_z(lam, nu, k_max=k_max)
            ll = float(np.sum(w * (y * np.log(lam) - nu * gammaln(y + 1.0) - lz)))
            penalty = 0.5 * float(tau_reg) * (log_nu ** 2)
            return -ll + penalty

        res = minimize(
            _neg_obj,
            x0=np.array([np.log(mu0), 0.0], dtype=float),
            bounds=[(-6.0, 5.0), (-1.5, 1.5)],
            method="L-BFGS-B",
            options={"maxiter": 25},
        )
        lam_hat = float(np.exp(res.x[0]))
        nu_hat = float(np.exp(res.x[1]))
        mean_hat, var_hat = cmp_moments(lam_hat, nu_hat, k_max=k_max)
        p0 = float(cmp_pmf(np.array([0.0]), lam_hat, nu_hat, k_max=k_max)[0])
        regime = (
            "underdispersed_staple" if nu_hat > 1.15
            else ("overdispersed_wildcard" if nu_hat < 0.85 else "near_poisson")
        )
        units_out.append({
            "unit_id": uid,
            "cmp_lambda": round(lam_hat, 6),
            "cmp_nu": round(nu_hat, 6),
            "cmp_mean": round(mean_hat, 6),
            "cmp_var": round(var_hat, 6),
            "cmp_prob_ge_1": round(max(0.0, min(1.0, 1.0 - p0)), 6),
            "dispersion_regime": regime,
        })

    return {"tau_reg": float(tau_reg), "units": units_out}
