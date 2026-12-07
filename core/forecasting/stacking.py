"""
core/forecasting/stacking.py
WP25.2: Convex Bayesian Stacking (Yao et al., 2018) replacing winner-take-all model selection.
Solves simplex-constrained convex optimization maximizing out-of-fold log predictive density
with L2 shrinkage toward uniform weights.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from scipy.optimize import minimize


def fit_bayesian_stacking(
    log_prob_matrix: np.ndarray,
    model_ids: List[str],
    l2_lambda: float = 0.05,
) -> Dict[str, Any]:
    """
    log_prob_matrix: shape (N_obs, M) of out-of-fold log predictive densities log p_m(y_i | y_{<t}).
    Maximizes sum_i log(sum_m w_m p_{i,m}) - l2_lambda * ||w - w_unif||_2^2
    subject to w_m >= 0, sum(w_m) == 1.
    """
    lp = np.asarray(log_prob_matrix, dtype=float)
    if lp.ndim != 2 or lp.shape[0] == 0 or lp.shape[1] == 0:
        m = len(model_ids)
        w_u = [1.0 / max(1, m)] * m
        return {
            "weights": {mid: round(float(w), 6) for mid, w in zip(model_ids, w_u)},
            "weights_array": w_u,
            "objective": 0.0,
            "converged": False,
            "l2_lambda": float(l2_lambda),
        }

    N, M = lp.shape
    w_unif = np.full(M, 1.0 / M, dtype=float)
    # Numerically stable log-sum-exp normalization per observation
    row_max = np.max(lp, axis=1, keepdims=True)
    P_scaled = np.exp(np.clip(lp - row_max, -50.0, 0.0))

    lam = float(max(0.0, l2_lambda))

    def neg_objective_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        w_c = np.maximum(0.0, w)
        mix = np.maximum(1e-15, P_scaled @ w_c)
        ll = float(np.sum(np.log(mix)))
        diff = w_c - w_unif
        pen = lam * float(np.dot(diff, diff))
        # Negative for minimization
        obj = -(ll - pen)
        # Gradient of -(ll - pen): -(P_scaled^T (1/mix)) + 2*lam*(w - w_unif)
        grad_ll = P_scaled.T @ (1.0 / mix)
        grad = -grad_ll + 2.0 * lam * diff
        return obj, grad

    bounds = [(0.0, 1.0)] * M
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(M, dtype=float)},)
    res = minimize(
        neg_objective_and_grad,
        x0=w_unif.copy(),
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w_opt = np.maximum(0.0, np.asarray(res.x, dtype=float))
    w_sum = float(np.sum(w_opt))
    if w_sum > 0:
        w_opt = w_opt / w_sum
    else:
        w_opt = w_unif.copy()

    return {
        "weights": {mid: round(float(w), 6) for mid, w in zip(model_ids, w_opt)},
        "weights_array": [float(w) for w in w_opt],
        "objective": round(float(-res.fun), 6),
        "converged": bool(res.success),
        "l2_lambda": lam,
        "n_observations": int(N),
    }
