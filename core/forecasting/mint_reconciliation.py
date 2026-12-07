"""
core/forecasting/mint_reconciliation.py
WP25.3: Non-Negative Minimum-Trace (NN-MinT) Coherent Hierarchical Reconciliation.
Links Total (150) -> Subjects -> Units -> Subtopics via constrained convex QP
with Ledoit-Wolf / diagonal-shrunk PSD covariance and exact zero-clipping conservation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from scipy.optimize import minimize


def _ensure_psd(mat: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clamped = np.maximum(float(min_eig), eigvals)
    return (eigvecs * eigvals_clamped) @ eigvecs.T


def mint_reconcile_hierarchy(
    y_hat_subjects: np.ndarray,
    y_hat_units: np.ndarray,
    y_hat_subtopics: np.ndarray,
    unit_to_subject_idx: List[int],
    subtopic_to_unit_idx: List[int],
    total_target: float = 150.0,
    residuals_bottom: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Constructs summing matrix S of shape (1 + S_cnt + U_cnt + M_cnt, M_cnt),
    builds Ledoit-Wolf / diagonal-shrunk PSD covariance W_h (eigvals >= 1e-6),
    and solves the convex QP:
        min_{b >= 0, sum(b) = total_target} (S b - y_hat)^T W_h^{-1} (S b - y_hat)
    guaranteeing exact hierarchical conservation without post-hoc clipping.
    """
    S_cnt = len(y_hat_subjects)
    U_cnt = len(y_hat_units)
    M_cnt = len(y_hat_subtopics)

    n_all = 1 + S_cnt + U_cnt + M_cnt
    S = np.zeros((n_all, M_cnt), dtype=float)
    S[0, :] = 1.0
    for m_idx in range(M_cnt):
        u_idx = subtopic_to_unit_idx[m_idx]
        s_idx = unit_to_subject_idx[u_idx]
        S[1 + s_idx, m_idx] = 1.0
        S[1 + S_cnt + u_idx, m_idx] = 1.0
        S[1 + S_cnt + U_cnt + m_idx, m_idx] = 1.0

    y_hat = np.concatenate([
        np.array([float(total_target)], dtype=float),
        np.asarray(y_hat_subjects, dtype=float),
        np.asarray(y_hat_units, dtype=float),
        np.asarray(y_hat_subtopics, dtype=float),
    ])

    # Shrunk PSD covariance W_h (eigenvalue floor 1e-6)
    w_diag = np.maximum(0.05, y_hat)
    n_top = 1 + S_cnt + U_cnt
    W_inv_top = np.diag(1.0 / w_diag[:n_top])

    if residuals_bottom is not None and residuals_bottom.shape[0] >= 2 and residuals_bottom.shape[1] == M_cnt:
        try:
            from sklearn.covariance import LedoitWolf

            lw = LedoitWolf(assume_centered=False).fit(residuals_bottom)
            cov_b = lw.covariance_
        except Exception:
            cov_emp = np.cov(residuals_bottom, rowvar=False)
            cov_b = 0.5 * cov_emp + 0.5 * np.diag(np.diag(cov_emp))
        W_bot = _ensure_psd(0.5 * cov_b + 0.5 * np.diag(w_diag[n_top:]), min_eig=1e-6)
        W_inv_bot = np.linalg.inv(W_bot)
    else:
        W_bot = np.diag(w_diag[n_top:])
        W_inv_bot = np.diag(1.0 / w_diag[n_top:])

    # Assert PSD on bottom block
    min_eig_obs = float(np.min(np.linalg.eigvalsh(0.5 * (W_bot + W_bot.T))))
    assert min_eig_obs >= 1e-6 - 1e-12, f"W_h not PSD: min_eig={min_eig_obs}"

    # Block-structured W_h^{-1}
    S_top = S[:n_top, :]
    S_bot = S[n_top:, :]
    y_top = y_hat[:n_top]
    y_bot = y_hat[n_top:]

    Q_mat = S_top.T @ W_inv_top @ S_top + S_bot.T @ W_inv_bot @ S_bot + 1e-10 * np.eye(M_cnt)
    rhs = S_top.T @ W_inv_top @ y_top + S_bot.T @ W_inv_bot @ y_bot

    b0 = np.maximum(0.0, np.asarray(y_hat_subtopics, dtype=float))
    b0_sum = float(np.sum(b0))
    if b0_sum > 0:
        b0 = b0 * (float(total_target) / b0_sum)
    else:
        b0 = np.full(M_cnt, float(total_target) / max(1, M_cnt), dtype=float)

    def qp_obj_grad(b: np.ndarray) -> tuple[float, np.ndarray]:
        Qb = Q_mat @ b
        val = float(0.5 * np.dot(b, Qb) - np.dot(rhs, b))
        grad = Qb - rhs
        return val, grad

    bounds = [(0.0, float(total_target))] * M_cnt
    constraints = (
        {"type": "eq", "fun": lambda b: float(np.sum(b) - total_target), "jac": lambda b: np.ones(M_cnt, dtype=float)},
    )
    res = minimize(
        qp_obj_grad,
        x0=b0,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    bottom_mint = np.asarray(res.x, dtype=float)
    # Only machine-epsilon zero clamp (-1e-9 -> 0.0) if solver left numerical dust
    bottom_mint = np.where((bottom_mint < 0.0) & (bottom_mint >= -1e-7), 0.0, bottom_mint)
    assert np.all(bottom_mint >= 0.0), f"NN-MinT returned negative values: min={np.min(bottom_mint)}"
    assert abs(float(np.sum(bottom_mint)) - float(total_target)) < 1e-5, (
        f"NN-MinT sum mismatch: {np.sum(bottom_mint)} vs {total_target}"
    )

    y_tilde = S @ bottom_mint
    return {
        "total": float(y_tilde[0]),
        "subjects": y_tilde[1 : 1 + S_cnt],
        "units": y_tilde[1 + S_cnt : 1 + S_cnt + U_cnt],
        "subtopics": y_tilde[1 + S_cnt + U_cnt :],
        "nn_mint_converged": bool(res.success),
        "min_covariance_eig": round(min_eig_obs, 8),
    }
