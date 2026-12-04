"""
core/forecasting/mint_reconciliation.py
WP15: Minimum-Trace (MinT) Coherent Hierarchical Reconciliation with Non-Negativity & IPF Raking.
Links Total (150) -> Subjects -> Units -> Subtopics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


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
    solves MinT projection y_tilde = S (S^T W^{-1} S)^{-1} S^T W^{-1} y_hat,
    clips >= 0, and applies IPF raking so all levels sum coherently to total_target.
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

    # Shrinkage-regularized diagonal covariance W (with tiny ridge for invertibility)
    w_diag = np.maximum(0.05, y_hat)
    if residuals_bottom is not None and residuals_bottom.shape[0] >= 2 and residuals_bottom.shape[1] == M_cnt:
        res_var = np.var(residuals_bottom, axis=0, ddof=1)
        w_diag[1 + S_cnt + U_cnt:] = np.maximum(0.02, 0.5 * res_var + 0.5 * w_diag[1 + S_cnt + U_cnt:])

    W_inv = np.diag(1.0 / w_diag)
    St_W_inv = S.T @ W_inv
    gram = St_W_inv @ S + 1e-8 * np.eye(M_cnt)
    bottom_mint = np.linalg.solve(gram, St_W_inv @ y_hat)
    bottom_mint = np.maximum(0.0, bottom_mint)

    # Exact IPF raking to sum identically to total_target (and preserve positivity)
    b_sum = float(np.sum(bottom_mint))
    if b_sum > 0:
        bottom_mint = bottom_mint * (float(total_target) / b_sum)
    else:
        bottom_mint = np.full(M_cnt, float(total_target) / max(1, M_cnt), dtype=float)

    y_tilde = S @ bottom_mint
    return {
        "total": float(y_tilde[0]),
        "subjects": y_tilde[1:1 + S_cnt],
        "units": y_tilde[1 + S_cnt:1 + S_cnt + U_cnt],
        "subtopics": y_tilde[1 + S_cnt + U_cnt:],
    }
