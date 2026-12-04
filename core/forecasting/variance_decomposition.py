"""
core/forecasting/variance_decomposition.py
WP15: Paired-Reexam One-Way Random-Effects ANOVA Variance Decomposition.
Separates within-cycle re-exam noise from between-cycle structural drift.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def compute_paired_variance_decomposition(
    counts_matrix: np.ndarray,
    cycle_groups: List[str],
    unit_ids: List[str],
    unit_subjects: List[str],
    base_half_life: float = 4.5,
    shrinkage_k: float = 3.0,
) -> Dict[str, Any]:
    """
    counts_matrix: shape (E, U) normalized counts per paper.
    cycle_groups: length E list of cycle group labels (e.g., '67th', '67th', '70th', '70th').
    """
    Q = np.asarray(counts_matrix, dtype=float)
    E, U = Q.shape

    grp_indices: Dict[str, List[int]] = {}
    ordered_grps: List[str] = []
    for i, g in enumerate(cycle_groups):
        if g not in grp_indices:
            grp_indices[g] = []
            ordered_grps.append(g)
        grp_indices[g].append(i)

    paired_grps = [g for g in ordered_grps if len(grp_indices[g]) >= 2]
    P = len(paired_grps)

    cycle_means = np.vstack([np.mean(Q[grp_indices[g], :], axis=0) for g in ordered_grps])  # (G, U)
    s2_between_raw = np.var(cycle_means, axis=0, ddof=1) if len(ordered_grps) > 1 else np.zeros(U, dtype=float)

    if P > 0:
        sq_diffs = np.zeros(U, dtype=float)
        for g in paired_grps:
            i1, i2 = grp_indices[g][0], grp_indices[g][1]
            sq_diffs += (Q[i1, :] - Q[i2, :]) ** 2
        sigma2_within = sq_diffs / (2.0 * P)
    else:
        sigma2_within = np.zeros(U, dtype=float)

    sigma2_between = np.maximum(0.0, s2_between_raw - 0.5 * sigma2_within)
    raw_rho = sigma2_between / (sigma2_between + sigma2_within + 1e-9)

    # Empirical Bayes shrinkage of rho_drift toward subject mean
    subj_rhos: Dict[str, List[float]] = {}
    for u_idx, sid in enumerate(unit_subjects):
        subj_rhos.setdefault(sid, []).append(float(raw_rho[u_idx]))
    subj_mean_rho = {sid: float(np.mean(vals)) for sid, vals in subj_rhos.items()}

    wt_data = P / (P + shrinkage_k) if P > 0 else 0.0
    units_out: List[Dict[str, Any]] = []
    for u_idx, uid in enumerate(unit_ids):
        sid = unit_subjects[u_idx]
        rho_shrunk = float(wt_data * raw_rho[u_idx] + (1.0 - wt_data) * subj_mean_rho.get(sid, 0.5))
        # High drift (rho -> 1) => shorter HL (2.5y); high within-cycle noise (rho -> 0) => longer HL (6.5y)
        adaptive_hl = float(np.clip(6.5 - 4.0 * rho_shrunk, 2.5, 6.5))
        units_out.append({
            "unit_id": uid,
            "subject_id": sid,
            "sigma2_within": round(float(sigma2_within[u_idx]), 6),
            "sigma2_between": round(float(sigma2_between[u_idx]), 6),
            "raw_drift_ratio": round(float(raw_rho[u_idx]), 6),
            "rho_drift_shrunk": round(rho_shrunk, 6),
            "adaptive_half_life_years": round(adaptive_hl, 4),
        })

    return {
        "n_cycle_groups": len(ordered_grps),
        "n_paired_cycles": P,
        "base_half_life_years": float(base_half_life),
        "units": units_out,
    }
