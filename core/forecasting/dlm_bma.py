"""
core/forecasting/dlm_bma.py
WP15: Conjugate Gamma-Poisson Dynamic Linear Model (West-Harrison) + Walk-Forward BMA Stacking.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.special import gammaln


def _negbin_log_pred(k: float, a_prior: float, b_prior: float) -> float:
    """One-step-ahead conjugate Gamma-Poisson predictive NegBin log-probability."""
    k_int = max(0, int(round(k)))
    a = max(1e-6, float(a_prior))
    b = max(1e-6, float(b_prior))
    p = b / (b + 1.0)
    return float(
        gammaln(k_int + a) - gammaln(a) - gammaln(k_int + 1.0)
        + a * np.log(max(1e-12, p)) + k_int * np.log(max(1e-12, 1.0 - p))
    )


def fit_conjugate_dlm(
    counts_by_cycle: np.ndarray,
    unit_ids: List[str],
    unit_subjects: List[str],
    discount_grid: Sequence[float] = (0.65, 0.75, 0.85, 0.95, 1.0),
    prior_a: float = 1.0,
    prior_b: float = 1.0,
) -> Dict[str, Any]:
    """
    counts_by_cycle: shape (G, U) ordered chronologically by cycle_group.
    Selects subject-specific adaptive discount factor delta_s via prequential log score.
    """
    Q = np.asarray(counts_by_cycle, dtype=float)
    G, U = Q.shape
    uniq_subjects = sorted(set(unit_subjects))
    subj_to_units = {s: [i for i, sid in enumerate(unit_subjects) if sid == s] for s in uniq_subjects}

    # Prequential score for each (subject, delta)
    subj_best_delta: Dict[str, float] = {}
    for sid in uniq_subjects:
        u_idxs = subj_to_units[sid]
        best_d = 0.85
        best_ll = -1e18
        for d in discount_grid:
            ll_sum = 0.0
            for ui in u_idxs:
                a, b = float(prior_a), float(prior_b)
                for t in range(G):
                    a_pred = d * a
                    b_pred = d * b
                    if t >= 1:
                        ll_sum += _negbin_log_pred(Q[t, ui], a_pred, b_pred)
                    a = a_pred + float(Q[t, ui])
                    b = b_pred + 1.0
            if ll_sum > best_ll:
                best_ll = ll_sum
                best_d = float(d)
        subj_best_delta[sid] = best_d

    units_out: List[Dict[str, Any]] = []
    for ui, uid in enumerate(unit_ids):
        sid = unit_subjects[ui]
        d = subj_best_delta[sid]
        a, b = float(prior_a), float(prior_b)
        for t in range(G):
            a = d * a + float(Q[t, ui])
            b = d * b + 1.0
        a_next = d * a
        b_next = d * b
        mean_next = a_next / max(1e-9, b_next)
        units_out.append({
            "unit_id": uid,
            "subject_id": sid,
            "discount_delta": d,
            "a_post": round(float(a_next), 6),
            "b_post": round(float(b_next), 6),
            "expected_q_dlm": round(float(mean_next), 6),
        })

    return {
        "subject_discount_rates": subj_best_delta,
        "units": units_out,
    }


def compute_bma_stacking_weights(
    model_losses: Dict[str, float],
    temperature: float = 0.25,
) -> Dict[str, float]:
    """
    Walk-forward BMA / Softmax stacking weights over candidate models
    using strictly out-of-sample composite loss.
    """
    if not model_losses:
        return {}
    names = list(model_losses.keys())
    losses = np.array([float(model_losses[k]) for k in names], dtype=float)
    min_l = float(np.min(losses))
    temp = max(1e-4, float(temperature))
    exps = np.exp(np.clip(-(losses - min_l) / temp, -30.0, 0.0))
    w = exps / float(np.sum(exps))
    return {k: round(float(wi), 6) for k, wi in zip(names, w)}
