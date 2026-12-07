"""
core/forecasting/beta_binomial.py
Level 2/3: Empirical Bayes Beta-Binomial Binary Appearance Forecast
for every canonical Unit and granular Subtopic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from scipy import stats


def fit_beta_binomial_binary(
    counts_matrix: np.ndarray,
    item_ids: List[str],
    item_subjects: List[str],
    active_totals: np.ndarray,
    decay: float = 1.0,
    total_questions: int = 150,
    nb_probs: Optional[Dict[str, float]] = None,
    divergence_threshold: float = 0.12,
    exam_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fits Subject-Grouped Empirical Bayes Beta-Binomial on binary appearance y_e = I(q_e >= 1).
    Falls back to Jeffreys prior (0.5, 0.5) if variance exceeds Bernoulli bound or < 3 items.
    """
    Q = np.asarray(counts_matrix, dtype=float)
    Y = (Q >= 1).astype(float)
    n_exams, n_items = Y.shape
    N_e = np.asarray(active_totals, dtype=float)

    w_tilde = (
        np.asarray(exam_weights, dtype=float)
        if exam_weights is not None
        else np.array([decay ** (n_exams - 1 - idx) for idx in range(n_exams)], dtype=float)
    )
    tau_e = N_e / float(total_questions)
    E_eff = float(np.sum(w_tilde * tau_e))

    # WP28.2 (F14): Weight binary presence indicator by exposure tau_e so 0 <= k_eff <= E_eff strictly
    k_eff = np.sum((w_tilde * tau_e)[:, None] * Y, axis=0)
    assert np.all(k_eff >= -1e-12) and np.all(k_eff <= E_eff + 1e-12), (
        f"Beta-Binomial exposure invariant violated: max(k_eff)={np.max(k_eff)} > E_eff={E_eff}"
    )
    rates = np.clip(k_eff / max(1e-9, E_eff), 0.0, 1.0)

    subj_groups: Dict[str, List[int]] = {}
    for idx, sid in enumerate(item_subjects):
        subj_groups.setdefault(sid, []).append(idx)

    priors: Dict[str, Dict[str, float]] = {}
    for sid, idxs in subj_groups.items():
        if len(idxs) >= 3:
            mu0 = float(np.mean(rates[idxs]))
            s02 = float(np.var(rates[idxs], ddof=1))
            if 0.0 < mu0 < 1.0 and s02 > 1e-8 and s02 < mu0 * (1.0 - mu0):
                kappa = (mu0 * (1.0 - mu0) / s02) - 1.0
                a0 = max(0.5, mu0 * kappa)
                b0 = max(0.5, (1.0 - mu0) * kappa)
            else:
                a0, b0 = 0.5, 0.5
        else:
            a0, b0 = 0.5, 0.5
        priors[sid] = {"alpha_0": round(a0, 4), "beta_0": round(b0, 4)}

    items_out: List[Dict[str, Any]] = []
    for j, iid in enumerate(item_ids):
        sid = item_subjects[j]
        a0 = priors[sid]["alpha_0"]
        b0 = priors[sid]["beta_0"]

        a_post = float(a0 + k_eff[j])
        b_post = float(b0 + max(0.0, E_eff - k_eff[j]))
        p_bb = float(np.clip(a_post / (a_post + b_post), 0.0, 1.0))
        ci_low = float(np.clip(stats.beta.ppf(0.05, a_post, b_post), 0.0, 1.0))
        ci_high = float(np.clip(stats.beta.ppf(0.95, a_post, b_post), 0.0, 1.0))

        p_nb = nb_probs.get(iid) if nb_probs else None
        div = abs(p_bb - float(p_nb)) if p_nb is not None else 0.0
        div_flag = (p_nb is not None) and (div > divergence_threshold)

        items_out.append({
            "item_id": iid,
            "subject_id": sid,
            "appearances_k": int(np.sum(Y[:, j])),
            "total_exams_E": int(n_exams),
            "k_eff": round(float(k_eff[j]), 4),
            "E_eff": round(E_eff, 4),
            "prob_bb_ge_1": round(p_bb, 4),
            "ci_90_lower": round(ci_low, 4),
            "ci_90_upper": round(ci_high, 4),
            "alpha_post": round(a_post, 4),
            "beta_post": round(b_post, 4),
            "prob_nb_ge_1": None if p_nb is None else round(float(p_nb), 4),
            "nb_bb_divergence": round(div, 4),
            "divergence_flag": bool(div_flag),
        })

    return {"decay": decay, "E_eff": round(E_eff, 4), "priors": priors, "items": items_out}
