"""
core/forecasting/gamma_poisson.py
Level 2: Unit-Level Empirical Bayes Gamma-Poisson -> Negative Binomial Predictive Engine
with Hurdle-Negative Binomial zero-inflation check and exact zero-truncated severity support.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


def _zero_truncated_negbin_pmf(c: int, r: float, p: float) -> float:
    if c <= 0:
        return 0.0
    p0 = float(p ** r)
    if p0 >= 1.0 - 1e-12:
        return 1.0 if c == 1 else 0.0
    return float(stats.nbinom.pmf(c, r, p) / (1.0 - p0))


def fit_gamma_poisson_units(
    unit_counts_matrix: np.ndarray,
    active_totals: np.ndarray,
    unit_ids: List[str],
    unit_subjects: List[str],
    decay: float = 1.0,
    total_questions: int = 150,
    hurdle_excess_threshold: float = 0.15,
    bb_appearance_probs: Optional[Dict[str, float]] = None,
    use_hurdle_where_flagged: bool = False,
    exam_weights: Optional[np.ndarray] = None,
    b0_bounds: Tuple[float, float] = (0.5, 4.0),
    prior_df: float = 5.0,
    cycle_groups: Optional[List[str]] = None,
    post68_mask: Optional[np.ndarray] = None,
    cycle_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fits Subject-Grouped Empirical Bayes Gamma-Poisson -> NegBin predictive distribution
    with WP7 calibrated b0_bounds, shrinkage diagnostics, and cross-exam volatility telemetry.
    """
    Q = np.asarray(unit_counts_matrix, dtype=float)
    N_e = np.asarray(active_totals, dtype=float)
    n_exams, n_units = Q.shape
    if n_exams == 0 or n_units == 0:
        raise ValueError("unit_counts_matrix must be non-empty")

    w_tilde = (
        np.asarray(exam_weights, dtype=float)
        if exam_weights is not None
        else np.array([decay ** (n_exams - 1 - idx) for idx in range(n_exams)], dtype=float)
    )
    tau_e = N_e / float(total_questions)
    E_eff = float(np.sum(w_tilde * tau_e))

    S_u = np.sum(w_tilde[:, None] * Q, axis=0)
    q_bar = S_u / max(1e-9, E_eff)

    # Pooled MoM fallback across all items when a subject has small df
    global_lambda = float(np.mean(q_bar))
    global_var_raw = float(np.var(q_bar, ddof=1)) if n_units > 1 else 0.0
    global_v_prior = max(0.15 * max(0.1, global_lambda), global_var_raw - (global_lambda / max(1e-9, E_eff)))

    # Hierarchical Empirical Bayes subject-grouped priors shrunk toward global between-unit variance
    min_b0, max_b0 = float(b0_bounds[0]), float(b0_bounds[1])
    subj_groups: Dict[str, List[int]] = {}
    for idx, sid in enumerate(unit_subjects):
        subj_groups.setdefault(sid, []).append(idx)

    subj_priors: Dict[str, Dict[str, float]] = {}
    for sid, idxs in subj_groups.items():
        lam_s = float(np.mean(q_bar[idxs])) if idxs else global_lambda
        lam_safe = max(0.1, lam_s)
        if len(idxs) >= 3:
            df_s = float(len(idxs) - 1)
            var_raw = float(np.var(q_bar[idxs], ddof=1))
            v_eb = max(0.0, var_raw - (lam_s / max(1e-9, E_eff)))
            v_prior = (df_s * v_eb + float(prior_df) * global_v_prior) / (df_s + float(prior_df))
        else:
            v_prior = global_v_prior
        v_prior = max(0.20 * global_v_prior, v_prior)
        b0 = float(np.clip(lam_safe / v_prior, min_b0, max_b0))
        a0 = float(lam_safe * b0)
        subj_priors[sid] = {"a0": float(a0), "b0": float(b0), "mean_rate": float(lam_s), "v_prior": float(v_prior)}

    # Precompute cycle-group and post-68th weighted empirical diagnostics
    q_norm = Q / np.maximum(1e-9, tau_e[:, None])
    w_norm = w_tilde / max(1e-12, float(np.sum(w_tilde)))
    denom_w = max(1e-12, 1.0 - float(np.sum(w_norm ** 2)))
    cw = np.ones(n_exams, dtype=float) if cycle_weights is None else np.asarray(cycle_weights, dtype=float)
    p68_m = np.asarray(post68_mask, dtype=bool) if post68_mask is not None else np.zeros(n_exams, dtype=bool)
    p68_w = cw * p68_m.astype(float)
    p68_w_sum = float(np.sum(p68_w))

    groups = [str(g) for g in cycle_groups] if (cycle_groups is not None and len(cycle_groups) == n_exams) else [str(i) for i in range(n_exams)]

    units_out: List[Dict[str, Any]] = []
    hurdle_flagged_count = 0

    for j, uid in enumerate(unit_ids):
        sid = unit_subjects[j]
        a0 = subj_priors[sid]["a0"]
        b0 = subj_priors[sid]["b0"]

        r_u = float(a0 + S_u[j])
        p_u = float((b0 + E_eff) / (b0 + E_eff + 1.0))
        lam_u = float((a0 + S_u[j]) / (b0 + E_eff))
        data_weight = float(E_eff / (b0 + E_eff)) if (b0 + E_eff) > 0 else 0.0
        prior_weight = float(1.0 - data_weight)

        # Exact NegBin probabilities
        p0_nb = float(stats.nbinom.pmf(0, r_u, p_u))
        prob_ge_1 = float(np.clip(1.0 - p0_nb, 0.0, 1.0))
        prob_ge_2 = float(np.clip(1.0 - stats.nbinom.cdf(1, r_u, p_u), 0.0, 1.0))
        prob_ge_3 = float(np.clip(1.0 - stats.nbinom.cdf(2, r_u, p_u), 0.0, 1.0))
        prob_ge_5 = float(np.clip(1.0 - stats.nbinom.cdf(4, r_u, p_u), 0.0, 1.0))

        q10 = float(stats.nbinom.ppf(0.10, r_u, p_u))
        q50 = float(stats.nbinom.ppf(0.50, r_u, p_u))
        q90 = float(stats.nbinom.ppf(0.90, r_u, p_u))

        hist_col = Q[:, j]
        hist_norm_col = q_norm[:, j]
        obs_zero_rate = float(np.mean(hist_col == 0))
        zero_excess = float(obs_zero_rate - p0_nb)
        is_hurdle_flagged = zero_excess > hurdle_excess_threshold
        if is_hurdle_flagged:
            hurdle_flagged_count += 1

        # Hurdle-NegBin integration (used if use_hurdle_where_flagged=True & unit flagged)
        p_bb = float(bb_appearance_probs.get(uid, prob_ge_1)) if bb_appearance_probs else prob_ge_1
        zero_trunc_mean = float(lam_u / max(1e-6, 1.0 - p0_nb)) if p0_nb < 1.0 - 1e-9 else 0.0
        hurdle_expected = float(p_bb * zero_trunc_mean)

        active_hurdle = bool(use_hurdle_where_flagged and is_hurdle_flagged)
        final_yield = hurdle_expected if active_hurdle else lam_u
        final_prob_ge_1 = p_bb if active_hurdle else prob_ge_1

        # Cross-exam empirical variance & distinct cycle_groups appeared
        raw_mean_j = float(q_bar[j])
        emp_var_w = float(np.sum(w_norm * ((hist_norm_col - raw_mean_j) ** 2)) / denom_w) if n_exams > 1 else 0.0
        nb_var_u = float(r_u * (1.0 - p_u) / max(1e-12, p_u ** 2))
        overdisp_ratio = float(emp_var_w / max(1e-6, final_yield))
        post68_mean = float(np.sum(p68_w * hist_norm_col) / p68_w_sum) if p68_w_sum > 0 else raw_mean_j
        cycles_appeared = len({g for g, val in zip(groups, hist_col) if val >= 1})

        units_out.append({
            "unit_id": uid,
            "subject_id": sid,
            "r_u": round(r_u, 6),
            "p_u": round(p_u, 6),
            "p_rec_u": round(p_u, 6),
            "S_u": round(float(S_u[j]), 8),
            "E_eff": round(E_eff, 8),
            "effective_exposure": round(E_eff, 4),
            "b0_used": round(b0, 4),
            "data_weight": round(data_weight, 4),
            "prior_weight": round(prior_weight, 4),
            "raw_weighted_mean": round(raw_mean_j, 4),
            "post68_weighted_mean": round(post68_mean, 4),
            "empirical_weighted_var": round(emp_var_w, 4),
            "empirical_overdispersion_ratio": round(overdisp_ratio, 4),
            "is_high_volatility_unit": bool(emp_var_w > nb_var_u and overdisp_ratio > 1.5),
            "cycles_appeared": int(cycles_appeared),
            "expected_yield": round(final_yield, 8),
            "expected_q_unreconciled": round(final_yield, 8),
            "expected_yield_nb": round(lam_u, 8),
            "expected_yield_hurdle": round(hurdle_expected, 4),
            "prob_nb_ge_1": round(prob_ge_1, 4),
            "prob_ge_1": round(final_prob_ge_1, 4),
            "prob_ge_2": round(prob_ge_2, 4),
            "prob_ge_3": round(prob_ge_3, 4),
            "prob_ge_5": round(prob_ge_5, 4),
            "q10": q10,
            "q50": q50,
            "q90": q90,
            "min_q": int(np.min(hist_col)),
            "median_q": float(np.median(hist_col)),
            "max_q": int(np.max(hist_col)),
            "last_exam_q": int(hist_col[-1]),
            "appearances_k": int(np.sum(hist_col >= 1)),
            "total_exams_E": int(n_exams),
            "observed_zero_rate": round(obs_zero_rate, 4),
            "nb_zero_prob": round(p0_nb, 4),
            "zero_inflation_excess": round(zero_excess, 4),
            "hurdle_flagged": is_hurdle_flagged,
            "hurdle_active": active_hurdle,
        })

    return {
        "decay": decay,
        "E_eff": round(E_eff, 4),
        "b0_bounds": [min_b0, max_b0],
        "subject_priors": subj_priors,
        "hurdle_flagged_count": hurdle_flagged_count,
        "units": units_out,
    }


def reconcile_gamma_poisson_units(
    gp_fit: Dict[str, Any],
    subj_exp_map: Dict[str, float],
) -> Dict[str, Any]:
    """
    WP7 Consistent NB Reconciliation:
    Scales unit means lambda_rec = c_s * lambda_u to match DM subject expectations,
    and updates p_rec_u = r_u / (r_u + lambda_rec) so NB(r_u, p_rec_u).mean() == expected_q_reconciled
    and quantiles/probabilities remain mathematically consistent.
    """
    subj_sums: Dict[str, float] = {}
    for u in gp_fit["units"]:
        subj_sums[u["subject_id"]] = subj_sums.get(u["subject_id"], 0.0) + float(u["expected_yield"])

    for u in gp_fit["units"]:
        sid = u["subject_id"]
        gp_val = float(u["expected_yield"])
        u["expected_q_gp"] = round(gp_val, 8)
        u["expected_q_unreconciled"] = round(gp_val, 8)
        denom = subj_sums.get(sid, 0.0)
        rec_val = subj_exp_map.get(sid, gp_val) * (gp_val / denom) if denom > 0 else gp_val
        u["expected_q_reconciled"] = rec_val
        u["expected_yield"] = rec_val

        r_u = max(1e-6, float(u["r_u"]))
        p_rec = float(r_u / (r_u + max(1e-9, rec_val))) if rec_val > 0 else 1.0 - 1e-9
        p_rec = float(np.clip(p_rec, 1e-6, 1.0 - 1e-9))
        u["p_rec_u"] = round(p_rec, 6)
        u["p_u"] = round(p_rec, 6)

        p0_nb = float(stats.nbinom.pmf(0, r_u, p_rec))
        u["prob_nb_ge_1"] = round(float(np.clip(1.0 - p0_nb, 0.0, 1.0)), 4)
        if not u.get("hurdle_active", False):
            u["prob_ge_1"] = u["prob_nb_ge_1"]
        u["prob_ge_2"] = round(float(np.clip(1.0 - stats.nbinom.cdf(1, r_u, p_rec), 0.0, 1.0)), 4)
        u["prob_ge_3"] = round(float(np.clip(1.0 - stats.nbinom.cdf(2, r_u, p_rec), 0.0, 1.0)), 4)
        u["prob_ge_5"] = round(float(np.clip(1.0 - stats.nbinom.cdf(4, r_u, p_rec), 0.0, 1.0)), 4)
        u["q10"] = float(stats.nbinom.ppf(0.10, r_u, p_rec))
        u["q50"] = float(stats.nbinom.ppf(0.50, r_u, p_rec))
        u["q90"] = float(stats.nbinom.ppf(0.90, r_u, p_rec))

        emp_var_w = float(u.get("empirical_weighted_var", 0.0))
        overdisp_ratio = float(emp_var_w / max(1e-6, rec_val))
        nb_var_rec = float(r_u * (1.0 - p_rec) / max(1e-12, p_rec ** 2))
        u["empirical_overdispersion_ratio"] = round(overdisp_ratio, 4)
        u["is_high_volatility_unit"] = bool(emp_var_w > nb_var_rec and overdisp_ratio > 1.5)

    gp_fit["reconciled_expected_sum"] = sum(float(u["expected_q_reconciled"]) for u in gp_fit["units"])
    return gp_fit


def reconcile_subtopics_to_units(
    gp_subtopics: Dict[str, Any],
    unit_exp_map: Dict[str, float],
    subtopic_to_unit_map: Dict[str, str],
) -> Dict[str, Any]:
    """
    WP29.1: Strict Parent-Child Subtopic-to-Unit NB Reconciliation.
    Scales subtopic means within each parent unit so sum(subtopic.expected_q_reconciled) == unit_exp_map[unit_id]
    to < 1e-9, and updates p_rec_u, prob_nb_ge_1, and quantiles consistently.
    """
    unit_sums: Dict[str, float] = {}
    for st in gp_subtopics["units"]:
        stid = str(st["unit_id"])
        parent_uid = str(subtopic_to_unit_map.get(stid, ""))
        unit_sums[parent_uid] = unit_sums.get(parent_uid, 0.0) + float(st["expected_yield"])

    for st in gp_subtopics["units"]:
        stid = str(st["unit_id"])
        parent_uid = str(subtopic_to_unit_map.get(stid, ""))
        gp_val = float(st["expected_yield"])
        st["expected_q_gp"] = round(gp_val, 6)
        st["expected_q_unreconciled"] = round(gp_val, 6)
        denom = unit_sums.get(parent_uid, 0.0)
        target_u = float(unit_exp_map.get(parent_uid, denom))
        rec_val = target_u * (gp_val / denom) if denom > 0 else gp_val
        st["expected_q_reconciled"] = rec_val
        st["expected_yield"] = rec_val

        r_u = max(1e-6, float(st["r_u"]))
        p_rec = float(r_u / (r_u + max(1e-9, rec_val))) if rec_val > 0 else 1.0 - 1e-9
        p_rec = float(np.clip(p_rec, 1e-6, 1.0 - 1e-9))
        st["p_rec_u"] = round(p_rec, 6)
        st["p_u"] = round(p_rec, 6)

        p0_nb = float(stats.nbinom.pmf(0, r_u, p_rec))
        st["prob_nb_ge_1"] = round(float(np.clip(1.0 - p0_nb, 0.0, 1.0)), 4)
        if not st.get("hurdle_active", False):
            st["prob_ge_1"] = st["prob_nb_ge_1"]
        st["prob_ge_2"] = round(float(np.clip(1.0 - stats.nbinom.cdf(1, r_u, p_rec), 0.0, 1.0)), 4)
        st["prob_ge_3"] = round(float(np.clip(1.0 - stats.nbinom.cdf(2, r_u, p_rec), 0.0, 1.0)), 4)
        st["prob_ge_5"] = round(float(np.clip(1.0 - stats.nbinom.cdf(4, r_u, p_rec), 0.0, 1.0)), 4)
        st["q10"] = float(stats.nbinom.ppf(0.10, r_u, p_rec))
        st["q50"] = float(stats.nbinom.ppf(0.50, r_u, p_rec))
        st["q90"] = float(stats.nbinom.ppf(0.90, r_u, p_rec))

    gp_subtopics["reconciled_expected_sum"] = sum(float(st["expected_q_reconciled"]) for st in gp_subtopics["units"])
    return gp_subtopics


def unit_predictive_pmf(unit_rec: Dict[str, Any], max_c: int, bb_prob_ge_1: Optional[float] = None) -> np.ndarray:
    """Computes normalized predictive PMF over c = 0..max_c for RPS/NLL/Pinball evaluation."""
    r_u = float(unit_rec["r_u"])
    p_u = float(unit_rec["p_u"])
    c_vals = np.arange(0, max_c + 1, dtype=int)

    if unit_rec.get("hurdle_active", False):
        p_app = float(bb_prob_ge_1 if bb_prob_ge_1 is not None else unit_rec["prob_ge_1"])
        pmf = np.zeros(max_c + 1, dtype=float)
        pmf[0] = max(0.0, 1.0 - p_app)
        raw_pos = np.array([_zero_truncated_negbin_pmf(int(c), r_u, p_u) for c in range(1, max_c + 1)], dtype=float)
        s_pos = float(np.sum(raw_pos))
        if s_pos > 0:
            pmf[1:] = p_app * (raw_pos / s_pos)
        else:
            pmf[1] = p_app
    else:
        pmf = np.array(stats.nbinom.pmf(c_vals, r_u, p_u), dtype=float)

    s = float(np.sum(pmf))
    if s > 0:
        pmf = pmf / s
    else:
        pmf[0] = 1.0
    return np.clip(pmf, 1e-12, 1.0)
