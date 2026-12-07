"""
core/forecasting/dirichlet_multinomial.py
Level 1: Constrained 150-Question Subject-Level Allocation via Pooled Method-of-Moments
Dirichlet-Multinomial, plus orthogonal Total Bihar Footprint Beta-Binomial model.
"""

from __future__ import annotations

from datetime import date
import math
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import stats


def compute_cycle_group_kish_ess(
    weights: np.ndarray,
    cycle_groups: Optional[List[str]] = None,
) -> float:
    """
    Canonical Cycle-Group Kish Effective Sample Size (ESS).
    Aggregates paper weights by base cycle group first so paired re-exams never inflate ESS,
    then returns (sum_g w_g)^2 / sum_g (w_g^2).
    """
    w = np.asarray(weights, dtype=float)
    n_exams = len(w)
    if n_exams <= 0:
        return 0.0
    groups = [str(g) for g in cycle_groups] if (cycle_groups is not None and len(cycle_groups) == n_exams) else [str(i) for i in range(n_exams)]
    w_by_group: Dict[str, float] = {}
    for g, wv in zip(groups, w):
        w_by_group[g] = w_by_group.get(g, 0.0) + float(wv)
    wg = np.asarray(list(w_by_group.values()), dtype=float)
    sum_wg = float(np.sum(wg))
    sum_wg2 = float(np.sum(wg ** 2))
    return float((sum_wg ** 2) / max(1e-12, sum_wg2))


def compute_calendar_exam_weights(
    n_exams: int,
    decay: float = 1.0,
    exam_dates: Optional[List[str]] = None,
    target_exam_date: Optional[str] = None,
    cycle_weights: Optional[np.ndarray] = None,
    half_life_years: Optional[float] = None,
    is_post_68_mask: Optional[np.ndarray] = None,
    post_68_regime_multiplier: float = 1.0,
    cycle_groups: Optional[List[str]] = None,
) -> np.ndarray:
    """
    WP7 Anchor-Invariant Cycle-Group Kish Weighting:
      1. Computes calendar age strictly relative to t_latest = max(exam_dates) (invariant to target_date shifts).
      2. Combines cycle_weight * exp(-ln(2) * dt / half_life) * regime_mult.
      3. Aggregates paired re-exams by cycle_group and rescales weights so sum(w_eff) == n_Kish_cycles.
    """
    if n_exams <= 0:
        return np.array([], dtype=float)
    cw = np.ones(n_exams, dtype=float) if cycle_weights is None else np.asarray(cycle_weights, dtype=float)
    reg = np.ones(n_exams, dtype=float)
    if is_post_68_mask is not None and float(post_68_regime_multiplier) != 1.0:
        reg = np.where(np.asarray(is_post_68_mask, dtype=bool), float(post_68_regime_multiplier), 1.0)

    if exam_dates is not None and half_life_years is not None and float(half_life_years) > 0.0:
        parsed = [date.fromisoformat(str(ed)) for ed in exam_dates]
        t_latest = max(parsed)
        hl = float(half_life_years)
        ln2 = math.log(2.0)
        cal_decay = np.array([math.exp(-ln2 * (max(0.0, (t_latest - d).days / 365.25) / hl)) for d in parsed], dtype=float)
        w_raw = np.maximum(1e-9, cw * cal_decay * reg)
    else:
        idx_decay = np.array([decay ** (n_exams - 1 - idx) for idx in range(n_exams)], dtype=float)
        w_raw = np.maximum(1e-9, cw * idx_decay * reg)

    # Aggregate by cycle_group so paired re-exams (0.5 + 0.5) never inflate Kish ESS
    n_kish = compute_cycle_group_kish_ess(w_raw, cycle_groups)
    return w_raw * (n_kish / max(1e-12, float(np.sum(w_raw))))


def _normalized_exam_weights(n_exams: int, decay: float = 1.0, active_mask: Optional[np.ndarray] = None) -> np.ndarray:
    if n_exams <= 0:
        return np.array([], dtype=float)
    raw = np.array([decay ** (n_exams - 1 - idx) for idx in range(n_exams)], dtype=float)
    if active_mask is not None:
        raw = np.where(active_mask, raw, 0.0)
    s = float(np.sum(raw))
    if s <= 0:
        return np.full(n_exams, 1.0 / n_exams, dtype=float)
    return raw / s


def _weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(vals)
    v_s = vals[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s) / max(1e-12, float(np.sum(w_s)))
    return float(np.interp(q, cdf, v_s))


def fit_dirichlet_multinomial(
    counts_matrix: np.ndarray,
    subject_ids: List[str],
    decay: float = 1.0,
    total_questions: int = 150,
    exam_weights: Optional[np.ndarray] = None,
    low_variance_anchor_auto_detect: bool = True,
    anchor_sd_threshold: float = 0.75,
    explicit_anchored_subjects: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    WP8 Anchored Level 1 Allocation:
      - Auto-detects low-variance fixed-quota subjects (SD <= anchor_sd_threshold, e.g. Maths ~10)
        and models them via empirical cycle-weighted discrete distribution.
      - Fits Pooled Method-of-Moments Dirichlet-Multinomial on remaining non-anchored subjects
        summing strictly to remaining total N_rem = total_questions - sum_A mu_k.
    Guarantees sum_k mu_k == total_questions (150.0) strictly.
    """
    counts = np.asarray(counts_matrix, dtype=float)
    n_exams, n_subj = counts.shape
    if n_exams == 0 or n_subj == 0:
        raise ValueError("counts_matrix must be non-empty")

    N_e = np.sum(counts, axis=1)
    if np.any(N_e <= 0):
        raise ValueError("Every exam must have strictly positive active question count N_e")

    w_raw_in = (
        np.asarray(exam_weights, dtype=float)
        if exam_weights is not None
        else np.array([decay ** (n_exams - 1 - idx) for idx in range(n_exams)], dtype=float)
    )
    w = w_raw_in / max(1e-12, float(np.sum(w_raw_in)))

    props = counts / N_e[:, None]  # (E, K)
    p_hat = np.sum(w[:, None] * props, axis=0)
    p_hat = p_hat / np.sum(p_hat)  # numerical sum = 1.0

    q_tilde = total_questions * props  # (E, K)
    mu = total_questions * p_hat

    denom_w = 1.0 - float(np.sum(w ** 2))
    if n_exams > 1 and denom_w > 1e-12:
        s_k2 = np.sum(w[:, None] * ((q_tilde - mu[None, :]) ** 2), axis=0) / denom_w
    else:
        s_k2 = np.zeros(n_subj, dtype=float)

    # WP8: Detect low-variance anchored subjects (never hardcoding subject IDs)
    explicit_set = set(explicit_anchored_subjects or [])
    anchor_mask = np.zeros(n_subj, dtype=bool)
    for k, sid in enumerate(subject_ids):
        sd_emp = float(np.sqrt(max(0.0, s_k2[k])))
        if sid in explicit_set or (low_variance_anchor_auto_detect and n_exams > 1 and sd_emp <= float(anchor_sd_threshold)):
            anchor_mask[k] = True
    # Ensure at least 2 subjects remain in Dirichlet-Multinomial if possible
    if np.sum(~anchor_mask) < 2 and n_subj >= 2:
        anchor_mask[:] = False

    non_anchor_idx = np.where(~anchor_mask)[0]
    mu_anchor_sum = float(np.sum(mu[anchor_mask]))
    rem_total = max(1.0, float(total_questions) - mu_anchor_sum)
    p_rem = p_hat[non_anchor_idx] / max(1e-12, float(np.sum(p_hat[non_anchor_idx])))

    V_obs = float(np.sum(s_k2[non_anchor_idx]))
    V_mult = float(rem_total * np.sum(p_rem * (1.0 - p_rem)))
    max_w = float(np.max(w_raw_in)) if len(w_raw_in) else 1.0
    w_decay = w_raw_in / max(1e-9, max_w)
    n_eff_obs = float(np.sum(w_decay * N_e)) * (rem_total / max(1.0, float(total_questions)))

    is_degenerate_multinomial = False
    if V_mult <= 0.0 or n_exams <= 0:
        is_degenerate_multinomial = True
        alpha_0 = float("inf")
        alpha_rem = np.full(len(non_anchor_idx), float("inf"), dtype=float)
        overdispersion_factor = 1.0
    else:
        alpha_cap = max(float(len(non_anchor_idx)), n_eff_obs)
        if n_exams > 1 and V_obs > V_mult:
            alpha_0_mom = max(1e-3, float((rem_total * V_mult - V_obs) / (V_obs - V_mult)))
            alpha_0 = min(alpha_0_mom, alpha_cap)
        else:
            alpha_0 = alpha_cap
        alpha_rem = alpha_0 * p_rem
        overdispersion_factor = float((alpha_0 + rem_total) / (alpha_0 + 1.0))

    alpha_full = np.zeros(n_subj, dtype=float)
    for local_i, k in enumerate(non_anchor_idx):
        alpha_full[k] = float(alpha_rem[local_i])

    subjects_out: List[Dict[str, Any]] = []
    for k, sid in enumerate(subject_ids):
        pk = float(p_hat[k])
        muk = float(mu[k])
        hist_vals = counts[:, k]
        is_anch = bool(anchor_mask[k])

        if is_anch:
            vark = float(s_k2[k])
            sdk = float(np.sqrt(max(0.0, vark)))
            svi = float(sdk / muk) if muk > 0 else 0.0
            emp_ints = np.rint(q_tilde[:, k]).astype(int)
            uniq_vals = sorted(set(emp_ints.tolist()))
            emp_probs = [float(np.sum(w[emp_ints == uv])) for uv in uniq_vals]
            s_ep = sum(emp_probs)
            emp_probs = [ep / s_ep if s_ep > 0 else 1.0 / len(uniq_vals) for ep in emp_probs]
            q10 = float(round(_weighted_quantile(q_tilde[:, k], w, 0.10)))
            q50 = float(round(_weighted_quantile(q_tilde[:, k], w, 0.50)))
            q90 = float(round(_weighted_quantile(q_tilde[:, k], w, 0.90)))
            ak_out = None
            alloc_mode = "ANCHORED_EMPIRICAL_QUOTA"
            emp_dist = {"values": uniq_vals, "probs": [round(x, 6) for x in emp_probs]}
        else:
            local_i = int(np.where(non_anchor_idx == k)[0][0])
            prk = float(p_rem[local_i])
            vark = float(rem_total * prk * (1.0 - prk) * overdispersion_factor)
            sdk = float(np.sqrt(max(0.0, vark)))
            svi = float(sdk / muk) if muk > 0 else 0.0
            n_rem_int = max(1, int(round(rem_total)))
            if prk <= 0.0:
                q10, q50, q90 = 0.0, 0.0, 0.0
            elif prk >= 1.0:
                q10, q50, q90 = float(n_rem_int), float(n_rem_int), float(n_rem_int)
            elif is_degenerate_multinomial:
                q10 = float(stats.binom.ppf(0.10, n_rem_int, prk))
                q50 = float(stats.binom.ppf(0.50, n_rem_int, prk))
                q90 = float(stats.binom.ppf(0.90, n_rem_int, prk))
            else:
                ak = max(1e-6, float(alpha_rem[local_i]))
                bk = max(1e-6, float(alpha_0 - alpha_rem[local_i]))
                q10 = float(stats.betabinom.ppf(0.10, n_rem_int, ak, bk))
                q50 = float(stats.betabinom.ppf(0.50, n_rem_int, ak, bk))
                q90 = float(stats.betabinom.ppf(0.90, n_rem_int, ak, bk))
            ak_out = None if is_degenerate_multinomial else round(float(alpha_rem[local_i]), 4)
            alloc_mode = "DIRICHLET_MULTINOMIAL"
            emp_dist = None

        subjects_out.append({
            "subject_id": sid,
            "proportion": round(pk, 6),
            "expected_count": round(muk, 6),
            "variance": round(vark, 4),
            "std_dev": round(sdk, 4),
            "svi": round(svi, 4),
            "q10": q10,
            "q50": q50,
            "q90": q90,
            "alpha_k": ak_out,
            "is_anchored_quota": is_anch,
            "allocation_mode": alloc_mode,
            "empirical_discrete_dist": emp_dist,
            "historical_min": int(np.min(hist_vals)),
            "historical_median": float(np.median(hist_vals)),
            "historical_max": int(np.max(hist_vals)),
            "last_exam_q": int(hist_vals[-1]),
        })

    return {
        "total_questions": total_questions,
        "n_exams": n_exams,
        "n_kish_effective": round(float(np.sum(w_raw_in)), 4),
        "decay": decay,
        "is_degenerate_multinomial": is_degenerate_multinomial,
        "anchored_subjects": [subject_ids[k] for k in range(n_subj) if anchor_mask[k]],
        "remaining_total_non_anchored": round(rem_total, 4),
        "alpha_0": None if is_degenerate_multinomial else round(alpha_0, 4),
        "V_obs": round(V_obs, 4),
        "V_mult": round(V_mult, 4),
        "expected_sum": float(np.sum(mu)),
        "alpha_vector_raw": None if is_degenerate_multinomial else [float(x) for x in alpha_full],
        "p_hat_raw": [float(x) for x in p_hat],
        "subjects": subjects_out,
    }


def forecast_orthogonal_bihar_footprint(
    bihar_counts: np.ndarray,
    active_totals: np.ndarray,
    decay: float = 1.0,
    total_questions: int = 150,
    exam_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Separate Beta-Binomial forecast on total Bihar-context questions (is_bihar_context=True)
    out of N_e, preserving sum-to-150 conservation in the primary subject allocation.
    """
    bc = np.asarray(bihar_counts, dtype=float)
    ne = np.asarray(active_totals, dtype=float)
    if exam_weights is not None:
        w_tilde = np.asarray(exam_weights, dtype=float)
        w = w_tilde / max(1e-9, float(np.sum(w_tilde)))
    else:
        w_tilde = np.array([decay ** (len(bc) - 1 - idx) for idx in range(len(bc))], dtype=float)
        w = _normalized_exam_weights(len(bc), decay=decay)
    props = bc / np.maximum(1.0, ne)

    mu_p = float(np.sum(w * props))
    e_eff = float(np.sum(w_tilde * (ne / total_questions)))
    s_eff = float(np.sum(w_tilde * bc))

    # Mild Empirical Bayes / Jeffreys base (0.5, 0.5) scaled conservatively
    a0, b0 = 0.5, 0.5
    a_post = a0 + s_eff
    b_post = b0 + max(0.0, e_eff * total_questions - s_eff)
    p_post = a_post / (a_post + b_post)

    expected_q = total_questions * p_post
    q10 = float(stats.betabinom.ppf(0.10, total_questions, a_post, b_post))
    q50 = float(stats.betabinom.ppf(0.50, total_questions, a_post, b_post))
    q90 = float(stats.betabinom.ppf(0.90, total_questions, a_post, b_post))

    return {
        "weighted_proportion": round(mu_p, 4),
        "posterior_proportion": round(p_post, 4),
        "expected_total_bihar_questions": round(expected_q, 2),
        "q10": q10,
        "q50": q50,
        "q90": q90,
        "historical_counts": [int(x) for x in bc],
    }
