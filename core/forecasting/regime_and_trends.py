"""
core/forecasting/regime_and_trends.py
Regime-Shift Detection (Pre-68th vs. Post-68th JSD + G-Test + 10,000 Permutation p-values),
Benjamini-Hochberg FDR-Controlled Mann-Kendall & Spearman Secular Trends,
and Inter-Unit Spearman Substitution Correlation Matrix.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


def _aggregate_by_cycle_group(
    mat: np.ndarray,
    cycle_groups: Optional[List[str]],
    cycle_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[str], List[List[int]]]:
    """Aggregates paired re-exam rows into 1 observation per canonical cycle_group via normalized within-group weights."""
    arr = np.asarray(mat, dtype=float)
    n = arr.shape[0]
    if cycle_groups is None or len(cycle_groups) != n:
        return arr, [str(i) for i in range(n)], [[i] for i in range(n)]

    cw = np.ones(n, dtype=float) if cycle_weights is None else np.asarray(cycle_weights, dtype=float)
    ordered_groups: List[str] = []
    idx_by_group: Dict[str, List[int]] = {}
    for i, g in enumerate(cycle_groups):
        gs = str(g)
        if gs not in idx_by_group:
            ordered_groups.append(gs)
            idx_by_group[gs] = []
        idx_by_group[gs].append(i)

    rows = []
    groups_idx: List[List[int]] = []
    for gs in ordered_groups:
        idxs = idx_by_group[gs]
        w_sub = np.maximum(1e-9, cw[idxs])
        w_sub = w_sub / float(np.sum(w_sub))
        if arr.ndim == 1:
            rows.append(float(np.sum(w_sub * arr[idxs])))
        else:
            rows.append(np.sum(w_sub[:, None] * arr[idxs], axis=0))
        groups_idx.append(idxs)
    return np.asarray(rows, dtype=float), ordered_groups, groups_idx


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / max(1e-12, np.sum(p))
    q = q / max(1e-12, np.sum(q))
    m = 0.5 * (p + q)
    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(1e-12, b[mask]))))
    return float(max(0.0, 0.5 * _kl(p, m) + 0.5 * _kl(q, m)))


def _g_test_stat(obs_table: np.ndarray) -> float:
    # 2 x K contingency table
    row_sums = obs_table.sum(axis=1, keepdims=True)
    col_sums = obs_table.sum(axis=0, keepdims=True)
    total = float(obs_table.sum())
    if total <= 0:
        return 0.0
    expected = (row_sums @ col_sums) / total
    mask = (obs_table > 0) & (expected > 0)
    return float(2.0 * np.sum(obs_table[mask] * np.log(obs_table[mask] / expected[mask])))


def permutation_regime_shift_test(
    counts_by_exam: np.ndarray,
    is_post_68_mask: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
    cycle_groups: Optional[List[str]] = None,
    cycle_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Tests whether Pre-68th vs Post-68th distributions differ using JSD & G-test
    with cycle-group block permutation p-values (aggregating paired re-exams into 1 block).
    """
    rng = np.random.default_rng(seed)
    post_raw = np.asarray(is_post_68_mask, dtype=bool)
    block_counts, block_names, block_idxs = _aggregate_by_cycle_group(counts_by_exam, cycle_groups, cycle_weights)
    block_post = np.array([bool(np.any(post_raw[idxs])) for idxs in block_idxs], dtype=bool)
    pre_mask = ~block_post
    post_mask = block_post
    if np.sum(pre_mask) == 0 or np.sum(post_mask) == 0:
        return {"applicable": False, "reason": "Need both pre-68th and post-68th exams"}

    pre_sum = np.sum(block_counts[pre_mask], axis=0)
    post_sum = np.sum(block_counts[post_mask], axis=0)
    keep = (pre_sum + post_sum) > 0
    table_obs = np.vstack([pre_sum[keep], post_sum[keep]])

    obs_jsd = _js_divergence(pre_sum[keep], post_sum[keep])
    obs_g = _g_test_stat(table_obs)

    # Exact block permutation whenever C(n_blocks, n_post_blocks) <= 5000; else Monte Carlo block permutation
    n_blocks = len(block_names)
    n_post_blocks = int(np.sum(post_mask))
    exact_space = int(math.comb(n_blocks, n_post_blocks))
    min_achievable_p = round(1.0 / max(1, exact_space), 6)
    is_underpowered = bool(min_achievable_p >= 0.05)

    ge_jsd = 0
    ge_g = 0
    if exact_space <= 5000:
        all_idx = set(range(n_blocks))
        n_eval = exact_space
        for post_tuple in itertools.combinations(range(n_blocks), n_post_blocks):
            perm_post = list(post_tuple)
            perm_pre = sorted(all_idx - set(perm_post))
            sp = np.sum(block_counts[perm_pre][:, keep], axis=0)
            sq = np.sum(block_counts[perm_post][:, keep], axis=0)
            if _js_divergence(sp, sq) >= obs_jsd - 1e-12:
                ge_jsd += 1
            if _g_test_stat(np.vstack([sp, sq])) >= obs_g - 1e-12:
                ge_g += 1
        p_jsd = round(ge_jsd / max(1, n_eval), 6)
        p_g = round(ge_g / max(1, n_eval), 6)
    else:
        for _ in range(n_perm):
            perm_idx = rng.permutation(n_blocks)
            perm_post = perm_idx[:n_post_blocks]
            perm_pre = perm_idx[n_post_blocks:]
            sp = np.sum(block_counts[perm_pre][:, keep], axis=0)
            sq = np.sum(block_counts[perm_post][:, keep], axis=0)
            if _js_divergence(sp, sq) >= obs_jsd - 1e-12:
                ge_jsd += 1
            if _g_test_stat(np.vstack([sp, sq])) >= obs_g - 1e-12:
                ge_g += 1
        p_jsd = round((ge_jsd + 1) / (n_perm + 1), 6)
        p_g = round((ge_g + 1) / (n_perm + 1), 6)

    # Block-bootstrap 80% CI for JSD across cycle blocks (seed-deterministic)
    jsd_boot = []
    pre_idx_b = np.where(pre_mask)[0]
    post_idx_b = np.where(post_mask)[0]
    for _ in range(500):
        b_pre = rng.choice(pre_idx_b, size=len(pre_idx_b), replace=True)
        b_post = rng.choice(post_idx_b, size=len(post_idx_b), replace=True)
        sp_b = np.sum(block_counts[b_pre][:, keep], axis=0)
        sq_b = np.sum(block_counts[b_post][:, keep], axis=0)
        jsd_boot.append(_js_divergence(sp_b, sq_b))
    jsd_ci80 = [round(float(np.quantile(jsd_boot, 0.10)), 6), round(float(np.quantile(jsd_boot, 0.90)), 6)]

    return {
        "applicable": True,
        "pre_exams_count": int(np.sum(~post_raw)),
        "post_exams_count": int(np.sum(post_raw)),
        "pre_cycle_blocks": int(np.sum(pre_mask)),
        "post_cycle_blocks": int(np.sum(post_mask)),
        "block_permutation": cycle_groups is not None,
        "exact_enumeration": exact_space <= 5000,
        "exact_permutation_space_size": exact_space,
        "min_achievable_p_value": min_achievable_p,
        "is_statistically_underpowered": is_underpowered,
        "underpowered_at_n6": bool(n_blocks <= 6),
        "status": "UNDERPOWERED_REPORT_EFFECT_SIZE" if is_underpowered else "POWERED",
        "jsd": round(obs_jsd, 6),
        "jsd_bootstrap_80pct_ci": jsd_ci80,
        "g_stat": round(obs_g, 4),
        "p_value_jsd_perm": p_jsd,
        "p_value_g_perm": p_g,
        "significant_shift_05": bool(p_jsd < 0.05) if not is_underpowered else False,
    }


def _benjamini_hochberg(p_values: List[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_vals = [1.0] * m
    prev_q = 1.0
    for rank_rev, (orig_idx, pval) in enumerate(reversed(indexed)):
        rank = m - rank_rev
        q = min(prev_q, float(pval) * m / rank)
        q_vals[orig_idx] = round(min(1.0, max(0.0, q)), 6)
        prev_q = q
    return q_vals


def compute_fdr_trends(
    series_dict: Dict[str, np.ndarray],
    fdr_q_threshold: float = 0.15,
    cycle_groups: Optional[List[str]] = None,
    cycle_weights: Optional[np.ndarray] = None,
    min_delta_mean: float = 0.75,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes Mann-Kendall tau and Spearman rho across ordered cycle groups
    (aggregating paired re-exams so exchangeability is preserved), then applies BH-FDR
    with a practical minimum effect size gate (|delta_mean_questions| >= min_delta_mean).
    """
    names = list(series_dict.keys())
    raw_p: List[float] = []
    stats_list: List[Dict[str, Any]] = []

    for name in names:
        y_raw = np.asarray(series_dict[name], dtype=float)
        y, _, _ = _aggregate_by_cycle_group(y_raw, cycle_groups, cycle_weights)
        n = len(y)
        x = np.arange(n, dtype=float)
        if n < 3 or np.all(y == y[0]):
            tau, p_tau, rho, p_rho = 0.0, 1.0, 0.0, 1.0
        else:
            res_kt = stats.kendalltau(x, y)
            res_sp = stats.spearmanr(x, y)
            tau = 0.0 if np.isnan(res_kt.statistic) else float(res_kt.statistic)
            p_tau = 1.0 if np.isnan(res_kt.pvalue) else float(res_kt.pvalue)
            rho = 0.0 if np.isnan(res_sp.statistic) else float(res_sp.statistic)
            p_rho = 1.0 if np.isnan(res_sp.pvalue) else float(res_sp.pvalue)

        mid = max(1, n // 2)
        raw_delta = float(np.mean(y[mid:]) - np.mean(y[:mid])) if n >= 2 else 0.0
        scale_to_q = 150.0 if (n > 0 and float(np.max(np.abs(y))) <= 1.0 + 1e-9) else 1.0
        delta_q = raw_delta * scale_to_q

        raw_p.append(p_tau)
        stats_list.append({
            "name": name,
            "mann_kendall_tau": round(tau, 4),
            "mann_kendall_p": round(p_tau, 5),
            "spearman_rho": round(rho, 4),
            "spearman_p": round(p_rho, 5),
            "delta_mean_questions": round(delta_q, 4),
        })

    q_vals = _benjamini_hochberg(raw_p)
    rng_tr = np.random.default_rng(42)
    n_blocks_eff = max(1, len(stats_list))
    out: Dict[str, Dict[str, Any]] = {}
    for rec, qv in zip(stats_list, q_vals):
        y_raw = np.asarray(series_dict[rec["name"]], dtype=float)
        y_blk, _, _ = _aggregate_by_cycle_group(y_raw, cycle_groups, cycle_weights)
        n_b = len(y_blk)
        scale_q = 150.0 if (n_b > 0 and float(np.max(np.abs(y_blk))) <= 1.0 + 1e-9) else 1.0
        min_mk_p = 2.0 / math.factorial(max(1, n_b)) if n_b <= 8 else 0.0
        min_bh_q = round(min(1.0, min_mk_p * n_blocks_eff), 6)

        mid_b = max(1, n_b // 2)
        if n_b >= 2:
            boot_d = []
            for _ in range(300):
                b1 = rng_tr.choice(y_blk[:mid_b], size=mid_b, replace=True)
                b2 = rng_tr.choice(y_blk[mid_b:], size=max(1, n_b - mid_b), replace=True)
                boot_d.append((float(np.mean(b2)) - float(np.mean(b1))) * scale_q)
            delta_ci80 = [round(float(np.quantile(boot_d, 0.10)), 4), round(float(np.quantile(boot_d, 0.90)), 4)]
        else:
            delta_ci80 = [0.0, 0.0]

        tau = rec["mann_kendall_tau"]
        delta_q = float(rec["delta_mean_questions"])
        fdr_pass = bool(qv < fdr_q_threshold and tau != 0.0)
        effect_pass = bool(abs(delta_q) >= float(min_delta_mean))
        if fdr_pass and effect_pass and tau > 0:
            label = "RISING"
        elif fdr_pass and effect_pass and tau < 0:
            label = "DECLINING"
        else:
            label = "STABLE / NO SIGNIFICANT TREND"
        rec["fdr_q_value"] = qv
        rec["min_attainable_bh_q"] = min_bh_q
        rec["underpowered_at_n6"] = bool(n_b <= 6)
        rec["delta_bootstrap_80pct_ci"] = delta_ci80
        rec["fdr_only_significant"] = fdr_pass
        rec["effect_size_pass"] = effect_pass
        rec["trend_label"] = label
        out[rec["name"]] = rec
    return out


def compute_unit_substitution_pairs(
    unit_counts_matrix: np.ndarray,
    unit_ids: List[str],
    top_k: int = 20,
    cycle_groups: Optional[List[str]] = None,
    cycle_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes pairwise Spearman correlation across cycle-group-aggregated historical vectors
    to highlight statistically negative substitution pairs that naturally hedge variance.
    """
    Q, _, _ = _aggregate_by_cycle_group(unit_counts_matrix, cycle_groups, cycle_weights)
    n_exams, n_units = Q.shape
    neg_pairs: List[Dict[str, Any]] = []
    corr_matrix = np.eye(n_units, dtype=float)

    if n_exams >= 3 and n_units >= 2:
        for i in range(n_units):
            for j in range(i + 1, n_units):
                if np.all(Q[:, i] == Q[0, i]) or np.all(Q[:, j] == Q[0, j]):
                    r, p = 0.0, 1.0
                else:
                    res = stats.spearmanr(Q[:, i], Q[:, j])
                    r = 0.0 if np.isnan(res.statistic) else float(res.statistic)
                    p = 1.0 if np.isnan(res.pvalue) else float(res.pvalue)
                corr_matrix[i, j] = r
                corr_matrix[j, i] = r
                if r < -0.25:
                    neg_pairs.append({
                        "unit_a": unit_ids[i],
                        "unit_b": unit_ids[j],
                        "spearman_r": round(r, 4),
                        "p_value": round(p, 5),
                    })

    neg_pairs.sort(key=lambda x: (x["spearman_r"], x["p_value"]))
    return {
        "unit_ids": unit_ids,
        "negative_substitution_pairs": neg_pairs[:top_k],
    }
