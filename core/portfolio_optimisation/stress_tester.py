"""
core/portfolio_optimisation/stress_tester.py
WP19: Adversarial Paper-Setter Stress-Test Suite (4 Deterministic BPSC Shocks).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def run_adversarial_stress_tests(
    mc_draws: np.ndarray,
    eta_plan: np.ndarray,
    unit_ids: List[str],
    unit_subjects: List[str],
    unit_qci_post68: np.ndarray,
    bihar_share_by_unit: np.ndarray,
    target_net_marks: float = 100.0,
) -> Dict[str, Any]:
    """
    Tests the WP18 plan against 4 deterministic adversarial BPSC shocks (each conserving 150 Qs):
      1. 69th_conceptual_shock: -0.10 accuracy penalty on factual-only (low QCI) units
      2. ca_surge_static_squeeze: CA surges to ~38 Qs, static scaled proportionally to sum to 150
      3. bihar_heavy_paper: Bihar-context units surge to ~40 Qs total, others scaled to sum to 150
      4. science_eco_polity_surge: History -10 Qs, Science+Economy+Polity +10 Qs
    """
    base_draws = mc_draws @ eta_plan
    base_exp = float(np.mean(base_draws))

    def _rescale_draws(target_subj_totals: Dict[str, float]) -> np.ndarray:
        out = np.zeros_like(mc_draws, dtype=float)
        row_sums = np.sum(mc_draws, axis=1)
        # Scale per subject across draws while strictly conserving sum == 150 per draw
        for sid in sorted(set(unit_subjects)):
            idxs = [i for i, s in enumerate(unit_subjects) if s == sid]
            s_cur = np.sum(mc_draws[:, idxs], axis=1)
            mean_cur = max(1e-6, float(np.mean(s_cur)))
            ratio = target_subj_totals.get(sid, mean_cur) / mean_cur
            out[:, idxs] = mc_draws[:, idxs] * ratio
        tot_out = np.sum(out, axis=1, keepdims=True)
        return np.where(tot_out > 0, out * (150.0 / np.maximum(1e-9, tot_out)), mc_draws)

    subj_means = {
        sid: float(np.mean(np.sum(mc_draws[:, [i for i, s in enumerate(unit_subjects) if s == sid]], axis=1)))
        for sid in sorted(set(unit_subjects))
    }

    # 1. 69th Conceptual Shock
    factual_mask = np.asarray(unit_qci_post68, dtype=float) < 1.15
    eta_shock1 = np.where(factual_mask, np.maximum(0.0, eta_plan - 0.1333), eta_plan)
    d1 = mc_draws @ eta_shock1

    # 2. CA Surge (~38 Qs) & Static Squeeze
    s2 = dict(subj_means)
    ca_old = s2.get("CURRENT_AFFAIRS", 25.0)
    ca_new = 38.0
    rem_scale = (150.0 - ca_new) / max(1e-6, 150.0 - ca_old)
    for k in list(s2.keys()):
        s2[k] = ca_new if k == "CURRENT_AFFAIRS" else s2[k] * rem_scale
    d2 = _rescale_draws(s2) @ eta_plan

    # 3. Bihar-Heavy Paper (~40 Bihar Qs)
    bhr_mask = np.asarray(bihar_share_by_unit, dtype=float) >= 0.40
    mc3 = mc_draws.astype(float).copy()
    if np.any(bhr_mask):
        b_cur = float(np.mean(np.sum(mc3[:, bhr_mask], axis=1)))
        if b_cur > 0:
            mc3[:, bhr_mask] *= (40.0 / b_cur)
            mc3[:, ~bhr_mask] *= ((150.0 - 40.0) / max(1e-6, 150.0 - b_cur))
            mc3 *= (150.0 / np.maximum(1e-9, np.sum(mc3, axis=1, keepdims=True)))
    d3 = mc3 @ eta_plan

    # 4. Science+Eco+Polity Surge (+10) vs History (-10)
    s4 = dict(subj_means)
    drop = min(10.0, max(0.0, s4.get("HISTORY", 30.0) - 5.0))
    s4["HISTORY"] = s4.get("HISTORY", 30.0) - drop
    for boost_sid in ["SCIENCE", "ECONOMY", "POLITY"]:
        if boost_sid in s4:
            s4[boost_sid] += drop / 3.0
    d4 = _rescale_draws(s4) @ eta_plan

    scenarios = {}
    worst_net = base_exp
    worst_name = "baseline"
    for name, arr in [
        ("69th_conceptual_shock", d1),
        ("ca_surge_static_squeeze", d2),
        ("bihar_heavy_paper", d3),
        ("science_eco_polity_surge", d4),
    ]:
        exp_v = float(np.mean(arr))
        p10_v = float(np.quantile(arr, 0.10))
        min_v = float(np.min(arr))
        regret = max(0.0, base_exp - exp_v)
        scenarios[name] = {
            "expected_net": round(exp_v, 2),
            "p10_net": round(p10_v, 2),
            "worst_case_net": round(min_v, 2),
            "prob_clear_cutoff": round(float(np.mean(arr >= float(target_net_marks))), 4),
            "regret_vs_baseline": round(regret, 2),
        }
        if exp_v < worst_net:
            worst_net = exp_v
            worst_name = name

    # Identify #1 vulnerability unit (largest expected net contribution loss or lowest eta on high-Q unit)
    mu_q = np.mean(mc_draws, axis=0)
    vuln_scores = mu_q * np.maximum(0.0, 0.70 - eta_plan)
    top_v_idx = int(np.argmax(vuln_scores))

    return {
        "baseline_expected_net": round(base_exp, 2),
        "worst_scenario": worst_name,
        "minimax_expected_net": round(worst_net, 2),
        "max_scenario_regret": round(max(0.0, base_exp - worst_net), 2),
        "top_vulnerability_unit": unit_ids[top_v_idx] if unit_ids else "",
        "top_vulnerability_subject": unit_subjects[top_v_idx] if unit_subjects else "",
        "scenarios": scenarios,
    }
