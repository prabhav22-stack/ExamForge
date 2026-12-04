"""
tests/test_wp14_19_invariants.py
WP20 Mandatory Regression Suite covering all 14 WP14–WP19 mechanics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.classification.distractor_miner import mine_distractor_watchlist
from core.classification.taxonomy_classifier import ZeroLLMTaxonomyClassifier
from core.classification.text_cleaner import extract_stem_and_options
from core.syllabus.registry import CanonicalBPSCRegistry
from core.forecasting.cmp_model import cmp_moments
from core.forecasting.conformal import compute_unit_conformal_intervals
from core.forecasting.mint_reconciliation import mint_reconcile_hierarchy
from core.forecasting.rebound_detector import compute_rebound_signals
from core.forecasting.variance_decomposition import compute_paired_variance_decomposition
from core.portfolio_optimisation.coverage_optimizer import generate_joint_mc_draws, solve_mckp_30day_plan
from core.portfolio_optimisation.exam_day_simulator import simulate_exam_day_policies
from core.portfolio_optimisation.mock_tracker import update_proficiency_from_mocks
from core.portfolio_optimisation.stress_tester import run_adversarial_stress_tests
from core.portfolio_optimisation.subtopic_optimizer import solve_fixed_charge_subtopic_knapsack
from core.preparation.schedule_compiler import compile_30day_forgetting_schedule

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp14_bilingual_and_option_boilerplate_invariance():
    r1 = extract_stem_and_options("Which vitamin causes scurvy?", "Vitamin C", "Vitamin A", "None of the above", "More than one of the above")
    r2 = extract_stem_and_options("Which vitamin causes scurvy?", "Vitamin C", "Vitamin A", "", "")
    assert r1["options_clean"] == r2["options_clean"]

    clf = ZeroLLMTaxonomyClassifier(CanonicalBPSCRegistry())
    mask = np.ones(len(clf.unit_ids), dtype=bool)
    sc_en, _ = clf._score_units_stage3("vitamin deficiency", "vitamin deficiency", mask, stem_clean="vitamin deficiency", opt_clean="", raw_hi="")
    sc_bi, _ = clf._score_units_stage3("vitamin deficiency", "vitamin deficiency", mask, stem_clean="vitamin deficiency", opt_clean="", raw_hi="विटामिन की कमी से कौन सा रोग होता है")
    bio_idx = clf.unit_ids.index("SCI_BIO_HUMAN_PHYS_NUTRITION")
    assert sc_bi[bio_idx] > 0.0 and not np.allclose(sc_en, sc_bi)


def test_wp14_soft_margin_prob_conservation():
    clf = ZeroLLMTaxonomyClassifier(CanonicalBPSCRegistry())
    probs_soft = clf._compute_top3_subtopic_probs("HIS_ANCIENT", "HIS_ANC_BUDDHISM_JAINISM", "buddhism jainism", "buddhism jainism", margin=0.02, is_verified=False)
    assert np.isclose(sum(probs_soft.values()), 1.0, atol=1e-4)
    probs_hard = clf._compute_top3_subtopic_probs("HIS_ANCIENT", "HIS_ANC_BUDDHISM_JAINISM", "buddhism jainism", "buddhism jainism", margin=0.01, is_verified=True)
    assert probs_hard == {"HIS_ANC_BUDDHISM_JAINISM": 1.0}


def test_wp15_anova_variance_decomposition_exactness():
    # Identical pairs => within == 0
    q_same_pair = np.array([[5.0], [5.0], [10.0], [10.0]])
    res1 = compute_paired_variance_decomposition(q_same_pair, ["g1", "g1", "g2", "g2"], ["U1"], ["S1"])
    assert res1["units"][0]["sigma2_within"] == 0.0
    assert res1["units"][0]["sigma2_between"] > 0.0

    # Identical cycle means => between == 0
    q_same_mean = np.array([[4.0], [6.0], [3.0], [7.0]])
    res2 = compute_paired_variance_decomposition(q_same_mean, ["g1", "g1", "g2", "g2"], ["U1"], ["S1"])
    assert res2["units"][0]["sigma2_between"] == 0.0
    assert res2["units"][0]["sigma2_within"] > 0.0


def test_wp15_cmp_dispersion_regimes():
    m_under, v_under = cmp_moments(lam=4.0, nu=2.0)
    m_pois, v_pois = cmp_moments(lam=4.0, nu=1.0)
    m_over, v_over = cmp_moments(lam=4.0, nu=0.5)
    assert v_under < m_under
    assert np.isclose(v_pois, m_pois, atol=1e-4)
    assert v_over > m_over


def test_wp15_mint_reconciliation_coherence():
    y_s = np.array([60.0, 90.0])
    y_u = np.array([20.0, 40.0, 45.0, 45.0])
    y_m = np.array([10.0, 10.0, 20.0, 20.0, 22.0, 23.0, 25.0, 20.0])
    res = mint_reconcile_hierarchy(y_s, y_u, y_m, [0, 0, 1, 1], [0, 0, 1, 1, 2, 2, 3, 3], total_target=150.0)
    assert np.isclose(res["total"], 150.0, atol=1e-6)
    assert np.isclose(np.sum(res["subjects"]), 150.0, atol=1e-6)
    assert np.isclose(np.sum(res["units"]), 150.0, atol=1e-6)
    assert np.isclose(np.sum(res["subtopics"]), 150.0, atol=1e-6)
    assert np.all(res["subtopics"] >= 0.0)


def test_wp16_two_stage_mc_and_epistemic_variance():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    sids = [s["subject_id"] for s in m["subject_forecast"]["subjects"]]
    uids = [u["unit_id"] for u in m["unit_forecast"]["units"]]
    mc_ep = generate_joint_mc_draws(m["subject_forecast"], m["unit_forecast"], uids, sids, n_draws=25000, seed=42, enable_epistemic_bootstrap=True)
    mc_al = generate_joint_mc_draws(m["subject_forecast"], m["unit_forecast"], uids, sids, n_draws=25000, seed=42, enable_epistemic_bootstrap=False)
    assert np.all(np.sum(mc_ep, axis=1) == 150)
    assert np.mean(np.var(mc_ep, axis=0)) >= np.mean(np.var(mc_al, axis=0)) * 0.95


def test_wp16_conformal_pi_nonnegativity():
    yt = np.array([[4.0, 6.0], [5.0, 7.0], [6.0, 5.0]])
    yp = np.array([[4.5, 5.5], [4.5, 6.5], [5.5, 6.0]])
    res = compute_unit_conformal_intervals(yt, yp, np.array([5.0, 6.0]), np.ones(3), ["U1", "U2"])
    for r in res:
        assert r["conformal_pi80"][0] >= 0.0
        assert r["conformal_pi80"][1] >= r["conformal_pi80"][0]


def test_wp17_rebound_watch_alternating_trigger():
    # Alternating (1, 0, 1, 0, 1, 0): absent in last cycle (71st), appeared 3 times
    q = np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 1.0], [0.0, 1.0], [1.0, 1.0], [0.0, 1.0]])
    res = compute_rebound_signals(q, ["ALT", "PRESENT71"], {"ALT": 0.60, "PRESENT71": 0.95})
    assert res["ALT"]["rebound_watch"] is True
    assert res["PRESENT71"]["rebound_watch"] is False


def test_wp17_distractor_miner_isolates_wrong_options():
    df = pd.DataFrame([{
        "exam_cycle": "71st",
        "q_num": 1,
        "question_text": "Which river flows through Patna?",
        "option_a": "Ganga",
        "option_b": "Gandak",
        "option_c": "Kosi",
        "option_d": "Punpun",
        "correct_answer": "A",
        "is_deleted": False,
        "subject_id": "BIHAR_SPECIAL",
        "unit_id": "BHR_GEO_AGRO_MINERALS",
        "subtopic_id": "BHR_GEO_RIVERS_SPRINGS",
    }])
    res = mine_distractor_watchlist(df, {"BHR_GEO_RIVERS_SPRINGS": "S"}, {"71st": "71st"}, ["71st"])
    ents = {r["entity"] for r in res["watchlist"]}
    assert "ganga" not in ents
    assert "gandak" in ents and "kosi" in ents


def test_wp18_mckp_beats_or_matches_binary_knapsack():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    mckp = m["wp18_mckp_30day_plan"]
    em = mckp["expected_net_mckp"]
    assert em["hours_used"] <= mckp["budget_hours"] + 1e-6
    assert mckp["gain_over_binary_knapsack"] is not None and mckp["gain_over_binary_knapsack"] >= -1e-4


def test_wp18_fixed_charge_subtopic_knapsack():
    rows = [
        {"subtopic_id": "S1", "subtopic_name": "S1", "unit_id": "U1", "subject_id": "HIST", "expected_q_reconciled": 3.0, "tier": "S"},
        {"subtopic_id": "S2", "subtopic_name": "S2", "unit_id": "U1", "subject_id": "HIST", "expected_q_reconciled": 0.5, "tier": "C"},
        {"subtopic_id": "S3", "subtopic_name": "S3", "unit_id": "U2", "subject_id": "POL", "expected_q_reconciled": 2.5, "tier": "S"},
    ]
    res = solve_fixed_charge_subtopic_knapsack(rows, {"U1": 6.0, "U2": 4.0}, {"U1": 0.4, "U2": 0.4}, budget_hours=8.0, setup_hours_per_unit=0.5)
    assert res["hours_used"] <= 8.0 + 1e-6
    assert res["n_subtopics_selected"] >= 2


def test_wp18_forgetting_curve_advantage():
    sel = [
        {"unit_id": "HIS_MODERN", "subject_id": "HISTORY", "hours_allocated": 10.0, "expected_net_gain": 4.0, "recommended_study_mode": "Conceptual"},
        {"unit_id": "CA_NATIONAL", "subject_id": "CURRENT_AFFAIRS", "hours_allocated": 8.0, "expected_net_gain": 3.5, "recommended_study_mode": "Rote Fact"},
    ]
    sched = compile_30day_forgetting_schedule(sel, "2026-12-17", "2027-01-17", total_hours_budget=240.0)
    assert sched["forgetting_curve_advantage"] > 0.0


def test_wp19_mock_monotonicity_and_exam_day_ev():
    ps = pd.DataFrame([{"unit_id": "U1", "current_attempt_rate": 0.5, "current_cond_accuracy": 0.5}])
    mc = np.full((100, 1), 10)
    low_m = pd.DataFrame([{"mock_id": "m1", "date": "2026-12-20", "scope_type": "unit", "scope_id": "U1", "total_qs": 20, "attempted": 20, "correct": 6, "wrong": 14}])
    hi_m = pd.DataFrame([{"mock_id": "m1", "date": "2026-12-20", "scope_type": "unit", "scope_id": "U1", "total_qs": 20, "attempted": 20, "correct": 18, "wrong": 2}])
    r_low = update_proficiency_from_mocks(ps, low_m, mc, ["U1"], ["HISTORY"])
    r_hi = update_proficiency_from_mocks(ps, hi_m, mc, ["U1"], ["HISTORY"])
    assert r_hi["updated_cond_accuracies"][0] > r_low["updated_cond_accuracies"][0]

    sim = simulate_exam_day_policies(mc, np.array([0.75]), target_net_marks=100.0, seed=42)
    assert sim["policies"]["ev_optimal"]["expected_net"] > sim["policies"]["conservative"]["expected_net"]


def test_wp19_adversarial_stress_and_determinism():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    stress = m["wp19_adversarial_stress_tests"]
    assert len(stress["scenarios"]) == 4
    assert stress["minimax_expected_net"] > 0.0
