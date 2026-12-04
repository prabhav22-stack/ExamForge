"""
tests/test_wp7_12_invariants.py
Mandatory WP13 verification suite covering WP7–WP12 invariants:
1. Anchor-invariant cycle-group Kish weighting
2. Calibrated Empirical Bayes shrinkage non-collapse
3. Reconciled Negative Binomial mean consistency
4. Fixed-quota Maths anchor & exact 150-question MC conservation
5. Exact 4-option -1/3 negative-marking algebra & elimination EV
6. Cutoff regime isolation (pre-68th vs negative-marking era vs 4-option -1/3)
7. Hours Knapsack MILP feasibility
8. Boilerplate stripper & >= 2 distinct cycle_group repeat clustering
9. Zero paired-cycle leakage in walk-forward evaluator
10. Exact permutation space enumeration for small block counts
11. Full seed-42 determinism
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import nbinom

from core.forecasting.concept_miner import BOILERPLATE_PHRASES_RE, mine_unit_repeat_clusters
from core.forecasting.dirichlet_multinomial import compute_calendar_exam_weights
from core.forecasting.regime_and_trends import permutation_regime_shift_test
from core.portfolio_optimisation.coverage_optimizer import (
    _solve_hours_knapsack_expected,
    compute_cutoff_milestones,
    generate_joint_mc_draws,
)
from core.portfolio_optimisation.progress_optimizer import elimination_ev, net_yield_per_question

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp7_kish_weight_invariance():
    dates = ["2020-12-27", "2022-05-08", "2022-09-30", "2023-02-12", "2023-09-30", "2024-12-13", "2025-01-04", "2025-09-13"]
    groups = ["66th", "67th", "67th", "68th", "69th", "70th", "70th", "71st"]
    cweights = np.array([1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 1.0], dtype=float)

    w1 = compute_calendar_exam_weights(len(dates), exam_dates=dates, target_exam_date="2027-01-17", half_life_years=4.5, cycle_weights=cweights, cycle_groups=groups)
    w2 = compute_calendar_exam_weights(len(dates), exam_dates=dates, target_exam_date="2030-01-17", half_life_years=4.5, cycle_weights=cweights, cycle_groups=groups)
    assert np.allclose(w1, w2, atol=1e-12)

    w_scaled = compute_calendar_exam_weights(len(dates), exam_dates=dates, target_exam_date="2027-01-17", half_life_years=4.5, cycle_weights=cweights * 5.0, cycle_groups=groups)
    assert np.allclose(w1, w_scaled, atol=1e-12)


def test_wp7_shrinkage_non_collapse():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        master = json.load(f)

    unit_dw = [float(u["data_weight"]) for u in master["unit_forecast"]["units"]]
    assert float(np.median(unit_dw)) >= 0.50

    sp_rows = master["subtopic_priority_matrix"]
    sp_dw = [float(r["data_weight"]) for r in sp_rows if "data_weight" in r]
    assert len(sp_dw) > 0
    assert float(np.median(sp_dw)) >= 0.65


def test_wp7_reconciled_nb_mean_consistency():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        master = json.load(f)

    units = master["unit_forecast"]["units"]
    rec_sum = 0.0
    for u in units:
        r_u = float(u["r_u"])
        p_rec = float(u["p_rec_u"])
        exp_rec = float(u["expected_q_reconciled"])
        nb_mean = float(nbinom.mean(r_u, p_rec))
        assert np.isclose(nb_mean, exp_rec, atol=1e-4), f"{u['unit_id']}: {nb_mean} != {exp_rec}"
        rec_sum += exp_rec
    assert np.isclose(rec_sum, 150.0, atol=1e-6)


def test_wp8_fixed_quota_maths_anchor_and_mc_sum():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        master = json.load(f)

    maths = next(s for s in master["subject_forecast"]["subjects"] if s["subject_id"] == "MENTAL_ABILITY")
    assert maths.get("is_anchored_quota") is True
    assert (float(maths["q90"]) - float(maths["q10"])) <= 3.0

    sids = [s["subject_id"] for s in master["subject_forecast"]["subjects"]]
    uids = [u["unit_id"] for u in master["unit_forecast"]["units"]]
    mc = generate_joint_mc_draws(master["subject_forecast"], master["unit_forecast"], uids, sids, n_draws=25000, seed=42)
    assert mc.shape[0] == 25000
    assert np.all(np.sum(mc, axis=1) == 150)


def test_wp9_exact_negative_marking_algebra():
    eta = net_yield_per_question(attempt_rate=0.80, cond_accuracy=0.75, neg_penalty=1.0 / 3.0)
    assert np.isclose(eta, 0.80 * (0.75 - (1.0 / 3.0) * 0.25), atol=1e-12)
    assert np.isclose(eta, 0.5333333333333333, atol=1e-12)

    assert np.isclose(elimination_ev(4, 1.0 / 3.0), 0.0, atol=1e-12)
    assert np.isclose(elimination_ev(3, 1.0 / 3.0), 1.0 / 9.0, atol=1e-12)
    assert np.isclose(elimination_ev(2, 1.0 / 3.0), 1.0 / 3.0, atol=1e-12)


def test_wp10_cutoff_regime_isolation_and_knapsack():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        master = json.load(f)

    cutoffs_df = pd.read_csv(REPO_ROOT / "data" / "registry" / "official_cutoffs.csv")
    curve = master["full_score_maximization_curve"]["all_units"]["expected_yield_curve"]
    milestones = compute_cutoff_milestones(cutoffs_df, curve)
    regimes = milestones["regimes"]
    assert "negative_marking_era" in regimes
    assert "neg_third_4opt" in regimes
    assert "no_negative_5opt_historical_only" in regimes
    assert regimes["negative_marking_era"]["ur_male"]["n"] == 4
    assert regimes["neg_third_4opt"]["ur_male"]["n"] == 3
    assert regimes["negative_marking_era"]["ur_male"]["max"] < 105.0

    # Knapsack feasibility
    gains = np.array([1.5, 2.0, -0.2, 0.8, 3.0])
    hrs = np.array([5.0, 8.0, 2.0, 4.0, 10.0])
    sel = _solve_hours_knapsack_expected(gains, hrs, budget_hours=15.0)
    assert float(np.sum(hrs[sel])) <= 15.0 + 1e-9
    assert all(gains[j] > 0 for j in sel)


def test_wp11_boilerplate_stripper_and_distinct_cycle_group():
    cleaned = BOILERPLATE_PHRASES_RE.sub(" ", "consider the following statements with reference to bihar")
    assert "consider the following statements" not in cleaned
    assert "with reference to" not in cleaned
    assert "bihar" in cleaned

    # Same cycle_group (70th & 70th_reexam) must NOT form a cluster
    same_grp_df = pd.DataFrame([
        {"exam_cycle": "70th", "q_num": 1, "unit_id": "HIST_MODERN", "temporality_class": "STATIC", "is_deleted": False, "stem_norm": "champaran satyagraha 1917 raj kumar shukla"},
        {"exam_cycle": "70th_reexam", "q_num": 2, "unit_id": "HIST_MODERN", "temporality_class": "STATIC", "is_deleted": False, "stem_norm": "champaran satyagraha 1917 raj kumar shukla"},
    ])
    c_same = mine_unit_repeat_clusters(
        same_grp_df,
        unit_ids=["HIST_MODERN"],
        cycle_groups_by_cycle={"70th": "70th", "70th_reexam": "70th"},
        seed=42,
    )
    assert c_same["HIST_MODERN"] == []

    # Distinct cycle_groups (68th & 71st) DO form a cluster
    diff_grp_df = pd.DataFrame([
        {"exam_cycle": "68th", "q_num": 1, "unit_id": "HIST_MODERN", "temporality_class": "STATIC", "is_deleted": False, "question_text": "Champaran satyagraha 1917 raj kumar shukla", "stem_norm": "champaran satyagraha 1917 raj kumar shukla"},
        {"exam_cycle": "71st", "q_num": 2, "unit_id": "HIST_MODERN", "temporality_class": "STATIC", "is_deleted": False, "question_text": "Champaran satyagraha 1917 raj kumar shukla", "stem_norm": "champaran satyagraha 1917 raj kumar shukla"},
    ])
    c_diff = mine_unit_repeat_clusters(
        diff_grp_df,
        unit_ids=["HIST_MODERN"],
        cycle_groups_by_cycle={"68th": "68th", "71st": "71st"},
        seed=42,
    )
    assert len(c_diff["HIST_MODERN"]) == 1
    assert c_diff["HIST_MODERN"][0]["repeat_cycle_count"] == 2


def test_wp12_zero_paired_cycle_leakage_and_exact_permutation():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        master = json.load(f)

    # Zero paired-cycle leakage: 67th_reexam skipped when 67th_cancelled excluded -> 5 folds evaluated
    wf = master["walk_forward_ablation"]
    winner = next(r for r in wf["ablation_table"] if r["id"] == wf["winner_id"])
    assert winner["folds_evaluated"] == 5

    # Exact permutation space C(6, 4) = 15
    counts = np.array([
        [30, 30, 30, 60],
        [31, 29, 30, 60],
        [29, 31, 30, 60],
        [40, 20, 30, 60],
        [41, 19, 30, 60],
        [39, 21, 30, 60],
    ], dtype=float)
    mask = np.array([False, False, True, True, True, True], dtype=bool)
    res = permutation_regime_shift_test(counts, mask, n_perm=10000, seed=42, cycle_groups=["g1", "g2", "g3", "g4", "g5", "g6"])
    assert res["exact_permutation_space_size"] == 15
    assert np.isclose(res["min_achievable_p_value"], 1.0 / 15.0, atol=1e-12)
    assert res["is_statistically_underpowered"] is True


def test_seed42_determinism():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        master = json.load(f)
    sids = [s["subject_id"] for s in master["subject_forecast"]["subjects"]]
    uids = [u["unit_id"] for u in master["unit_forecast"]["units"]]
    mc1 = generate_joint_mc_draws(master["subject_forecast"], master["unit_forecast"], uids, sids, n_draws=500, seed=42)
    mc2 = generate_joint_mc_draws(master["subject_forecast"], master["unit_forecast"], uids, sids, n_draws=500, seed=42)
    assert np.array_equal(mc1, mc2)
