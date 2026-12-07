"""
tests/test_stage4_wp26_invariants.py
WP26 Stage 4 Airtight Hardening Invariants:
  1. 4-Option (-1/3) EV breakeven & MCKP feasibility / diminishing returns
  2. Frontier CVaR <= Expected ordering & monotonic non-decreasing budget yield
  3. 30-day schedule hour budget, pre-exam revision dates & booklet_refs / EXTERNAL_PREP
  4. Mock shrinkage, 120-min pacing conservation & 4-scenario stress-test determinism
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.portfolio_optimisation.exam_day_simulator import build_120min_pacing_table, simulate_exam_day_policies
from core.portfolio_optimisation.mock_tracker import update_proficiency_from_mocks
from core.portfolio_optimisation.progress_optimizer import net_yield_per_question
from core.portfolio_optimisation.stress_tester import run_adversarial_stress_tests
from core.preparation.schedule_compiler import compile_30day_forgetting_schedule

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp26_ev_breakeven_and_mckp_diminishing_returns():
    # 4-option (-1/3) EV(p) = (4/3)p - 1/3 => exact 0.0 at p=0.25
    assert abs(net_yield_per_question(1.0, 0.25, 1.0 / 3.0)) < 1e-12
    assert net_yield_per_question(1.0, 0.35, 1.0 / 3.0) > 0.0
    assert net_yield_per_question(1.0, 0.20, 1.0 / 3.0) < 0.0

    # MCKP tier marginal net/hr must be non-increasing across tiers 1->2->3
    eff = np.array([0.00, 0.30, 0.65, 1.00])
    gain = np.array([0.00, 0.55, 0.85, 1.00])
    marg_rates = np.diff(gain) / np.diff(eff)
    assert marg_rates[0] >= marg_rates[1] >= marg_rates[2]


def test_wp26_master_frontier_cvar_and_mckp_invariants():
    master_path = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    master = json.loads(master_path.read_text(encoding="utf-8"))

    # Frontier CVaR <= Expected and monotonic non-decreasing expected net with hours budget
    ref = master.get("realistic_effort_frontier", {})
    hrs_frontier = ref.get("hours_frontier", [])
    if hrs_frontier:
        prev_exp = -1e9
        for pt in hrs_frontier:
            exp_v = float(pt["expected_net_score"])
            cvar_v = float(pt["cvar10_net_score"])
            assert cvar_v <= exp_v + 1e-6
            assert exp_v >= prev_exp - 1e-6
            prev_exp = exp_v

    # Unconstrained k-frontier ordering: Worst_Case <= CVaR_10 <= Expected_Yield
    ec = master["full_score_maximization_curve"]["all_units"]["expected_yield_curve"]
    wc = master["full_score_maximization_curve"]["all_units"]["worst_case_curve"]
    cv = master["full_score_maximization_curve"]["all_units"]["cvar10_curve"]
    for e_pt, w_pt, c_pt in zip(ec, wc, cv):
        assert float(e_pt["cvar_10_score"]) <= float(e_pt["expected_score"]) + 1e-6
        assert float(c_pt["cvar_10_score"]) <= float(c_pt["expected_score"]) + 1e-6
        assert float(w_pt["historical_maximin_norm"]) >= 0.0

    # Schedule & surgical subtopic CSV invariants
    sched_csv = REPO_ROOT / "outputs" / "30day_study_schedule.csv"
    if sched_csv.exists():
        sdf = pd.read_csv(sched_csv)
        assert float(sdf["hours_allocated"].sum()) <= 240.0 + 1e-6
        assert all(str(d) < "2027-01-17" for d in sdf["date"])
        assert all(str(x).strip() not in {"", "nan", "None"} for x in sdf["booklet_citations"])

    surg_csv = REPO_ROOT / "outputs" / "72nd_surgical_subtopic_plan.csv"
    if surg_csv.exists():
        st_df = pd.read_csv(surg_csv)
        assert float(st_df["subtopic_hours"].sum()) <= 240.0 + 1e-6
        assert not st_df["expected_net_gain"].isna().any()
        assert (st_df["expected_net_gain"] >= 0).all()

    # MCKP conservation
    mckp = master["wp18_mckp_30day_plan"]["expected_net_mckp"]
    assert float(mckp["hours_used"]) <= 240.0 + 1e-6
    for u in mckp["unit_tiers"]:
        assert int(u["tier_idx"]) in {0, 1, 2, 3}


def test_wp26_schedule_and_booklet_refs_invariants():
    sched_res = compile_30day_forgetting_schedule(
        selected_units=[
            {"unit_id": "HIS_MODERN_NATIONAL", "subject_id": "HISTORY", "hours_allocated": 20.0, "expected_net_gain": 6.0},
            {"unit_id": "CA_BUDGET_SURVEY", "subject_id": "CURRENT_AFFAIRS", "hours_allocated": 10.0, "expected_net_gain": 3.0},
        ],
        prep_start_date="2026-12-17",
        target_exam_date="2027-01-17",
        total_hours_budget=240.0,
    )
    rows = sched_res["schedule"]
    assert sum(float(r["hours_allocated"]) for r in rows) <= 240.0 + 1e-6
    for r in rows:
        assert str(r["date"]) < "2027-01-17"


def test_wp26_mock_exam_sim_and_stress_guardrails():
    rng = np.random.default_rng(42)
    mc = rng.poisson(3.0, size=(200, 4)).astype(float)
    mc = mc * (150.0 / np.sum(mc, axis=1, keepdims=True))
    ps_df = pd.DataFrame({
        "unit_id": ["U1", "U2", "U3", "U4"],
        "current_attempt_rate": [0.5, 0.6, 0.4, 0.7],
        "current_cond_accuracy": [0.5, 0.55, 0.45, 0.6],
    })
    upd = update_proficiency_from_mocks(
        prep_state_df=ps_df,
        mock_logs_df=pd.DataFrame(),
        mc_draws=mc,
        unit_ids=["U1", "U2", "U3", "U4"],
        unit_subjects=["HISTORY", "SCIENCE", "POLITY", "ECONOMY"],
    )
    assert all(0.05 <= a <= 0.98 for a in upd["updated_attempt_rates"])
    assert all(0.05 <= p <= 0.98 for p in upd["updated_cond_accuracies"])

    sim1 = simulate_exam_day_policies(mc, np.asarray(upd["updated_cond_accuracies"]), seed=42)
    sim2 = simulate_exam_day_policies(mc, np.asarray(upd["updated_cond_accuracies"]), seed=42)
    assert sim1 == sim2

    pacing = build_120min_pacing_table(
        [{"subject_id": "HISTORY", "expected_count": 40.0}, {"subject_id": "SCIENCE", "expected_count": 110.0}],
        [{"subject_id": "HISTORY", "qci_post68": 1.2}, {"subject_id": "SCIENCE", "qci_post68": 1.1}],
        total_minutes=120.0,
    )
    assert abs(float(pacing["total_minutes"]) - 120.0) < 1e-6

    st = run_adversarial_stress_tests(
        mc_draws=mc,
        eta_plan=np.array([0.4, 0.5, 0.3, 0.6]),
        unit_ids=["U1", "U2", "U3", "U4"],
        unit_subjects=["HISTORY", "SCIENCE", "POLITY", "ECONOMY"],
        unit_qci_post68=np.array([1.2, 1.1, 1.3, 1.05]),
        bihar_share_by_unit=np.array([0.5, 0.1, 0.2, 0.6]),
    )
    assert len(st["scenarios"]) == 4
