"""
tests/test_wp28_audit_closure.py
WP28: Adversarial Audit Remediation Tests closing F01-F16:
  1. F01 & F15: Daily bin-packed schedule (2026-12-17..2027-01-16, 0 empty days, <= daily_cap) & conceptual retention
  2. F04: Weighted conformal rho >= 0.92 & explicit parametric fallback flag
  3. F05: Nested OOF stacking leakage freedom
  4. F07: Symmetric-tie MILP perturbation dominance over mip_rel_gap=1e-12
  5. F08: Parity gate mutation catches (CSV cell, unit_forecast PDF) & AST catches (__import__, requests)
  6. F12: Byte-identical ReportLab PDF output across consecutive builds
  7. F13 & F14: OMR Option-E blank-miss monotonicity & Beta-Binomial k_eff <= E_eff
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp

from core.calibration.evaluator import CalibrationEvaluator
from core.forecasting.beta_binomial import fit_beta_binomial_binary
from core.forecasting.conformal import compute_unit_conformal_intervals, weighted_quantile
from core.portfolio_optimisation.coverage_optimizer import _MCKP_CVAR_OPTS, _add_lex_tiebreak
from core.portfolio_optimisation.exam_day_simulator import simulate_exam_day_policies
from core.preparation.schedule_compiler import compile_30day_forgetting_schedule
from core.reporting.pdf_builder import PDFReportGenerator
from scripts.verify_parity import verify_all
from tests.test_zero_llm_enforcement import check_source_code_clean

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp28_f01_f15_schedule_bin_packer_and_conceptual_retention():
    # Single conceptual unit retention check (F15)
    sc_1 = compile_30day_forgetting_schedule(
        selected_units=[{"unit_id": "HIS_CONCEPT", "subject_id": "HISTORY", "hours_allocated": 10.0, "expected_net_gain": 5.0}],
        prep_start_date="2026-12-17",
        target_exam_date="2027-01-17",
        total_hours_budget=240.0,
        daily_hours_cap=8.5,
    )
    assert sc_1["retention_adjusted_expected_net_gain"] >= sc_1["naive_reverse_order_retained_gain"]

    # Production schedule CSV checks (F01)
    sched_csv = REPO_ROOT / "outputs" / "30day_study_schedule.csv"
    df = pd.read_csv(sched_csv)
    assert df["date"].min() == "2026-12-17"
    assert df["date"].max() == "2027-01-16"
    daily = df.groupby("date")["hours_allocated"].sum()
    assert len(daily) == 31, f"Expected 31 active days (0 empty), got {len(daily)}"
    assert float(daily.max()) <= 8.5 + 1e-6
    assert float(daily.min()) > 0.0
    assert float(df["hours_allocated"].sum()) <= 240.0 + 1e-6


def test_wp28_f04_conformal_rho_and_fallback_flag():
    with open(REPO_ROOT / "config" / "engine_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    rho = float(cfg["forecasting"]["conformal_recency_rho"])
    assert rho >= 0.92

    from core.forecasting.conformal import _effective_conformal_cap

    w5 = np.array([rho ** (5 - 1 - i) for i in range(5)], dtype=float)
    assert _effective_conformal_cap(w5) >= 0.80  # valid finite-sample 80% cap at F=5 (fails at rho=0.85)
    w10 = np.array([rho ** (10 - 1 - i) for i in range(10)], dtype=float)
    q80_f10 = weighted_quantile(np.arange(10.0, 0.0, -1.0), w10, 0.80, finite_sample_plus_one=True)
    assert q80_f10 < 10.0  # strictly below max residual when oldest residual isn't dominating mass

    res = compute_unit_conformal_intervals(
        y_true_hist=np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]),
        y_pred_hist=np.full((5, 1), 2.5),
        y_pred_next=np.array([2.5]),
        exam_weights=np.ones(5),
        unit_ids=["U1"],
        recency_rho=rho,
    )
    # At F=5, q=0.90 still exceeds sum(w)/(sum(w)+1), so fallback flag must trigger explicitly
    assert res[0]["conformal_fallback_used"] is True
    assert res[0]["conformal_fallback_q90"] is True


def test_wp28_f05_nested_oof_stacking_no_leakage():
    master = json.loads((REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    st_meta = master["walk_forward_ablation"]["stacking_meta"]
    assert st_meta["n_cycle_groups_evaluated"] >= 4
    nested = st_meta.get("nested_fold_weights", [])
    assert len(nested) >= 4
    for rec in nested:
        assert rec["test_cycle_group"] not in rec["prior_cycle_groups_used"]


def test_wp28_f07_milp_lex_tiebreak_uniqueness():
    # Equal-objective items: must pick lexicographically earliest indices consistently across constraint shuffle
    n = 12
    c = _add_lex_tiebreak(np.full(n, -5.0), n)
    h = np.full(n, 3.0)
    r1 = milp(c=c, integrality=np.ones(n, dtype=int), bounds=Bounds(np.zeros(n), np.ones(n)), constraints=LinearConstraint(h.reshape(1, -1), lb=-np.inf, ub=12.0), options=_MCKP_CVAR_OPTS)
    r2 = milp(c=c, integrality=np.ones(n, dtype=int), bounds=Bounds(np.zeros(n), np.ones(n)), constraints=LinearConstraint(h[::-1].reshape(1, -1), lb=-np.inf, ub=12.0), options=_MCKP_CVAR_OPTS)
    assert np.array_equal(np.round(r1.x), np.round(r2.x))
    assert np.array_equal(np.round(r1.x), np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]))


def test_wp28_f08_mutation_gate_and_ast_enforcement(tmp_path):
    # AST catches dynamic __import__ and requests
    with pytest.raises(AssertionError):
        check_source_code_clean("x = __import__('anthropic')\n", "core/forecasting/fake.py")
    with pytest.raises(AssertionError):
        check_source_code_clean("import requests\n", "core/forecasting/fake.py")
    with pytest.raises(AssertionError):
        check_source_code_clean("import importlib\nimportlib.import_module('openai')\n", "app.py")

    # Copy outputs/ & processed/ into tmp_path? Just verify CSV mutation & unit_forecast mutation on isolated outputs copy
    out_copy = tmp_path / "outputs"
    proc_copy = tmp_path / "processed"
    shutil.copytree(REPO_ROOT / "outputs", out_copy)
    shutil.copytree(REPO_ROOT / "data" / "processed", proc_copy)

    # Control: unmodified passes
    verify_all(root_dir=REPO_ROOT, outputs_dir=out_copy, proc_dir=proc_copy)

    # Mutation 1: perturb subtopic CSV cell by 1e-4
    sp_p = out_copy / "72nd_subtopic_priority_matrix.csv"
    df_sp = pd.read_csv(sp_p)
    df_sp.loc[0, "expected_q_reconciled"] = float(df_sp.loc[0, "expected_q_reconciled"]) + 1e-4
    df_sp.to_csv(sp_p, index=False)
    with pytest.raises(AssertionError):
        verify_all(root_dir=REPO_ROOT, outputs_dir=out_copy, proc_dir=proc_copy)
    shutil.copyfile(REPO_ROOT / "outputs" / "72nd_subtopic_priority_matrix.csv", sp_p)

    # Mutation 2: alter unit_forecast value in JSON copy vs PDF
    mj_p = proc_copy / "72ND_BPSC_FORECAST_MASTER.json"
    mj = json.loads(mj_p.read_text(encoding="utf-8"))
    mj["unit_forecast"]["units"][0]["expected_yield"] = 99.99
    mj_p.write_text(json.dumps(mj), encoding="utf-8")
    with pytest.raises(AssertionError):
        verify_all(root_dir=REPO_ROOT, outputs_dir=out_copy, proc_dir=proc_copy)


def test_wp28_f12_pdf_byte_identical_determinism(tmp_path):
    master_p = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    p1 = tmp_path / "r1.pdf"
    p2 = tmp_path / "r2.pdf"
    PDFReportGenerator.generate_from_master(master_p, p1)
    PDFReportGenerator.generate_from_master(master_p, p2)
    assert p1.read_bytes() == p2.read_bytes(), "ReportLab PDF bytes differed across consecutive runs!"


def test_wp28_f13_f14_omr_e_penalty_and_beta_binomial_exposure():
    mc = np.full((100, 2), 75.0)
    acc = np.array([0.55, 0.55])
    s0 = simulate_exam_day_policies(mc, acc, omr_option_e_blank_miss_rate=0.0, seed=42)
    s5 = simulate_exam_day_policies(mc, acc, omr_option_e_blank_miss_rate=0.05, seed=42)
    assert s5["policies"]["ev_optimal"]["expected_net"] < s0["policies"]["ev_optimal"]["expected_net"]

    # Beta-Binomial exposure guard (F14)
    bb = fit_beta_binomial_binary(np.array([[1]]), ["U1"], ["S1"], np.array([75.0]), exam_weights=np.array([1.0]))
    it = bb["items"][0]
    assert 0.0 <= it["k_eff"] <= it["E_eff"] + 1e-12
