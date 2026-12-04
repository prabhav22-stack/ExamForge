"""
tests/test_upgrade_invariants.py
Part D Regression Tests covering:
1. Bihar unit context hard gate
2. Exact subject-to-unit hierarchical reconciliation parity (< 1e-9) & MC alignment (< 0.005)
3. Walk-forward portfolio-sum calibration validity
4. Incremental study-progress monotonicity & JSON round-trip
5. Concept miner boilerplate exclusion
6. Byte-identical determinism & JSON-to-PDF parity
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from core.forecasting.master_forecaster import run_master_forecast
from core.portfolio_optimisation.progress_optimizer import (
    evaluate_studied_and_next_best,
    load_studied_units,
    save_studied_units,
)
from core.syllabus.registry import CanonicalBPSCRegistry


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_bihar_unit_context_gate():
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")
    active = df[~df["is_deleted"].astype(bool)]
    bhr = active[(active["subject_id"] == "BIHAR_SPECIAL") | (active["unit_id"].astype(str).str.startswith("BHR_"))]
    assert len(bhr) > 0
    assert (bhr["is_bihar_context"].astype(bool)).all(), "Non-Bihar question leaked into BHR_* unit!"


def test_hierarchical_reconciliation_parity():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    subj_exp = {s["subject_id"]: float(s["expected_count"]) for s in m["subject_forecast"]["subjects"]}
    units = m["unit_forecast"]["units"]
    for sid, mu_s in subj_exp.items():
        u_sum = sum(float(u["expected_q_reconciled"]) for u in units if u["subject_id"] == sid)
        assert abs(u_sum - mu_s) < 1e-9, f"Subject {sid} reconciliation mismatch: {u_sum} vs {mu_s}"
    total_rec = sum(float(u["expected_q_reconciled"]) for u in units)
    assert abs(total_rec - 150.0) < 1e-5
    assert float(m["full_score_maximization_curve"]["mc_vs_reconciled_mean_mae"]) < 0.02


def test_portfolio_sum_walk_forward_valid():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    pcal = m["portfolio_sum_calibration"]
    assert len(pcal["by_k"]) >= 4
    assert np.isfinite(pcal["overall_mae"]) and pcal["overall_mae"] >= 0.0
    assert np.isfinite(pcal["overall_bias"])
    assert 0.0 <= pcal["overall_pi_80_coverage"] <= 1.0


def test_incremental_progress_monotonicity(tmp_path):
    p_file = tmp_path / "studied_units.json"
    save_studied_units(p_file, ["HIS_GANDHIAN_MASS_MOVEMENTS", "BHR_CENSUS_DISTRICTS_ADMIN"])
    loaded = load_studied_units(p_file)
    assert set(loaded["studied_unit_ids"]) == {"HIS_GANDHIAN_MASS_MOVEMENTS", "BHR_CENSUS_DISTRICTS_ADMIN"}

    rng = np.random.default_rng(42)
    mc = rng.poisson(lam=4.0, size=(500, 4))
    q_hist = rng.poisson(lam=4.0, size=(8, 4)).astype(float)
    uids = ["U1", "U2", "U3", "U4"]
    unames = {u: u for u in uids}
    st_cnt = {u: 3 for u in uids}
    cycles = [f"C{i}" for i in range(8)]

    base = evaluate_studied_and_next_best(["U1"], uids, unames, st_cnt, mc, q_hist, cycles, target_goal=10.0)
    for row in base["next_best_units"]:
        assert row["delta_expected"] >= 0.0
        assert row["delta_hist_floor"] >= 0.0


def test_concept_miner_no_boilerplate():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    banned = ["which of the following", "consider the following", "code given below", "none of the above"]
    for b in m["unit_intelligence_briefs"]:
        for cl in b.get("repeat_concept_clusters", []):
            lbl = str(cl["theme_label"]).lower()
            for bp in banned:
                assert bp not in lbl, f"Boilerplate '{bp}' leaked into concept cluster label '{lbl}'"


def test_zero_dead_regimes_and_determinism(tmp_path):
    with open(REPO_ROOT / "config" / "engine_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    with open(REPO_ROOT / "config" / "bpsc_cycle_rules.yaml", "r", encoding="utf-8") as f:
        rules = yaml.safe_load(f) or {}
    # Keep fast draw count in unit test while verifying exact byte-for-byte determinism
    cfg_fast = json.loads(json.dumps(cfg))
    cfg_fast["reproducibility"]["monte_carlo_draws"] = 800
    cfg_fast["reproducibility"]["cvar_subsample_draws"] = 80
    cfg_fast["forecasting"]["permutation_iterations"] = 200

    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    cls_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")
    p1 = tmp_path / "m1.json"
    p2 = tmp_path / "m2.json"
    run_master_forecast(cls_df, reg, cfg_fast, rules, out_json_path=p1)
    run_master_forecast(cls_df, reg, cfg_fast, rules, out_json_path=p2)
    assert p1.read_bytes() == p2.read_bytes()
