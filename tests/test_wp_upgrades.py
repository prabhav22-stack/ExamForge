"""
tests/test_wp_upgrades.py
Unit and integration invariants covering Work Packages 1–6:
1. Paired re-exam cycle weights sum to 1.0 per cycle (67th and 70th).
2. Two-level hierarchical MC draws conserve sum == 150 per draw and keep Quant variance
   strictly tighter than volatile subjects (Economy / Current Affairs).
3. BUDGET_SURVEY_DATA zero double-counting conservation across Level 1 subjects.
4. PURE_CURRENT_AFFAIRS exclusion from concept_miner.py.
5. Dual National vs. Bihar lag window outputs in ca_window.py and Realistic Prep Mode.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from core.forecasting.concept_miner import mine_unit_repeat_clusters
from core.portfolio_optimisation.coverage_optimizer import generate_joint_mc_draws
from core.preparation.ca_window import compute_empirical_ca_window


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_paired_cycle_weights_sum_to_one():
    with open(REPO_ROOT / "config" / "bpsc_cycle_rules.yaml", "r", encoding="utf-8") as f:
        rules = yaml.safe_load(f) or {}

    by_group = {}
    for _, meta in rules["cycles"].items():
        grp = str(meta["cycle_group"])
        by_group[grp] = by_group.get(grp, 0.0) + float(meta["cycle_weight"])

    assert abs(by_group["67th"] - 1.0) < 1e-9
    assert abs(by_group["70th"] - 1.0) < 1e-9
    for grp, total_w in by_group.items():
        assert abs(total_w - 1.0) < 1e-9, f"Cycle group {grp} weight sum != 1.0: {total_w}"


def test_hierarchical_mc_sum_and_quant_variance_bounds():
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        master = json.load(f)

    sids = [s["subject_id"] for s in master["subject_forecast"]["subjects"]]
    uids = [u["unit_id"] for u in master["unit_forecast"]["units"]]
    usubs = [u["subject_id"] for u in master["unit_forecast"]["units"]]
    mc = generate_joint_mc_draws(master["subject_forecast"], master["unit_forecast"], uids, sids, n_draws=2000, seed=42)

    assert np.all(np.sum(mc, axis=1) == 150)

    def _subj_var(target_sid: str) -> float:
        idxs = [i for i, s in enumerate(usubs) if s == target_sid]
        return float(np.var(np.sum(mc[:, idxs], axis=1)))

    var_quant = _subj_var("MENTAL_ABILITY")
    var_ca = _subj_var("CURRENT_AFFAIRS")
    assert var_quant < var_ca, f"Expected tight Quant variance < CA variance, got {var_quant:.3f} vs {var_ca:.3f}"


def test_budget_survey_zero_double_counting_conservation():
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")
    active = df[~df["is_deleted"].astype(bool)]
    budget = active[active["temporality_class"] == "BUDGET_SURVEY_DATA"]
    assert len(budget) > 0
    # Dual-tagged rows carry underlying_domain_subject_id but occupy strictly 1.0 slot in subject_id == CURRENT_AFFAIRS
    assert (budget["subject_id"] == "CURRENT_AFFAIRS").all()
    for _, grp in active.groupby("exam_cycle"):
        assert int(grp["subject_id"].value_counts().sum()) == len(grp)


def test_concept_miner_excludes_pure_current_affairs():
    sample = pd.DataFrame([
        {
            "exam_cycle": "70th",
            "q_num": 1,
            "unit_id": "CA_SUMMITS_INTL",
            "temporality_class": "PURE_CURRENT_AFFAIRS",
            "is_deleted": False,
            "stem_norm": "india hosted g20 summit new delhi declaration",
        },
        {
            "exam_cycle": "71st",
            "q_num": 2,
            "unit_id": "CA_SUMMITS_INTL",
            "temporality_class": "PURE_CURRENT_AFFAIRS",
            "is_deleted": False,
            "stem_norm": "india hosted g20 summit new delhi declaration",
        },
    ])
    clusters = mine_unit_repeat_clusters(sample, unit_ids=["CA_SUMMITS_INTL"], seed=42)
    assert clusters["CA_SUMMITS_INTL"] == []


def test_ca_window_dual_national_and_bihar_splits():
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")
    with open(REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json", "r", encoding="utf-8") as f:
        master = json.load(f)
    gp_units = master["unit_forecast"]["units"]
    unit_names = {b["unit_id"]: b["unit_name"] for b in master["unit_intelligence_briefs"]}
    res = compute_empirical_ca_window(df, gp_units, unit_names, ["CURRENT_AFFAIRS"], target_exam_date="2027-01-17")

    assert "national_intl_ca" in res and "bihar_anchored_ca" in res
    assert "window_80pct" in res["national_intl_ca"] and "window_90pct" in res["national_intl_ca"]
    assert "window_80pct" in res["bihar_anchored_ca"] and "window_90pct" in res["bihar_anchored_ca"]
    assert "realistic_effort_frontier" in master
    assert len(master["realistic_effort_frontier"]["marks_vs_effort_curve"]) == len(gp_units)
