"""
tests/test_math_invariants.py
Enforces strict mathematical, assumption-free scoring, conservation, probability bounds,
MILP worst-case feasibility, and byte-reproducible JSON outputs (seed 42).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from core.forecasting.master_forecaster import run_master_forecast
from core.portfolio_optimisation.coverage_optimizer import generate_joint_mc_draws
from core.syllabus.registry import CanonicalBPSCRegistry


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_master_json_math_and_milp_invariants():
    master_p = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    with open(master_p, "r", encoding="utf-8") as f:
        master = json.load(f)

    # 1. Exact 150.0 Dirichlet-Multinomial expectation sum
    assert abs(master["subject_forecast"]["expected_sum"] - 150.0) < 1e-6

    # 2. NegBin & Beta-Binomial bounds and monotonic quantiles
    for u in master["unit_forecast"]["units"]:
        assert 0.0 <= u["prob_nb_ge_1"] <= 1.0
        assert 0.0 <= u["prob_ge_1"] <= 1.0
        assert 0.0 <= u["prob_ge_2"] <= 1.0
        assert u["q10"] <= u["q50"] <= u["q90"]
        assert u["expected_yield"] >= 0.0

    for b in master["unit_binary_appearance"]["items"]:
        assert 0.0 <= b["prob_bb_ge_1"] <= 1.0
        assert b["ci_90_lower"] <= b["prob_bb_ge_1"] <= b["ci_90_upper"]

    # 3. MC draws sum identically to 150 per draw
    sids = [s["subject_id"] for s in master["subject_forecast"]["subjects"]]
    uids = [u["unit_id"] for u in master["unit_forecast"]["units"]]
    mc = generate_joint_mc_draws(master["subject_forecast"], master["unit_forecast"], uids, sids, n_draws=500, seed=42)
    assert np.all(np.sum(mc, axis=1) == 150)

    # 4. MILP Minimum-Unit Worst-Case Cover satisfies min_e sum_{u in S} q_{u,e} >= C*
    cls_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")
    active = cls_df[~cls_df["is_deleted"].astype(bool)]
    cycles = [p["exam_cycle"] for p in master["historical_papers"]]
    q_norm = np.zeros((len(cycles), len(uids)), dtype=float)
    for ei, cyc in enumerate(cycles):
        sub = active[active["exam_cycle"] == cyc]
        ne = float(len(sub))
        vc = sub["unit_id"].value_counts().to_dict()
        for uj, uid in enumerate(uids):
            q_norm[ei, uj] = 150.0 * float(vc.get(uid, 0)) / ne

    uid_to_idx = {u: i for i, u in enumerate(uids)}
    for cov in master["full_score_maximization_curve"]["all_units"]["min_units_for_target"]:
        if cov["min_units_norm_feasible"]:
            idxs = [uid_to_idx[u] for u in cov["min_units_norm_ids"]]
            worst_hist = float(np.min(np.sum(q_norm[:, idxs], axis=1)))
            assert worst_hist >= float(cov["target_score"]) - 1e-6

    # 5. Full score-maximization trajectory spans 1..|U| monotonically
    exp_curve = master["full_score_maximization_curve"]["all_units"]["expected_yield_curve"]
    assert len(exp_curve) == len(uids)
    assert [r["k"] for r in exp_curve] == list(range(1, len(uids) + 1))


def test_deterministic_reproducibility_seed_42(tmp_path):
    with open(REPO_ROOT / "config" / "engine_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    with open(REPO_ROOT / "config" / "bpsc_cycle_rules.yaml", "r", encoding="utf-8") as f:
        rules = yaml.safe_load(f) or {}

    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    cls_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")

    # Full-scale invariants are validated above on the production master JSON;
    # keep draw counts compact here while exercising every code path identically.
    cfg_det = json.loads(json.dumps(cfg))
    cfg_det["reproducibility"]["monte_carlo_draws"] = 800
    cfg_det["reproducibility"]["cvar_subsample_draws"] = 80
    cfg_det["forecasting"]["permutation_iterations"] = 200

    p1 = tmp_path / "run1.json"
    p2 = tmp_path / "run2.json"
    run_master_forecast(cls_df, reg, cfg_det, rules, out_json_path=p1)
    run_master_forecast(cls_df, reg, cfg_det, rules, out_json_path=p2)
    assert p1.read_bytes() == p2.read_bytes(), "Determinism violation: consecutive runs with seed 42 differed"
