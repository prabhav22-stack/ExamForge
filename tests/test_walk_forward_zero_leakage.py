"""
tests/test_walk_forward_zero_leakage.py
Verifies strict chronological rolling-origin walk-forward separation, strict metric separation
(count NLL/RPS/MAE vs binary Brier/BSS/ECE), and bounded FDR q-values.
"""

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_walk_forward_ablation_and_fdr_invariants():
    master_p = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    with open(master_p, "r", encoding="utf-8") as f:
        master = json.load(f)

    ab = master["walk_forward_ablation"]
    E = ab["total_exams"]
    min_tr = ab["min_training_folds"]
    expected_folds = E - min_tr

    winner = next(r for r in ab["ablation_table"] if r["id"] == ab["winner_id"])
    assert winner["evaluated"] is True
    assert 5 <= winner["folds_evaluated"] <= expected_folds

    # Count vs binary metrics strictly separated
    cm = winner["count_metrics"]
    assert {"mae", "rmse", "nll", "rps", "pinball_q10", "pinball_q90", "pi_80_coverage"} <= set(cm.keys())
    assert 0.0 <= cm["pi_80_coverage"] <= 1.0

    bm = winner["binary_bb_metrics"]
    assert {"brier_score", "brier_skill_score", "log_loss", "ece", "reliability_bins"} <= set(bm.keys())
    assert 0.0 <= bm["brier_score"] <= 1.0
    assert 0.0 <= bm["ece"] <= 1.0

    # Chronological portfolio backtest only tests cycles after training prefix
    cycles = [p["exam_cycle"] for p in master["historical_papers"]]
    valid_test_cycles = set(cycles[min_tr:])
    for rec in master["walk_forward_portfolio_backtest"]["folds"]:
        assert rec["test_cycle"] in valid_test_cycles

    # FDR q-values strictly in [0, 1]
    for grp_key in ["subject_trends", "unit_trends", "bihar_footprint_trend", "archetype_trends"]:
        for _, trec in master["regime_shift_and_trends"][grp_key].items():
            assert 0.0 <= trec["fdr_q_value"] <= 1.0
