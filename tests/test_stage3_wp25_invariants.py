"""
tests/test_stage3_wp25_invariants.py
WP25 Stage 3 Airtight Hardening Invariants:
  1. Zero within-cycle re-exam leakage + N_eff_cycles accounting
  2. Convex Bayesian Stacking simplex & deterministic stability
  3. NN-MinT exact hierarchical conservation & non-negativity without clipping
  4. Weighted conformal finite-sample small-T validity
"""

from __future__ import annotations

import numpy as np

from core.calibration.evaluator import CalibrationEvaluator
from core.forecasting.conformal import compute_unit_conformal_intervals
from core.forecasting.mint_reconciliation import mint_reconcile_hierarchy
from core.forecasting.stacking import fit_bayesian_stacking


def test_wp25_zero_within_cycle_leakage_and_n_eff():
    rng = np.random.default_rng(42)
    exam_cycles = ["66th", "67th_cancelled", "67th_reexam", "68th", "69th", "70th", "70th_reexam", "71st"]
    cycle_groups = ["66th", "67th", "67th", "68th", "69th", "70th", "70th", "71st"]
    cycle_weights = np.array([1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 1.0], dtype=float)
    exam_dates = [
        "2020-12-27", "2022-05-08", "2022-09-30", "2023-02-12",
        "2023-09-30", "2024-12-13", "2025-01-04", "2025-09-13",
    ]
    is_post_68 = np.array([d >= "2023-02-12" for d in exam_dates], dtype=bool)
    U = 6
    Q = rng.poisson(lam=4.0, size=(8, U)).astype(float)
    N_e = np.sum(Q, axis=1) + 120.0
    unit_ids = [f"U_{i}" for i in range(U)]
    unit_subjects = ["HISTORY"] * 3 + ["SCIENCE"] * 3

    ab = CalibrationEvaluator.run_walk_forward_ablation(
        unit_counts_matrix=Q,
        active_totals=N_e,
        exam_cycles=exam_cycles,
        is_post_68_mask=is_post_68,
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        min_training_folds=2,
        exam_dates=exam_dates,
        cycle_weights=cycle_weights,
        cycle_groups=cycle_groups,
        stacking_l2_lambda=0.05,
    )
    assert ab["t_papers"] == 8
    assert abs(ab["n_eff_cycles"] - 6.0) < 1e-9
    # Verify cycle-grouped folds: 67th_reexam (index 2) only has 1 prior distinct group (66th),
    # so with min_training_folds=2 it is skipped; total folds = 5 (68th, 69th, 70th, 70th_reexam, 71st)
    m02 = next(r for r in ab["ablation_table"] if r["id"] == "M02")
    assert m02["folds_evaluated"] == 5


def test_wp25_bayesian_stacking_simplex_and_determinism():
    rng = np.random.default_rng(42)
    lp = -rng.uniform(0.5, 3.0, size=(80, 8))
    mids = [f"M0{i}" for i in range(1, 9)]
    r1 = fit_bayesian_stacking(lp, mids, l2_lambda=0.05)
    r2 = fit_bayesian_stacking(lp, mids, l2_lambda=0.05)

    w1 = np.array(r1["weights_array"], dtype=float)
    w2 = np.array(r2["weights_array"], dtype=float)
    assert np.all(w1 >= 0.0)
    assert abs(float(np.sum(w1)) - 1.0) < 1e-6
    assert np.array_equal(w1, w2)


def test_wp25_nn_mint_exact_conservation_and_parity():
    # Include negative / noisy inconsistent inputs to verify QP non-negativity without clipping
    y_subj = np.array([35.0, 25.0, 90.0])
    y_unit = np.array([20.0, 15.0, 25.0, 50.0, 40.0])
    y_sub = np.array([12.0, -2.0, 10.0, 15.0, 25.0, 30.0, 20.0, 40.0])
    unit_to_subj = [0, 0, 1, 2, 2]
    sub_to_unit = [0, 0, 1, 1, 2, 3, 3, 4]

    rng = np.random.default_rng(42)
    res_bot = rng.normal(0.0, 1.0, size=(6, 8))

    out = mint_reconcile_hierarchy(
        y_hat_subjects=y_subj,
        y_hat_units=y_unit,
        y_hat_subtopics=y_sub,
        unit_to_subject_idx=unit_to_subj,
        subtopic_to_unit_idx=sub_to_unit,
        total_target=150.0,
        residuals_bottom=res_bot,
    )
    subs = np.asarray(out["subtopics"], dtype=float)
    units = np.asarray(out["units"], dtype=float)
    subjs = np.asarray(out["subjects"], dtype=float)

    assert np.all(subs >= 0.0)
    assert abs(float(np.sum(subs)) - 150.0) < 1e-6
    assert abs(float(out["total"]) - 150.0) < 1e-6
    # Exact parent-child equality
    for u_idx in range(len(units)):
        child_sum = float(np.sum([subs[m] for m, u in enumerate(sub_to_unit) if u == u_idx]))
        assert abs(units[u_idx] - child_sum) < 1e-9
    for s_idx in range(len(subjs)):
        child_sum = float(np.sum([units[u] for u, s in enumerate(unit_to_subj) if s == s_idx]))
        assert abs(subjs[s_idx] - child_sum) < 1e-9


def test_wp25_weighted_conformal_small_t_validity():
    y_true = np.array([[2.0, 5.0], [3.0, 4.0]])
    y_pred = np.array([[2.5, 4.5], [2.8, 4.2]])
    y_next = np.array([2.7, 4.4])
    res = compute_unit_conformal_intervals(
        y_true_hist=y_true,
        y_pred_hist=y_pred,
        y_pred_next=y_next,
        exam_weights=np.ones(2),
        unit_ids=["U1", "U2"],
        recency_rho=0.85,
    )
    assert len(res) == 2
    for idx, item in enumerate(res):
        lo, hi = item["conformal_pi80"]
        assert np.isfinite(lo) and np.isfinite(hi)
        assert 0.0 <= lo <= y_next[idx] <= hi
        assert hi > lo
