"""
tests/test_round2_metamorphic.py
Round 2 Section 7: Metamorphic & Property Tests for Stage 3 Forecasting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from core.forecasting.dirichlet_multinomial import compute_calendar_exam_weights, fit_dirichlet_multinomial
from core.forecasting.gamma_poisson import (
    fit_gamma_poisson_units,
    reconcile_gamma_poisson_units,
    reconcile_subtopics_to_units,
)
from core.portfolio_optimisation.coverage_optimizer import generate_joint_mc_draws


def _toy_data():
    S = np.array([[30, 30, 90], [32, 28, 90], [28, 32, 90], [31, 29, 90]], dtype=float)
    U = np.array([[15, 15, 15, 15, 45, 45], [16, 16, 14, 14, 45, 45], [14, 14, 16, 16, 45, 45], [15, 16, 15, 14, 45, 45]], dtype=float)
    V = np.hstack([U / 2.0, U / 2.0])
    tots = np.full(4, 150.0)
    s_ids = ["S1", "S2", "S3"]
    u_ids = ["U1", "U2", "U3", "U4", "U5", "U6"]
    u_s = ["S1", "S1", "S2", "S2", "S3", "S3"]
    st_ids = [f"ST{i}" for i in range(12)]
    st_s = u_s * 2
    st_u = {st_ids[i]: u_ids[i % 6] for i in range(12)}
    return S, U, V, tots, s_ids, u_ids, u_s, st_ids, st_s, st_u


def test_duplicate_paper_changes_neff_as_expected():
    dates = ["2022-05-08", "2023-02-12", "2024-12-13", "2025-09-13"]
    grps = ["67", "68", "70", "71"]
    w1 = compute_calendar_exam_weights(4, exam_dates=dates, half_life_years=3.0, cycle_groups=grps)
    # Duplicate 71st as an independent cycle vs as a paired re-exam (0.5 each)
    w_indep = compute_calendar_exam_weights(5, exam_dates=dates + ["2025-09-13"], half_life_years=3.0, cycle_groups=grps + ["72"])
    cw_pair = np.array([1.0, 1.0, 1.0, 0.5, 0.5])
    w_pair = compute_calendar_exam_weights(5, exam_dates=dates + ["2025-09-13"], half_life_years=3.0, cycle_weights=cw_pair, cycle_groups=grps + ["71"])
    assert np.sum(w_indep) > np.sum(w1)
    assert abs(np.sum(w_pair) - np.sum(w1)) < 1e-6


def test_reorder_and_rename_subtopics_invariant():
    S, U, V, tots, s_ids, u_ids, u_s, st_ids, st_s, st_u = _toy_data()
    gp1 = fit_gamma_poisson_units(V, tots, st_ids, st_s, decay=1.0, total_questions=150)
    perm = list(reversed(range(len(st_ids))))
    st_ids_p = [st_ids[i] for i in perm]
    st_s_p = [st_s[i] for i in perm]
    gp2 = fit_gamma_poisson_units(V[:, perm], tots, st_ids_p, st_s_p, decay=1.0, total_questions=150)
    m1 = {u["unit_id"]: u["expected_yield"] for u in gp1["units"]}
    m2 = {u["unit_id"]: u["expected_yield"] for u in gp2["units"]}
    for k in m1:
        assert abs(m1[k] - m2[k]) < 1e-9

    # Rename IDs
    st_ren = [f"REN_{x}" for x in st_ids]
    gp3 = fit_gamma_poisson_units(V, tots, st_ren, st_s, decay=1.0, total_questions=150)
    for a, b in zip(gp1["units"], gp3["units"]):
        assert abs(a["expected_yield"] - b["expected_yield"]) < 1e-9


def test_split_subtopic_and_add_zero_subtopic():
    S, U, V, tots, s_ids, u_ids, u_s, st_ids, st_s, st_u = _toy_data()
    dm = fit_dirichlet_multinomial(S, s_ids, decay=1.0, total_questions=150)
    s_map = {s["subject_id"]: float(s["expected_count"]) for s in dm["subjects"]}
    gp_u = fit_gamma_poisson_units(U, tots, u_ids, u_s, decay=1.0, total_questions=150)
    reconcile_gamma_poisson_units(gp_u, s_map)
    u_map = {u["unit_id"]: float(u["expected_q_reconciled"]) for u in gp_u["units"]}

    # Split ST0 into two halves and add an all-zero subtopic ST_ZERO to U1
    V_split = np.column_stack([V[:, 0] * 0.5, V[:, 0] * 0.5, V[:, 1:], np.zeros(len(tots))])
    st_ids_s = ["ST0_A", "ST0_B"] + st_ids[1:] + ["ST_ZERO"]
    st_s_s = [st_s[0], st_s[0]] + st_s[1:] + [st_s[0]]
    st_u_s = dict(st_u)
    st_u_s["ST0_A"] = st_u["ST0"]
    st_u_s["ST0_B"] = st_u["ST0"]
    st_u_s["ST_ZERO"] = st_u["ST0"]

    gp_st = fit_gamma_poisson_units(V_split, tots, st_ids_s, st_s_s, decay=1.0, total_questions=150)
    reconcile_subtopics_to_units(gp_st, u_map, st_u_s)
    u1_sum = sum(float(x["expected_q_reconciled"]) for x in gp_st["units"] if st_u_s[x["unit_id"]] == "U1")
    assert abs(u1_sum - u_map["U1"]) < 1e-6


def test_determinism_and_seed_invariance_stage3():
    S, U, V, tots, s_ids, u_ids, u_s, st_ids, st_s, st_u = _toy_data()
    dm1 = fit_dirichlet_multinomial(S, s_ids, decay=1.0, total_questions=150)
    dm2 = fit_dirichlet_multinomial(S, s_ids, decay=1.0, total_questions=150)
    h1 = hashlib.sha256(json.dumps(dm1, sort_keys=True).encode()).hexdigest()
    h2 = hashlib.sha256(json.dumps(dm2, sort_keys=True).encode()).hexdigest()
    assert h1 == h2

    gp_u = fit_gamma_poisson_units(U, tots, u_ids, u_s, decay=1.0, total_questions=150)
    reconcile_gamma_poisson_units(gp_u, {s["subject_id"]: float(s["expected_count"]) for s in dm1["subjects"]})
    mc42 = generate_joint_mc_draws(dm1, gp_u, u_ids, s_ids, n_draws=500, seed=42)
    mc43 = generate_joint_mc_draws(dm1, gp_u, u_ids, s_ids, n_draws=500, seed=43)
    assert not np.array_equal(mc42, mc43)
