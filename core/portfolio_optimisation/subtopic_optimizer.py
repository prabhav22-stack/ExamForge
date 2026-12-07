"""
core/portfolio_optimisation/subtopic_optimizer.py
WP18: Surgical Fixed-Charge 134-Subtopic Knapsack MILP.
Explicitly identifies units to complete whole vs. cherry-pick subtopics.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def solve_fixed_charge_subtopic_knapsack(
    subtopic_rows: List[Dict[str, Any]],
    unit_hours_map: Dict[str, float],
    unit_delta_eta_map: Dict[str, float],
    budget_hours: float = 240.0,
    setup_hours_per_unit: float = 0.5,
) -> Dict[str, Any]:
    """
    Max sum_m y_m * E[Q_m] * delta_eta_m
    s.t. y_m <= z_{unit(m)}  for all m
         sum_u c_setup * z_u + sum_m t_m * y_m <= budget_hours
         y_m, z_u in {0, 1}
    """
    M = len(subtopic_rows)
    if M == 0 or budget_hours <= 0:
        return {"selected_subtopics": [], "unit_strategy_summary": [], "hours_used": 0.0, "expected_gain_net": 0.0}

    # WP26.1: Strict canonical ordering before constructing MILP matrices
    subtopic_rows = sorted(
        subtopic_rows,
        key=lambda r: (str(r.get("subject_id", "")), str(r.get("unit_id", "")), str(r.get("subtopic_id", ""))),
    )

    units = sorted({str(r["unit_id"]) for r in subtopic_rows})
    U = len(units)
    u_to_idx = {u: i for i, u in enumerate(units)}
    st_counts_per_unit: Dict[str, int] = {}
    for r in subtopic_rows:
        uid = str(r["unit_id"])
        st_counts_per_unit[uid] = st_counts_per_unit.get(uid, 0) + 1

    gains = np.zeros(M, dtype=float)
    st_hours = np.zeros(M, dtype=float)
    for m, r in enumerate(subtopic_rows):
        uid = str(r["unit_id"])
        eq = float(r.get("expected_q_reconciled", 0.0))
        d_eta = float(unit_delta_eta_map.get(uid, 0.30))
        gains[m] = max(0.0, eq * d_eta)
        u_hrs = float(unit_hours_map.get(uid, 6.0))
        st_hours[m] = max(0.25, u_hrs / max(1, st_counts_per_unit.get(uid, 1)))

    # Variables: [y_0..y_{M-1}, z_0..z_{U-1}]
    n_vars = M + U
    c = np.zeros(n_vars, dtype=float)
    c[:M] = -gains
    # WP26.1 / WP28.3 (F07): Perturbation 1e-6*(i+1)/n strictly dominates mip_rel_gap=1e-12
    c = c + 1e-6 * (np.arange(1, n_vars + 1, dtype=float) / float(max(1, n_vars)))

    rows_A = []
    lb = []
    ub = []

    # y_m - z_{unit(m)} <= 0
    for m, r in enumerate(subtopic_rows):
        row = np.zeros(n_vars, dtype=float)
        row[m] = 1.0
        row[M + u_to_idx[str(r["unit_id"])]] = -1.0
        rows_A.append(row)
        lb.append(-np.inf)
        ub.append(0.0)

    # Budget constraint: sum t_m y_m + sum c_setup z_u <= budget_hours
    b_row = np.zeros(n_vars, dtype=float)
    b_row[:M] = st_hours
    b_row[M:] = float(setup_hours_per_unit)
    rows_A.append(b_row)
    lb.append(-np.inf)
    ub.append(float(budget_hours))

    A = np.vstack(rows_A)
    res = milp(
        c=c,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(A, lb=np.asarray(lb, dtype=float), ub=np.asarray(ub, dtype=float)),
        options={"mip_rel_gap": 1e-12, "node_limit": 200000, "presolve": True},
    )

    if res.x is not None:
        x = np.round(res.x).astype(int)
        sel_m = [m for m in range(M) if x[m] == 1]
        sel_u = {units[u_i] for u_i in range(U) if x[M + u_i] == 1}
    else:
        # Deterministic fallback greedy
        order = np.argsort(-(gains / np.maximum(0.25, st_hours)))
        sel_m, sel_u, used = [], set(), 0.0
        for m in order:
            uid = str(subtopic_rows[m]["unit_id"])
            add_h = st_hours[m] + (setup_hours_per_unit if uid not in sel_u else 0.0)
            if gains[m] > 0 and used + add_h <= budget_hours + 1e-9:
                sel_m.append(int(m))
                sel_u.add(uid)
                used += add_h

    selected_rows = []
    sel_by_unit: Dict[str, int] = {}
    hrs_by_unit: Dict[str, float] = {}
    gain_by_unit: Dict[str, float] = {}
    for m in sel_m:
        r = subtopic_rows[m]
        uid = str(r["unit_id"])
        sel_by_unit[uid] = sel_by_unit.get(uid, 0) + 1
        hrs_by_unit[uid] = hrs_by_unit.get(uid, 0.0) + float(st_hours[m])
        gain_by_unit[uid] = gain_by_unit.get(uid, 0.0) + float(gains[m])
        selected_rows.append({
            "subtopic_id": r["subtopic_id"],
            "subtopic_name": r["subtopic_name"],
            "unit_id": uid,
            "subject_id": r["subject_id"],
            "tier": r.get("tier", "C"),
            "expected_q_reconciled": round(float(r.get("expected_q_reconciled", 0.0)), 4),
            "subtopic_hours": round(float(st_hours[m]), 2),
            "expected_net_gain": round(float(gains[m]), 4),
        })
    selected_rows.sort(
        key=lambda x: (-float(x["expected_net_gain"]), str(x["subject_id"]), str(x["unit_id"]), str(x["subtopic_id"]))
    )

    unit_summary = []
    for uid in units:
        tot_st = st_counts_per_unit[uid]
        taken = sel_by_unit.get(uid, 0)
        if taken == 0:
            mode = "SKIP"
        elif taken == tot_st:
            mode = "COMPLETE_WHOLE"
        else:
            mode = f"CHERRY_PICK ({taken}/{tot_st})"
        unit_summary.append({
            "unit_id": uid,
            "selected_subtopics": taken,
            "total_subtopics": tot_st,
            "strategy": mode,
            "hours_allocated": round(hrs_by_unit.get(uid, 0.0) + (setup_hours_per_unit if taken > 0 else 0.0), 2),
            "expected_net_gain": round(gain_by_unit.get(uid, 0.0), 4),
        })

    total_hrs = float(sum(st_hours[m] for m in sel_m) + setup_hours_per_unit * len(sel_u))
    total_gain = float(sum(gains[m] for m in sel_m))
    return {
        "budget_hours": float(budget_hours),
        "setup_hours_per_unit": float(setup_hours_per_unit),
        "n_subtopics_selected": len(selected_rows),
        "n_units_touched": len(sel_u),
        "hours_used": round(total_hrs, 2),
        "expected_gain_net": round(total_gain, 4),
        "selected_subtopics": selected_rows,
        "unit_strategy_summary": unit_summary,
    }
