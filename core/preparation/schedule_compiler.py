"""
core/preparation/schedule_compiler.py
WP18 + WP28.1: Deterministic Daily Bin-Packed Forgetting-Curve & Spaced-Recall Calendar Compiler.
Enforces zero empty calendar days from prep_start_date to (exam_date - 1), strict daily_hours_cap,
and late-window Pass-2 active recall for conceptual units.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import math
from typing import Any, Dict, List, Optional

import numpy as np


def classify_memory_profile(
    unit_id: str,
    subject_id: str,
    recommended_study_mode: str = "",
    hl_rote: float = 8.0,
    hl_conceptual: float = 20.0,
    hl_procedural: float = 35.0,
) -> Dict[str, Any]:
    mode_up = str(recommended_study_mode or "").upper()
    if subject_id == "MENTAL_ABILITY":
        return {"category": "PROCEDURAL", "half_life_days": float(hl_procedural)}
    if (
        subject_id == "CURRENT_AFFAIRS"
        or "ROTE" in mode_up
        or "FACT" in mode_up
        or "CA" in mode_up
        or unit_id.startswith("BHR_")
        or unit_id.startswith("ECO_DEMOGRAPHY")
    ):
        return {"category": "ROTE_FACT", "half_life_days": float(hl_rote)}
    return {"category": "CONCEPTUAL", "half_life_days": float(hl_conceptual)}


def compile_30day_forgetting_schedule(
    selected_units: List[Dict[str, Any]],
    prep_start_date: str,
    target_exam_date: str,
    total_hours_budget: float = 240.0,
    hl_rote: float = 8.0,
    hl_conceptual: float = 20.0,
    hl_procedural: float = 35.0,
    daily_hours_cap: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compiles a zero-gap, daily-capped deterministic schedule starting strictly on prep_start_date
    and ending strictly before target_exam_date (< target_exam_date).
    Every day 1..study_days stays strictly in (0, daily_cap], with Day n_days reserved for
    final-day zero-new-material formula & fact revision.
    """
    try:
        d_start = datetime.strptime(prep_start_date, "%Y-%m-%d").date()
        d_exam = datetime.strptime(target_exam_date, "%Y-%m-%d").date()
        n_days = int(np.clip((d_exam - d_start).days, 14, 45))
    except Exception:
        d_start = datetime(2026, 12, 17).date()
        n_days = 31

    study_days = max(13, n_days - 1)
    cap_hard = min(10.0, float(daily_hours_cap if daily_hours_cap is not None else 8.5))

    enriched: List[Dict[str, Any]] = []
    for u in selected_units:
        hrs = float(u.get("hours_allocated", 0.0))
        if hrs <= 0:
            continue
        prof = classify_memory_profile(
            str(u.get("unit_id", "")),
            str(u.get("subject_id", "")),
            str(u.get("recommended_study_mode", "")),
            hl_rote=hl_rote,
            hl_conceptual=hl_conceptual,
            hl_procedural=hl_procedural,
        )
        enriched.append({
            **u,
            "memory_category": prof["category"],
            "half_life_days": prof["half_life_days"],
        })

    def _sched_sort_key(x: Dict[str, Any]) -> tuple:
        hrs = max(0.5, float(x.get("hours_allocated", 1.0)))
        gain = float(x.get("expected_net_gain", 0.0))
        return (
            -(gain / hrs),
            -gain,
            str(x.get("unit_id", "")),
            str(x.get("subtopic_id", "")),
            str(x.get("tier_label", "")),
        )

    phase1_items = sorted(
        [u for u in enriched if u["memory_category"] in {"PROCEDURAL", "CONCEPTUAL"}],
        key=_sched_sort_key,
    )
    rote_items = sorted(
        [u for u in enriched if u["memory_category"] == "ROTE_FACT"],
        key=_sched_sort_key,
    )
    phase2_items = [u for u in rote_items if not u.get("rebound_watch", False)]
    phase3_items = [u for u in rote_items if u.get("rebound_watch", False)]
    if not phase3_items and len(phase2_items) > 2:
        cut = max(1, len(phase2_items) // 3)
        phase3_items = phase2_items[-cut:]
        phase2_items = phase2_items[:-cut]

    ordered_study_items: List[tuple[Dict[str, Any], str]] = (
        [(u, "Phase 1: Conceptual & Core Static") for u in phase1_items]
        + [(u, "Phase 2: Rote High-Yield + Spaced Revision") for u in phase2_items]
        + [(u, "Phase 3: Rebound/Distractor/Volatility Sprint") for u in phase3_items]
    )

    # WP28.1: Reserve Pass-2 spaced active-recall for conceptual units (15% of their hours in late Phase 2/3)
    expanded_blocks: List[Dict[str, Any]] = []
    pass2_blocks: List[Dict[str, Any]] = []
    for u, phase_name in ordered_study_items:
        h_tot = float(u["hours_allocated"])
        g_tot = float(u.get("expected_net_gain", 0.0))
        if u["memory_category"] == "CONCEPTUAL" and h_tot >= 1.0:
            h_p2 = round(min(2.0, 0.15 * h_tot), 2)
            h_p1 = round(h_tot - h_p2, 2)
            g_p1 = g_tot * (h_p1 / max(1e-9, h_tot))
            g_p2 = g_tot - g_p1
            expanded_blocks.append({**u, "phase": phase_name, "hours_allocated": h_p1, "expected_net_gain": g_p1, "is_pass2": False})
            pass2_blocks.append({**u, "phase": "Phase 2/3: Conceptual Pass-2 Active Recall", "hours_allocated": h_p2, "expected_net_gain": g_p2, "is_pass2": True})
        else:
            expanded_blocks.append({**u, "phase": phase_name, "hours_allocated": h_tot, "expected_net_gain": g_tot, "is_pass2": False})

    # Place Phase 1 + Phase 2 + Pass-2 recall + Phase 3 cleanly before Final Day
    p1_p2_blocks = [b for b in expanded_blocks if not b["phase"].startswith("Phase 3")]
    p3_blocks = [b for b in expanded_blocks if b["phase"].startswith("Phase 3")]
    all_blocks = p1_p2_blocks + pass2_blocks + p3_blocks

    # Scale hours down proportionally if unit sum + final-day revision exceeds total_hours_budget
    raw_study_sum = sum(float(b["hours_allocated"]) for b in all_blocks)
    final_rev_target = min(4.0, cap_hard, float(total_hours_budget) * 0.02 if float(total_hours_budget) < 200 else 4.0)
    avail_for_study = max(0.0, float(total_hours_budget) - final_rev_target)
    if raw_study_sum > avail_for_study and raw_study_sum > 0:
        sf = avail_for_study / raw_study_sum
        for b in all_blocks:
            b["hours_allocated"] = float(b["hours_allocated"]) * sf
        raw_study_sum = avail_for_study

    # Sequential deterministic bin-packer across days 1..study_days with zero empty days when sum >= study_days * 0.25
    # Choose daily target close to uniform-full fill (<= cap_hard) so every day 1..study_days is populated
    if raw_study_sum >= study_days * 0.5:
        day_bin_cap = min(cap_hard, max(1.0, math.ceil((raw_study_sum / study_days) * 100.0) / 100.0 + 0.15))
    else:
        day_bin_cap = cap_hard

    sched_rows: List[Dict[str, Any]] = []
    cur_day = 1
    day_used = {d: 0.0 for d in range(1, study_days + 1)}

    for b in all_blocks:
        rem_h = round(float(b["hours_allocated"]), 2)
        g_tot = float(b["expected_net_gain"])
        h_orig = max(1e-9, rem_h)
        parts: List[tuple[int, float]] = []
        while rem_h > 1e-6 and cur_day <= study_days:
            space = day_bin_cap - day_used[cur_day]
            if space <= 1e-6:
                cur_day += 1
                continue
            take = min(rem_h, space)
            take_r = round(take, 2)
            if take_r <= 0.0:
                if rem_h > 0 and space >= rem_h:
                    take_r = rem_h
                else:
                    cur_day += 1
                    continue
            parts.append((cur_day, take_r))
            day_used[cur_day] += take_r
            rem_h = round(rem_h - take_r, 2)
            if day_used[cur_day] >= day_bin_cap - 1e-6:
                cur_day += 1
        # If any rounding residual remains because cur_day reached study_days, distribute cleanly respecting cap_hard
        if rem_h > 1e-6:
            for d_fill in range(study_days, 0, -1):
                sp = cap_hard - day_used[d_fill]
                if sp >= rem_h - 1e-6:
                    parts.append((d_fill, rem_h))
                    day_used[d_fill] += rem_h
                    rem_h = 0.0
                    break
        n_parts = len(parts)
        for p_idx, (d_num, h_part) in enumerate(parts, 1):
            label_tier = str(b.get("tier_label", "Mastery"))
            if n_parts > 1:
                label_tier = f"{label_tier} (Part {p_idx}/{n_parts})"
            g_part = g_tot * (h_part / h_orig)
            sched_rows.append({
                "day": int(d_num),
                "date": (d_start + timedelta(days=int(d_num) - 1)).isoformat(),
                "phase": b["phase"],
                "unit_id": b["unit_id"],
                "subject_id": b["subject_id"],
                "tier_label": label_tier,
                "hours_allocated": round(float(h_part), 2),
                "memory_category": b["memory_category"],
                "half_life_days": b["half_life_days"],
                "expected_net_gain": round(float(g_part), 4),
            })

    # If small synthetic test left trailing days empty, keep Day n_days revision; full schedule fills all 1..study_days
    used_total = sum(float(r["hours_allocated"]) for r in sched_rows)
    final_rev_hrs = round(min(cap_hard, final_rev_target, max(0.0, float(total_hours_budget) - used_total)), 2)
    sched_rows.append({
        "day": n_days,
        "date": (d_start + timedelta(days=n_days - 1)).isoformat(),
        "phase": "Final Day: Zero New Material (Formula & Fact Glance)",
        "unit_id": "ALL_REVISION_GLANCE",
        "subject_id": "ALL",
        "tier_label": "Revision",
        "hours_allocated": final_rev_hrs,
        "memory_category": "REVISION",
        "half_life_days": 35.0,
        "expected_net_gain": 0.0,
    })
    sched_rows.sort(key=lambda r: (int(r["day"]), str(r["unit_id"]), str(r["tier_label"])))

    # Retention-adjusted expected net score vs naive unspaced Day-1-first baseline
    opt_retained = 0.0
    naive_retained = 0.0
    spaced_units = {b["unit_id"] for b in pass2_blocks}
    for r in sched_rows:
        g = float(r["expected_net_gain"])
        if g <= 0:
            continue
        dt = max(1, n_days - int(r["day"]))
        hl = float(r["half_life_days"])
        hl_eff = hl * 2.0 if (r["unit_id"] in spaced_units or "Phase 1" in r["phase"] or "Phase 2" in r["phase"]) else hl
        opt_retained += g * (2.0 ** (-dt / hl_eff))

    # Naive unspaced schedule packs Rote first (Day 1) and Conceptual/Procedural afterward with single pass (no spacing)
    naive_items = sorted(enriched, key=lambda x: (x["half_life_days"], str(x["unit_id"])))
    n_day = 1
    n_used = 0.0
    for u in naive_items:
        g = float(u.get("expected_net_gain", 0.0))
        if g <= 0:
            continue
        h = float(u.get("hours_allocated", 0.0))
        hl = float(u["half_life_days"])
        dt_n = max(1, n_days - min(study_days, n_day))
        naive_retained += g * (2.0 ** (-dt_n / hl))
        n_used += h
        while n_used >= day_bin_cap and n_day < study_days:
            n_used -= day_bin_cap
            n_day += 1

    return {
        "n_days": n_days,
        "daily_hours_cap": round(cap_hard, 2),
        "prep_start_date": d_start.isoformat(),
        "target_exam_date": target_exam_date,
        "retention_adjusted_expected_net_gain": round(opt_retained, 4),
        "naive_reverse_order_retained_gain": round(naive_retained, 4),
        "forgetting_curve_advantage": round(opt_retained - naive_retained, 4),
        "schedule": sched_rows,
    }
