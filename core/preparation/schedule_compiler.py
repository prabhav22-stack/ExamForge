"""
core/preparation/schedule_compiler.py
WP18: Forgetting-Curve & Spaced-Recall 30-Day Calendar Compiler.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List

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
) -> Dict[str, Any]:
    """
    Compiles a day-by-day 30-day schedule (clamped to [14, 45] days) partitioned into:
      Phase 1 (~60%): Conceptual & Procedural Core Static
      Phase 2 (~25%): Rote High-Yield Sprint + Pass-2 Spaced Revision
      Phase 3 (~15% minus final day): High-Volatility Recall + Distractor Watchlist + Rebound Sprint
      Final Day: Zero new material — light formula/fact glance
    Computes retention_adjusted_expected_net_score vs naive reverse order.
    """
    try:
        d_start = datetime.strptime(prep_start_date, "%Y-%m-%d").date()
        d_exam = datetime.strptime(target_exam_date, "%Y-%m-%d").date()
        n_days = int(np.clip((d_exam - d_start).days, 14, 45))
    except Exception:
        d_start = datetime(2026, 12, 17).date()
        n_days = 31

    study_days = max(13, n_days - 1)
    p1_end = max(1, int(round(0.60 * study_days)))
    p2_end = max(p1_end + 1, int(round(0.85 * study_days)))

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

    # Order: Phase 1 (Procedural + Conceptual, highest net/hr first), Phase 2/3 (Rote closest to exam)
    phase1_items = sorted(
        [u for u in enriched if u["memory_category"] in {"PROCEDURAL", "CONCEPTUAL"}],
        key=lambda x: -float(x.get("expected_net_gain", 0.0)) / max(0.5, float(x.get("hours_allocated", 1.0))),
    )
    rote_items = sorted(
        [u for u in enriched if u["memory_category"] == "ROTE_FACT"],
        key=lambda x: -float(x.get("expected_net_gain", 0.0)) / max(0.5, float(x.get("hours_allocated", 1.0))),
    )
    # Within rote_items, put rebound_watch / high volatility near Phase 3
    phase2_items = [u for u in rote_items if not u.get("rebound_watch", False)]
    phase3_items = [u for u in rote_items if u.get("rebound_watch", False)]
    if not phase3_items and len(phase2_items) > 2:
        cut = max(1, len(phase2_items) // 3)
        phase3_items = phase2_items[-cut:]
        phase2_items = phase2_items[:-cut]

    def _assign_days(items: List[Dict[str, Any]], d_lo: int, d_hi: int, phase_name: str) -> List[Dict[str, Any]]:
        if not items:
            return []
        span = max(1, d_hi - d_lo + 1)
        tot_h = max(1e-6, sum(float(x["hours_allocated"]) for x in items))
        rows = []
        cum_h = 0.0
        for x in items:
            h = float(x["hours_allocated"])
            mid_frac = (cum_h + 0.5 * h) / tot_h
            day_num = min(d_hi, d_lo + int(mid_frac * span))
            cum_h += h
            rows.append({
                "day": day_num,
                "date": (d_start + timedelta(days=day_num - 1)).isoformat(),
                "phase": phase_name,
                "unit_id": x["unit_id"],
                "subject_id": x["subject_id"],
                "tier_label": x.get("tier_label", "Mastery"),
                "hours_allocated": round(h, 2),
                "memory_category": x["memory_category"],
                "half_life_days": x["half_life_days"],
                "expected_net_gain": round(float(x.get("expected_net_gain", 0.0)), 4),
            })
        return rows

    sched_rows = (
        _assign_days(phase1_items, 1, p1_end, "Phase 1: Conceptual & Core Static")
        + _assign_days(phase2_items, p1_end + 1, p2_end, "Phase 2: Rote High-Yield + Spaced Revision")
        + _assign_days(phase3_items, p2_end + 1, study_days, "Phase 3: Rebound/Distractor/Volatility Sprint")
    )
    sched_rows.append({
        "day": n_days,
        "date": (d_start + timedelta(days=n_days - 1)).isoformat(),
        "phase": "Final Day: Zero New Material (Formula & Fact Glance)",
        "unit_id": "ALL_REVISION_GLANCE",
        "subject_id": "ALL",
        "tier_label": "Revision",
        "hours_allocated": 4.0,
        "memory_category": "REVISION",
        "half_life_days": 35.0,
        "expected_net_gain": 0.0,
    })

    # Retention-adjusted expected net score (spaced revision doubles half-life for Phase 1/2 items)
    opt_retained = 0.0
    naive_retained = 0.0
    for r in sched_rows:
        g = float(r["expected_net_gain"])
        if g <= 0:
            continue
        dt = max(1, n_days - int(r["day"]))
        hl = float(r["half_life_days"])
        # Phase 1/2 items get Pass-2 spaced revision, doubling effective half-life
        hl_eff = hl * 2.0 if "Phase 1" in r["phase"] or "Phase 2" in r["phase"] else hl
        opt_retained += g * (2.0 ** (-dt / hl_eff))
        # Naive reverse order puts short-HL rote items on Day 1 without spaced revision
        dt_rev = max(1, n_days - (study_days + 1 - int(r["day"])))
        naive_retained += g * (2.0 ** (-dt_rev / hl))

    return {
        "n_days": n_days,
        "prep_start_date": d_start.isoformat(),
        "target_exam_date": target_exam_date,
        "retention_adjusted_expected_net_gain": round(opt_retained, 4),
        "naive_reverse_order_retained_gain": round(naive_retained, 4),
        "forgetting_curve_advantage": round(opt_retained - naive_retained, 4),
        "schedule": sched_rows,
    }
