"""
ui/page_syllabus_ref.py
WP31.4 Page 4: Clean, Slider-Free Syllabus Weighting, Reliability Badges,
WP22 Booklet Page Citations, Blind Spots & Distractor Watchlist.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.practice.analytics import compute_streak_and_coverage


def render_syllabus_ref_page(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    master: Dict[str, Any],
    root_dir: Path,
) -> None:
    st.subheader("Syllabus Weighting, Booklet Pages & Watchlists")
    r3_path = root_dir / "data" / "processed" / "round3_audit_report.json"
    r3 = json.loads(r3_path.read_text(encoding="utf-8")) if r3_path.exists() else {}
    r3_u_map = {u["unit_id"]: u for u in r3.get("p3_unit_classifications", [])}

    cov = compute_streak_and_coverage(bank_df, attempts_df)
    subj_cov = cov["subject_coverage"]

    # Subject Overview
    subj_rows = []
    for s in sorted(master["subject_forecast"]["subjects"], key=lambda x: -float(x["expected_count"])):
        sid = str(s["subject_id"])
        sc = subj_cov.get(sid, {"cleared": 0, "total": 0, "pct": 0.0})
        subj_rows.append({
            "subject_id": sid,
            "subject_name": s["subject_name"],
            "expected_q": round(float(s["expected_count"]), 2),
            "pi_80": f"[{s['q10']:.0f}, {s['q90']:.0f}]",
            "pyqs_cleared": f"{sc['cleared']}/{sc['total']} ({sc['pct']:.1f}%)",
        })
    st.markdown("**8 Canonical Subjects**")
    st.dataframe(pd.DataFrame(subj_rows), use_container_width=True, hide_index=True)

    # 43 Units Reference
    brief_map = {b["unit_id"]: b for b in master.get("unit_intelligence_briefs", [])}
    unit_rows = []
    for u in sorted(master["unit_forecast"]["units"], key=lambda x: -float(x["expected_q_reconciled"])):
        uid = str(u["unit_id"])
        br = brief_map.get(uid, {})
        refs = "; ".join(r["citation"] for r in br.get("booklet_refs", []) if r.get("citation")) or "EXTERNAL_PREP"
        r3u = r3_u_map.get(uid, {})
        unit_rows.append({
            "unit_id": uid,
            "subject_id": u["subject_id"],
            "unit_name": br.get("unit_name", uid),
            "exp_q": round(float(u["expected_q_reconciled"]), 2),
            "reliability": r3u.get("reliability_class", "N/A"),
            "boot_80_ci": str(r3u.get("boot_80_ci", "-")),
            "booklet_refs": refs,
        })
    st.markdown("**43 Canonical Units — Reliability & WP22 Booklet Pages**")
    st.dataframe(pd.DataFrame(unit_rows), use_container_width=True, hide_index=True)

    t_bs, t_dw = st.tabs(["Booklet Blind Spots", "Distractor Watchlist"])
    with t_bs:
        bs_p = root_dir / "data" / "processed" / "booklet_blind_spots.csv"
        if bs_p.exists():
            bs_df = pd.read_csv(bs_p)
            q_bs = st.text_input("Filter Blind Spots", key="bs_search")
            if q_bs.strip():
                bs_df = bs_df[bs_df.astype(str).apply(lambda r: q_bs.strip().lower() in " ".join(r).lower(), axis=1)]
            st.dataframe(bs_df.head(100), use_container_width=True, hide_index=True)
    with t_dw:
        dw_p = root_dir / "outputs" / "72nd_distractor_watchlist.csv"
        if dw_p.exists():
            dw_df = pd.read_csv(dw_p)
            q_dw = st.text_input("Filter Distractor Watchlist", key="dw_search")
            if q_dw.strip():
                dw_df = dw_df[dw_df.astype(str).apply(lambda r: q_dw.strip().lower() in " ".join(r).lower(), axis=1)]
            st.dataframe(dw_df.head(150), use_container_width=True, hide_index=True)
