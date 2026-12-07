"""
ui/page_ledger.py
WP31.4 Page 2: Attempt Ledger, Score Trend, 43-Unit Diagnostic Matrix,
Guessing EV Audit, Pacing Radar & Searchable Question History.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.practice.analytics import (
    compute_confidence_ev_audit,
    compute_pacing_radar,
    compute_score_summary,
    compute_unit_diagnostics,
)
from core.practice.attempt_store import AttemptStore, sync_to_mock_logs


def render_ledger_page(store: AttemptStore, master: Dict[str, Any], mock_logs_path: Path) -> None:
    st.subheader("Attempt Ledger & Score-Leak Analytics")
    sess_df = store.load_sessions_df()
    att_df = store.load_attempts_df()

    b1, b2, _ = st.columns([1.2, 1.2, 2.0])
    if b1.button("Sync Ledger & `mock_logs.csv`"):
        store.push_sync(message="Manual ExamForge ledger sync")
        synced = sync_to_mock_logs(store, mock_logs_path)
        st.success(f"Synced {len(synced)} unit-session rows to `{store.backend_label}` & `{mock_logs_path.name}`.")
    b2.download_button(
        "Download Ledger CSV",
        data=store.export_ledger_csv_bytes(),
        file_name="examforge_attempt_ledger.csv",
        mime="text/csv",
    )

    if att_df.empty:
        st.info("No attempts recorded yet. Complete a session on Page 1 (Daily Test Studio) to unlock analytics.")
        return

    ov = compute_score_summary(att_df)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total PYQs Solved", ov["total_questions"])
    k2.metric("Overall Accuracy", f"{ov['accuracy_pct']:.1f}%")
    k3.metric("Avg Scaled-150 Net", f"{ov['scaled_150_net']:.2f}")
    k4.metric("Total -1/3 Bleed", f"-{ov['neg_marking_bleed'] + ov['blank_penalty_drag']:.2f}")

    # Score Trend Chart with 88.0 / 91.67 / 95.0 cutoffs
    if not sess_df.empty:
        comp = sess_df[sess_df["completed_at"].notna()].copy()
        if not comp.empty:
            comp["scaled_150"] = comp["net_score"].astype(float) * 150.0 / np.maximum(1, comp["total_questions"].astype(float))
            fig = go.Figure(go.Scatter(
                x=comp["started_at"].astype(str).str[:16],
                y=comp["scaled_150"],
                mode="lines+markers",
                name="Scaled Net / 150",
                line=dict(color="#1E3A8A", width=2.5),
            ))
            fig.add_hline(y=88.0, line_dash="dash", line_color="#D97706", annotation_text="71st UR (88.0)")
            fig.add_hline(y=91.67, line_dash="dash", line_color="#DC2626", annotation_text="Post-68th Peak (91.67)")
            fig.add_hline(y=95.0, line_dash="dot", line_color="#059669", annotation_text="Safe Buffer (95.0)")
            fig.update_layout(title="Session Net Score Trend (Scaled to 150)", height=320, yaxis_title="Scaled Score")
            st.plotly_chart(fig, use_container_width=True)

    # 43-Unit Diagnostic Matrix
    udiag = compute_unit_diagnostics(att_df, master)
    st.subheader("43-Unit Diagnostic Matrix (with WP22 Booklet Page Citations)")
    st.dataframe(
        udiag[["unit_id", "subject_id", "attempted", "attempt_rate_pct", "accuracy_pct", "net_bleed", "avg_sec_per_q", "expected_72nd_q", "priority_fix_score", "booklet_refs"]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "accuracy_pct": st.column_config.ProgressColumn("Accuracy %", min_value=0, max_value=100, format="%.1f%%"),
            "priority_fix_score": st.column_config.NumberColumn("Priority Fix", format="%.3f"),
            "net_bleed": st.column_config.NumberColumn("-1/3 Bleed", format="%.2f"),
        },
    )

    # Guessing EV Audit + Error-Tag Split + Pacing Radar
    c_ev, c_err, c_pac = st.columns(3)
    with c_ev:
        st.markdown("**Guessing EV Audit (vs 25% Breakeven)**")
        st.dataframe(compute_confidence_ev_audit(att_df), use_container_width=True, hide_index=True)
    with c_err:
        st.markdown("**Error-Tag Split**")
        err_vc = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])]["error_tag"].value_counts().reset_index()
        err_vc.columns = ["error_tag", "count"]
        st.dataframe(err_vc, use_container_width=True, hide_index=True)
    with c_pac:
        st.markdown("**Pacing Radar**")
        radar = compute_pacing_radar(att_df)
        st.metric("Rushed Mistakes (<12s & Wrong)", radar["rushed_mistake_count"])
        if not radar["time_trap_units"].empty:
            st.dataframe(radar["time_trap_units"], use_container_width=True, hide_index=True)
        else:
            st.caption("No >55s & <50% Time-Trap units flagged yet.")

    # Searchable Question Ledger
    st.subheader("Searchable Question Ledger")
    f1, f2, f3 = st.columns(3)
    s_flt = f1.multiselect("Subject", sorted(att_df["subject_id"].dropna().unique().tolist()))
    o_flt = f2.multiselect("Outcome", sorted(att_df["outcome"].dropna().unique().tolist()))
    e_flt = f3.multiselect("Error Tag", sorted(att_df["error_tag"].dropna().unique().tolist()))
    view = att_df.copy()
    if s_flt:
        view = view[view["subject_id"].isin(s_flt)]
    if o_flt:
        view = view[view["outcome"].isin(o_flt)]
    if e_flt:
        view = view[view["error_tag"].isin(e_flt)]
    st.dataframe(view.sort_values("created_at", ascending=False).head(300), use_container_width=True, hide_index=True)
