"""
ui/page_ledger.py
WP38.5 Page 2: Diagnostics & Focus Advisor Hub powered by backend.service.DiagnosticService.
4-Tab Architecture:
  1. Action Center (Prescriptions, Guessing EV, Pacing & Fatigue, Score Trend)
  2. Unit & Subtopic Matrix (43 Units & 134 Subtopics with Mastery Badges)
  3. AI Coach & Autopsy (WP36 Executive Brief, Semantic Autopsy, Ask My Ledger)
  4. Session History & Export (CA Coverage, Searchable Ledger, Sync & CSV)
"""

from __future__ import annotations

import html
import json
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.ai_coach import DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, GeminiCoach, resolve_gemini_api_key
from backend.schemas import DiagnosticsSummaryResponse, FocusActionPlan
from backend.service import DiagnosticService
from core.practice.analytics import select_questions
from core.practice.attempt_store import AttemptStore, sync_to_mock_logs
from ui.components.exam_runner import new_quiz_state
from ui.labels import clean_caption, GLOSSARY, booklet_label, subject_label, unit_label

MASTERY_BADGE_MAP = {
    "CRITICAL_LEAK": ("Critical Leak", "ef-badge-danger"),
    "NEEDS_WORK": ("Needs Work", "ef-badge-warn"),
    "DEVELOPING": ("Developing", "ef-badge-accent"),
    "SOLID": ("Solid", "ef-badge-success"),
    "UNMEASURED": ("Unmeasured", ""),
}


@st.cache_data(scope="session", max_entries=12, show_spinner=False)
def _run_diagnostics_cached(
    ledger_sig: str,
    _bank_df: pd.DataFrame,
    _att_df: pd.DataFrame,
    _sess_df: pd.DataFrame,
    _vault_df: pd.DataFrame,
    _master: Dict[str, Any],
    _audit: Dict[str, Any],
) -> Dict[str, Any]:
    svc = DiagnosticService(
        bank_df=_bank_df,
        attempts_df=_att_df,
        sessions_df=_sess_df,
        vault_df=_vault_df,
        master_json=_master,
        audit_json=_audit,
    )
    return svc.get_full_report().model_dump()


@st.cache_data(scope="session", max_entries=12, show_spinner=False)
def _run_error_focus_cached(
    ledger_sig: str,
    days_window: Optional[int],
    subject_id: Optional[str],
    _bank_df: pd.DataFrame,
    _att_df: pd.DataFrame,
    _sess_df: pd.DataFrame,
    _vault_df: pd.DataFrame,
    _master: Dict[str, Any],
    _audit: Dict[str, Any],
) -> Dict[str, Any]:
    """WP42: cached error-forensics + mistake-driven focus + CA theme payloads."""
    svc = DiagnosticService(
        bank_df=_bank_df,
        attempts_df=_att_df,
        sessions_df=_sess_df,
        vault_df=_vault_df,
        master_json=_master,
        audit_json=_audit,
    )
    focus = svc.get_mistake_driven_focus(top_units=8, top_subtopics=15, subject_id=subject_id)
    forensics = svc.get_error_forensics(days_window=days_window, subject_id=subject_id)
    return {
        "focus": focus.model_dump(),
        "forensics": forensics.model_dump(),
    }


@st.fragment
def render_ledger_page(
    store: AttemptStore,
    master: Dict[str, Any],
    mock_logs_path: Path,
    bank_df: Optional[pd.DataFrame] = None,
    test_studio_page: Optional[object] = None,
    root_dir: Optional[Path] = None,
) -> None:
    st.title("Performance")
    att_df = store.load_attempts_df()
    if att_df.empty:
        with st.container(border=True):
            st.info(
                "No tests yet — diagnostics appear after your first session. "
                "Head to **Today** and start today's short session; wrong answers flow "
                "into Mistake Vault and this page starts suggesting what to fix."
            )
            if test_studio_page is not None and st.button("Go to Today", type="primary", key="ledger_first_run_cta"):
                st.switch_page(test_studio_page)
        return
    sess_df = store.load_sessions_df()
    vault_df = store.load_vault_df()

    exam_date_str = str((master or {}).get("target_exam", {}).get("exam_date", "2027-01-17"))[:10]
    try:
        exam_d = date.fromisoformat(exam_date_str)
    except Exception:
        exam_d = date(2027, 1, 17)

    r3_audit: Dict[str, Any] = {}
    if root_dir is not None:
        r3_p = Path(root_dir) / "data" / "processed" / "round3_audit_report.json"
        if r3_p.exists():
            r3_audit = json.loads(r3_p.read_text(encoding="utf-8"))

    last_att_ts = str(att_df["created_at"].iloc[-1]) if not att_df.empty else "empty"
    last_v_ts = str(vault_df["updated_at"].iloc[0]) if not vault_df.empty else "empty"
    sig = f"{len(att_df)}|{len(sess_df)}|{len(vault_df)}|{last_att_ts}|{last_v_ts}"

    def _launch_drill(
        mode: str,
        subjects: List[str],
        units: List[str],
        subtopics: Optional[List[str]] = None,
        n_q: int = 15,
    ) -> None:
        if store.load_draft_session():
            st.warning("Finish or discard the saved session in Today before starting another drill.")
            return
        if bank_df is None or bank_df.empty:
            st.warning("Question bank unavailable to launch drill.")
            return
        pool = bank_df
        if subtopics:
            sub_pool = bank_df[bank_df["subtopic_id"].astype(str).isin(subtopics)]
            if not sub_pool.empty:
                pool = sub_pool
        q_df = select_questions(
            bank_df=pool,
            attempts_df=att_df,
            vault_df=vault_df,
            mode=mode if not subtopics else "DAILY_SUBJECT_DRILL",
            filters={"subjects": subjects, "units": units},
            n_questions=n_q,
            unseen_first=True,
            seed=int(time.time()) % 100000,
        )
        if q_df.empty:
            st.warning("No matching questions found for this prescription drill.")
            return
        subj_lbl = ",".join(subjects) if subjects else "ADVISOR"
        qstate = new_quiz_state(mode, subj_lbl, q_df, feedback=True, blank_pen=False)
        st.session_state["wp31_quiz"] = qstate
        st.session_state["active_session"] = qstate["session_id"]
        if test_studio_page is not None:
            st.switch_page(test_studio_page)

    modes = sess_df.set_index("session_id")["mode"]
    attempt_modes = att_df.session_id.map(modes)
    first = att_df.drop_duplicates("question_id")
    revision = att_df[attempt_modes.eq("MISTAKE_REDRILL")]
    timed = att_df[attempt_modes.eq("DAILY_MIXED_CAPSULE")]
    # Headline mock average uses real past papers only; reconstructed mocks
    # (random mixed-year sample) are charted separately in History below.
    mocks = sess_df[sess_df["mode"].isin(["FULL_150_MOCK", "FULL_MOCK"])]
    with st.container(key="daily_stats"):
        columns = st.columns(4)
        for col, title, frame in zip(columns, ["First attempt", "Revision", "Timed mixed"], [first, revision, timed]):
            picks = frame[frame.outcome.isin(["CORRECT", "WRONG"])]
            value = f"{picks.outcome.eq('CORRECT').mean():.0%}" if len(picks) else "—"
            col.metric(title,value,help=f"Accuracy over {len(picks)} answer choices. Skips excluded.")
        score = mocks.tail(5).scaled_150_score.mean() if len(mocks) else None
        columns[3].metric("Last 5 past-paper mocks · /150", f"{score:.1f}" if score is not None else "—")
    target = float((master or {}).get("target_exam", {}).get("safety_net_target_net", 95) or 95)
    st.caption(f"Mock target · {target:g} / 150     •     {len(first)} unique questions     •     "
               f"{att_df.time_spent_sec.mean():.0f} seconds per question across sessions")

    from ui.components.progress import insights
    with st.container(border=True):
        insights(att_df, sess_df, bank_df, master)

    t_action, t_matrix, t_err, t_ai, t_history = st.tabs([
        "Overview",
        "Mastery",
        "Error & CA Themes",
        "AI coach",
        "History",
    ], key="performance_tab", on_change="rerun")

    if t_action.open or t_matrix.open or t_ai.open:
        report = _run_diagnostics_cached(
            sig,
            bank_df if bank_df is not None else pd.DataFrame(),
            att_df,
            sess_df,
            vault_df,
            master,
            r3_audit,
        )

    # ------------------------------------------------------------------
    # TAB 1: Action Center
    # ------------------------------------------------------------------
    if t_action.open:
        with t_action:
            prescriptions = report["action_plan"]["prescriptions"]
            # Backend-generated prescription text embeds raw unit IDs (GEO_INDIAN…);
            # swap in display names at render time without touching the payload.
            _all_briefs = {b["unit_id"]: b for b in (master.get("unit_intelligence_briefs") or [])} if isinstance(master, dict) else {}
            _known_units = sorted(
                {str(u.get("unit_id")) for u in (report.get("unit_focus") or []) if u.get("unit_id")}
                | {str(u) for c in prescriptions for u in ((c.get("drill_payload") or {}).get("units") or [])},
                key=len, reverse=True,
            )

            def _human(txt: str) -> str:
                out = str(txt or "")
                for _uid in _known_units:
                    out = out.replace(_uid, unit_label(_uid, _all_briefs))
                out = out.replace(" and review WP22 pages (EXTERNAL_PREP)", "")
                for sid in att_df.subject_id.dropna().unique():
                    out = out.replace(f"({sid})", f"({subject_label(sid,master)})")
                return clean_caption(out.replace("EXTERNAL_PREP", "External reference").replace("-0.00", "0.00"))
            with st.container(border=True):
                st.markdown("##### What to Focus On Next")
                if not prescriptions:
                    st.info("Complete your first test session on **Today** to unlock personalized mark-recovery prescriptions.")
                else:
                    p_cols = st.columns(min(4, len(prescriptions)), gap="medium")
                    for idx_p, card in enumerate(prescriptions[:4]):
                        with p_cols[idx_p]:
                            with st.container(border=True):
                                sev = card["severity"]
                                sev_cls = "ef-badge-danger" if sev == "HIGH" else ("ef-badge-warn" if sev == "MEDIUM" else "ef-badge-success")
                                st.html(f"<span class='ef-badge {sev_cls}'>{html.escape(sev)}</span>")
                                st.markdown(f"**{_human(card['title'])}**")
                                st.caption(_human(card["evidence_metric"]))
                                st.write(_human(card["recommended_action"]))
                                if card.get("booklet_refs") and card["booklet_refs"] != "EXTERNAL_PREP":
                                    st.caption(booklet_label(card["booklet_refs"]))
                                dp = card.get("drill_payload") or {}
                                if st.button(
                                    f"Drill This Now ({dp.get('n_questions', 15)} Qs)",
                                    type="primary" if idx_p == 0 else "secondary",
                                    key=f"adv_drill_{card['card_id']}",
                                    width="stretch",
                                ):
                                    _launch_drill(
                                        mode=str(dp.get("mode", "DAILY_SUBJECT_DRILL")),
                                        subjects=list(dp.get("subjects") or []),
                                        units=list(dp.get("units") or []),
                                        n_q=int(dp.get("n_questions", 15)),
                                    )

            if not att_df.empty:
                st.write("")
                fig = go.Figure()
                for label, group in [("Past papers",["FULL_150_MOCK","FULL_MOCK"]),
                                     ("Reconstructed",["RECONSTRUCTED_MOCK"]),("Timed mixed",["DAILY_MIXED_CAPSULE"]),
                                     ("Learning",["DAILY_SUBJECT_DRILL","SAME_DAY_TWO_SUBJECT"])]:
                    rows = sess_df[sess_df["mode"].isin(group) & sess_df.completed_at.notna()]
                    if not rows.empty:
                        fig.add_scatter(x=rows.completed_at,y=rows.scaled_150_score,name=label,mode="lines+markers")
                if fig.data:
                    fig.add_hline(y=target,line_dash="dot",annotation_text="Mock target")
                    fig.update_layout(title="Net scores scaled to 150",height=320,legend=dict(orientation="h"))
                    st.plotly_chart(fig,width="stretch")
                    st.caption("Short sessions fluctuate more. Compare scores within the same mode.")
                c_ev, c_err, c_pac = st.columns(3, gap="medium")
                with c_ev:
                    with st.container(border=True):
                        st.markdown("**Confidence and accuracy**")
                        st.dataframe(pd.DataFrame(report["guessing_ev"]["tiers"]), width="stretch", hide_index=True)
                with c_err:
                    with st.container(border=True):
                        st.markdown("**Error-Tag Split**")
                        err_vc = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])]["error_tag"].value_counts().reset_index()
                        err_vc.columns = ["error_tag", "count"]
                        err_vc["Penalty marks"] = (err_vc["count"] / 3).round(2)
                        st.dataframe(err_vc, width="stretch", hide_index=True)
                with c_pac:
                    with st.container(border=True):
                        st.markdown("**Pacing**")
                        pf = report["pacing_fatigue"]
                        st.metric("Rushed Mistakes (<12s & Wrong)", f"{pf['rushed_mistake_count']} ({pf['rushed_error_rate_pct']}%)")
                        if pf["fatigue_delta_pct"] is not None:
                            st.caption(
                                f"2nd-Half Fatigue Delta ({pf['sessions_analyzed_for_fatigue']} sessions >=20Q): "
                                f"`{pf['fatigue_delta_pct']:+.1f}%`"
                            )
                        if pf["time_trap_units"]:
                            st.dataframe(pd.DataFrame(pf["time_trap_units"]), width="stretch", hide_index=True)
                        else:
                            st.caption("No >55s & <50% Time-Trap units flagged yet.")

    # ------------------------------------------------------------------
    # TAB 2: Unit & Subtopic Matrix
    # ------------------------------------------------------------------
    if t_matrix.open:
        with t_matrix:
            u_df = pd.DataFrame(report["unit_focus"])
            st.markdown("##### 43 Canonical Units — Mastery & Mark-Recovery Matrix")
            if not u_df.empty:
                tier_counts = u_df["mastery_tier"].value_counts().to_dict()
                badge_html = []
                for tier_k, (lbl, cls) in MASTERY_BADGE_MAP.items():
                    cnt = int(tier_counts.get(tier_k, 0))
                    if cnt > 0:
                        badge_html.append(f"<span class='ef-badge {cls}'>{lbl}: {cnt}</span>")
                st.html(f"<div class='ef-badge-row'>{''.join(badge_html)}</div>")

                u_flt = (
                    st.segmented_control(
                        "Unit filter",
                        ["All Units", "Critical Leaks", "Unmeasured Core", "Solid"],
                        default="All Units",
                        key="wp35_unit_flt",
                    )
                    or "All Units"
                )
                u_view = u_df.copy()
                if u_flt == "Critical Leaks":
                    u_view = u_view[u_view["mastery_tier"].isin(["CRITICAL_LEAK", "NEEDS_WORK"])]
                elif u_flt == "Unmeasured Core":
                    u_view = u_view[u_view["blindspot_priority"] == "UNMEASURED_CORE"]
                elif u_flt == "Solid":
                    u_view = u_view[u_view["mastery_tier"] == "SOLID"]

                u_view["shrunk_mastery_pct"] = (u_view["shrunk_mastery"] * 100.0).round(1)
                u_view["ci_80"] = u_view.apply(lambda r: f"[{r['ci_low_80']*100:.0f}%, {r['ci_high_80']*100:.0f}%]", axis=1)
                _briefs = {b["unit_id"]: b for b in (master.get("unit_intelligence_briefs") or [])} if isinstance(master, dict) else {}
                _rel_lbl = {"INFORMATIVE-ROBUST": "Robust evidence", "PRIOR-DRIVEN": "Prior-driven", "FRAGILE": "Fragile evidence"}
                u_disp = pd.DataFrame({
                    "Unit": u_view["unit_id"].map(lambda u: unit_label(u, _briefs)),
                    "Subject": u_view["subject_id"].map(lambda s: subject_label(s, master)),
                    "Attempts": u_view["attempts"],
                    "Adjusted mastery* %": u_view["shrunk_mastery_pct"],
                    "80% range": u_view["ci_80"],
                    "Status": u_view["mastery_tier"].map(lambda t: MASTERY_BADGE_MAP.get(str(t), (str(t), ""))[0]),
                    "Recoverable marks": u_view["recoverable_marks"],
                    "Marks lost": u_view["net_bleed"],
                    "Evidence": u_view["reliability_class"].map(lambda r: _rel_lbl.get(str(r), str(r))),
                    "Common mistake": u_view["dominant_error_tag"],
                    "Booklet": u_view["booklet_refs"].map(lambda r: booklet_label(r)),
                })
                st.caption("*Adjusted mastery shrinks small samples toward the average — early values are estimates, not verdicts.")
                st.dataframe(
                    u_disp,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Adjusted mastery* %": st.column_config.ProgressColumn("Adjusted mastery %", min_value=0, max_value=100, format="%.1f%%", help=GLOSSARY["adjusted_mastery"]),
                        "Recoverable marks": st.column_config.NumberColumn("Recoverable", format="%.2f"),
                        "Marks lost": st.column_config.NumberColumn("Marks lost", format="%.2f"),
                    },
                )

            st.divider()
            st.markdown("##### 134 Subtopics — Exploratory Focus Matrix")
            st_df = pd.DataFrame(report["subtopic_focus"])
            if not st_df.empty:
                sf1, sf2, sf3 = st.columns([1.2, 1.2, 1.4], vertical_alignment="bottom")
                b_flt = sf1.selectbox("Bucket", ["ALL", "FIX_NOW", "TEST_NEXT", "ON_TRACK"], key="wp35_st_bucket")
                s_opts = ["ALL"] + sorted(st_df["subject_id"].unique().tolist())
                subj_flt = sf2.selectbox("Subject", s_opts, key="wp35_st_subj")

                st_view = st_df.copy()
                if b_flt != "ALL":
                    st_view = st_view[st_view["bucket"] == b_flt]
                if subj_flt != "ALL":
                    st_view = st_view[st_view["subject_id"] == subj_flt]

                if sf3.button("Drill Top Weak Subtopics (15 Qs)", type="primary", width="stretch"):
                    top_st_ids = st_view.head(5)["subtopic_id"].astype(str).tolist()
                    _launch_drill(mode="DAILY_SUBJECT_DRILL", subjects=[], units=[], subtopics=top_st_ids, n_q=15)

                st_view["shrunk_mastery_pct"] = (st_view["shrunk_mastery"] * 100.0).round(1)
                from ui.labels import subtopic_label as _st_label
                _briefs2 = {b["unit_id"]: b for b in (master.get("unit_intelligence_briefs") or [])} if isinstance(master, dict) else {}
                st_disp = pd.DataFrame({
                    "Subtopic": st_view["subtopic_id"].map(_st_label),
                    "Unit": st_view["unit_id"].map(lambda u: unit_label(u, _briefs2)),
                    "Subject": st_view["subject_id"].map(lambda s: subject_label(s, master)),
                    "Priority": st_view["bucket"],
                    "Bank questions": st_view["bank_pyq_count"],
                    "Solved": st_view["solved"],
                    "Wrong": st_view["wrong_count"],
                    "Adjusted mastery* %": st_view["shrunk_mastery_pct"],
                    "In review queue": st_view["unresolved_vault_count"],
                    "Focus score": st_view["focus_score"],
                    "Booklet": st_view["booklet_refs"].map(lambda r: booklet_label(r)),
                })
                st.dataframe(
                    st_disp,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Adjusted mastery* %": st.column_config.ProgressColumn("Adjusted mastery %", min_value=0, max_value=100, format="%.1f%%", help=GLOSSARY["adjusted_mastery"]),
                        "Focus score": st.column_config.NumberColumn("Focus Score", format="%.2f"),
                    },
                )

    # ------------------------------------------------------------------
    # TAB: WP42 Error Forensics & CA Theme Focus
    # ------------------------------------------------------------------
    if t_err.open:
        with t_err:
            from ui.labels import subtopic_label as _42_st_label

            _ef1, _ef2, _ef3 = st.columns([1.2, 1.2, 1.6], vertical_alignment="bottom")
            _win_lbl = _ef1.segmented_control(
                "Time window", ["All Time", "Last 7 Days", "Last 14 Days"],
                default="All Time", key="wp42_window",
            ) or "All Time"
            _days_win = {"Last 7 Days": 7, "Last 14 Days": 14}.get(_win_lbl)
            _subj_opts = ["ALL"] + sorted(
                (att_df["subject_id"].dropna().astype(str).unique().tolist() if not att_df.empty else [])
                or (bank_df["subject_id"].dropna().astype(str).unique().tolist() if bank_df is not None and not bank_df.empty and "subject_id" in bank_df.columns else [])
            )
            _ef_subj = _ef2.selectbox(
                "Subject", _subj_opts, key="wp42_subject",
                format_func=lambda s: "All subjects" if s == "ALL" else subject_label(s, master),
            )
            _ef_subj_arg = None if _ef_subj == "ALL" else _ef_subj
            _ef3.caption(
                "Mistakes are scored by severity: confident wrong answers and repeat "
                "misses count most, recent ones count more. CA blind spots stay visible even before you attempt them."
            )

            _bank42 = bank_df if bank_df is not None else pd.DataFrame()
            _payload42 = _run_error_focus_cached(
                sig, _days_win, _ef_subj_arg, _bank42, att_df, sess_df, vault_df, master, r3_audit
            )
            _foren = _payload42["forensics"]
            _focus42 = _payload42["focus"]
            _ca42 = _focus42.get("ca_theme_report") or {}
            _briefs42 = {b["unit_id"]: b for b in (master.get("unit_intelligence_briefs") or [])} if isinstance(master, dict) else {}

            def _launch42(ids, label):
                ids = [str(i) for i in (ids or [])]
                if not ids:
                    st.warning("No drill questions available for this focus yet — try another target or loosen the subject filter.")
                    return
                st.session_state["wp42_drill_ids"] = ids
                st.session_state["wp42_drill_label"] = label
                if test_studio_page is not None:
                    st.switch_page(test_studio_page)
                else:
                    st.info(f"{len(ids)} questions queued — open Today to start.")

            # --- Section 1: Mistake forensics strip ---
            st.markdown("##### Mistake Forensics")
            if _foren.get("total_attempts", 0) == 0:
                st.info("No attempts in this window yet — forensics populate after your first test. CA blind spots below still use bank density.")
            _elim = _foren.get("elimination_forensics") or {}
            _fx1, _fx2, _fx3, _fx4 = st.columns(4)
            _fx1.metric("Wrong + Blank", f"{_foren.get('total_wrong', 0) + _foren.get('total_blank_penalized', 0)}",
                        delta=f"{_foren.get('total_negative_bleed', 0):.2f} marks lost")
            _fx2.metric("Overconfident SURE misses", f"{_foren.get('overconfident_sure_misses', 0)}",
                        delta="needs concept re-read" if _foren.get("overconfident_sure_misses", 0) else "none 🎉")
            _fx3.metric("Premature eliminations", f"{_elim.get('premature_correct_eliminations', 0)}",
                        delta="correct option struck out")
            _fx4.metric("50-50 conversion", f"{float(_elim.get('fifty_fifty_conversion_rate', 0)) * 100:.0f}%",
                        delta=f"{_elim.get('fifty_fifty_miss_count', 0)} fifty-fifty misses")

            _fc1, _fc2 = st.columns([1.0, 1.3], gap="medium")
            with _fc1:
                with st.container(border=True):
                    st.markdown("**Where your marks leak (by error type)**")
                    _tag_rows = [r for r in (_foren.get("error_tag_breakdown") or []) if r.get("count")]
                    if _tag_rows:
                        st.dataframe(pd.DataFrame(_tag_rows), width="stretch", hide_index=True, column_config={
                            "error_tag": "Error type", "count": "Count",
                            "pct_of_errors": st.column_config.NumberColumn("% of errors", format="%.1f%%"),
                            "marks_lost": st.column_config.NumberColumn("Marks lost", format="%.2f"),
                        })
                    else:
                        st.caption("No errors recorded in this window.")
                    if _foren.get("recoverable_option_e_marks", 0):
                        st.caption(f"Skipping instead of guessing on below-breakeven tiers would recover ~{_foren['recoverable_option_e_marks']:.2f} marks.")
            with _fc2:
                with st.container(border=True):
                    st.markdown("**Question-format traps**")
                    _fmt_rows = _foren.get("format_error_profile") or []
                    _flagged = [r for r in _fmt_rows if r.get("flag_reason")]
                    if _flagged:
                        st.html("<div class='ef-badge-row'>" + "".join(
                            f"<span class='ef-badge ef-badge-danger'>{html.escape(str(r['question_format'].replace('_', ' ')))}: {r['error_rate']:.0f}% error</span>"
                            for r in _flagged
                        ) + "</div>")
                    _fmt_disp = [r for r in _fmt_rows if r.get("attempted")]
                    if _fmt_disp:
                        st.dataframe(pd.DataFrame(_fmt_disp), width="stretch", hide_index=True, column_config={
                            "question_format": "Format", "attempted": "Attempted", "wrong": "Wrong",
                            "error_rate": st.column_config.NumberColumn("Error rate", format="%.1f%%"),
                            "avg_sec_per_q": st.column_config.NumberColumn("Avg sec/Q", format="%.1f"),
                            "flag_reason": "Why flagged",
                        })
                    else:
                        st.caption("Attempt some questions to build your format profile.")
                    _leaks42 = _foren.get("repeat_concept_leaks") or []
                    if _leaks42:
                        st.caption(f"**Repeat-concept leaks:** {len(_leaks42)} recurring BPSC concept(s) missed — top: " +
                                   ", ".join(f"{unit_label(l.get('unit_id', ''), _briefs42)} ({l.get('repeat_cycle_count')}×)" for l in _leaks42[:3]))

            st.divider()

            # --- Section 2: Priority units & subtopics from your mistakes ---
            st.markdown("##### Priority Units & Subtopics — From Your Mistakes")
            _units42 = _focus42.get("top_focus_units") or []
            if _units42:
                _u_disp = pd.DataFrame([{
                    "Unit": unit_label(u["unit_id"], _briefs42),
                    "Subject": subject_label(u["subject_id"], master),
                    "Why focus": u.get("why_focus", ""),
                    "Dominant trap": (u.get("dominant_error_tag") or "").replace("_", " ").title(),
                    "Format trap": (u.get("dominant_format_trap") or "").replace("_", " "),
                    "Booklet": (u.get("booklet_refs") or "").replace("WP22: ", ""),
                    "Study action": u.get("study_action", ""),
                } for u in _units42])
                st.dataframe(_u_disp, width="stretch", hide_index=True)
                _pick_u = st.selectbox(
                    "Unit to drill", _units42, key="wp42_pick_unit",
                    format_func=lambda u: f"{unit_label(u['unit_id'], _briefs42)} — {u.get('why_focus', '')[:70]}",
                )
                if _pick_u and st.button(
                    f"Drill These Mistakes — {unit_label(_pick_u['unit_id'], _briefs42)} ({len(_pick_u.get('drill_question_ids') or [])} Qs)",
                    type="primary", key="wp42_drill_unit", width="stretch",
                ):
                    _launch42(_pick_u.get("drill_question_ids") or [], f"Unit focus: {_pick_u['unit_id']}")

            _subs42 = _focus42.get("top_focus_subtopics") or []
            if _subs42:
                _s_disp = pd.DataFrame([{
                    "Subtopic": _42_st_label(s["subtopic_id"]),
                    "Unit": unit_label(s["unit_id"], _briefs42),
                    "Bucket": ("Mistake hotspot" if s.get("bucket") == "MISTAKE_HOTSPOTS" else "Untested · high density" if s.get("bucket") == "HIGH_DENSITY_UNTESTED" else s.get("bucket", "")),
                    "Why focus": s.get("why_focus", ""),
                    "Dominant trap": (s.get("dominant_error_tag") or "").replace("_", " ").title(),
                    "Booklet": (s.get("booklet_refs") or "").replace("WP22: ", ""),
                } for s in _subs42])
                st.dataframe(_s_disp, width="stretch", hide_index=True)
                _pick_s = st.selectbox(
                    "Subtopic to drill", _subs42, key="wp42_pick_sub",
                    format_func=lambda s: f"{_42_st_label(s['subtopic_id'])} — {s.get('why_focus', '')[:70]}",
                )
                if _pick_s and st.button(
                    f"Drill These Mistakes — {_42_st_label(_pick_s['subtopic_id'])} ({len(_pick_s.get('drill_question_ids') or [])} Qs)",
                    type="primary", key="wp42_drill_sub", width="stretch",
                ):
                    _launch42(_pick_s.get("drill_question_ids") or [], f"Subtopic focus: {_pick_s['subtopic_id']}")

            _rx42 = _focus42.get("next_session_prescription") or {}
            _err_rx = _rx42.get("error_fix_drill") or {}
            if _err_rx.get("question_ids"):
                if st.button(f"▶ Start prescribed Error Fix Drill ({len(_err_rx['question_ids'])} Qs)", key="wp42_drill_rx", width="stretch"):
                    _launch42(_err_rx["question_ids"], "Error Fix Drill")

            st.divider()

            # --- Section 3: CA Theme Focus Radar ---
            st.markdown("##### Current Affairs Theme Focus")
            _themes42 = _ca42.get("themes") or []
            if _themes42:
                _tier_color = {"CRITICAL_THEME": "#DC2626", "HIGH_FOCUS": "#D97706", "BLINDSPOT_UNTOUCHED": "#8B5CF6", "ON_TRACK": "#059669"}
                _fig42 = go.Figure(go.Bar(
                    x=[t.get("priority_score", 0) for t in _themes42],
                    y=[t.get("theme_label") or t.get("theme_id") for t in _themes42],
                    orientation="h",
                    marker_color=[_tier_color.get(t.get("priority_tier", ""), "#2563EB") for t in _themes42],
                ))
                _fig42.update_layout(
                    title="CA theme priority (severity + bleed + vault + bank weight)",
                    height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Priority score",
                )
                _fig42.update_yaxes(autorange="reversed")
                st.plotly_chart(_fig42, width="stretch")

                _ca_disp = pd.DataFrame([{
                    "Theme": t.get("theme_label") or t.get("theme_id"),
                    "Tier": (t.get("priority_tier") or "").replace("_", " ").title(),
                    "Priority": t.get("priority_score"),
                    "Error %": t.get("error_rate"),
                    "Mastery %": round(float(t.get("shrunk_mastery", 0.5)) * 100, 1),
                    "SURE misses": t.get("sure_misses"),
                    "In vault": t.get("unresolved_vault_count"),
                    "CA hooks": t.get("ca_update_hooks_logged"),
                    "72nd bank": t.get("bank_72nd_counterpart_count"),
                    "69-71 bank": t.get("bank_recent_69_71_count"),
                    "Action": t.get("recommended_action", ""),
                } for t in _themes42])
                st.dataframe(_ca_disp, width="stretch", hide_index=True, column_config={
                    "Priority": st.column_config.NumberColumn("Priority", format="%.2f"),
                    "Error %": st.column_config.NumberColumn("Error %", format="%.1f%%"),
                    "Mastery %": st.column_config.NumberColumn("Mastery %", format="%.1f%%"),
                })

                _bsc1, _bsc2 = st.columns(2, gap="medium")
                with _bsc1:
                    with st.container(border=True):
                        st.markdown("**Bihar vs National-International CA**")
                        for _seg in ("BIHAR", "NATIONAL_INTL"):
                            _row = (_ca42.get("bihar_vs_national_split") or {}).get(_seg) or {}
                            st.metric(
                                "Bihar CA" if _seg == "BIHAR" else "National / Intl CA",
                                f"{_row.get('accuracy_pct', 0):.1f}% accurate",
                                delta=f"{_row.get('error_rate', 0):.1f}% error · -{_row.get('net_bleed', 0):.2f} marks · {_row.get('attempted', 0)} attempted",
                            )
                with _bsc2:
                    with st.container(border=True):
                        st.markdown("**By era: 72nd counterparts vs recent PYQs**")
                        for _seg, _lbl in (("72ND_COUNTERPART", "72nd Updated (2026–27)"), ("RECENT_69_71", "69th–71st recent"), ("EVERGREEN", "Older / evergreen")):
                            _row = (_ca42.get("era_split") or {}).get(_seg) or {}
                            st.metric(
                                _lbl,
                                f"{_row.get('accuracy_pct', 0):.1f}% accurate",
                                delta=f"{_row.get('error_rate', 0):.1f}% error · {_row.get('attempted', 0)} attempted",
                            )

                _pick_ca = st.selectbox(
                    "CA theme to drill", _themes42, key="wp42_pick_ca",
                    format_func=lambda t: f"{t.get('theme_label') or t.get('theme_id')} — {str(t.get('priority_tier', '')).replace('_', ' ').title()}",
                )
                if _pick_ca and st.button(
                    f"Drill Top Weak CA Theme — {_pick_ca.get('theme_label') or _pick_ca.get('theme_id')} ({len(_pick_ca.get('drill_question_ids') or [])} Qs)",
                    type="primary", key="wp42_drill_ca", width="stretch",
                ):
                    _launch42(_pick_ca.get("drill_question_ids") or [], f"CA theme: {_pick_ca.get('theme_id')}")
            else:
                st.info("No Current Affairs themes in the bank yet.")

    # ------------------------------------------------------------------
    # TAB 4: AI Coach & Autopsy
    # ------------------------------------------------------------------
    if t_ai.open:
        with t_ai:
            if not resolve_gemini_api_key():
                st.info("Add `GEMINI_API_KEY` in Settings or Streamlit Secrets to unlock the Gemini AI Diagnostic Coach.")
            else:
                coach = GeminiCoach(
                    deep_model=store.get_setting("ai_deep_model", DEFAULT_DEEP_MODEL),
                    fast_model=store.get_setting("ai_fast_model", DEFAULT_FAST_MODEL),
                    store=store,
                )
                summary_obj = DiagnosticsSummaryResponse(**report)
                plan_obj = FocusActionPlan(**report["action_plan"])
                fp_now = store.compute_ledger_fingerprint()

                st.markdown("##### Section A — 3-Day Executive Prescription Brief")
                b_gen, b_reg = st.columns([1.8, 1.0])
                if b_gen.button("Generate / Refresh 3-Day Brief", type="primary", width="stretch"):
                    with st.spinner("Generating 3-Day Executive Brief..."):
                        try:
                            days_rem = max(1, (exam_d - date.today()).days)
                            brief = coach.generate_executive_brief(summary_obj, plan_obj, days_rem, regenerate=False)
                            st.session_state["wp36_exec_brief"] = brief.model_dump()
                        except Exception as exc:
                            st.error(f"AI Brief error: {exc}")
                if b_reg.button("Regenerate Fresh", key="wp36_regen_brief", width="stretch"):
                    with st.spinner("Regenerating fresh brief..."):
                        try:
                            days_rem = max(1, (exam_d - date.today()).days)
                            brief = coach.generate_executive_brief(summary_obj, plan_obj, days_rem, regenerate=True)
                            st.session_state["wp36_exec_brief"] = brief.model_dump()
                        except Exception as exc:
                            st.error(f"AI Brief error: {exc}")

                cached_b = store.get_ai_cache("executive_brief", fp_now)
                brief_d = st.session_state.get("wp36_exec_brief") or (cached_b.get("payload") if cached_b else None)
                if brief_d:
                    if cached_b:
                        st.caption(f"Cached at `{cached_b.get('cached_at', '')[:19]}` · Fingerprint `{fp_now}`")
                    st.success(f"**Readiness:** {brief_d['readiness_headline']}")
                    ec1, ec2, ec3 = st.columns(3, gap="medium")
                    with ec1:
                        with st.container(border=True):
                            st.markdown("**Strengths to Protect**")
                            for s in brief_d.get("strengths_to_protect", []):
                                st.markdown(f"- **{s['unit_or_theme']}**: {s['evidence_metric']} (*{s['retention_cadence']}*)")
                    with ec2:
                        with st.container(border=True):
                            st.markdown("**Top High-Yield Fixes**")
                            for wi, w in enumerate(brief_d.get("priority_weaknesses", [])[:3]):
                                st.markdown(f"- **{w['unit_id']}** ({w['expected_mark_recovery']}): {w['concrete_48h_action']} · `{w['exact_booklet_pages']}`")
                                if st.button(f"Drill {w['unit_id']} (15 Qs)", key=f"ai_wk_drill_{wi}_{w['unit_id']}"):
                                    _launch_drill(mode="DAILY_SUBJECT_DRILL", subjects=[], units=[w["unit_id"]], n_q=15)
                    with ec3:
                        with st.container(border=True):
                            sdh = brief_d.get("stop_doing_habit", {})
                            tp = brief_d.get("tomorrow_study_pair", {})
                            st.markdown("**Stop-Doing Habit**")
                            st.warning(f"{sdh.get('habit', '')} ({sdh.get('measured_bleed', '')}) -> {sdh.get('replacement_rule', '')}")
                            st.markdown("**Tomorrow's 2-Subject Pair**")
                            st.caption(f"`{tp.get('subject_a', '')}` + `{tp.get('subject_b', '')}` ({tp.get('recommended_split', '')}): {tp.get('rationale', '')}")
                            if tp.get("subject_a") and tp.get("subject_b"):
                                if st.button("Set as Today's 2 Subjects", key="wp36_set_two_subjs", width="stretch"):
                                    store.set_setting("today_subjects", f"{tp['subject_a']},{tp['subject_b']}")
                                    st.success(f"Saved `{tp['subject_a']}, {tp['subject_b']}` as Today's 2 Subjects!")

                st.divider()
                st.markdown("##### Section B — Semantic Mistake Autopsy & Elimination Forensics")
                if st.button("Run Mistake Autopsy (Last 30 Misses)", width="stretch"):
                    with st.spinner("Running semantic mistake autopsy..."):
                        try:
                            missed = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])].to_dict(orient="records") if not att_df.empty else []
                            blk = {str(r["question_id"]): dict(r) for _, r in bank_df.iterrows()} if bank_df is not None and not bank_df.empty else {}
                            autopsy = coach.run_mistake_autopsy(missed, blk)
                            st.session_state["wp36_autopsy"] = autopsy.model_dump()
                        except Exception as exc:
                            st.error(f"Autopsy error: {exc}")

                cached_au = store.get_ai_cache("mistake_autopsy", fp_now)
                au_d = st.session_state.get("wp36_autopsy") or (cached_au.get("payload") if cached_au else None)
                if au_d:
                    for cl in au_d.get("clusters", []):
                        with st.container(border=True):
                            st.markdown(f"**{cl['cluster_name']}** `{cl['pattern_type']}` (Freq: {cl['frequency']})")
                            st.write(cl["why_it_happens"])
                            st.caption(f"Fix Rule: {cl['fix_rule']} · Qs: {', '.join(cl.get('question_ids', [])[:6])}")
                    ef = au_d.get("elimination_forensics", {})
                    if ef:
                        with st.container(border=True):
                            st.markdown("**Elimination Forensics**")
                            st.write(f"- **Premature Eliminations:** {ef.get('premature_correct_eliminations', '')}")
                            st.write(f"- **50-50 Diagnosis:** {ef.get('fifty_fifty_diagnosis', '')}")
                            st.write(f"- **Option E Advice:** {ef.get('option_e_advice', '')}")

                st.divider()
                st.markdown("##### Section C — Ask My Ledger")
                starters = [
                    "Which 2 subjects should I pair tomorrow and why?",
                    "Where am I bleeding the most -1/3 marks right now?",
                    "Audit my 50-50 and Guess decisions vs Option E",
                    "Build a 3-day rescue plan for my weakest unit",
                ]
                scols = st.columns(2)
                chosen_starter = None
                for si, st_txt in enumerate(starters):
                    if scols[si % 2].button(st_txt, key=f"wp36_chip_{si}", width="stretch"):
                        chosen_starter = st_txt

                chat_hist = st.session_state.setdefault("wp36_chat_history", [])
                for msg in chat_hist:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

                user_q = st.chat_input("Ask about your weak units, pacing, or tomorrow's plan...") or chosen_starter
                if user_q:
                    prev_hist = list(chat_hist)
                    chat_hist.append({"role": "user", "content": user_q})
                    with st.chat_message("user"):
                        st.markdown(user_q)
                    with st.chat_message("assistant"):
                        with st.spinner("Analyzing your ledger..."):
                            try:
                                vtop = vault_df.head(10).to_dict(orient="records") if not vault_df.empty else []
                                ans_txt = coach.ask_ledger(user_q, prev_hist, summary_obj, plan_obj, vtop)
                            except Exception as exc:
                                ans_txt = f"AI Coach error: {exc}"
                            st.markdown(ans_txt)
                            chat_hist.append({"role": "assistant", "content": ans_txt})

    # ------------------------------------------------------------------
    # TAB 4: Session History & Export
    # ------------------------------------------------------------------
    if t_history.open:
        with t_history:
            recent = mocks.sort_values("completed_at").tail(10)
            scores = pd.to_numeric(recent["scaled_150_score"], errors="coerce").dropna()
            if len(scores) >= 5:
                st.markdown("##### Recent past-paper scores")
                median, spread, total = st.columns(3)
                median.metric("Median / 150", f"{scores.median():.1f}")
                spread.metric("Middle half / 150", f"{scores.quantile(.25):.1f}–{scores.quantile(.75):.1f}")
                total.metric("Best / 150", f"{scores.max():.1f}")
                st.caption(f"Based on {len(scores)} recent completed past-paper mocks.")
            b1, b2 = st.columns(2)
            if b1.button("Sync Ledger & `mock_logs.csv`", type="primary", width="stretch"):
                try:
                    store.push_sync(message="Manual ExamForge ledger sync")
                    synced = sync_to_mock_logs(store, mock_logs_path)
                except Exception as exc:
                    st.error(f"Sync failed — nothing was overwritten. Details: {exc}")
                else:
                    st.success(f"Synced {len(synced)} unit-session rows to `{store.backend_label}` & `{mock_logs_path.name}`.")
            b2.download_button(
                "Download Ledger CSV",
                data=store.export_ledger_csv_bytes,
                on_click="ignore",
                file_name="examforge_attempt_ledger.csv",
                mime="text/csv",
                width="stretch",
            )

            if not sess_df.empty:
                st.markdown("##### Completed Sessions")
                st.dataframe(sess_df.sort_values("started_at", ascending=False), width="stretch", hide_index=True)

            if bank_df is not None and not bank_df.empty:
                ca_bank = bank_df[bank_df["subject_id"].astype(str) == "CURRENT_AFFAIRS"]
                if not ca_bank.empty:
                    solved_qids = set(att_df["question_id"].astype(str).unique().tolist()) if not att_df.empty else set()
                    ca_rows: List[Dict[str, Any]] = []
                    for uid, grp in ca_bank.groupby(ca_bank["unit_id"].fillna("CA_GENERAL").replace("", "CA_GENERAL")):
                        tot_u = int(len(grp))
                        rev_u = int(grp["question_id"].astype(str).isin(solved_qids).sum())
                        ca_rows.append({
                            "ca_archetype": str(uid),
                            "reviewed": rev_u,
                            "total_pyqs": tot_u,
                            "coverage_pct": round(100.0 * rev_u / max(1, tot_u), 1),
                        })
                    st.markdown("##### CA Archetype Coverage")
                    st.dataframe(
                        pd.DataFrame(ca_rows).sort_values("coverage_pct", ascending=False),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "coverage_pct": st.column_config.ProgressColumn("Coverage %", min_value=0, max_value=100, format="%.1f%%"),
                        },
                    )

            if att_df.empty:
                st.info("No individual question attempts logged yet.")
            else:
                st.markdown("##### Searchable Question Ledger")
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
                st.caption(f"Showing {min(len(view), 300)} of {len(view)} attempts (most recent first). Use the filters above to narrow down.")
                st.dataframe(view.sort_values("created_at", ascending=False).head(300), width="stretch", hide_index=True)
