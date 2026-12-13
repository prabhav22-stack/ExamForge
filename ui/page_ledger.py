"""Personal focus, trends, exam insights and attempt history."""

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
from ui.labels import booklet_label, subject_label, unit_label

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
    st.caption("Find recurring mistakes, test uncertain answers and choose your next drill.")
    t_focus, t_trends, t_err, t_ai, t_history = st.tabs(
        ["Study focus", "Trends & pace", "Error & CA Themes", "AI coach", "History"],
        key="performance_tab", on_change="rerun")
    if t_focus.open:
        from ui.learning_focus import render_focus
        with t_focus:
            render_focus(att_df, bank_df, master, store, test_studio_page)
        return
    if att_df.empty and not t_history.open:
        st.info("Finish a session to unlock trends and detailed diagnostics.")
        return
    sess_df = store.load_sessions_df()
    vault_df = store.load_vault_df()

    exam_date_str = str((master or {}).get("target_exam", {}).get("exam_date", "2027-01-17"))[:10]
    try:
        exam_d = date.fromisoformat(exam_date_str)
    except Exception:
        exam_d = date(2027, 1, 17)

    r3_audit: Dict[str, Any] = {}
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

    mocks = sess_df[sess_df["mode"].isin(["FULL_150_MOCK", "FULL_MOCK"])]
    if t_trends.open or (t_ai.open and resolve_gemini_api_key()):
        report = _run_diagnostics_cached(
            sig, bank_df if bank_df is not None else pd.DataFrame(),
            att_df, sess_df, vault_df, master, r3_audit)
    if t_trends.open:
        with t_trends:
            from ui.components.progress import insights
            st.caption("All attempts, including retries. First answers and delayed retests are on Study focus.")
            with st.container(border=True, key="trend_panel"):
                insights(att_df, sess_df, bank_df, master)
            target = (master or {}).get("target_exam", {}).get("safety_net_target_net")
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
                    if target is not None:
                        fig.add_hline(y=float(target),line_dash="dot",annotation_text="Mock target")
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
                "Focus lists rank recorded errors. A confident miss flags a CA theme as critical. "
                "CA blind spots stay visible even before you attempt them."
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
            st.markdown("##### Patterns in your mistakes")
            if _foren.get("total_attempts", 0) == 0:
                st.info("No attempts in this window yet — forensics populate after your first test. CA blind spots below still use bank density.")
            _elim = _foren.get("elimination_forensics") or {}
            _fx1, _fx2, _fx3, _fx4 = st.columns(4)
            _fx1.metric("Wrong + penalised blanks", f"{_foren.get('total_wrong', 0) + _foren.get('total_blank_penalized', 0)}",
                        delta=f"{_foren.get('total_negative_bleed', 0):.2f} marks lost")
            _fx2.metric("Confident misses", f"{_foren.get('overconfident_sure_misses', 0)}",
                        delta="needs concept re-read" if _foren.get("overconfident_sure_misses", 0) else "none 🎉")
            _fx3.metric("Premature eliminations", f"{_elim.get('premature_correct_eliminations', 0)}",
                        delta="correct option struck out")
            _fx4.metric("50-50 conversion", f"{float(_elim.get('fifty_fifty_conversion_rate', 0)) * 100:.0f}%",
                        delta=f"{_elim.get('fifty_fifty_miss_count', 0)} fifty-fifty misses")

            _fc1, _fc2 = st.columns([1.0, 1.3], gap="medium")
            with _fc1:
                with st.container(border=True):
                    st.markdown("**Mistakes by cause**")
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
                        st.caption(f"In these past attempts, skipping groups with a negative average would have saved ~{_foren['recoverable_option_e_marks']:.2f} marks.")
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
                    title="CA errors by theme (wrong and penalized blanks)",
                    height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Recorded errors",
                )
                _fig42.update_yaxes(autorange="reversed")
                st.plotly_chart(_fig42, width="stretch")

                _ca_disp = pd.DataFrame([{
                    "Theme": t.get("theme_label") or t.get("theme_id"),
                    "Tier": (t.get("priority_tier") or "").replace("_", " ").title(),
                    "Errors": t.get("priority_score"),
                    "Error %": t.get("error_rate") if t["attempted"] else None,
                    "Attempts": t["attempted"],
                    "SURE misses": t.get("sure_misses"),
                    "In vault": t.get("unresolved_vault_count"),
                    "CA hooks": t.get("ca_update_hooks_logged"),
                    "72nd bank": t.get("bank_72nd_counterpart_count"),
                    "69-71 bank": t.get("bank_recent_69_71_count"),
                    "Action": t.get("recommended_action", ""),
                } for t in _themes42])
                st.dataframe(_ca_disp, width="stretch", hide_index=True, column_config={
                    "Errors": st.column_config.NumberColumn("Errors", format="%d"),
                    "Error %": st.column_config.NumberColumn("Error %", format="%.1f%%"),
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
                def coach():
                    # Defer network-client setup until an explicit request.
                    return GeminiCoach(
                        deep_model=store.get_setting("ai_deep_model", DEFAULT_DEEP_MODEL),
                        fast_model=store.get_setting("ai_fast_model", DEFAULT_FAST_MODEL),
                        store=store,
                    )
                summary_obj = DiagnosticsSummaryResponse(**report)
                plan_obj = FocusActionPlan(**report["action_plan"])
                fp_now = store.compute_ledger_fingerprint()

                st.markdown("##### Section A — 3-Day Executive Prescription Brief")
                b_gen, b_reg = st.columns([1.8, 1.0])
                if b_gen.button("Build a three-day plan", type="primary", width="stretch"):
                    with st.spinner("Generating 3-Day Executive Brief..."):
                        try:
                            days_rem = max(1, (exam_d - date.today()).days)
                            brief = coach().generate_executive_brief(summary_obj, plan_obj, days_rem, regenerate=False)
                            st.session_state["wp36_exec_brief"] = brief.model_dump()
                        except Exception as exc:
                            st.error(f"AI Brief error: {exc}")
                if b_reg.button("Regenerate", key="wp36_regen_brief", width="stretch"):
                    with st.spinner("Regenerating fresh brief..."):
                        try:
                            days_rem = max(1, (exam_d - date.today()).days)
                            brief = coach().generate_executive_brief(summary_obj, plan_obj, days_rem, regenerate=True)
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
                if st.button("Analyse the last 30 mistakes", width="stretch"):
                    with st.spinner("Running semantic mistake autopsy..."):
                        try:
                            missed = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])].to_dict(orient="records") if not att_df.empty else []
                            blk = {str(r["question_id"]): dict(r) for _, r in bank_df.iterrows()} if bank_df is not None and not bank_df.empty else {}
                            autopsy = coach().run_mistake_autopsy(missed, blk)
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
                                ans_txt = coach().ask_ledger(user_q, prev_hist, summary_obj, plan_obj, vtop)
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
