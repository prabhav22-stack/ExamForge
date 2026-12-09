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

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.ai_coach import DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, GeminiCoach, resolve_gemini_api_key
from backend.schemas import DiagnosticsSummaryResponse, FocusActionPlan
from backend.service import DiagnosticService
from core.practice.analytics import compute_score_summary, select_questions
from core.practice.attempt_store import AttemptStore, sync_to_mock_logs
from ui.components.exam_runner import new_quiz_state
from ui.labels import GLOSSARY, booklet_label, subject_label, unit_label

MASTERY_BADGE_MAP = {
    "CRITICAL_LEAK": ("Critical Leak", "ef-badge-danger"),
    "NEEDS_WORK": ("Needs Work", "ef-badge-warn"),
    "DEVELOPING": ("Developing", "ef-badge-accent"),
    "SOLID": ("Solid", "ef-badge-success"),
    "UNMEASURED": ("Unmeasured", ""),
}


@st.cache_data(show_spinner=False)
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


def render_ledger_page(
    store: AttemptStore,
    master: Dict[str, Any],
    mock_logs_path: Path,
    bank_df: Optional[pd.DataFrame] = None,
    test_studio_page: Optional[object] = None,
    root_dir: Optional[Path] = None,
) -> None:
    st.subheader("Diagnostics & Ledger")
    if store.load_attempts_df().empty:
        with st.container(border=True):
            st.info(
                "No tests yet — diagnostics appear after your first session. "
                "Head to **Test Studio** and start today's short session; wrong answers flow "
                "into Mistake Vault and this page starts suggesting what to fix."
            )
            if test_studio_page is not None and st.button("Go to Test Studio", type="primary", key="ledger_first_run_cta"):
                st.switch_page(test_studio_page)
    sess_df = store.load_sessions_df()
    att_df = store.load_attempts_df()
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

    report = _run_diagnostics_cached(
        sig,
        bank_df if bank_df is not None else pd.DataFrame(),
        att_df,
        sess_df,
        vault_df,
        master,
        r3_audit,
    )

    def _launch_drill(
        mode: str,
        subjects: List[str],
        units: List[str],
        subtopics: Optional[List[str]] = None,
        n_q: int = 15,
    ) -> None:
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

    # Top Summary Strip
    if not att_df.empty:
        excl_sids = (
            set(sess_df[sess_df["exclude_from_score_pace"].fillna(False).astype(bool)]["session_id"].astype(str).tolist())
            if not sess_df.empty
            else set()
        )
        pace_att_df = att_df[~att_df["session_id"].astype(str).isin(excl_sids)]
        ov = compute_score_summary(pace_att_df if not pace_att_df.empty else att_df)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total PYQs Solved", f"{len(att_df):,}", delta=f"{report['unique_solved_qs']:,} unique")
        k2.metric("Overall Accuracy", f"{ov['accuracy_pct']:.1f}%")
        k3.metric("Avg Scaled-150 Net", f"{ov['scaled_150_net']:.2f}")
        k4.metric("Marks lost to wrong picks", f"-{ov['neg_marking_bleed'] + ov['blank_penalty_drag']:.2f}", help="Total -1/3 deductions from wrong answers (plus blank penalties where enforced).")

    t_action, t_matrix, t_ai, t_history = st.tabs([
        "Action Center",
        "Unit & Subtopic Matrix",
        "AI Coach & Autopsy",
        "Session History & Export",
    ])

    # ------------------------------------------------------------------
    # TAB 1: Action Center
    # ------------------------------------------------------------------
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
            return out
        with st.container(border=True):
            st.markdown("##### What to Focus On Next")
            if not prescriptions:
                st.info("Complete your first test session on **Test Studio** to unlock personalized mark-recovery prescriptions.")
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
                            if card.get("booklet_refs"):
                                st.caption(booklet_label(card["booklet_refs"]))
                            dp = card.get("drill_payload") or {}
                            if st.button(
                                f"Drill This Now ({dp.get('n_questions', 15)} Qs)",
                                type="primary" if sev == "HIGH" else "secondary",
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
            include_ca_in_chart = st.checkbox("Include CA Pattern Lab in Score Trend Chart", value=False)
            if not sess_df.empty:
                comp = sess_df[sess_df["completed_at"].notna()].copy()
                if not include_ca_in_chart:
                    comp = comp[~comp["exclude_from_score_pace"].fillna(False).astype(bool)]
                if not comp.empty:
                    comp["scaled_150"] = comp["net_score"].astype(float) * 150.0 / np.maximum(1, comp["total_questions"].astype(float))
                    fig = go.Figure(
                        go.Scatter(
                            x=comp["started_at"].astype(str).str[:16],
                            y=comp["scaled_150"],
                            mode="lines+markers",
                            name="Scaled Net / 150",
                            line=dict(color="#2563EB", width=2.5),
                        )
                    )
                    fig.add_hline(y=88.0, line_dash="dash", line_color="#D97706", annotation_text="71st UR (88.0)")
                    fig.add_hline(y=91.67, line_dash="dash", line_color="#DC2626", annotation_text="Post-68th Peak (91.67)")
                    fig.add_hline(y=95.0, line_dash="dot", line_color="#059669", annotation_text="Safe Buffer (95.0)")
                    fig.update_layout(title="Session Net Score Trend (Scaled to 150)", height=310, yaxis_title="Scaled Score", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, width="stretch")

            c_ev, c_err, c_pac = st.columns(3, gap="medium")
            with c_ev:
                with st.container(border=True):
                    st.markdown("**Guessing EV Audit (vs 25% Breakeven)**")
                    st.dataframe(pd.DataFrame(report["guessing_ev"]["tiers"]), width="stretch", hide_index=True)
            with c_err:
                with st.container(border=True):
                    st.markdown("**Error-Tag Split**")
                    err_vc = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])]["error_tag"].value_counts().reset_index()
                    err_vc.columns = ["error_tag", "count"]
                    st.dataframe(err_vc, width="stretch", hide_index=True)
            with c_pac:
                with st.container(border=True):
                    st.markdown("**Pacing & Fatigue Radar**")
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
    # TAB 3: AI Coach & Autopsy
    # ------------------------------------------------------------------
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
    with t_history:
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
            data=store.export_ledger_csv_bytes(),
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
