"""
ui/page_ledger.py
WP35.3 Page 2: Diagnostics & Focus Advisor Hub powered by backend.service.DiagnosticService.
Includes Action Center prescriptions with 1-click drills, 43-Unit & 134-Subtopic Focus Matrices,
Score Trend, Guessing EV + Pacing/Fatigue Radar, CA Coverage, and Searchable Question Ledger.
"""

from __future__ import annotations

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
from ui.page_test_studio import _new_quiz_state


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
    st.subheader("Diagnostics & Focus Advisor")
    sess_df = store.load_sessions_df()
    att_df = store.load_attempts_df()
    vault_df = store.load_vault_df()

    b1, b2, b3 = st.columns([1.2, 1.2, 1.8], vertical_alignment="center")
    if b1.button("Sync Ledger & `mock_logs.csv`", width="stretch"):
        store.push_sync(message="Manual ExamForge ledger sync")
        synced = sync_to_mock_logs(store, mock_logs_path)
        st.success(f"Synced {len(synced)} unit-session rows to `{store.backend_label}` & `{mock_logs_path.name}`.")
    b2.download_button(
        "Download Ledger CSV",
        data=store.export_ledger_csv_bytes(),
        file_name="examforge_attempt_ledger.csv",
        mime="text/csv",
        width="stretch",
    )
    include_ca_in_chart = b3.checkbox("Include CA Pattern Lab in Score Chart", value=False)

    # Load Round 3 audit JSON for reliability badges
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

    def _launch_drill(mode: str, subjects: List[str], units: List[str], subtopics: Optional[List[str]] = None, n_q: int = 15) -> None:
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
        st.session_state["wp31_quiz"] = _new_quiz_state(mode, subj_lbl, q_df, feedback=True, blank_pen=False)
        if test_studio_page is not None:
            st.switch_page(test_studio_page)

    # Top "What to Focus On Next" Action Center
    prescriptions = report["action_plan"]["prescriptions"]
    with st.container(border=True):
        st.markdown("##### What to Focus On Next (Action Center)")
        if not prescriptions:
            st.info("Complete a session on Daily Test Studio to unlock personalized prescriptions.")
        else:
            p_cols = st.columns(min(4, len(prescriptions)))
            for idx_p, card in enumerate(prescriptions[:4]):
                with p_cols[idx_p]:
                    with st.container(border=True):
                        sev = card["severity"]
                        if sev == "HIGH":
                            st.error(f"**[{sev}] {card['title']}**")
                        elif sev == "MEDIUM":
                            st.warning(f"**[{sev}] {card['title']}**")
                        else:
                            st.success(f"**[{sev}] {card['title']}**")
                        st.caption(card["evidence_metric"])
                        st.write(card["recommended_action"])
                        if card.get("booklet_refs"):
                            st.caption(f"WP22: `{card['booklet_refs']}`")
                        dp = card.get("drill_payload") or {}
                        if st.button(
                            f"Drill This Now ({dp.get('n_questions', 15)} Qs)",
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
        if not sess_df.empty and not include_ca_in_chart:
            excl_sids = set(
                sess_df[sess_df["exclude_from_score_pace"].fillna(False).astype(bool)]["session_id"].astype(str).tolist()
            )
            pace_att_df = att_df[~att_df["session_id"].astype(str).isin(excl_sids)]
        else:
            pace_att_df = att_df

        ov = compute_score_summary(pace_att_df if not pace_att_df.empty else att_df)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total PYQs Solved", len(att_df))
        k2.metric("Overall Accuracy", f"{ov['accuracy_pct']:.1f}%")
        k3.metric("Avg Scaled-150 Net", f"{ov['scaled_150_net']:.2f}")
        k4.metric("Total -1/3 Bleed", f"-{ov['neg_marking_bleed'] + ov['blank_penalty_drag']:.2f}")

    # Unit, Subtopic & AI Coach Tabs
    t_units, t_subs, t_ai = st.tabs(["Unit Focus Matrix (43 Units)", "Subtopic Focus List (134 Subtopics)", "AI Coach & Autopsy"])

    with t_units:
        u_df = pd.DataFrame(report["unit_focus"])
        if not u_df.empty:
            u_flt = st.segmented_control(
                "Quick filter",
                ["All Units", "Critical Leaks", "Unmeasured Core"],
                default="All Units",
                key="wp35_unit_flt",
            ) or "All Units"
            u_view = u_df.copy()
            if u_flt == "Critical Leaks":
                u_view = u_view[u_view["mastery_tier"].isin(["CRITICAL_LEAK", "NEEDS_WORK"])]
            elif u_flt == "Unmeasured Core":
                u_view = u_view[u_view["blindspot_priority"] == "UNMEASURED_CORE"]

            u_view["shrunk_mastery_pct"] = (u_view["shrunk_mastery"] * 100.0).round(1)
            u_view["ci_80"] = u_view.apply(lambda r: f"[{r['ci_low_80']*100:.0f}%, {r['ci_high_80']*100:.0f}%]", axis=1)
            st.dataframe(
                u_view[[
                    "unit_id", "subject_id", "attempts", "shrunk_mastery_pct", "ci_80",
                    "mastery_tier", "recoverable_marks", "net_bleed", "reliability_class",
                    "dominant_error_tag", "booklet_refs",
                ]],
                width="stretch",
                hide_index=True,
                column_config={
                    "shrunk_mastery_pct": st.column_config.ProgressColumn("Shrunk Mastery %", min_value=0, max_value=100, format="%.1f%%"),
                    "recoverable_marks": st.column_config.NumberColumn("Recoverable", format="%.2f"),
                    "net_bleed": st.column_config.NumberColumn("-1/3 Bleed", format="%.2f"),
                },
            )

    with t_subs:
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

            if sf3.button("Drill Top Weak Subtopics (15 Qs)", width="stretch"):
                top_st_ids = st_view.head(5)["subtopic_id"].astype(str).tolist()
                _launch_drill(mode="DAILY_SUBJECT_DRILL", subjects=[], units=[], subtopics=top_st_ids, n_q=15)

            st_view["shrunk_mastery_pct"] = (st_view["shrunk_mastery"] * 100.0).round(1)
            st.dataframe(
                st_view[[
                    "subtopic_id", "unit_id", "subject_id", "bucket", "bank_pyq_count",
                    "solved", "wrong_count", "shrunk_mastery_pct", "unresolved_vault_count",
                    "focus_score", "booklet_refs",
                ]],
                width="stretch",
                hide_index=True,
                column_config={
                    "shrunk_mastery_pct": st.column_config.ProgressColumn("Shrunk Mastery %", min_value=0, max_value=100, format="%.1f%%"),
                    "focus_score": st.column_config.NumberColumn("Focus Score", format="%.2f"),
                },
            )

    with t_ai:
        if not resolve_gemini_api_key():
            st.info("Add `GEMINI_API_KEY` in Settings / Streamlit Secrets to unlock AI Coach.")
        else:
            coach = GeminiCoach(
                deep_model=store.get_setting("ai_deep_model", DEFAULT_DEEP_MODEL),
                fast_model=store.get_setting("ai_fast_model", DEFAULT_FAST_MODEL),
                store=store,
            )
            summary_obj = DiagnosticsSummaryResponse(**report)
            plan_obj = FocusActionPlan(**report["action_plan"])
            fp_now = store.compute_ledger_fingerprint()

            # Section A: 3-Day Executive Prescription Brief
            st.markdown("##### Section A — 3-Day Executive Prescription Brief")
            b_gen, b_reg = st.columns([1.8, 1.0])
            if b_gen.button("Generate / Refresh 3-Day Brief", type="primary", width="stretch"):
                with st.spinner("Generating 3-Day Executive Brief..."):
                    try:
                        days_rem = max(1, (date(2027, 1, 17) - date.today()).days)
                        brief = coach.generate_executive_brief(summary_obj, plan_obj, days_rem, regenerate=False)
                        st.session_state["wp36_exec_brief"] = brief.model_dump()
                    except Exception as exc:
                        st.error(f"AI Brief error: {exc}")
            if b_reg.button("Regenerate Fresh", key="wp36_regen_brief", width="stretch"):
                with st.spinner("Regenerating fresh brief..."):
                    try:
                        days_rem = max(1, (date(2027, 1, 17) - date.today()).days)
                        brief = coach.generate_executive_brief(summary_obj, plan_obj, days_rem, regenerate=True)
                        st.session_state["wp36_exec_brief"] = brief.model_dump()
                    except Exception as exc:
                        st.error(f"AI Brief error: {exc}")

            cached_b = store.get_ai_cache("executive_brief", fp_now)
            brief_d = st.session_state.get("wp36_exec_brief") or (cached_b.get("payload") if cached_b else None)
            if brief_d:
                if cached_b:
                    st.caption(f"Cached at `{cached_b.get('cached_at', '')[:19]}` | Fingerprint: `{fp_now}`")
                st.success(f"**Readiness:** {brief_d['readiness_headline']}")
                ec1, ec2, ec3 = st.columns(3)
                with ec1:
                    with st.container(border=True):
                        st.markdown("**Strengths to Protect**")
                        for s in brief_d.get("strengths_to_protect", []):
                            st.markdown(f"- **{s['unit_or_theme']}**: {s['evidence_metric']} (*{s['retention_cadence']}*)")
                with ec2:
                    with st.container(border=True):
                        st.markdown("**Top High-Yield Fixes**")
                        for wi, w in enumerate(brief_d.get("priority_weaknesses", [])[:3]):
                            st.markdown(f"- **{w['unit_id']}** ({w['expected_mark_recovery']}): {w['concrete_48h_action']} | Pages: `{w['exact_booklet_pages']}`")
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

            # Section B: Semantic Mistake Autopsy & Elimination Forensics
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
                        st.caption(f"Fix Rule: {cl['fix_rule']} | Qs: {', '.join(cl.get('question_ids', [])[:6])}")
                ef = au_d.get("elimination_forensics", {})
                if ef:
                    with st.container(border=True):
                        st.markdown("**Elimination Forensics**")
                        st.write(f"- **Premature Eliminations:** {ef.get('premature_correct_eliminations', '')}")
                        st.write(f"- **50-50 Diagnosis:** {ef.get('fifty_fifty_diagnosis', '')}")
                        st.write(f"- **Option E Advice:** {ef.get('option_e_advice', '')}")

            # Section C: Grounded "Ask My Ledger" Chat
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
                chat_hist.append({"role": "user", "content": user_q})
                with st.chat_message("user"):
                    st.markdown(user_q)
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing your ledger..."):
                        try:
                            vtop = vault_df.head(10).to_dict(orient="records") if not vault_df.empty else []
                            ans_txt = coach.ask_ledger(user_q, chat_hist, summary_obj, plan_obj, vtop)
                        except Exception as exc:
                            ans_txt = f"AI Coach error: {exc}"
                        st.markdown(ans_txt)
                        chat_hist.append({"role": "assistant", "content": ans_txt})

    if att_df.empty:
        return

    # Score Trend Chart with 88.0 / 91.67 / 95.0 cutoffs
    if not sess_df.empty:
        comp = sess_df[sess_df["completed_at"].notna()].copy()
        if not include_ca_in_chart:
            comp = comp[~comp["exclude_from_score_pace"].fillna(False).astype(bool)]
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
            st.plotly_chart(fig, width="stretch")

    # Guessing EV + Pacing/Fatigue Radar
    c_ev, c_err, c_pac = st.columns(3)
    with c_ev:
        st.markdown("**Guessing EV Audit (vs 25% Breakeven)**")
        ev_df = pd.DataFrame(report["guessing_ev"]["tiers"])
        st.dataframe(ev_df, width="stretch", hide_index=True)
    with c_err:
        st.markdown("**Error-Tag Split**")
        err_vc = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])]["error_tag"].value_counts().reset_index()
        err_vc.columns = ["error_tag", "count"]
        st.dataframe(err_vc, width="stretch", hide_index=True)
    with c_pac:
        st.markdown("**Pacing & Fatigue Radar**")
        pf = report["pacing_fatigue"]
        st.metric("Rushed Mistakes (<12s & Wrong)", f"{pf['rushed_mistake_count']} ({pf['rushed_error_rate_pct']}%)")
        if pf["fatigue_delta_pct"] is not None:
            st.caption(f"2nd-Half Fatigue Delta ({pf['sessions_analyzed_for_fatigue']} sessions >=20Q): `{pf['fatigue_delta_pct']:+.1f}%`")
        if pf["time_trap_units"]:
            st.dataframe(pd.DataFrame(pf["time_trap_units"]), width="stretch", hide_index=True)
        else:
            st.caption("No >55s & <50% Time-Trap units flagged yet.")

    # CA Archetype Coverage Breakdown
    if bank_df is not None and not bank_df.empty:
        ca_bank = bank_df[bank_df["subject_id"].astype(str) == "CURRENT_AFFAIRS"]
        if not ca_bank.empty:
            solved_qids = set(att_df["question_id"].astype(str).unique().tolist())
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
            st.subheader("CA Archetype Coverage (% of CA PYQs Reviewed)")
            st.dataframe(
                pd.DataFrame(ca_rows).sort_values("coverage_pct", ascending=False),
                width="stretch",
                hide_index=True,
                column_config={
                    "coverage_pct": st.column_config.ProgressColumn("Coverage %", min_value=0, max_value=100, format="%.1f%%"),
                },
            )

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
    st.dataframe(view.sort_values("created_at", ascending=False).head(300), width="stretch", hide_index=True)
