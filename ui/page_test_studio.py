"""
ui/page_test_studio.py
WP34.2 Page 1: 60/40 Hybrid Daily Exam Cockpit, 4-Card Quick Launch,
2-Column Exam Question Stage + Session Rail, Integrated Option Strike-Through,
5-Option vs 4-Option Skip Separation, and GitHub Ledger Sync.
"""

from __future__ import annotations

import html
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from backend.ai_coach import DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, GeminiCoach, resolve_gemini_api_key
from core.practice.analytics import (
    CA_ARCHETYPE_UNITS,
    _cycle_num,
    compute_daily_routine_plan,
    compute_optimal_daily_target,
    compute_streak_and_coverage,
    compute_today_split_progress,
    compute_unit_diagnostics,
    select_questions,
)
from core.practice.attempt_store import (
    AttemptStore,
    is_substantive_option_e,
    score_response,
    sync_to_mock_logs,
)

MODE_LABELS = {
    "DAILY_SUBJECT_DRILL": "Subject Sprint",
    "SAME_DAY_TWO_SUBJECT": "2-Subject Check",
    "DAILY_MIXED_CAPSULE": "Mixed Capsule",
    "CA_PATTERN_LAB": "CA Pattern Lab",
    "FULL_150_MOCK": "Full 150 Mock",
    "MISTAKE_REDRILL": "Mistake Re-Drill",
    "DISTRACTOR_WATCHLIST": "Watchlist",
}
LABEL_TO_MODE = {v: k for k, v in MODE_LABELS.items()}

CONF_LABELS = {"SURE": "Sure", "FIFTY_FIFTY": "50-50", "GUESS": "Guess"}
LABEL_TO_CONF = {v: k for k, v in CONF_LABELS.items()}


def _inject_keyboard_shortcuts() -> None:
    """Binds keys 1-5 / a-e to option buttons and Enter / ArrowRight to Next."""
    st.html(
        """
        <script>
        (function() {
            if (window.__efKeyBound) return;
            window.__efKeyBound = true;
            document.addEventListener('keydown', function(e) {
                const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
                if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
                const k = e.key.toLowerCase();
                const optMap = {'1': 'A.', 'a': 'A.', '2': 'B.', 'b': 'B.', '3': 'C.', 'c': 'C.', '4': 'D.', 'd': 'D.', '5': 'E.', 'e': 'E.'};
                const btns = Array.from(document.querySelectorAll('button'));
                if (k in optMap) {
                    const pfx = optMap[k];
                    const target = btns.find(b => b.innerText && b.innerText.trim().startsWith(pfx));
                    if (target && !target.disabled) target.click();
                } else if (k === 'enter' || e.key === 'ArrowRight') {
                    const nxt = btns.find(b => b.innerText && b.innerText.trim().startsWith('Next'));
                    if (nxt && !nxt.disabled) nxt.click();
                }
            });
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def render_test_studio(
    bank_df: pd.DataFrame,
    store: AttemptStore,
    master: Dict[str, Any],
    mock_logs_path: Path,
) -> None:
    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()
    sessions_df = store.load_sessions_df()

    opt = compute_optimal_daily_target(bank_df, attempts_df, vault_df)
    raw_target = store.get_setting("daily_q_target", "")
    daily_target = int(raw_target) if raw_target.isdigit() else opt["recommended_daily_qs"]
    default_unseen = store.get_setting("default_unseen_first", "1") == "1"
    default_blank = store.get_setting("default_blank_penalty", "0") == "1"
    default_pal_exp = store.get_setting("default_palette_expanded", "1") == "1"

    plan = compute_daily_routine_plan(optimal_daily_qs=daily_target)
    split = compute_today_split_progress(sessions_df, attempts_df)
    sc = compute_streak_and_coverage(bank_df, attempts_df, daily_target=daily_target)

    # Top Cockpit Routine Strip
    r_badge, r_prog = st.columns([1.2, 2.8], vertical_alignment="center")
    if plan["phase"] == "HYBRID_60_40":
        r_badge.success(f"{plan['phase_label']} ({plan['days_remaining']}d left)")
    else:
        r_badge.warning(f"{plan['phase_label']} ({plan['days_remaining']}d left)")
    split_text = (
        f"Today Split — Same-Day: {split['same_day_done']}/{plan['same_day_target']} | "
        f"Mixed: {split['mixed_done']}/{plan['mixed_target']} | CA Lab: {split['ca_lab_done']}"
    )
    r_prog.progress(min(1.0, split["total_done"] / max(1, daily_target)), text=split_text)

    # Top 4-Card Cockpit Header (excluding CA_PATTERN_LAB from Scaled-150 Net Pace)
    rem_today = max(0, daily_target - sc["today_qs"])
    comp_sess = (
        sessions_df[
            sessions_df["completed_at"].notna()
            & (~sessions_df["exclude_from_score_pace"].fillna(False).astype(bool))
        ]
        if not sessions_df.empty
        else pd.DataFrame()
    )
    if not comp_sess.empty:
        avg_last5 = float(comp_sess.tail(5)["scaled_150_score"].astype(float).mean())
        pace_delta = f"{avg_last5 - 88.0:+.2f} vs 88.0 UR"
    else:
        avg_last5 = 0.0
        pace_delta = "0 scored sessions"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Today's target",
        f"{sc['today_qs']} / {daily_target} Qs",
        delta="Target met" if rem_today == 0 else f"{rem_today} left today",
    )
    k2.metric(
        "PYQ bank cleared",
        f"{opt['unique_solved']:,} / {opt['total_bank']:,}",
        delta=f"{opt['pct_cleared']}% | {opt['recommended_daily_qs']}/day pace",
    )
    k3.metric(
        "Scaled-150 net pace",
        f"{avg_last5:.2f}" if not comp_sess.empty else "--",
        delta=pace_delta,
    )
    k4.metric(
        "Streak & due vault",
        f"{sc['streak_days']}d",
        delta=f"{opt['due_review_count']} due",
    )

    if bank_df.empty:
        st.warning("Unified PYQ bank is empty. Run `python scripts/run_pipeline.py` first.")
        return

    quiz_active = bool(st.session_state.get("wp31_quiz")) and not bool(st.session_state["wp31_quiz"].get("submitted"))

    # Compute unseen counts per subject for Subject Pills
    solved_qids = set(attempts_df["question_id"].astype(str).tolist()) if not attempts_df.empty else set()
    unseen_mask = ~bank_df["question_id"].astype(str).isin(solved_qids)
    subj_list = sorted(bank_df["subject_id"].astype(str).unique().tolist())
    pill_to_subj: Dict[str, str] = {f"ALL ({int(unseen_mask.sum())})": "ALL"}
    for sid in subj_list:
        u_cnt = int((unseen_mask & (bank_df["subject_id"].astype(str) == sid)).sum())
        pill_to_subj[f"{sid} ({u_cnt})"] = sid
    pill_opts = list(pill_to_subj.keys())

    def _launch_session(
        mode: str,
        subjects: List[str],
        units: List[str],
        n_q: int,
        cyc: str,
        unseen: bool,
        fb: bool,
        blk: bool,
        extra_flt: Optional[Dict[str, Any]] = None,
    ) -> None:
        flt = {"subjects": subjects, "units": units, "exam_cycle": cyc}
        if extra_flt:
            flt.update(extra_flt)
        q_df = select_questions(
            bank_df=bank_df,
            attempts_df=attempts_df,
            vault_df=vault_df,
            mode=mode,
            filters=flt,
            n_questions=n_q,
            unseen_first=unseen,
            seed=int(time.time()) % 100000,
        )
        if q_df.empty:
            st.warning("No matching questions found for these filters.")
            return
        subj_lbl = ",".join(subjects) if subjects else "ALL"
        st.session_state["wp31_quiz"] = _new_quiz_state(mode, subj_lbl, q_df, feedback=fb, blank_pen=blk)
        st.rerun()

    # 4-Card Quick-Launch Row (Visible when idle)
    if not quiz_active:
        st.markdown("##### 60/40 Hybrid & CA Pattern Quick-Launch")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            with st.container(border=True, key="launcher_sprint"):
                sd_n = plan["same_day_target"] if plan["same_day_target"] > 0 else 20
                st.markdown(f"**Same-Day 2-Subject ({sd_n} Qs)**")
                saved_two = [s for s in store.get_setting("today_subjects", "HISTORY,POLITY").split(",") if s in subj_list]
                if len(saved_two) < 2:
                    saved_two = ["HISTORY", "POLITY"] if {"HISTORY", "POLITY"}.issubset(subj_list) else subj_list[:2]
                picked_two = st.pills(
                    "Pick 2 subjects",
                    subj_list,
                    selection_mode="multi",
                    default=saved_two[:2],
                    key="wp33_two_subjs",
                )
                eff_two = list(picked_two or [])[:2]
                if len(eff_two) == 2 and ",".join(eff_two) != store.get_setting("today_subjects", ""):
                    store.set_setting("today_subjects", ",".join(eff_two))
                half_a = sd_n // 2
                st.caption(f"Instant Feedback | {half_a} + {sd_n - half_a} split")
                if st.button("Start 2-Subject Check ->", key="btn_launch_two_subj", width="stretch"):
                    use_two = eff_two if len(eff_two) == 2 else saved_two[:2]
                    _launch_session("SAME_DAY_TWO_SUBJECT", use_two, [], sd_n, "ALL", default_unseen, True, False)

        with c2:
            with st.container(border=True, key="launcher_capsule"):
                mix_n = plan["mixed_target"] if plan["mixed_target"] > 0 else 30
                st.markdown(f"**Evening Mixed Capsule ({mix_n} Qs)**")
                st.caption("Timed Exam Mode (-1/3 + Option E) | 25% due vault + 8-subject mix.")
                if st.button("Start Evening Capsule ->", key="btn_launch_capsule", type="primary", width="stretch"):
                    _launch_session("DAILY_MIXED_CAPSULE", [], [], mix_n, "ALL", default_unseen, False, True)

        with c3:
            with st.container(border=True, key="launcher_ca_lab"):
                st.markdown("**Special CA Pattern Lab (15 Qs)**")
                ca_scope = st.segmented_control(
                    "CA scope",
                    ["All CA", "Bihar CA", "69th-71st"],
                    default="69th-71st",
                    key="wp33_ca_scope",
                ) or "69th-71st"
                ca_u_sel = st.multiselect("CA unit (optional)", CA_ARCHETYPE_UNITS, key="wp33_ca_units")
                st.caption("Newest-first; excluded from Scaled-150 pace.")
                if st.button("Launch CA Pattern Lab ->", key="btn_launch_ca_lab", width="stretch"):
                    rec = "Recent Era (69th-71st)" if ca_scope == "69th-71st" else "All Cycles (47th-71st)"
                    scp = "Bihar-Context CA Only" if ca_scope == "Bihar CA" else "All CA"
                    _launch_session(
                        "CA_PATTERN_LAB",
                        ["CURRENT_AFFAIRS"],
                        ca_u_sel,
                        15,
                        "ALL",
                        default_unseen,
                        True,
                        False,
                        extra_flt={"ca_recency": rec, "ca_scope": scp, "ca_units": ca_u_sel},
                    )

        with c4:
            with st.container(border=True, key="launcher_sniper"):
                st.markdown("**Weak-Unit / Mistake Sniper (20 Qs)**")
                st.caption("Targets highest -1/3 bleed unit or due Mistake Vault items.")
                if st.button("Launch Sniper ->", key="btn_launch_sniper", width="stretch"):
                    udiag = compute_unit_diagnostics(attempts_df, master)
                    tested = udiag[udiag["attempted"] > 0]
                    target_u = [str(tested.iloc[0]["unit_id"])] if not tested.empty else [str(udiag.iloc[0]["unit_id"])] if not udiag.empty else []
                    _launch_session("WEAK_UNIT_SNIPER", [], target_u, 20, "ALL", default_unseen, True, False)

    def _render_custom_builder() -> None:
        with st.container(border=True):
            sel_pills = st.pills(
                "Subject filter (live unseen counts)",
                pill_opts,
                selection_mode="multi",
                default=[pill_opts[0]],
                key="wp32_subj_pills",
            )
            eff_subjs = [pill_to_subj[p] for p in (sel_pills or []) if p in pill_to_subj and pill_to_subj[p] != "ALL"]

            c_mode, c_cnt = st.columns([1.8, 1.0])
            mode_lbl = c_mode.segmented_control(
                "Mode",
                list(MODE_LABELS.values()),
                default="Subject Sprint",
                key="wp32_mode_seg",
            ) or "Subject Sprint"
            mode_val = LABEL_TO_MODE[mode_lbl]

            cnt_lbl = c_cnt.segmented_control(
                "Count",
                ["15", "20", "30", "50", "150"],
                default="150" if mode_val == "FULL_150_MOCK" else ("20" if mode_val == "SAME_DAY_TWO_SUBJECT" else "30"),
                key="wp32_cnt_seg",
                disabled=(mode_val == "FULL_150_MOCK"),
            ) or "30"
            n_qs = 150 if mode_val == "FULL_150_MOCK" else int(cnt_lbl)

            u_pool = bank_df[bank_df["subject_id"].isin(eff_subjs)] if eff_subjs else bank_df
            u_opts = sorted(u_pool["unit_id"].replace("", np.nan).dropna().astype(str).unique().tolist())
            cycles_avail = sorted(bank_df[~bank_df["is_pre_66th"].astype(bool)]["exam_cycle"].astype(str).unique().tolist())

            sel_units: List[str] = []
            sel_cyc = cycles_avail[-1] if (mode_val == "FULL_150_MOCK" and cycles_avail) else "ALL"
            unseen_only = default_unseen
            instant_fb = mode_val not in {"FULL_150_MOCK", "DAILY_MIXED_CAPSULE"}
            enforce_blank = True if mode_val in {"FULL_150_MOCK", "DAILY_MIXED_CAPSULE"} else default_blank

            with st.expander("Customize Session & Filters", expanded=False):
                f1, f2 = st.columns(2)
                sel_units = f1.multiselect("Units (optional)", u_opts, disabled=(mode_val == "FULL_150_MOCK"))
                sel_cyc = f2.selectbox(
                    "Exam cycle",
                    cycles_avail if mode_val == "FULL_150_MOCK" else ["ALL"] + cycles_avail,
                    index=(len(cycles_avail) - 1 if mode_val == "FULL_150_MOCK" and cycles_avail else 0),
                )
                tg1, tg2, tg3 = st.columns(3)
                unseen_only = tg1.toggle("Unseen first", value=default_unseen)
                instant_fb = tg2.toggle("Instant feedback", value=instant_fb)
                enforce_blank = tg3.toggle("Enforce blank -1/3", value=enforce_blank)

            if st.button("Start Custom Session", type="primary"):
                _launch_session(mode_val, eff_subjs, sel_units, n_qs, sel_cyc, unseen_only, instant_fb, enforce_blank)

    if quiz_active:
        with st.expander("Session builder & filters (collapsed during active test)", expanded=False):
            _render_custom_builder()
    else:
        _render_custom_builder()

    if not st.session_state.get("wp31_quiz"):
        return

    @st.fragment
    def _quiz_runner_fragment() -> None:
        qstate = st.session_state.get("wp31_quiz")
        if not qstate:
            return

        _inject_keyboard_shortcuts()

        qs = qstate["questions"]
        n_tot = len(qs)
        idx = int(qstate["q_idx"])
        cur = qs[idx]
        qid = str(cur["question_id"])
        sub_e = is_substantive_option_e(cur.get("option_e", ""))

        def _flush_time() -> None:
            dt_q = time.time() - float(qstate.get("q_enter_ts", time.time()))
            qstate["q_times"][qid] = qstate["q_times"].get(qid, 0.0) + max(0.0, dt_q)
            qstate["q_enter_ts"] = time.time()

        def _submit_now() -> None:
            _flush_time()
            att_rows = []
            for i_q, qitem in enumerate(qs):
                iqid = str(qitem["question_id"])
                isel = qstate["answers"].get(iqid, "")
                is_sub_e = is_substantive_option_e(qitem.get("option_e", ""))
                iout, _ = score_response(
                    isel,
                    qitem["correct_option"],
                    qstate["enforce_blank"],
                    option_e_is_substantive=is_sub_e,
                )
                att_rows.append({
                    "attempt_id": f"{qstate['session_id']}_{i_q:03d}",
                    "question_id": iqid,
                    "exam_cycle": qitem["exam_cycle"],
                    "subject_id": qitem["subject_id"],
                    "unit_id": qitem["unit_id"],
                    "subtopic_id": qitem["subtopic_id"],
                    "selected_option": isel,
                    "correct_option": qitem["correct_option"],
                    "outcome": iout,
                    "confidence_tag": qstate["confidences"].get(iqid, "NONE"),
                    "error_tag": qstate["error_tags"].get(iqid, "NONE"),
                    "time_spent_sec": qstate["q_times"].get(iqid, 0.0),
                    "struck_options": list(qstate["eliminated"].get(iqid, [])),
                })
            qstate["summary"] = store.save_session_attempts(
                session_id=qstate["session_id"],
                mode=qstate["mode"],
                attempt_rows=att_rows,
                duration_sec=time.time() - float(qstate["start_ts"]),
                subject_filter=qstate.get("subject_filter", "ALL"),
                exclude_from_score_pace=(qstate["mode"] == "CA_PATTERN_LAB"),
            )
            sync_to_mock_logs(store, mock_logs_path)
            qstate["final_elapsed_sec"] = time.time() - float(qstate["start_ts"])
            qstate["submitted"] = True
            st.rerun(scope="fragment")

        col_stage, col_rail = st.columns([0.72, 0.28], gap="large")

        # ------------------------------------------------------------------
        # LEFT: Question Stage (~72%)
        # ------------------------------------------------------------------
        with col_stage:
            subj_s = str(cur.get("subject_id") or "")
            unit_s = str(cur.get("unit_id") or cur.get("eduteria_section") or "")
            badges = [
                f"<span class='ef-badge ef-badge-accent'>Q {idx + 1}/{n_tot}</span>",
                f"<span class='ef-badge'>{html.escape(str(cur.get('exam_cycle', '')))} BPSC</span>",
                f"<span class='ef-badge'>{html.escape(subj_s)}</span>",
            ]
            if unit_s and unit_s != subj_s:
                badges.append(f"<span class='ef-badge'>{html.escape(unit_s)}</span>")
            if cur.get("is_distractor_watchlist"):
                badges.append("<span class='ef-badge ef-badge-accent'>WATCHLIST</span>")

            hdr_l, hdr_r = st.columns([3.6, 1.4], vertical_alignment="center")
            hdr_l.html(f"<div class='ef-badge-row'>{''.join(badges)}</div>")
            is_saved_bmk = qid in qstate["bookmarked"] or qid in qstate["flagged"]
            if hdr_r.button(
                "Saved / Flagged" if is_saved_bmk else "Flag / Bookmark",
                key=f"fbmk_{qstate['session_id']}_{qid}",
                width="stretch",
            ):
                if is_saved_bmk:
                    if qid in qstate["bookmarked"]:
                        qstate["bookmarked"].remove(qid)
                    if qid in qstate["flagged"]:
                        qstate["flagged"].remove(qid)
                    store.upsert_vault_item(qid, bookmarked=False)
                else:
                    qstate["bookmarked"].append(qid)
                    qstate["flagged"].append(qid)
                    store.upsert_vault_item(qid, bookmarked=True)
                st.rerun(scope="fragment")

            with st.container(border=True):
                st.html(f"<div class='ef-stem'>{html.escape(str(cur['stem_en']))}</div>")
                if cur.get("stem_hi"):
                    st.caption(cur["stem_hi"])

                elim_set = set(qstate["eliminated"].get(qid, []))
                prev_ans = qstate["answers"].get(qid)
                is_sub = bool(qstate["submitted"])

                # Integrated Option Rows A-D (and E if substantive)
                opt_keys = ["A", "B", "C", "D", "E"]
                for opt_k in opt_keys:
                    if opt_k == "E" and not sub_e:
                        # 4-option paper: E is Skip / Unattempted (0 marks)
                        if st.button(
                            "E. Unattempted / Skip (0 marks)",
                            key=f"pick_{qstate['session_id']}_{qid}_E",
                            type="primary" if prev_ans == "E" else "secondary",
                            disabled=is_sub,
                            width="stretch",
                        ):
                            qstate["answers"][qid] = "E"
                            st.rerun(scope="fragment")
                        continue

                    txt = str(cur.get(f"option_{opt_k.lower()}", ""))
                    is_struck = opt_k in elim_set
                    opt_lbl = f"{opt_k}. ~~{txt}~~" if is_struck else f"{opt_k}. {txt}"
                    r_pick, r_strike = st.columns([0.90, 0.10], vertical_alignment="center")
                    if r_pick.button(
                        opt_lbl,
                        key=f"pick_{qstate['session_id']}_{qid}_{opt_k}",
                        type="primary" if prev_ans == opt_k else "secondary",
                        disabled=is_sub,
                        width="stretch",
                    ):
                        qstate["answers"][qid] = opt_k
                        st.rerun(scope="fragment")
                    if r_strike.button(
                        "⊘",
                        key=f"strike_{qstate['session_id']}_{qid}_{opt_k}",
                        help=f"Strike out Option {opt_k}",
                        disabled=is_sub,
                        width="stretch",
                    ):
                        if is_struck:
                            elim_set.discard(opt_k)
                        else:
                            elim_set.add(opt_k)
                        qstate["eliminated"][qid] = sorted(elim_set)
                        st.rerun(scope="fragment")

                # 5-option paper: explicit Skip / Leave Unattempted button below options
                if sub_e:
                    if st.button(
                        "Skip / Leave Unattempted (0 marks)",
                        key=f"skip5_{qstate['session_id']}_{qid}",
                        type="primary" if prev_ans == "SKIP" else "secondary",
                        disabled=is_sub,
                        width="stretch",
                    ):
                        qstate["answers"][qid] = "SKIP"
                        st.rerun(scope="fragment")

                st.caption("Keys 1–5 / A–E to pick, Enter / → for Next")

                # Clean 3-pill optional Confidence Selector (None = unselected)
                conf_cur = qstate["confidences"].get(qid, "NONE")
                conf_pick = st.pills(
                    "Confidence (optional)",
                    list(CONF_LABELS.values()),
                    selection_mode="single",
                    default=CONF_LABELS.get(conf_cur) if conf_cur in CONF_LABELS else None,
                    key=f"conf_{qstate['session_id']}_{qid}",
                )
                qstate["confidences"][qid] = LABEL_TO_CONF.get(conf_pick, "NONE") if conf_pick else "NONE"

                checked_set = set(qstate.get("checked", []))
                show_rev = is_sub or (bool(qstate["feedback_mode"]) and (qid in qstate["answers"] or qid in checked_set))
                if show_rev:
                    sel_cur = qstate["answers"].get(qid, "")
                    out_lbl, delta_v = score_response(
                        sel_cur,
                        cur["correct_option"],
                        qstate["enforce_blank"],
                        option_e_is_substantive=sub_e,
                    )
                    fn = st.success if out_lbl == "CORRECT" else (st.info if out_lbl == "SKIPPED_E" else st.error)
                    fn(
                        f"Outcome: **{out_lbl}** ({delta_v:+.2f}) | Official: **{cur['correct_option']}** | "
                        f"WP22 Booklet: `{cur['booklet_refs']}`"
                    )
                    if cur.get("explanation_text"):
                        st.caption(f"Explanation: {cur['explanation_text']}")

                    rv1, rv2 = st.columns([1.1, 2.0])
                    cur_err = qstate["error_tags"].get(qid, "NONE")
                    new_err = rv1.selectbox(
                        "Error tag",
                        ["NONE", "FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS"],
                        index=["NONE", "FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS"].index(cur_err),
                        key=f"err_{qstate['session_id']}_{qid}",
                    )
                    if new_err != cur_err:
                        qstate["error_tags"][qid] = new_err
                        if is_sub:
                            store.update_attempt_error_tag(f"{qstate['session_id']}_{idx:03d}", new_err)
                        store.upsert_vault_item(qid, error_tag=new_err)

                    cur_note = qstate["notes"].get(qid, "")
                    new_note = rv2.text_input("Personal flash note", value=cur_note, key=f"note_{qstate['session_id']}_{qid}")
                    if new_note != cur_note:
                        qstate["notes"][qid] = new_note
                        store.upsert_vault_item(qid, personal_note=new_note)

                if qstate["mode"] == "CA_PATTERN_LAB" or (subj_s == "CURRENT_AFFAIRS" and show_rev):
                    with st.container(border=True):
                        scope_tag = "Bihar" if cur.get("is_bihar_context") else "National-Intl"
                        old_tag = " | Older Cycle — Focus on Pattern, Not Outdated Fact" if _cycle_num(cur.get("exam_cycle")) < 70 else ""
                        st.info(
                            f"**CA Pattern Lens** — Archetype: `{cur.get('unit_id') or 'CA_GENERAL'}` | "
                            f"`{scope_tag}` | Cycle: `{cur.get('exam_cycle')}`{old_tag}"
                        )
                        ca_l, ca_r = st.columns([3.0, 1.1], vertical_alignment="bottom")
                        cur_ca = qstate["ca_notes"].get(qid, "")
                        new_ca = ca_l.text_input(
                            "72nd BPSC (2026-27) Update Hook",
                            value=cur_ca,
                            placeholder="e.g., 2026-27 Union/Bihar Budget figure, latest winner, new rank...",
                            key=f"canote_{qstate['session_id']}_{qid}",
                        )
                        if ca_r.button("Save 2026-27 Update", key=f"cabtn_{qstate['session_id']}_{qid}", width="stretch"):
                            qstate["ca_notes"][qid] = new_ca
                            store.upsert_vault_item(qid, ca_update_note=new_ca, is_ca_update_hook=True)
                            st.success("Saved 2026-27 CA update hook to ledger.")

                        if resolve_gemini_api_key():
                            if st.button("Fetch 2026-27 Update (Google Search)", key=f"cag_btn_{qstate['session_id']}_{qid}"):
                                with st.spinner("Searching verified 2026-27 updates..."):
                                    try:
                                        coach = GeminiCoach(
                                            deep_model=store.get_setting("ai_deep_model", DEFAULT_DEEP_MODEL),
                                            fast_model=store.get_setting("ai_fast_model", DEFAULT_FAST_MODEL),
                                            store=store,
                                        )
                                        upd = coach.fetch_ca_2026_27_update(cur)
                                        st.session_state[f"ca_preview_{qid}"] = upd.model_dump()
                                    except Exception as exc:
                                        st.error(f"AI Search error: {exc}")
                            prev_u = st.session_state.get(f"ca_preview_{qid}")
                            if prev_u:
                                st.success(f"**{prev_u['archetype_label']}** ({prev_u['confidence_note']}): {prev_u['updated_2026_27_fact']}")
                                st.caption(f"BPSC Pattern: {prev_u['what_bpsc_actually_tests']}")
                                for src in prev_u.get("sources", [])[:4]:
                                    st.markdown(f"- [{src.get('title', 'Source')}]({src.get('url', '')})")
                                if st.button("Save AI Update to Hook", key=f"casave_{qstate['session_id']}_{qid}"):
                                    qstate["ca_notes"][qid] = prev_u["updated_2026_27_fact"]
                                    store.upsert_vault_item(qid, ca_update_note=prev_u["updated_2026_27_fact"], is_ca_update_hook=True)
                                    st.success("Saved AI 2026-27 update to ledger.")
                        else:
                            st.caption("Add `GEMINI_API_KEY` in Settings / Streamlit Secrets to unlock Google Search CA updates.")

            # Focused Footer Navigation (no duplicate Flag, no Submit Session)
            if qstate["feedback_mode"] and not is_sub:
                f_prev, f_chk, f_next = st.columns(3)
                if f_prev.button("← Previous", disabled=(idx == 0), key=f"prev_{qstate['session_id']}", width="stretch"):
                    _flush_time()
                    qstate["q_idx"] = max(0, idx - 1)
                    st.rerun(scope="fragment")
                if f_chk.button("Check Answer", disabled=(qid in checked_set), key=f"chk_{qstate['session_id']}", width="stretch"):
                    qstate.setdefault("checked", []).append(qid)
                    st.rerun(scope="fragment")
                if f_next.button("Next →", disabled=(idx >= n_tot - 1), key=f"next_{qstate['session_id']}", width="stretch"):
                    _flush_time()
                    qstate["q_idx"] = min(n_tot - 1, idx + 1)
                    st.rerun(scope="fragment")
            else:
                f_prev, f_next = st.columns(2)
                if f_prev.button("← Previous", disabled=(idx == 0), key=f"prev_{qstate['session_id']}", width="stretch"):
                    _flush_time()
                    qstate["q_idx"] = max(0, idx - 1)
                    st.rerun(scope="fragment")
                if f_next.button("Next →", disabled=(idx >= n_tot - 1), key=f"next_{qstate['session_id']}", width="stretch"):
                    _flush_time()
                    qstate["q_idx"] = min(n_tot - 1, idx + 1)
                    st.rerun(scope="fragment")

        # ------------------------------------------------------------------
        # RIGHT: Compact Session Rail (~28%)
        # ------------------------------------------------------------------
        with col_rail:
            with st.container(border=True):
                @st.fragment(run_every=None if qstate["submitted"] else 1)
                def _live_timer_chip() -> None:
                    if qstate["submitted"] and qstate.get("summary"):
                        elapsed_s = float(qstate.get("final_elapsed_sec", 0.0))
                    else:
                        elapsed_s = max(0.0, time.time() - float(qstate["start_ts"]))
                    t_str = f"{int(elapsed_s // 60):02d}:{int(elapsed_s % 60):02d}"
                    if qstate["mode"] == "FULL_150_MOCK":
                        rem_s = max(0.0, 7200.0 - elapsed_s)
                        t_str += f" / -{int(rem_s // 60):02d}:{int(rem_s % 60):02d}"
                    st.markdown(f"**Session Rail** &nbsp; `⏱ {t_str}`")

                _live_timer_chip()
                answered_cnt = len(qstate["answers"])
                st.progress(answered_cnt / max(1, n_tot), text=f"Answered: {answered_cnt} / {n_tot}")

                def _render_palette() -> None:
                    with st.container(key="pal_grid"):
                        p_cols = st.columns(4, gap="small")
                        for qi in range(n_tot):
                            q_k = str(qs[qi]["question_id"])
                            if qi == idx:
                                status_help = "Current question"
                            elif q_k in qstate["answers"]:
                                status_help = "Answered"
                            elif q_k in qstate["flagged"]:
                                status_help = "Flagged"
                            else:
                                status_help = "Unanswered"
                            if p_cols[qi % 4].button(
                                f"{qi + 1}",
                                key=f"dot_{qstate['session_id']}_{qi}",
                                type="primary" if qi == idx else "secondary",
                                help=status_help,
                                width="stretch",
                            ):
                                _flush_time()
                                qstate["q_idx"] = qi
                                st.rerun(scope="fragment")

                with st.expander("Question Palette", expanded=default_pal_exp):
                    _render_palette()

                unanswered = max(0, n_tot - answered_cnt)
                if not qstate["submitted"]:
                    if unanswered > 0:
                        with st.popover("Submit Session", width="stretch"):
                            st.warning(f"You have **{unanswered}** unanswered question(s) — Submit anyway?")
                            if st.button("Confirm Submit", type="primary", key=f"sub_conf_{qstate['session_id']}", width="stretch"):
                                _submit_now()
                    else:
                        if st.button("Submit Session", type="primary", key=f"sub_{qstate['session_id']}", width="stretch"):
                            _submit_now()
                elif qstate.get("summary"):
                    sm = qstate["summary"]
                    st.success(
                        f"Saved! Net: **{sm['net_score']:.2f}/{sm['total_questions']}** "
                        f"(Scaled 150: **{sm['scaled_150_score']:.2f}**) | "
                        f"C={sm['correct']}, W={sm['wrong']}, Skip={sm['skipped_e']}, Blank={sm['blank_penalized']}"
                    )
                    if resolve_gemini_api_key():
                        if st.button("AI Micro-Debrief (Fast)", key=f"debrief_{qstate['session_id']}", width="stretch"):
                            with st.spinner("Generating micro-debrief..."):
                                try:
                                    coach = GeminiCoach(
                                        deep_model=store.get_setting("ai_deep_model", DEFAULT_DEEP_MODEL),
                                        fast_model=store.get_setting("ai_fast_model", DEFAULT_FAST_MODEL),
                                        store=store,
                                    )
                                    att_df_now = store.load_attempts_df()
                                    s_atts = att_df_now[att_df_now["session_id"] == qstate["session_id"]].to_dict(orient="records")
                                    blk = {str(q["question_id"]): q for q in qs}
                                    db = coach.debrief_session(sm, s_atts, blk)
                                    st.session_state[f"debrief_res_{qstate['session_id']}"] = db.model_dump()
                                except Exception as exc:
                                    st.error(f"Debrief error: {exc}")
                        db_res = st.session_state.get(f"debrief_res_{qstate['session_id']}")
                        if db_res:
                            st.info(f"**{db_res['headline_verdict']}**\n\n- **Leak:** {db_res['biggest_leak']}\n- **Pacing/EV:** {db_res['pacing_and_guessing_note']}\n- **Next 15m:** {db_res['next_15min_action']}")

    _quiz_runner_fragment()


def _new_quiz_state(mode: str, subject_filter: str, q_df: pd.DataFrame, feedback: bool = True, blank_pen: bool = False) -> Dict[str, Any]:
    return {
        "session_id": f"SES_{uuid.uuid4().hex[:10]}",
        "mode": mode,
        "subject_filter": subject_filter,
        "feedback_mode": feedback,
        "enforce_blank": blank_pen,
        "questions": q_df.to_dict(orient="records"),
        "q_idx": 0,
        "answers": {},
        "confidences": {},
        "error_tags": {},
        "notes": {},
        "ca_notes": {},
        "eliminated": {},
        "checked": [],
        "flagged": [],
        "bookmarked": [],
        "q_times": {},
        "start_ts": time.time(),
        "q_enter_ts": time.time(),
        "submitted": False,
        "summary": None,
    }
