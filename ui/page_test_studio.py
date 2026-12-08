"""
ui/page_test_studio.py
WP33.3 Page 1: 60/40 Hybrid Daily Exam Cockpit, 4-Card Quick Launch,
Special Current Affairs Pattern Lab, CA Pattern Lens, Question-Dot Navigator & Keyboard Shortcuts.
"""

from __future__ import annotations

import html
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st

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
from core.practice.attempt_store import AttemptStore, score_response, sync_to_mock_logs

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

CONF_LABELS = {"NONE": "None", "SURE": "Sure", "FIFTY_FIFTY": "50-50", "GUESS": "Guess"}
LABEL_TO_CONF = {v: k for k, v in CONF_LABELS.items()}


def _inject_keyboard_shortcuts() -> None:
    """Binds keys 1-5 / a-e to option clicks and Enter / ArrowRight to Next button."""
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
                const optMap = {'1': 0, 'a': 0, '2': 1, 'b': 1, '3': 2, 'c': 2, '4': 3, 'd': 3, '5': 4, 'e': 4};
                if (k in optMap) {
                    const radios = document.querySelectorAll('div[role="radiogroup"] label');
                    if (radios && radios[optMap[k]]) {
                        radios[optMap[k]].click();
                    }
                } else if (k === 'enter' || e.key === 'ArrowRight') {
                    const btns = Array.from(document.querySelectorAll('button'));
                    const nxt = btns.find(b => b.innerText && b.innerText.trim() === 'Next');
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

        # Card 1: Same-Day 2-Subject Check (20 Qs, Instant Feedback)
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
                    _launch_session("SAME_DAY_TWO_SUBJECT", use_two, [], sd_n, "ALL", True, True, False)

        # Card 2: Evening Mixed Capsule (30 Qs or 50 Qs in Taper, Timed -1/3 + Option E)
        with c2:
            with st.container(border=True, key="launcher_capsule"):
                mix_n = plan["mixed_target"] if plan["mixed_target"] > 0 else 30
                st.markdown(f"**Evening Mixed Capsule ({mix_n} Qs)**")
                st.caption("Timed Exam Mode (-1/3 + Option E) | 25% due vault + 8-subject mix.")
                if st.button("Start Evening Capsule ->", key="btn_launch_capsule", type="primary", width="stretch"):
                    _launch_session("DAILY_MIXED_CAPSULE", [], [], mix_n, "ALL", True, False, True)

        # Card 3: Special CA Pattern Lab (15 Qs, Recent-First)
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
                        True,
                        True,
                        False,
                        extra_flt={"ca_recency": rec, "ca_scope": scp, "ca_units": ca_u_sel},
                    )

        # Card 4: Weak-Unit / Mistake Sniper (20 Qs)
        with c4:
            with st.container(border=True, key="launcher_sniper"):
                st.markdown("**Weak-Unit / Mistake Sniper (20 Qs)**")
                st.caption("Targets highest -1/3 bleed unit or due Mistake Vault items.")
                if st.button("Launch Sniper ->", key="btn_launch_sniper", width="stretch"):
                    udiag = compute_unit_diagnostics(attempts_df, master)
                    tested = udiag[udiag["attempted"] > 0]
                    target_u = [str(tested.iloc[0]["unit_id"])] if not tested.empty else [str(udiag.iloc[0]["unit_id"])] if not udiag.empty else []
                    _launch_session("WEAK_UNIT_SNIPER", [], target_u, 20, "ALL", True, True, False)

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
            unseen_only = True
            instant_fb = mode_val not in {"FULL_150_MOCK", "DAILY_MIXED_CAPSULE"}
            enforce_blank = mode_val in {"FULL_150_MOCK", "DAILY_MIXED_CAPSULE"}

            with st.expander("Customize Session & Filters", expanded=False):
                f1, f2 = st.columns(2)
                sel_units = f1.multiselect("Units (optional)", u_opts, disabled=(mode_val == "FULL_150_MOCK"))
                sel_cyc = f2.selectbox(
                    "Exam cycle",
                    cycles_avail if mode_val == "FULL_150_MOCK" else ["ALL"] + cycles_avail,
                    index=(len(cycles_avail) - 1 if mode_val == "FULL_150_MOCK" and cycles_avail else 0),
                )
                tg1, tg2, tg3 = st.columns(3)
                unseen_only = tg1.toggle("Unseen first", value=True)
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

        elapsed = time.time() - float(qstate["start_ts"])
        timer_txt = f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
        if qstate["mode"] == "FULL_150_MOCK":
            rem = max(0.0, 7200.0 - elapsed)
            timer_txt += f" / -{int(rem // 60):02d}:{int(rem % 60):02d}"

        # Top Runner Bar
        b_meta, b_bmk, b_tmr = st.columns([3.2, 0.9, 0.9], vertical_alignment="center")
        wl_tag = " | `WATCHLIST`" if cur.get("is_distractor_watchlist") else ""
        b_meta.markdown(
            f"**Q {idx + 1}/{n_tot}** &nbsp; `{cur['exam_cycle']} BPSC` &nbsp; "
            f"`{cur['subject_id']}` / `{cur['unit_id'] or cur['eduteria_section']}`{wl_tag}"
        )
        is_bmk = qid in qstate["bookmarked"]
        if b_bmk.button("Bookmarked" if is_bmk else "Bookmark", key=f"bmk_{qstate['session_id']}_{qid}", width="stretch"):
            if is_bmk:
                qstate["bookmarked"].remove(qid)
            else:
                qstate["bookmarked"].append(qid)
            store.upsert_vault_item(qid, bookmarked=(not is_bmk))
            st.rerun(scope="fragment")
        b_tmr.caption(f"⏱ {timer_txt} | {len(qstate['answers'])}/{n_tot}")

        # Clickable Question-Dot Navigator
        dot_cols = st.columns(min(15, max(1, n_tot)))
        for qi in range(n_tot):
            q_k = str(qs[qi]["question_id"])
            if qi == idx:
                lbl = f"▶{qi + 1}"
            elif q_k in qstate["answers"]:
                lbl = f"✓{qi + 1}"
            elif q_k in qstate["flagged"]:
                lbl = f"⚑{qi + 1}"
            else:
                lbl = f"{qi + 1}"
            if dot_cols[qi % len(dot_cols)].button(lbl, key=f"dot_{qstate['session_id']}_{qi}", width="stretch"):
                qstate["q_idx"] = qi
                st.rerun(scope="fragment")

        # Main Question Card
        with st.container(border=True):
            st.html(f"<div class='ef-stem'>{html.escape(str(cur['stem_en']))}</div>")
            if cur.get("stem_hi"):
                st.caption(cur["stem_hi"])

            elim_set = set(qstate["eliminated"].get(qid, []))
            ec1, ec2, ec3, ec4 = st.columns(4)
            for opt_k, ecol in zip(["A", "B", "C", "D"], [ec1, ec2, ec3, ec4]):
                crossed = ecol.checkbox(
                    f"Strike {opt_k}",
                    value=(opt_k in elim_set),
                    key=f"elim_{qstate['session_id']}_{qid}_{opt_k}",
                )
                if crossed:
                    elim_set.add(opt_k)
                else:
                    elim_set.discard(opt_k)
            qstate["eliminated"][qid] = sorted(elim_set)

            def _fmt_opt(k: str) -> str:
                txt = str(cur.get(f"option_{k.lower()}", ""))
                if k in elim_set:
                    return f"{k}. ~~{txt}~~"
                return f"{k}. {txt}"

            opt_keys = ["A", "B", "C", "D", "E"]
            prev_ans = qstate["answers"].get(qid)
            sel_key = st.radio(
                "Select option (keys 1-5 / A-E, Enter = Next)",
                opt_keys,
                index=opt_keys.index(prev_ans) if prev_ans in opt_keys else None,
                format_func=_fmt_opt,
                key=f"opt_{qstate['session_id']}_{qid}",
                disabled=bool(qstate["submitted"]),
            )
            if sel_key is not None:
                qstate["answers"][qid] = sel_key

            conf_prev = CONF_LABELS.get(qstate["confidences"].get(qid, "NONE"), "None")
            conf_lbl = st.segmented_control(
                "Confidence",
                list(CONF_LABELS.values()),
                default=conf_prev,
                key=f"conf_{qstate['session_id']}_{qid}",
                disabled=bool(qstate["submitted"]),
            )
            if conf_lbl:
                qstate["confidences"][qid] = LABEL_TO_CONF[conf_lbl]

            show_rev = bool(qstate["submitted"]) or (bool(qstate["feedback_mode"]) and qid in qstate["answers"])
            if show_rev:
                sel_cur = qstate["answers"].get(qid, "")
                out_lbl, delta_v = score_response(sel_cur, cur["correct_option"], qstate["enforce_blank"])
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
                    if qstate["submitted"]:
                        store.update_attempt_error_tag(f"{qstate['session_id']}_{idx:03d}", new_err)
                    store.upsert_vault_item(qid, error_tag=new_err)

                cur_note = qstate["notes"].get(qid, "")
                new_note = rv2.text_input("Personal flash note", value=cur_note, key=f"note_{qstate['session_id']}_{qid}")
                if new_note != cur_note:
                    qstate["notes"][qid] = new_note
                    store.upsert_vault_item(qid, personal_note=new_note)

            # CA Pattern Lens (active in CA_PATTERN_LAB or when a CURRENT_AFFAIRS Q is revealed)
            if qstate["mode"] == "CA_PATTERN_LAB" or (str(cur.get("subject_id")) == "CURRENT_AFFAIRS" and show_rev):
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

        def _flush_time() -> None:
            dt_q = time.time() - float(qstate.get("q_enter_ts", time.time()))
            qstate["q_times"][qid] = qstate["q_times"].get(qid, 0.0) + max(0.0, dt_q)
            qstate["q_enter_ts"] = time.time()

        n1, n2, n3, n4 = st.columns(4)
        if n1.button("Previous", disabled=(idx == 0), key=f"prev_{qstate['session_id']}", width="stretch"):
            _flush_time()
            qstate["q_idx"] = max(0, idx - 1)
            st.rerun(scope="fragment")
        if n2.button("Next", disabled=(idx >= n_tot - 1), key=f"next_{qstate['session_id']}", width="stretch"):
            _flush_time()
            qstate["q_idx"] = min(n_tot - 1, idx + 1)
            st.rerun(scope="fragment")
        if n3.button("Unflag" if qid in qstate["flagged"] else "Flag", key=f"flg_{qstate['session_id']}", width="stretch"):
            if qid in qstate["flagged"]:
                qstate["flagged"].remove(qid)
            else:
                qstate["flagged"].append(qid)
            st.rerun(scope="fragment")
        if n4.button("Submit Session", type="primary", disabled=bool(qstate["submitted"]), key=f"sub_{qstate['session_id']}", width="stretch"):
            _flush_time()
            att_rows = []
            for i_q, qitem in enumerate(qs):
                iqid = str(qitem["question_id"])
                isel = qstate["answers"].get(iqid, "")
                iout, _ = score_response(isel, qitem["correct_option"], qstate["enforce_blank"])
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
            qstate["submitted"] = True
            st.rerun(scope="fragment")

        if qstate["submitted"] and qstate.get("summary"):
            sm = qstate["summary"]
            st.success(
                f"Saved to {store.backend_label} & synced! Net: **{sm['net_score']:.2f}/{sm['total_questions']}** "
                f"(Scaled 150: **{sm['scaled_150_score']:.2f}**) | Correct={sm['correct']}, Wrong={sm['wrong']}, Skipped(E)={sm['skipped_e']}, Blank={sm['blank_penalized']}"
            )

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
        "flagged": [],
        "bookmarked": [],
        "q_times": {},
        "start_ts": time.time(),
        "q_enter_ts": time.time(),
        "submitted": False,
        "summary": None,
    }
