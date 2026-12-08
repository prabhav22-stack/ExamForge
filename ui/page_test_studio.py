"""
ui/page_test_studio.py
WP32.3 Page 1: Daily Exam Cockpit with 4-Card Header, 1-Click Presets,
Subject Unseen Pills, Question-Dot Navigator, Keyboard Shortcuts, and GitHub Ledger Sync.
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
    compute_optimal_daily_target,
    compute_streak_and_coverage,
    compute_unit_diagnostics,
    select_questions,
)
from core.practice.attempt_store import AttemptStore, score_response, sync_to_mock_logs

MODE_LABELS = {
    "DAILY_SUBJECT_DRILL": "Subject Sprint",
    "DAILY_MIXED_CAPSULE": "Mixed Capsule",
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
    sc = compute_streak_and_coverage(bank_df, attempts_df, daily_target=daily_target)

    # Top 4-Card Cockpit Header
    rem_today = max(0, daily_target - sc["today_qs"])
    comp_sess = sessions_df[sessions_df["completed_at"].notna()] if not sessions_df.empty else pd.DataFrame()
    if not comp_sess.empty:
        avg_last5 = float(comp_sess.tail(5)["scaled_150_score"].astype(float).mean())
        pace_delta = f"{avg_last5 - 88.0:+.2f} vs 88.0 UR"
    else:
        avg_last5 = 0.0
        pace_delta = "0 sessions yet"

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

    def _launch_session(mode: str, subjects: List[str], units: List[str], n_q: int, cyc: str, unseen: bool, fb: bool, blk: bool) -> None:
        q_df = select_questions(
            bank_df=bank_df,
            attempts_df=attempts_df,
            vault_df=vault_df,
            mode=mode,
            filters={"subjects": subjects, "units": units, "exam_cycle": cyc},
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

    # 1-Click Quick-Launch Row (Visible when idle)
    if not quiz_active:
        st.markdown("##### Quick-launch drills")
        q1, q2, q3 = st.columns(3)
        with q1:
            with st.container(border=True, key="launcher_capsule"):
                st.markdown("**Daily Mixed Capsule (35 Qs)**")
                st.caption("Subject-weighted 72nd BPSC mix + up to 25% due spaced reviews.")
                if st.button("Start Mixed Capsule ->", key="btn_launch_capsule", type="primary", width="stretch"):
                    _launch_session("DAILY_MIXED_CAPSULE", [], [], 35, "ALL", True, True, False)

        # Determine active subject for Focus Sprint card
        cur_pills = st.session_state.get("wp32_subj_pills", [pill_opts[0]])
        eff_preview_subjs = [pill_to_subj[p] for p in cur_pills if p in pill_to_subj and pill_to_subj[p] != "ALL"]
        sprint_subj = eff_preview_subjs[0] if eff_preview_subjs else "HISTORY"
        with q2:
            with st.container(border=True, key="launcher_sprint"):
                st.markdown(f"**Subject Focus Sprint (20 Qs)**")
                st.caption(f"Unseen-first targeted sprint for `{sprint_subj}`.")
                if st.button(f"Start {sprint_subj} Sprint ->", key="btn_launch_sprint", width="stretch"):
                    _launch_session("DAILY_SUBJECT_DRILL", [sprint_subj], [], 20, "ALL", True, True, False)

        with q3:
            with st.container(border=True, key="launcher_sniper"):
                st.markdown("**Weak-Unit / Mistake Sniper (20 Qs)**")
                st.caption("Targets highest -1/3 bleed unit or untested high-weight unit.")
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

            c_mode, c_cnt = st.columns([1.6, 1.0])
            mode_lbl = c_mode.segmented_control(
                "Mode",
                list(MODE_LABELS.values()),
                default="Subject Sprint",
                key="wp32_mode_seg",
            ) or "Subject Sprint"
            mode_val = LABEL_TO_MODE[mode_lbl]

            cnt_lbl = c_cnt.segmented_control(
                "Count",
                ["15", "25", "35", "50", "150"],
                default="150" if mode_val == "FULL_150_MOCK" else "25",
                key="wp32_cnt_seg",
                disabled=(mode_val == "FULL_150_MOCK"),
            ) or "25"
            n_qs = 150 if mode_val == "FULL_150_MOCK" else int(cnt_lbl)

            u_pool = bank_df[bank_df["subject_id"].isin(eff_subjs)] if eff_subjs else bank_df
            u_opts = sorted(u_pool["unit_id"].replace("", np.nan).dropna().astype(str).unique().tolist())
            cycles_avail = sorted(bank_df[~bank_df["is_pre_66th"].astype(bool)]["exam_cycle"].astype(str).unique().tolist())

            sel_units: List[str] = []
            sel_cyc = cycles_avail[-1] if (mode_val == "FULL_150_MOCK" and cycles_avail) else "ALL"
            unseen_only = True
            instant_fb = mode_val != "FULL_150_MOCK"
            enforce_blank = mode_val == "FULL_150_MOCK"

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
                instant_fb = tg2.toggle("Instant feedback", value=(mode_val != "FULL_150_MOCK"))
                enforce_blank = tg3.toggle("Enforce blank -1/3", value=(mode_val == "FULL_150_MOCK"))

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
        "eliminated": {},
        "flagged": [],
        "bookmarked": [],
        "q_times": {},
        "start_ts": time.time(),
        "q_enter_ts": time.time(),
        "submitted": False,
        "summary": None,
    }
