"""
ui/page_test_studio.py
WP31.4 Page 1: Daily Test Studio (Default Home) with @st.fragment quiz runner,
option strike-through elimination, live timer, confidence bar, and Mistake Vault sync.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st

from core.practice.analytics import compute_streak_and_coverage, compute_unit_diagnostics, select_questions
from core.practice.attempt_store import AttemptStore, score_response, sync_to_mock_logs


def render_test_studio(
    bank_df: pd.DataFrame,
    store: AttemptStore,
    master: Dict[str, Any],
    mock_logs_path: Path,
) -> None:
    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()
    daily_target = int(store.get_setting("daily_q_target", "30") or "30")
    sc = compute_streak_and_coverage(bank_df, attempts_df, daily_target=daily_target)

    # Compact Top Strip
    t1, t2, t3 = st.columns([1.4, 1.0, 1.4])
    t1.metric("Today's Progress", f"{sc['today_qs']} / {sc['daily_target']} Qs")
    t2.metric("Active Streak", f"{sc['streak_days']} day(s)")
    with t3:
        st.write("")
        if st.button("Fix My Weakest Unit (20 Qs)", use_container_width=True):
            udiag = compute_unit_diagnostics(attempts_df, master)
            tested = udiag[udiag["attempted"] > 0]
            target_u = [str(tested.iloc[0]["unit_id"])] if not tested.empty else []
            q_df = select_questions(
                bank_df=bank_df,
                attempts_df=attempts_df,
                vault_df=vault_df,
                mode="WEAK_UNIT_SNIPER",
                filters={"units": target_u} if target_u else {},
                n_questions=20,
                unseen_first=True,
                seed=int(time.time()) % 100000,
            )
            if not q_df.empty:
                st.session_state["wp31_quiz"] = _new_quiz_state("WEAK_UNIT_SNIPER", "WEAKEST", q_df, feedback=True, blank_pen=False)
                st.rerun()

    if bank_df.empty:
        st.warning("Unified PYQ bank is empty. Run `python scripts/run_pipeline.py` first.")
        return

    quiz_active = bool(st.session_state.get("wp31_quiz")) and not bool(st.session_state["wp31_quiz"].get("submitted"))

    def _render_setup():
        with st.container(border=True):
            subj_opts = ["ALL"] + sorted(bank_df["subject_id"].astype(str).unique().tolist())
            sel_subjs = st.pills("Subject Filter", subj_opts, selection_mode="multi", default=["ALL"])
            if not sel_subjs or "ALL" in sel_subjs:
                eff_subjs = []
            else:
                eff_subjs = list(sel_subjs)

            c1, c2, c3 = st.columns([1.2, 1.2, 0.8])
            mode_val = c1.selectbox(
                "Mode",
                ["DAILY_SUBJECT_DRILL", "FULL_150_MOCK", "WEAK_UNIT_SNIPER", "MISTAKE_REDRILL", "DISTRACTOR_WATCHLIST"],
                format_func=lambda m: {
                    "DAILY_SUBJECT_DRILL": "Daily Subject Drill",
                    "FULL_150_MOCK": "Full 150-Q Mock",
                    "WEAK_UNIT_SNIPER": "Weak-Unit Sniper",
                    "MISTAKE_REDRILL": "Mistake Re-Drill",
                    "DISTRACTOR_WATCHLIST": "Distractor Watchlist",
                }[m],
            )
            u_pool = bank_df[bank_df["subject_id"].isin(eff_subjs)] if eff_subjs else bank_df
            u_opts = sorted(u_pool["unit_id"].replace("", np.nan).dropna().astype(str).unique().tolist())
            sel_units = c2.multiselect("Units (Optional)", u_opts, disabled=(mode_val == "FULL_150_MOCK"))
            n_qs = c3.selectbox("Count", [10, 20, 30, 50, 150], index=2 if mode_val != "FULL_150_MOCK" else 4, disabled=(mode_val == "FULL_150_MOCK"))

            cycles_avail = sorted(bank_df[~bank_df["is_pre_66th"].astype(bool)]["exam_cycle"].astype(str).unique().tolist())
            tg1, tg2, tg3, tg4 = st.columns(4)
            sel_cyc = tg1.selectbox("Cycle (Mock/Filter)", ["ALL"] + cycles_avail if mode_val != "FULL_150_MOCK" else cycles_avail, index=(len(cycles_avail) - 1 if mode_val == "FULL_150_MOCK" and cycles_avail else 0))
            unseen_only = tg2.toggle("Unseen First", value=True)
            instant_fb = tg3.toggle("Instant Feedback", value=(mode_val != "FULL_150_MOCK"))
            enforce_blank = tg4.toggle("Enforce Blank -1/3", value=(mode_val == "FULL_150_MOCK"))

            if st.button("Start Session", type="primary"):
                q_df = select_questions(
                    bank_df=bank_df,
                    attempts_df=attempts_df,
                    vault_df=vault_df,
                    mode=mode_val,
                    filters={"subjects": eff_subjs, "units": sel_units, "exam_cycle": sel_cyc},
                    n_questions=150 if mode_val == "FULL_150_MOCK" else int(n_qs),
                    unseen_first=bool(unseen_only),
                    seed=int(time.time()) % 100000,
                )
                if q_df.empty:
                    st.warning("No matching questions found for these filters.")
                else:
                    subj_lbl = ",".join(eff_subjs) if eff_subjs else "ALL"
                    st.session_state["wp31_quiz"] = _new_quiz_state(mode_val, subj_lbl, q_df, feedback=bool(instant_fb), blank_pen=bool(enforce_blank))
                    st.rerun()

    if quiz_active:
        with st.expander("Session Setup (collapsed during active test)", expanded=False):
            _render_setup()
    else:
        _render_setup()

    @st.fragment
    def _quiz_runner_fragment():
        qstate = st.session_state.get("wp31_quiz")
        if not qstate:
            st.info("Pick your subjects/mode above and click **Start Session**.")
            return

        qs = qstate["questions"]
        n_tot = len(qs)
        idx = int(qstate["q_idx"])
        cur = qs[idx]
        qid = str(cur["question_id"])

        elapsed = time.time() - float(qstate["start_ts"])
        timer_txt = f"Elapsed {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
        if qstate["mode"] == "FULL_150_MOCK":
            rem = max(0.0, 7200.0 - elapsed)
            timer_txt += f" | Remaining {int(rem // 60):02d}:{int(rem % 60):02d}"

        hdr_l, hdr_r = st.columns([3.0, 1.0])
        hdr_l.progress((idx + 1) / max(1, n_tot), text=f"Q {idx + 1}/{n_tot} | {timer_txt} | Answered {len(qstate['answers'])}/{n_tot}")
        with hdr_r:
            with st.popover("Palette"):
                p_cols = st.columns(5)
                for qi in range(n_tot):
                    q_k = str(qs[qi]["question_id"])
                    mark = "✅" if q_k in qstate["answers"] else ("🚩" if q_k in qstate["flagged"] else f"{qi+1}")
                    if p_cols[qi % 5].button(mark, key=f"pal_{qstate['session_id']}_{qi}"):
                        qstate["q_idx"] = qi
                        st.rerun(scope="fragment")

        with st.container(border=True):
            top_meta, top_bmk = st.columns([4.0, 1.0])
            wl_tag = " | `WATCHLIST`" if cur.get("is_distractor_watchlist") else ""
            top_meta.markdown(f"**[{cur['exam_cycle']} Q{cur['q_num']}]** `{cur['subject_id']}` / `{cur['unit_id'] or cur['eduteria_section']}`{wl_tag}")
            is_bmk = qid in qstate["bookmarked"]
            if top_bmk.button("Bookmarked" if is_bmk else "Bookmark", key=f"bmk_{qstate['session_id']}_{qid}"):
                if is_bmk:
                    qstate["bookmarked"].remove(qid)
                else:
                    qstate["bookmarked"].append(qid)
                store.upsert_vault_item(qid, bookmarked=(not is_bmk))
                st.rerun(scope="fragment")

            st.markdown(cur["stem_en"])
            if cur.get("stem_hi"):
                st.caption(cur["stem_hi"])

            # Option Strike-Through Elimination Mode
            st.caption("Elimination Strike-Through (cross out ruled-out options):")
            elim_set = set(qstate["eliminated"].get(qid, []))
            ec1, ec2, ec3, ec4 = st.columns(4)
            for opt_k, ecol in zip(["A", "B", "C", "D"], [ec1, ec2, ec3, ec4]):
                crossed = ecol.checkbox(f"Strike {opt_k}", value=(opt_k in elim_set), key=f"elim_{qstate['session_id']}_{qid}_{opt_k}")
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
                "Select Option",
                opt_keys,
                index=opt_keys.index(prev_ans) if prev_ans in opt_keys else None,
                format_func=_fmt_opt,
                key=f"opt_{qstate['session_id']}_{qid}",
                disabled=bool(qstate["submitted"]),
            )
            if sel_key is not None:
                qstate["answers"][qid] = sel_key

            conf_prev = qstate["confidences"].get(qid, "NONE")
            conf_val = st.segmented_control(
                "Confidence",
                ["NONE", "SURE", "FIFTY_FIFTY", "GUESS"],
                default=conf_prev,
                key=f"conf_{qstate['session_id']}_{qid}",
                disabled=bool(qstate["submitted"]),
            )
            if conf_val:
                qstate["confidences"][qid] = conf_val

            show_rev = bool(qstate["submitted"]) or (bool(qstate["feedback_mode"]) and qid in qstate["answers"])
            if show_rev:
                sel_cur = qstate["answers"].get(qid, "")
                out_lbl, delta_v = score_response(sel_cur, cur["correct_option"], qstate["enforce_blank"])
                fn = st.success if out_lbl == "CORRECT" else (st.info if out_lbl == "SKIPPED_E" else st.error)
                fn(f"Outcome: **{out_lbl}** ({delta_v:+.2f}) | Official: **{cur['correct_option']}** | Booklet: `{cur['booklet_refs']}`")
                if cur.get("explanation_text"):
                    st.caption(f"Explanation: {cur['explanation_text']}")

                rv1, rv2 = st.columns([1.0, 2.0])
                cur_err = qstate["error_tags"].get(qid, "NONE")
                new_err = rv1.selectbox(
                    "Error Tag",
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
                new_note = rv2.text_input("Personal Flash Note", value=cur_note, key=f"note_{qstate['session_id']}_{qid}")
                if new_note != cur_note:
                    qstate["notes"][qid] = new_note
                    store.upsert_vault_item(qid, personal_note=new_note)

        def _flush_time():
            dt_q = time.time() - float(qstate.get("q_enter_ts", time.time()))
            qstate["q_times"][qid] = qstate["q_times"].get(qid, 0.0) + max(0.0, dt_q)
            qstate["q_enter_ts"] = time.time()

        n1, n2, n3, n4 = st.columns(4)
        if n1.button("Previous", disabled=(idx == 0), key=f"prev_{qstate['session_id']}"):
            _flush_time()
            qstate["q_idx"] = max(0, idx - 1)
            st.rerun(scope="fragment")
        if n2.button("Next", disabled=(idx >= n_tot - 1), key=f"next_{qstate['session_id']}"):
            _flush_time()
            qstate["q_idx"] = min(n_tot - 1, idx + 1)
            st.rerun(scope="fragment")
        if n3.button("Unflag" if qid in qstate["flagged"] else "Flag", key=f"flg_{qstate['session_id']}"):
            if qid in qstate["flagged"]:
                qstate["flagged"].remove(qid)
            else:
                qstate["flagged"].append(qid)
            st.rerun(scope="fragment")
        if n4.button("Submit Session", type="primary", disabled=bool(qstate["submitted"]), key=f"sub_{qstate['session_id']}"):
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
