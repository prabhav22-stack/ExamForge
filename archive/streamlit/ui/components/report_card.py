"""
ui/components/report_card.py
WP38.4: Post-Test CBT Exam Scorecard, Subject-Wise Breakdown,
WP36 AI Micro-Debrief, and Filtered Solution Explorer.
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from backend.ai_coach import DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, GeminiCoach, resolve_gemini_api_key
from core.practice.attempt_store import NEG_PENALTY, AttemptStore, is_substantive_option_e, score_response
from core.practice.direct_classifier import DEFAULT_MODEL_PATH as DIRECT_CLF_MODEL_PATH
from core.practice.direct_classifier import HierarchicalDirectClassifier
from core.practice.taxonomy_ontology import get_ontology, get_valid_subtopics, get_valid_units
from ui.components.solution import preview_explanation, solution
from ui.labels import booklet_label, subject_label

# Late import to avoid a circular import (exam_runner imports this module).
def _fmt_stem(stem: str) -> str:
    from ui.components.exam_runner import format_question_stem_html

    return format_question_stem_html(stem)


def _preview_expl(text: str):
    return preview_explanation(text)

QUESTION_FORMAT_LABELS = {
    "NEGATIVE_STEM": "Negative Stem",
    "MATCH_LIST": "Match List",
    "CHRONOLOGY": "Chronology",
    "STATEMENT_EVAL": "Statement Eval",
    "ASSERTION_REASON": "Assertion-Reason",
    "NUMERICAL_ABILITY": "Numerical Ability",
}


def build_wp40_metadata_badges(cur: Dict[str, Any]) -> List[str]:
    """Return subtle WP40 HTML badge spans for question format, repeat concept, and 72nd verification."""
    badges: List[str] = []

    q_fmt = str(cur.get("question_format") or "").strip().upper()
    if q_fmt in QUESTION_FORMAT_LABELS:
        badges.append(f"<span class='ef-badge'>{html.escape(QUESTION_FORMAT_LABELS[q_fmt])}</span>")

    try:
        rep_cnt = int(cur.get("repeat_cycle_count") or 0)
    except (TypeError, ValueError):
        rep_cnt = 0
    if rep_cnt > 1:
        raw_cycles = cur.get("repeat_cycles")
        if isinstance(raw_cycles, (list, tuple)):
            rep_cycles = ", ".join(str(c).strip() for c in raw_cycles if str(c).strip())
        else:
            rep_cycles = str(raw_cycles or "").strip()
        tooltip = f"Tested {rep_cnt}x: {rep_cycles}" if rep_cycles else f"Tested {rep_cnt}x"
        badges.append(
            f"<span class='ef-badge' title='{html.escape(tooltip, quote=True)}'>Repeat Concept ({rep_cnt}x)</span>"
        )

    wp40_stat = str(cur.get("wp40_verified_status") or "").strip().upper()
    if cur.get("is_72nd_ca_counterpart") and wp40_stat in ("VERIFIED_PASS", "VERIFIED_FIXED"):
        badges.append("<span class='ef-badge ef-badge-success'>72nd Verified</span>")

    return badges


@st.cache_resource(show_spinner=False)
def _load_direct_classifier_cached() -> Optional[HierarchicalDirectClassifier]:
    """Safely load Direct Classifier v2 from disk if present; never raises if missing."""
    if not DIRECT_CLF_MODEL_PATH.exists():
        return None
    try:
        return HierarchicalDirectClassifier.load(DIRECT_CLF_MODEL_PATH)
    except Exception:
        return None


def render_fix_classification_popover(
    cur: Dict[str, Any],
    qstate: Dict[str, Any],
    store: AttemptStore,
    key_prefix: str,
    rerun_fragment: bool = False,
) -> None:
    """Render compact inline popover to override Subject -> Unit -> Subtopic classification."""
    qid = str(cur.get("question_id") or "")
    if not qid:
        return

    with st.popover("Fix Classification"):
        ont = get_ontology()
        subjects = ont.all_subjects()
        if not subjects:
            st.warning("Taxonomy registry unavailable.")
            return

        cur_subj = str(cur.get("subject_id") or "")
        subj_idx = subjects.index(cur_subj) if cur_subj in subjects else 0
        sel_subj = st.selectbox(
            "Subject",
            subjects,
            index=subj_idx,
            key=f"{key_prefix}_subj_{qid}",
        )

        units = get_valid_units(sel_subj)
        cur_unit = str(cur.get("unit_id") or "")
        unit_idx = units.index(cur_unit) if cur_unit in units else 0
        sel_unit = st.selectbox(
            "Unit",
            units,
            index=unit_idx if units else None,
            key=f"{key_prefix}_unit_{qid}",
        )

        subtopics = get_valid_subtopics(sel_unit) if sel_unit else []
        cur_sub = str(cur.get("subtopic_id") or "")
        sub_idx = subtopics.index(cur_sub) if cur_sub in subtopics else 0
        sel_sub = st.selectbox(
            "Subtopic",
            subtopics,
            index=sub_idx if subtopics else None,
            key=f"{key_prefix}_sub_{qid}",
        )

        # Optional Direct Classifier top-2 suggestion preview
        clf = _load_direct_classifier_cached()
        if clf is not None:
            try:
                opts_text = " ".join(
                    str(cur.get(c) or "").strip()
                    for c in ("option_a", "option_b", "option_c", "option_d", "option_e")
                    if str(cur.get(c) or "").strip()
                )
                pred = clf.predict_with_routing(
                    question_id=qid,
                    stem_text=str(cur.get("stem_en") or ""),
                    options_text=opts_text,
                    existing_subject_id=cur_subj,
                    existing_unit_id=cur_unit,
                    existing_subtopic_id=cur_sub,
                )
                top2_str = f" · #2 `{pred.top2_unit_id}` ({pred.top2_unit_prob:.0%})" if pred.top2_unit_id else ""
                st.caption(
                    f"ML Suggest: #1 `{pred.subject_id}` → `{pred.unit_id}` ({pred.unit_prob:.0%}){top2_str}"
                )
            except Exception:
                pass

        note_val = st.text_input(
            "Override note (optional)",
            value="",
            placeholder="Reason for reclassification...",
            key=f"{key_prefix}_note_{qid}",
        )

        if st.button("Save Override", type="primary", key=f"{key_prefix}_save_{qid}", width="stretch"):
            if sel_subj and sel_unit and sel_sub:
                store.save_classification_override(
                    question_id=qid,
                    subject_id=sel_subj,
                    unit_id=sel_unit,
                    subtopic_id=sel_sub,
                    note=note_val.strip(),
                )
                cur["subject_id"] = sel_subj
                cur["unit_id"] = sel_unit
                cur["subtopic_id"] = sel_sub
                qstate.setdefault("classification_overrides", {})[qid] = {
                    "subject_id": sel_subj,
                    "unit_id": sel_unit,
                    "subtopic_id": sel_sub,
                    "note": note_val.strip(),
                }
                st.success(f"Saved: {sel_subj} / {sel_unit} / {sel_sub}")
                if rerun_fragment:
                    st.rerun()
                else:
                    st.rerun()

ERROR_TAG_LABELS = {
    "FACT_GAP": "Fact Gap",
    "CONCEPT_TRAP": "Concept Trap",
    "SILLY_MISTAKE": "Silly Mistake",
    "CA_MISS": "CA Miss",
}
LABEL_TO_ERR = {v: k for k, v in ERROR_TAG_LABELS.items()}


def response_label(item, pick):
    if not pick:
        return "Left blank"
    outcome, _ = score_response(pick, item["correct_option"], False,
                                option_e_is_substantive=is_substantive_option_e(item.get("option_e")))
    return {"CORRECT": "Correct", "WRONG": "Incorrect", "SKIPPED_E": "Explicitly skipped"}[outcome]


def filter_solution_indices(
    qs: List[Dict[str, Any]],
    qstate: Dict[str, Any],
    filter_name: str,
) -> List[int]:
    """Returns question indices matching the selected solution explorer filter."""
    flt = str(filter_name or "All").strip()
    marked_set = set(str(x) for x in (qstate.get("marked") or qstate.get("flagged") or []))
    answers = qstate.get("answers", {})
    enforce_blank = bool(qstate.get("enforce_blank", False))

    indices: List[int] = []
    for i, q in enumerate(qs):
        qid = str(q["question_id"])
        sel = answers.get(qid, "")
        sub_e = is_substantive_option_e(q.get("option_e", ""))
        outcome, _ = score_response(sel, q["correct_option"], enforce_blank, option_e_is_substantive=sub_e)
        if flt == "All":
            indices.append(i)
        elif flt in {"Wrong", "Lost marks"} and outcome in {"WRONG", "BLANK_PENALTY"}:
            indices.append(i)
        elif flt == "Correct" and outcome == "CORRECT":
            indices.append(i)
        elif flt == "Incorrect" and outcome == "WRONG":
            indices.append(i)
        elif flt == "Left blank" and not sel:
            indices.append(i)
        elif flt in {"Skipped", "Explicitly skipped"} and sel and outcome == "SKIPPED_E":
            indices.append(i)
        elif flt == "Marked" and qid in marked_set:
            indices.append(i)
    return indices


def build_subject_breakdown_df(qs: List[Dict[str, Any]], qstate: Dict[str, Any]) -> pd.DataFrame:
    """Computes a per-subject scorecard DataFrame from submitted session state."""
    answers = qstate.get("answers", {})
    enforce_blank = bool(qstate.get("enforce_blank", False))
    buckets: Dict[str, Dict[str, Any]] = {}

    for q in qs:
        sid = str(q.get("subject_id") or "GENERAL")
        qid = str(q["question_id"])
        sel = answers.get(qid, "")
        sub_e = is_substantive_option_e(q.get("option_e", ""))
        outcome, delta = score_response(sel, q["correct_option"], enforce_blank, option_e_is_substantive=sub_e)

        row = buckets.setdefault(
            sid,
            {"Subject": sid, "Total": 0, "Correct": 0, "Wrong": 0, "Left blank": 0, "Skipped": 0, "Net": 0.0},
        )
        row["Total"] += 1
        if outcome == "CORRECT":
            row["Correct"] += 1
        elif not sel:
            row["Left blank"] += 1
        elif outcome == "WRONG":
            row["Wrong"] += 1
        else:
            row["Skipped"] += 1
        row["Net"] += float(delta)

    out_rows = []
    for row in buckets.values():
        att = row["Correct"] + row["Wrong"]
        row["Accuracy %"] = round(100.0 * row["Correct"] / att, 1) if att > 0 else 0.0
        row["Net"] = round(row["Net"], 2)
        out_rows.append(row)

    df = pd.DataFrame(out_rows)
    if not df.empty:
        df = df.sort_values(["Total", "Net"], ascending=[False, False]).reset_index(drop=True)
    return df


def render_report_card(
    qstate: Dict[str, Any],
    store: AttemptStore,
    master: Dict[str, Any],
) -> None:
    """Renders the post-submission CBT scorecard, AI Micro-Debrief, and filtered Solution Explorer."""
    qs = qstate["questions"]
    sm = qstate.get("summary") or {}
    sid_sess = str(qstate.get("session_id", ""))
    elapsed_s = float(qstate.get("final_elapsed_sec", 0.0))
    n_tot = max(1, int(sm.get("total_questions", len(qs))))
    cor = int(sm.get("correct", 0))
    wrg = int(sm.get("wrong", 0))
    skp = int(sm.get("skipped_e", 0))
    blk = int(sm.get("blank_penalized", 0))
    att = int(sm.get("attempted", cor + wrg))
    net = float(sm.get("net_score", 0.0))
    scaled = float(sm.get("scaled_150_score", 0.0))
    acc_pct = (100.0 * cor / att) if att > 0 else 0.0
    bleed = round((wrg + blk) * NEG_PENALTY, 2)
    avg_sec = elapsed_s / n_tot

    h_left, h_right = st.columns([3.0, 1.3], vertical_alignment="center")
    h_left.subheader("Session results")
    h_left.caption(f"{n_tot} questions · {int(elapsed_s // 60)} min {int(elapsed_s % 60)} sec")

    if h_right.button("Start Another Test", type="primary", width="stretch", key=f"rc_new_{sid_sess}"):
        st.session_state.pop("wp31_quiz", None)
        st.session_state.pop("active_session", None)
        st.rerun()

    # 5 Hero KPI Cards
    with st.container(key="result_metrics"):
        m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Net Score", f"{net:.2f} / {n_tot}", delta=f"{cor} correct")
    if qstate["mode"] in {"FULL_MOCK", "FULL_150_MOCK", "RECONSTRUCTED_MOCK"}:
        m2.metric("Scaled to 150",f"{scaled:.2f}")
    else:
        m2.metric("Answered", f"{att} / {n_tot}")
    m3.metric("Accuracy", f"{acc_pct:.1f}%", delta=f"{att} attempted")
    blanks = sum(not qstate["answers"].get(str(q["question_id"])) for q in qs)
    explicit = len(filter_solution_indices(qs, qstate, "Explicitly skipped"))
    m4.metric("Incorrect / Explicitly skipped", f"{wrg} / {explicit}", delta=f"{blanks} left blank", delta_color="off")
    m5.metric("Penalty marks", f"−{bleed:.2f}" if bleed else "0.00", delta=f"{avg_sec:.1f}s / Q")
    if wrg or blk:
        penalties = []
        if wrg:
            penalties.append(f"Incorrect answers −{wrg * NEG_PENALTY:.2f}")
        if blk:
            penalties.append(f"Penalized blanks −{blk * NEG_PENALTY:.2f}")
        st.caption(" · ".join(penalties))

    first_picks = qstate.get("first_answers", {})
    if first_picks:
        improved = worsened = same_score = 0
        for question in qs:
            question_id = str(question["question_id"])
            first = first_picks.get(question_id)
            final = qstate["answers"].get(question_id, "")
            if first is None or first == final:
                continue
            scoring = {
                "enforce_blank_penalty": qstate.get("enforce_blank", False),
                "option_e_is_substantive": is_substantive_option_e(question.get("option_e", "")),
            }
            _, before = score_response(first, question["correct_option"], **scoring)
            _, after = score_response(final, question["correct_option"], **scoring)
            improved += int(after > before)
            worsened += int(after < before)
            same_score += int(after == before)
        if improved or worsened or same_score:
            st.caption(f"First to final response · {improved} improved · {worsened} lost marks · {same_score} kept the same score")

    c_tbl, c_ai = st.columns([1.45, 1.0], gap="large")
    with c_tbl:
        with st.container(border=True):
            st.markdown("**Subject-Wise Breakdown**")
            bdf = build_subject_breakdown_df(qs, qstate)
            if not bdf.empty:
                _disp = bdf[["Subject", "Total", "Correct", "Wrong", "Skipped", "Left blank", "Accuracy %", "Net"]].rename(columns={"Wrong": "Incorrect", "Skipped": "Explicitly skipped"})
                _disp["Subject"] = _disp["Subject"].map(lambda s: subject_label(s, master))
                st.dataframe(_disp, width="stretch", hide_index=True)

    with c_ai:
        with st.container(border=True):
            st.markdown("**Post-Session Debrief**")
            if resolve_gemini_api_key():
                if st.button("AI Micro-Debrief (Fast)", type="primary", key=f"rc_debrief_{sid_sess}", width="stretch"):
                    with st.spinner("Generating micro-debrief..."):
                        try:
                            coach = GeminiCoach(
                                deep_model=store.get_setting("ai_deep_model", DEFAULT_DEEP_MODEL),
                                fast_model=store.get_setting("ai_fast_model", DEFAULT_FAST_MODEL),
                                store=store,
                            )
                            att_df_now = store.load_attempts_df()
                            s_atts = att_df_now[att_df_now["session_id"] == sid_sess].to_dict(orient="records")
                            blk_map = {str(q["question_id"]): q for q in qs}
                            db = coach.debrief_session(sm, s_atts, blk_map)
                            st.session_state[f"debrief_res_{sid_sess}"] = db.model_dump()
                        except Exception as exc:
                            st.error(f"Debrief error: {exc}")
                db_res = st.session_state.get(f"debrief_res_{sid_sess}")
                if db_res:
                    st.info(
                        f"**{db_res['headline_verdict']}**\n\n"
                        f"- **Leak:** {db_res['biggest_leak']}\n"
                        f"- **Pacing/EV:** {db_res['pacing_and_guessing_note']}\n"
                        f"- **Next 15m:** {db_res['next_15min_action']}"
                    )
                else:
                    st.caption("Click **AI Micro-Debrief (Fast)** for a 15-second leak & pacing verdict.")
            else:
                st.caption("Add `GEMINI_API_KEY` in Settings or Streamlit Secrets to unlock AI Micro-Debrief.")

    st.divider()
    _explorer(qstate, store, master)


@st.fragment
def _explorer(qstate, store, master):
    sid_sess = qstate["session_id"]
    qs = qstate["questions"]
    st.subheader("Solution Explorer")

    flt_choice = (
        st.segmented_control(
            "Filter Questions",
            ["All", "Lost marks", "Incorrect", "Left blank", "Explicitly skipped", "Correct", "Marked"],
            default="All",
            key=f"rc_flt_{sid_sess}",
        )
        or "All"
    )
    matched_idx = filter_solution_indices(qs, qstate, flt_choice)
    if not matched_idx:
        st.info(f"No questions match the `{flt_choice}` filter.")
        return

    pos_key = f"rc_pos_{sid_sess}_{flt_choice}"
    cur_pos = int(st.session_state.get(pos_key, 0))
    if cur_pos >= len(matched_idx) or cur_pos < 0:
        cur_pos = 0
        st.session_state[pos_key] = 0

    st.caption(f"{cur_pos + 1} of {len(matched_idx)} · {flt_choice}")
    nav_l, nav_mid, nav_r = st.columns([1, 2.2, 1])
    def move(position):
        st.session_state[pos_key] = position

    nav_l.button("← Previous", disabled=cur_pos == 0, key=f"rc_prev_{sid_sess}",
                 on_click=move, args=(cur_pos - 1,), width="stretch")
    jump = f"rc_jump_{sid_sess}_{flt_choice}_{cur_pos}"
    def jump_to():
        move(st.session_state[jump])

    def preview(position):
        index = matched_idx[position]
        item = qs[index]
        pick = qstate["answers"].get(str(item["question_id"]), "")
        result = response_label(item, pick)
        return f"Q{index + 1} · {result} · {str(item['stem_en'])[:52]}"

    nav_mid.selectbox("Questions", range(len(matched_idx)), index=cur_pos,
                      format_func=preview, label_visibility="collapsed", key=jump, on_change=jump_to)
    if cur_pos + 1 < len(matched_idx):
        label = {"Left blank": "Next blank question", "All": "Next solution"}.get(flt_choice, "Next match")
        nav_r.button(label + " →", key=f"rc_next_{sid_sess}", on_click=move,
                     args=(cur_pos + 1,), width="stretch")
    elif nav_r.button("Retry these questions", disabled=bool(store.load_draft_session())):
        from ui.components.exam_runner import new_quiz_state
        retry = new_quiz_state("MISTAKE_REDRILL", "FILTERED", pd.DataFrame([qs[i] for i in matched_idx]))
        st.session_state["wp31_quiz"] = retry
        st.session_state["active_session"] = retry["session_id"]
        st.rerun()

    qi = matched_idx[cur_pos]
    cur = qs[qi]
    qid = str(cur["question_id"])
    sel = qstate["answers"].get(qid, "")
    sub_e = is_substantive_option_e(cur.get("option_e", ""))
    outcome, delta_v = score_response(
        sel, cur["correct_option"], qstate.get("enforce_blank", False), option_e_is_substantive=sub_e
    )
    time_s = float(qstate.get("q_times", {}).get(qid, 0.0))

    with st.container(border=True, key="solution_detail"):
        result = response_label(cur, sel)
        st.subheader(f"Question {qi + 1} of {len(qs)}")
        st.caption(f"{cur.get('exam_cycle', '')} · Paper Q{cur.get('q_num', qi+1)} · {subject_label(cur['subject_id'], master)}")
        from ui.components.exam_runner import stem_has_markdown_table

        if stem_has_markdown_table(cur["stem_en"]):
            st.markdown(str(cur["stem_en"]))
        else:
            st.html(f"<div class='ef-stem'>{_fmt_stem(str(cur['stem_en']))}</div>")

        cor_opt = str(cur["correct_option"]).strip().upper()
        opt_keys = ["A", "B", "C", "D", "E"] if sub_e else ["A", "B", "C", "D"]
        def choice(letter):
            return f"{letter} · {cur.get('option_' + letter.lower(), '')}"

        retrying = st.toggle("Try again with the solution hidden", key=f"blind_mode_{sid_sess}")
        if retrying:
            with st.form(f"blind_retry_{sid_sess}_{qid}"):
                pick = st.radio("Your retry answer", opt_keys, format_func=choice, index=None)
                checked = st.form_submit_button("Check retry")
            retry_key = f"blind_result_{sid_sess}_{qid}"
            if checked and pick is not None:
                st.session_state[retry_key] = pick
            picked = st.session_state.get(retry_key)
            if picked is None:
                return
            st.caption(f"Retry · {choice(picked)} · {'Correct' if picked == cor_opt else 'Incorrect'}")
            if st.button("Clear retry", key=f"clear_retry_{sid_sess}_{qid}"):
                st.session_state.pop(retry_key, None)
                st.rerun(scope="fragment")

        st.markdown(f"**{result}** · {delta_v:+.2f} marks")
        response = choice(sel) if sel in opt_keys else result
        st.html(f'<div class="ef-response"><div><small>Your response</small>'
                f'{html.escape(response)}</div><div><small>Keyed answer</small>'
                f'{html.escape(choice(cor_opt))}</div></div>')
        solution(cur, allow_practise=True, attempted_ids=set(qstate["answers"]))
        with st.expander(f"View all {len(opt_keys)} options", on_change="rerun",
                         key=f"review_options_{sid_sess}_{qid}") as options_panel:
            if options_panel.open:
                for letter in opt_keys:
                    st.write(choice(letter))
        with st.expander("Attempt details"):
            st.caption(f"Time spent · {time_s:.1f} seconds")
        if st.button("Save for revision", key=f"save_review_{sid_sess}_{qid}"):
            store.upsert_vault_item(qid, bookmarked=True)
            st.success("Added to Revision")
        with st.popover("Report a problem"):
            import json
            with st.form(f"problem_{sid_sess}_{qid}"):
                problem = st.selectbox("Problem", ["Garbled text", "Wrong key", "Conflicting explanation", "Missing figure or table"])
                field = st.selectbox("Affected field", ["Question", *opt_keys, "Answer key", "Explanation"])
                if st.form_submit_button("Save report"):
                    report = dict(question_id=qid, paper=cur.get("exam_cycle"), number=cur.get("q_num"),
                                  booklet="A" if cur.get("booklet_keys") else cur.get("booklet_set"),
                                  language=qstate.get("languages", {}).get(qid, "English"),
                                  order=qstate.get("option_orders", {}).get(qid, "ABCD") + ("E" if sub_e else ""), options=[choice(k) for k in opt_keys],
                                  field=field, problem=problem, key=cor_opt)
                    from datetime import datetime, timezone
                    from uuid import uuid4

                    report.update(issue_id=uuid4().hex, status="open",
                                  reported_at=datetime.now(timezone.utc).isoformat(),
                                  source=cur.get("ca_source_url") or cur.get("booklet_refs"),
                                  stem=cur.get("stem_en"))
                    store.set_setting(f"issue_{sid_sess}_{qid}_{field}_{report['issue_id']}",
                                      json.dumps(report, default=str))
                    st.success("Report recorded in your ledger")
        if not sel:
            reason_key = f"reason_{sid_sess}_{qid}"
            reasons = ["Ran out of time", "Couldn’t find the pattern", "Left for later"]
            old = store.get_setting(reason_key, "")
            reason = st.pills("Why left blank? (optional)", reasons, default=old or None, key=reason_key)
            if (reason or "") != old:
                store.set_setting(reason_key, reason or "")

        # Error Tag Pills & Personal Note
        n_col = st
        if outcome == "WRONG":
            e_col, n_col = st.columns([1.2, 2.0])
            cur_err = qstate.get("error_tags", {}).get(qid, "NONE")
            err_pick = e_col.pills(
                "Error Tag",
                list(ERROR_TAG_LABELS.values()),
                selection_mode="single",
                default=ERROR_TAG_LABELS.get(cur_err),
                key=f"rc_err_{sid_sess}_{qid}",
            )
            new_err = LABEL_TO_ERR.get(err_pick, "NONE") if err_pick else "NONE"
            if new_err != cur_err:
                qstate.setdefault("error_tags", {})[qid] = new_err
                store.update_attempt_error_tag(f"{sid_sess}_{qi:03d}", new_err)
                store.upsert_vault_item(qid, error_tag=new_err)

        cur_note = qstate.get("notes", {}).get(qid, "")
        new_note = n_col.text_area("Personal Flash Note", value=cur_note, key=f"rc_note_{sid_sess}_{qid}", height=68)
        if new_note != cur_note:
            qstate.setdefault("notes", {})[qid] = new_note
            store.upsert_vault_item(qid, personal_note=new_note)

        render_fix_classification_popover(cur, qstate, store, key_prefix=f"rc_fix_{sid_sess}", rerun_fragment=False)
