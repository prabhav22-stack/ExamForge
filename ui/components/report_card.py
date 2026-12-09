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
from ui.labels import booklet_label, subject_label

# Late import to avoid a circular import (exam_runner imports this module).
def _fmt_stem(stem: str) -> str:
    from ui.components.exam_runner import format_question_stem_html

    return format_question_stem_html(stem)


def _preview_expl(text: str):
    from ui.components.exam_runner import preview_explanation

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
                    st.rerun(scope="fragment")
                else:
                    st.rerun()

ERROR_TAG_LABELS = {
    "FACT_GAP": "Fact Gap",
    "CONCEPT_TRAP": "Concept Trap",
    "SILLY_MISTAKE": "Silly Mistake",
    "CA_MISS": "CA Miss",
}
LABEL_TO_ERR = {v: k for k, v in ERROR_TAG_LABELS.items()}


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
        elif flt == "Wrong" and outcome in {"WRONG", "BLANK_PENALTY"}:
            indices.append(i)
        elif flt == "Correct" and outcome == "CORRECT":
            indices.append(i)
        elif flt == "Skipped" and outcome == "SKIPPED_E":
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
            {"Subject": sid, "Total": 0, "Correct": 0, "Wrong": 0, "Skipped": 0, "Net": 0.0},
        )
        row["Total"] += 1
        if outcome == "CORRECT":
            row["Correct"] += 1
        elif outcome in {"WRONG", "BLANK_PENALTY"}:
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

    cutoffs = (master or {}).get("wp18_mckp_30day_plan", {}).get("cutoff_thresholds", {})
    ur_71 = float(cutoffs.get("ur_71st", 88.0))
    ur_peak = float(cutoffs.get("ur_post68_peak", 91.67))

    # Top Scorecard Header
    h_left, h_right = st.columns([3.0, 1.3], vertical_alignment="center")
    dur_lbl = f"{int(elapsed_s // 60):02d}:{int(elapsed_s % 60):02d}"
    h_left.markdown(
        f"### Exam Scorecard — `{qstate.get('mode', '')}`\n"
        f"Session `{sid_sess}` · Duration `{dur_lbl}` · Scope `{qstate.get('subject_filter', 'ALL')}`"
    )
    if h_right.button("Start Another Test", type="primary", width="stretch", key=f"rc_new_{sid_sess}"):
        st.session_state.pop("wp31_quiz", None)
        st.session_state.pop("active_session", None)
        st.rerun()

    # 5 Hero KPI Cards
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Net Score", f"{net:.2f} / {n_tot}", delta=f"{cor} correct")
    m2.metric(
        "Scaled-150 Score",
        f"{scaled:.2f}",
        delta=f"{scaled - ur_71:+.2f} vs {ur_71:.1f} UR (Peak {ur_peak:.2f})",
    )
    m3.metric("Accuracy", f"{acc_pct:.1f}%", delta=f"{att} attempted")
    m4.metric("Wrong / Skipped", f"{wrg} / {skp}", delta=f"{blk} blank" if blk else "0 blanks")
    m5.metric("-1/3 Bleed & Pace", f"-{bleed:.2f}", delta=f"{avg_sec:.1f}s / Q")

    c_tbl, c_ai = st.columns([1.45, 1.0], gap="large")
    with c_tbl:
        with st.container(border=True):
            st.markdown("**Subject-Wise Breakdown**")
            bdf = build_subject_breakdown_df(qs, qstate)
            if not bdf.empty:
                _disp = bdf[["Subject", "Total", "Correct", "Wrong", "Skipped", "Accuracy %", "Net"]].copy()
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
    st.markdown("#### Solution Explorer")

    flt_choice = (
        st.segmented_control(
            "Filter Questions",
            ["All", "Wrong", "Correct", "Skipped", "Marked"],
            default="All",
            key=f"rc_flt_{sid_sess}",
        )
        or "All"
    )
    matched_idx = filter_solution_indices(qs, qstate, flt_choice)
    if not matched_idx:
        st.info(f"No questions match the `{flt_choice}` filter.")
        return

    pos_key = f"rc_pos_{sid_sess}"
    cur_pos = int(st.session_state.get(pos_key, 0))
    if cur_pos >= len(matched_idx) or cur_pos < 0:
        cur_pos = 0
        st.session_state[pos_key] = 0

    nav_l, nav_mid, nav_r = st.columns([1.0, 2.2, 1.0], vertical_alignment="center")
    if nav_l.button("← Prev Solution", disabled=(cur_pos == 0), key=f"rc_prev_{sid_sess}", width="stretch"):
        st.session_state[pos_key] = max(0, cur_pos - 1)
        st.rerun(scope="fragment")
    picked_pos = nav_mid.selectbox(
        "Jump to question",
        options=list(range(len(matched_idx))),
        index=cur_pos,
        format_func=lambda p: f"Q{matched_idx[p] + 1}/{len(qs)} — {qs[matched_idx[p]]['question_id']} ({qs[matched_idx[p]]['subject_id']})",
        label_visibility="collapsed",
        key=f"rc_jump_{sid_sess}_{flt_choice}",
    )
    if picked_pos != cur_pos:
        st.session_state[pos_key] = int(picked_pos)
        st.rerun(scope="fragment")
    if nav_r.button("Next Solution →", disabled=(cur_pos >= len(matched_idx) - 1), key=f"rc_next_{sid_sess}", width="stretch"):
        st.session_state[pos_key] = min(len(matched_idx) - 1, cur_pos + 1)
        st.rerun(scope="fragment")

    qi = matched_idx[st.session_state[pos_key]]
    cur = qs[qi]
    qid = str(cur["question_id"])
    sel = qstate["answers"].get(qid, "")
    sub_e = is_substantive_option_e(cur.get("option_e", ""))
    outcome, delta_v = score_response(
        sel, cur["correct_option"], qstate.get("enforce_blank", False), option_e_is_substantive=sub_e
    )
    time_s = float(qstate.get("q_times", {}).get(qid, 0.0))

    with st.container(border=True):
        verdict_badge = "ef-badge-success" if outcome == "CORRECT" else ("ef-badge-warn" if outcome == "SKIPPED_E" else "ef-badge-danger")
        meta_badges = "".join(build_wp40_metadata_badges(cur))
        st.html(
            "<div class='ef-badge-row'>"
            f"<span class='ef-badge ef-badge-accent'>Q {qi + 1}/{len(qs)}</span>"
            f"<span class='ef-badge {verdict_badge}'>{html.escape(outcome)} ({delta_v:+.2f})</span>"
            f"<span class='ef-badge'>{html.escape(str(cur.get('exam_cycle', '')))} BPSC</span>"
            f"<span class='ef-badge'>{html.escape(str(cur.get('subject_id', '')))}</span>"
            f"<span class='ef-badge ef-mono'>{time_s:.1f}s</span>"
            f"{meta_badges}"
            "</div>"
        )
        st.html(f"<div class='ef-stem'>{_fmt_stem(str(cur['stem_en']))}</div>")

        cor_opt = str(cur["correct_option"]).strip().upper()
        opt_keys = ["A", "B", "C", "D", "E"] if sub_e else ["A", "B", "C", "D"]
        for ok in opt_keys:
            txt = str(cur.get(f"option_{ok.lower()}", ""))
            tag_str = ""
            if ok == cor_opt and ok == sel:
                tag_str = " [Your Pick · Correct]"
                cls_tag = "opt_cor"
            elif ok == cor_opt:
                tag_str = " [Official Answer]"
                cls_tag = "opt_cor"
            elif ok == sel:
                tag_str = " [Your Pick · Wrong]"
                cls_tag = "opt_wrg"
            else:
                cls_tag = "opt_idle"

            with st.container(key=f"opt_row_{cls_tag}_rc_{sid_sess}_{qid}_{ok}"):
                st.button(f"{ok}. {txt}{tag_str}", disabled=True, key=f"rc_opt_{sid_sess}_{qid}_{ok}", width="stretch")

        st.caption(
            f"Your Pick: **{sel or 'BLANK'}** | Official: **{cor_opt}** | "
            f"WP22 Booklet: `{cur.get('booklet_refs', 'EXTERNAL_PREP')}`"
        )
        if cur.get("explanation_text"):
            _prev, _trunc = _preview_expl(str(cur["explanation_text"]))
            st.info(f"**Explanation:** {_prev}")
            if _trunc:
                with st.expander("Show full explanation"):
                    st.write(str(cur["explanation_text"]))

        # Error Tag Pills & Personal Note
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
