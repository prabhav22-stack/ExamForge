"""
ui/components/exam_runner.py
WP38.4: Authentic CBT Exam Focus Runner with Sticky Exam Topbar,
Pause & Submit @st.dialog Modals, Formatted Stem Card, Tactile Option Cards
with Strike-Through & Deselect, 5-State Question Palette, and Safe Keyboard Shortcuts.
"""

from __future__ import annotations

from collections import Counter
import html
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from backend.ai_coach import DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, GeminiCoach, resolve_gemini_api_key
from core.practice.analytics import _cycle_num
from core.practice.attempt_store import AttemptStore, is_substantive_option_e, score_response, sync_to_mock_logs
from ui.components.interactive_exam import exam_controls
from ui.components.report_card import (
    ERROR_TAG_LABELS,
    LABEL_TO_ERR,
    render_fix_classification_popover,
    render_report_card,
)
from ui.components.solution import preview_explanation, solution  # preview_explanation re-exported for tests/callers
from ui.labels import GLOSSARY, booklet_label, cycle_label, subject_label, unit_label

MODE_TITLES = {
    "DAILY_SUBJECT_DRILL": "Subject Sprint",
    "SAME_DAY_TWO_SUBJECT": "Same-Day 2-Subject Check",
    "DAILY_MIXED_CAPSULE": "Evening Mixed Capsule",
    "CA_PATTERN_LAB": "72nd CA Pattern Lab",
    "FULL_150_MOCK": "Past paper",
    "RECONSTRUCTED_MOCK": "Reconstructed mock",
    "QB_PRACTICE": "QB Practice",
    "MISTAKE_REDRILL": "Mistake Vault Re-Drill",
    "WEAK_UNIT_SNIPER": "Weak-Unit Sniper",
    "DISTRACTOR_WATCHLIST": "Distractor Watchlist",
}

CONF_LABELS = {"SURE": "Sure", "FIFTY_FIFTY": "50-50", "GUESS": "Guess"}
LABEL_TO_CONF = {v: k for k, v in CONF_LABELS.items()}

PALETTE_CODE_MAP = {
    "SKIPPED": "skip",
    "NOT_VISITED": "nv",
    "UNANSWERED": "unans",
    "ANSWERED": "ans",
    "MARKED": "mrk",
    "ANSWERED_MARKED": "ansmrk",
}


def new_quiz_state(
    mode: str,
    subject_filter: str,
    q_df: pd.DataFrame,
    feedback: bool = True,
    blank_pen: bool = False,
) -> Dict[str, Any]:
    """Initializes an isolated CBT exam session state dict."""
    records = q_df.to_dict(orient="records")
    first_qid = [str(records[0]["question_id"])] if records else []
    now_ts = time.time()
    return {
        "session_id": f"SES_{uuid.uuid4().hex[:10]}",
        "mode": mode,
        "subject_filter": subject_filter,
        "feedback_mode": feedback,
        "enforce_blank": blank_pen,
        "questions": records,
        "option_orders": {str(r["question_id"]): r["option_order"] for r in records
                          if isinstance(r.get("option_order"), str)},
        "q_idx": 0,
        "visited": first_qid,
        "answers": {},
        "confidences": {},
        "error_tags": {},
        "notes": {},
        "ca_notes": {},
        "eliminated": {},
        "checked": [],
        "marked": [],
        "flagged": [],
        "bookmarked": [],
        "q_times": {},
        "start_ts": now_ts,
        "q_enter_ts": now_ts,
        "paused": False,
        "paused_accum_sec": 0.0,
        "pause_started_ts": None,
        "submitted": False,
        "summary": None,
    }


def _question_state(answer, option_e, is_marked, is_visited):
    ans = str(answer or "").strip()
    if ans in {"SKIP", "UNATTEMPTED"} or (ans == "E" and not is_substantive_option_e(option_e)):
        return "SKIPPED"
    is_answered = bool(ans)
    if is_answered and is_marked:
        return "ANSWERED_MARKED"
    if is_marked:
        return "MARKED"
    if is_answered:
        return "ANSWERED"
    if is_visited:
        return "UNANSWERED"
    return "NOT_VISITED"


def _palette_states(questions, qstate):
    marked = set(map(str, qstate.get("marked") or qstate.get("flagged") or []))
    visited = set(map(str, qstate.get("visited") or []))
    answers = qstate.get("answers", {})
    for question in questions:
        qid = str(question["question_id"])
        yield _question_state(answers.get(qid), question.get("option_e"), qid in marked, qid in visited)


def resolve_palette_state(qid: str, qstate: Dict[str, Any]) -> str:
    question = next((q for q in qstate.get("questions", []) if str(q["question_id"]) == qid),
                    {"question_id": qid})
    return next(_palette_states([question], qstate))


def palette_state_counts(qs: List[Dict[str, Any]], qstate: Dict[str, Any]) -> Dict[str, int]:
    """Counts questions across all 5 palette states."""
    counts = dict.fromkeys(PALETTE_CODE_MAP, 0)
    for state in _palette_states(qs, qstate):
        counts[state] += 1
    return counts


def build_submit_summary_counts(qstate: Dict[str, Any]) -> Dict[str, int]:
    """Computes live submission summary counts for the Submit Confirmation Modal."""
    qs = qstate.get("questions", [])
    answers = qstate.get("answers", {})
    marked_set = set(str(x) for x in (qstate.get("marked") or qstate.get("flagged") or []))
    answered = 0
    skipped_0 = 0
    unanswered_blank = 0

    for q in qs:
        qid = str(q["question_id"])
        sel = str(answers.get(qid, "") or "").strip().upper()
        sub_e = is_substantive_option_e(q.get("option_e", ""))
        if sel in {"SKIP", "UNATTEMPTED"} or (sel == "E" and not sub_e):
            skipped_0 += 1
        elif sel in {"A", "B", "C", "D"} or (sel == "E" and sub_e):
            answered += 1
        else:
            unanswered_blank += 1

    return {
        "total": len(qs),
        "answered": answered,
        "skipped_0": skipped_0,
        "marked_for_review": len(marked_set),
        "unanswered_blank": unanswered_blank,
    }


def format_question_stem_html(stem: str) -> str:
    """
    Formats raw MCQ stems cleanly into escaped HTML, breaking numbered statements
    (1., 2., 3. / (1), (2), (3)) and List-I / List-II blocks onto readable lines
    without mutating the underlying stem string.
    """
    raw = str(stem or "").strip()
    if not raw:
        return ""

    # Detect List-I / List-II match stems or >=2 numbered statement markers
    has_list = bool(re.search(r"\bList\s*[-–—]?\s*(?:I|1)\b", raw, re.IGNORECASE) and re.search(r"\bList\s*[-–—]?\s*(?:II|2)\b", raw, re.IGNORECASE))
    num_markers = re.findall(r"(?:^|\s)(?:\(\d+\)|\d+\.|[ivx]+\.)\s+", raw, re.IGNORECASE)

    if re.search(r"(?i)assertion.*reason", raw, re.S):
        lines = re.split(r"(?i)\s+(?=(?:assertion|reason)\s*[:(])", raw)
    elif has_list:
        formatted = re.sub(r"\s+(List\s*[-–—]?\s*(?:I|II|1|2)\b)", r"\n\1", raw, flags=re.IGNORECASE)
        formatted = re.sub(r"\s+([A-Da-d]\.\s+)", r"\n\1", formatted)
        formatted = re.sub(r"\s+(\(\d+\)\s+|\d+\.\s+)", r"\n\1", formatted)
        lines = [ln.strip() for ln in formatted.splitlines() if ln.strip()]
    elif len(num_markers) >= 2:
        formatted = re.sub(r"\s+(\(\d+\)\s+|\d+\.\s+)", r"\n\1", raw)
        formatted = re.sub(r"\s+(Select\s+the\s+correct|Which\s+of\s+the\s+(?:above|statements)|Codes?:)", r"\n\1", formatted, flags=re.IGNORECASE)
        lines = [ln.strip() for ln in formatted.splitlines() if ln.strip()]
    else:
        return f"<p>{html.escape(raw)}</p>"

    html_parts: List[str] = []
    for i, ln in enumerate(lines):
        esc = html.escape(ln)
        if i > 0 and re.match(r"^(?:\(\d+\)|\d+\.|[A-Da-d]\.|List\s*[-–—]?\s*(?:I|II|1|2))", ln, re.IGNORECASE):
            html_parts.append(f"<div class='ef-stem-sub'>{esc}</div>")
        else:
            html_parts.append(f"<p>{esc}</p>")
    return "".join(html_parts)


def stem_has_markdown_table(stem: Any) -> bool:
    """True when the stem carries a Markdown pipe table (WP43 reconstructed
    List-I/List-II stems) — those must render via st.markdown, not escaped HTML."""
    lines = str(stem or "").splitlines()
    for i, ln in enumerate(lines[:-1]):
        nxt = lines[i + 1].strip()
        if "|" in ln and "-" in nxt and re.fullmatch(r"[\s|:\-]+", nxt):
            return True
    return False


def compute_timer_status(qstate: Dict[str, Any], now_ts: Optional[float] = None) -> Dict[str, Any]:
    """Computes pause-aware elapsed/remaining time and urgency level for the exam topbar."""
    now = time.time() if now_ts is None else float(now_ts)
    if qstate.get("submitted") and qstate.get("summary"):
        elapsed_s = float(qstate.get("final_elapsed_sec", 0.0))
    else:
        accum_pause = float(qstate.get("paused_accum_sec", 0.0))
        cur_pause = (now - float(qstate["pause_started_ts"])) if (qstate.get("paused") and qstate.get("pause_started_ts")) else 0.0
        elapsed_s = max(0.0, now - float(qstate.get("start_ts", now)) - accum_pause - cur_pause)

    t_str = f"{int(elapsed_s // 60):02d}:{int(elapsed_s % 60):02d}"
    mode = str(qstate.get("mode", ""))
    n_tot = max(1, len(qstate.get("questions", [])))
    budget_sec: Optional[float] = None
    if mode in {"FULL_150_MOCK", "RECONSTRUCTED_MOCK"}:
        budget_sec = 48.0 * n_tot
    elif mode == "DAILY_MIXED_CAPSULE" and not qstate.get("feedback_mode", True):
        budget_sec = float(max(600, n_tot * 48))

    tier = "normal"
    display = t_str
    if budget_sec is not None:
        rem_s = max(0.0, budget_sec - elapsed_s)
        frac = rem_s / max(1.0, budget_sec)
        if frac < 0.05:
            tier = "crit"
        elif frac < 0.20:
            tier = "warn"
        display = f"{int(rem_s // 60):02d}:{int(rem_s % 60):02d} left" if rem_s else "Time up"

    return {"elapsed_sec": elapsed_s, "budget_sec": budget_sec, "display": display, "tier": tier}


def inject_keyboard_shortcuts() -> None:
    """
    Silent CBT keyboard listener:
      1-4 / A-D -> Select Option A-D
      5 / E     -> Select Option E / Skip
      M         -> Toggle Mark for Review
      ArrowLeft -> Previous Question
      ArrowRight / Enter -> Save & Next (or Next)
    Automatically ignores keystrokes when focus is inside input/textarea/select/contentEditable
    or when no CBT Exam Stage (`.ef-cbt-stage-marker`) is active on the page.
    """
    st.html(
        """
        <script>
        (function() {
            if (window.__efCbtKeyBound) return;
            window.__efCbtKeyBound = true;
            document.addEventListener('keydown', function(e) {
                if (!document.querySelector('.ef-cbt-stage-marker')) return;
                const tgt = e.target;
                const tag = (tgt && tgt.tagName) ? tgt.tagName.toLowerCase() : '';
                if (tag === 'input' || tag === 'textarea' || tag === 'select' || (tgt && tgt.isContentEditable)) return;
                if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || document.querySelector('[role="dialog"]')) return;
                if (e.key === 'Enter' && tag === 'button') return;
                if (!document.querySelector('.ef-keys-on')) return;

                const k = (e.key || '').toLowerCase();
                const btns = Array.from(document.querySelectorAll('button'));
                const optMap = {'1': 'A.', 'a': 'A.', '2': 'B.', 'b': 'B.', '3': 'C.', 'c': 'C.', '4': 'D.', 'd': 'D.', '5': 'E.', 'e': 'E.'};

                if (k in optMap) {
                    const pfx = optMap[k];
                    let target = document.querySelector('[data-ef-pick="' + pfx[0] + '"]') || btns.find(b => b.innerText && b.innerText.trim().startsWith(pfx));
                    if (!target && pfx === 'E.') {
                        target = btns.find(b => b.innerText && b.innerText.trim().startsWith('Skip / Leave Unattempted'));
                    }
                    if (target && !target.disabled) {
                        e.preventDefault();
                        target.click();
                    }
                } else if (k === 'm') {
                    const mrk = document.querySelector('.st-key-exam_actions [class*="st-key-mrk_"] button');
                    if (mrk && !mrk.disabled) {
                        e.preventDefault();
                        mrk.click();
                    }
                } else if (e.key === 'ArrowLeft') {
                    const prv = btns.find(b => b.innerText && b.innerText.trim().startsWith('← Prev'));
                    if (prv && !prv.disabled) {
                        e.preventDefault();
                        prv.click();
                    }
                } else if (e.key === 'ArrowRight' || k === 'enter') {
                    const nxt = btns.find(b => b.innerText && (b.innerText.trim().startsWith('Save & Next') || b.innerText.trim().startsWith('Next')));
                    if (nxt && !nxt.disabled) {
                        e.preventDefault();
                        nxt.click();
                    }
                }
            });
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def inject_exam_safety_js() -> None:
    """Warn before a refresh/navigation loses an unfinished test.

    Draft autosave (AttemptStore.save_draft_session) is the real safety net;
    this only prevents accidental loss. The top app navigation is also
    hidden while an exam is live so a stray tap can't abandon a 150-Q mock —
    Pause (with Discard) and Finish remain in the exam topbar.
    """
    st.html(
        """
        <script>
        (function() {
            if (window.__efExamSafetyBound) return;
            window.__efExamSafetyBound = true;
            window.addEventListener('beforeunload', function(e) {
                if (document.querySelector('.ef-cbt-stage-marker')) {
                    e.preventDefault();
                    e.returnValue = 'Your unfinished test is autosaved as a draft and can be resumed.';
                }
            });
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def render_exam_runner(
    store: AttemptStore,
    master: Dict[str, Any],
    mock_logs_path: Path,
    default_pal_exp: bool = True,
) -> None:
    """Renders the full CBT exam workspace and post-test report card inside @st.fragment."""

    @st.fragment
    def _runner_fragment() -> None:
        qstate = st.session_state.get("wp31_quiz")
        if not qstate:
            return

        if qstate.get("submitted"):
            if qstate.get("log_warning"):
                st.warning(qstate["log_warning"])
            render_report_card(qstate, store, master)
            return

        if store.get_setting("shortcuts", "1") == "1":
            inject_keyboard_shortcuts()
            st.html("<span class=ef-keys-on hidden></span>")
        inject_exam_safety_js()
        st.html("<span class='ef-cbt-stage-marker' style='display:none'></span>")

        # Resuming a restored draft: freeze the clock while the app was closed.
        _away_since = qstate.pop("draft_saved_ts", None)
        if _away_since:
            qstate.pop("focus_question", None)
        if _away_since and not qstate.get("paused"):
            _away = max(0.0, time.time() - float(_away_since))
            if _away > 1.0:
                qstate["start_ts"] = float(qstate.get("start_ts", time.time())) + _away
                qstate["q_enter_ts"] = float(qstate.get("q_enter_ts", time.time())) + _away

        qs = qstate["questions"]
        n_tot = len(qs)
        idx = int(qstate["q_idx"])
        cur = qs[idx]
        qid = str(cur["question_id"])
        sid_sess = str(qstate["session_id"])
        sub_e = is_substantive_option_e(cur.get("option_e", ""))
        native_controls = store.get_setting("exam_controls", "interactive") == "native"

        context_key = f"_exam_context_{sid_sess}"
        last_idx, generation = st.session_state.get(context_key, (idx, 0))
        generation += int(last_idx != idx)
        st.session_state[context_key] = (idx, generation)
        context = f"{sid_sess}:{idx}:{qid}:{generation}"

        def still_current() -> bool:
            active = st.session_state.get("wp31_quiz")
            return (
                active is qstate and active["q_idx"] == idx
                and st.session_state.get(context_key) == (idx, generation)
                and not any(active.get(state) for state in ("paused", "reviewing", "submitted"))
            )

        # Mark current question as visited
        visited_list = qstate.setdefault("visited", [])
        if qid not in visited_list:
            visited_list.append(qid)

        # Draft autosave: persist whenever answers/navigation actually change,
        # so a tablet refresh or accidental close never loses a test.
        # IMPORTANT (latency): on the GitHub-backed store each save commits
        # the whole ledger via API (seconds). Rate-limit commits to at most
        # one per 15s of click activity; navigation/check/pause handlers set
        # _draft_force so leaving a question always persists immediately.
        _DRAFT_SYNC_INTERVAL_SEC = 15.0
        _sig = (sid_sess, idx, repr([qstate.get(k) for k in (
            "answers", "checked", "marked", "eliminated", "confidences", "recall", "notes", "bookmarked", "paused"
        )]))
        if st.session_state.get("_draft_sig") != _sig and hasattr(store, "save_draft_session"):
            _now = time.time()
            _force = bool(st.session_state.pop("_draft_force", False))
            _last_save = float(st.session_state.get("_draft_last_save_ts", 0.0) or 0.0)
            if _force or (_now - _last_save) >= _DRAFT_SYNC_INTERVAL_SEC:
                try:
                    _draft_copy = {k: v for k, v in qstate.items() if k not in {"summary", "focus_question"}}
                    _draft_copy["draft_saved_ts"] = _now
                    store.save_draft_session(_draft_copy)
                    st.session_state["_draft_failed"] = False
                    st.session_state["_draft_sig"] = _sig
                    st.session_state["_draft_last_save_ts"] = _now
                except Exception:
                    st.session_state["_draft_failed"] = True
                    st.warning("Autosave unavailable. Keep this session open until you submit.")

        def _flush_time() -> None:
            if qstate.get("paused"):
                return
            dt_q = time.time() - float(qstate.get("q_enter_ts", time.time()))
            qstate["q_times"][qid] = qstate["q_times"].get(qid, 0.0) + max(0.0, dt_q)
            qstate["q_enter_ts"] = time.time()

        def _force_draft_save() -> None:
            """Persist the draft now (navigation/check/pause), bypassing the
            15s autosave rate limit so no answer is lost on refresh."""
            st.session_state["_draft_force"] = True

        def _select_option(option: str) -> None:
            answers = qstate["answers"]
            if qstate["q_idx"] == idx and qid not in qstate.get("checked", []):
                qstate.setdefault("first_answers", {}).setdefault(qid, option)
                answers[qid] = option
                _force_draft_save()

        def _toggle_strike(option: str) -> None:
            eliminated = set(qstate["eliminated"].get(qid, []))
            eliminated.symmetric_difference_update([option])
            qstate["eliminated"][qid] = sorted(eliminated)

        def _go_to(index: int) -> None:
            _flush_time()
            _force_draft_save()
            qstate["q_idx"] = index
            qstate["focus_question"] = True

        def _commit_submission() -> None:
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
                    "attempt_id": f"{sid_sess}_{i_q:03d}",
                    "question_id": iqid,
                    "exam_cycle": qitem["exam_cycle"],
                    "subject_id": qitem["subject_id"],
                    "unit_id": qitem["unit_id"],
                    "subtopic_id": qitem["subtopic_id"],
                    "selected_option": isel,
                    "option_order": qstate.get("option_orders", {}).get(iqid, "ABCD"),
                    "recall": qstate.get("recall", {}).get(iqid, ""),
                    "correct_option": qitem["correct_option"],
                    "outcome": iout,
                    "confidence_tag": qstate["confidences"].get(iqid, "NONE"),
                    "error_tag": qstate["error_tags"].get(iqid, "NONE"),
                    "time_spent_sec": qstate["q_times"].get(iqid, 0.0),
                    "struck_options": list(qstate["eliminated"].get(iqid, [])),
                })

            t_stat = compute_timer_status(qstate)
            qstate["summary"] = store.save_session_attempts(
                session_id=sid_sess,
                mode=qstate["mode"],
                attempt_rows=att_rows,
                duration_sec=t_stat["elapsed_sec"],
                subject_filter=qstate.get("subject_filter", "ALL"),
                exclude_from_score_pace=(qstate["mode"] == "CA_PATTERN_LAB"),
            )
            try:
                sync_to_mock_logs(store, mock_logs_path)
            except OSError:
                qstate["log_warning"] = "Score saved. Refresh the mock log from Settings."
            qstate["final_elapsed_sec"] = t_stat["elapsed_sec"]
            qstate["submitted"] = True
            try:
                store.clear_draft_session()
            except Exception:
                pass
            st.session_state.pop("_draft_sig", None)
            st.session_state.pop("_draft_last_save_ts", None)
            st.session_state.pop("active_session", None)
            st.rerun()

        def _pause_screen() -> None:
            st.subheader("Session paused")
            st.info("Timer is paused and the active question is hidden. Take a breather and resume when ready.")
            def _resume() -> None:
                p_start = qstate.get("pause_started_ts")
                if p_start:
                    qstate["paused_accum_sec"] = float(qstate.get("paused_accum_sec", 0.0)) + max(0.0, time.time() - float(p_start))
                qstate["paused"] = False
                qstate["pause_started_ts"] = None
                qstate["q_enter_ts"] = time.time()

            st.button("Resume Test", type="primary", width="stretch", key=f"dlg_resume_{sid_sess}", on_click=_resume)
            st.caption(store.save_status() if hasattr(store, 'save_status') else 'Paused')
            if st.button("Discard unfinished test", key=f"dlg_discard_{sid_sess}", width="stretch"):
                try:
                    store.clear_draft_session()
                except Exception:
                    pass
                st.session_state.pop("_draft_sig", None)
                st.session_state.pop("_draft_last_save_ts", None)
                st.session_state.pop("wp31_quiz", None)
                st.session_state.pop("active_session", None)
                st.rerun()

        def _review_submission() -> None:
            st.subheader("Review before submitting")
            sc = build_submit_summary_counts(qstate)
            c1, c2 = st.columns(2)
            c1.metric("Answered", sc["answered"])
            c2.metric("Skipped (0 marks)", sc["skipped_0"])
            c3, c4 = st.columns(2)
            c3.metric("Marked for Review", sc["marked_for_review"])
            c4.metric("Left blank", sc["unanswered_blank"])

            if qstate.get("enforce_blank") and sc["unanswered_blank"] > 0:
                st.warning(
                    f"**{sc['unanswered_blank']}** unanswered blank question(s) will incur a **-1/3 blank penalty** "
                    f"(-{sc['unanswered_blank'] / 3.0:.2f} marks). Return and use the explicit skip control to avoid the penalty."
                )
            elif sc["unanswered_blank"] > 0:
                st.info(f"You have **{sc['unanswered_blank']}** unanswered question(s) (no blank penalty in this mode).")

            def revisit(index):
                qstate["reviewing"] = False
                _go_to(index)

            flagged = set(qstate.get("marked") or qstate.get("flagged") or [])
            first_marked = next((i for i, q in enumerate(qs) if str(q["question_id"]) in flagged), None)
            first_blank = next((i for i, q in enumerate(qs) if not qstate["answers"].get(str(q["question_id"]))), None)
            if first_marked is not None or first_blank is not None:
                with st.container(horizontal=True):
                    if first_marked is not None:
                        st.button(f"Review marked · Q{first_marked + 1}", on_click=revisit, args=(first_marked,))
                    if first_blank is not None:
                        st.button(f"Review blank · Q{first_blank + 1}", on_click=revisit, args=(first_blank,))

            states_review = [state.replace("_", " ").title() for state in _palette_states(qs, qstate)]
            selected = st.selectbox("Revisit a question", range(n_tot),
                                    index=qstate.get("review_position", idx),
                                    format_func=lambda i: f"Q{i+1} · {states_review[i]}",
                                    key=f"review_list_{sid_sess}")
            qstate["review_position"] = selected
            st.button("Open selected question", on_click=revisit, args=(selected,))
            st.caption("Correct +1 · Incorrect −⅓ · Explicit skip 0 · Marking has no score effect")
            b_conf, b_canc = st.columns(2)
            if b_conf.button("Confirm & Submit", type="primary", width="stretch", key=f"dlg_sub_{sid_sess}"):
                _commit_submission()
            def _return_to_test() -> None:
                qstate["reviewing"] = False

            b_canc.button("Return to Test", width="stretch", key=f"dlg_canc_{sid_sess}", on_click=_return_to_test)

        # ------------------------------------------------------------------
        # Sticky Exam Topbar
        # ------------------------------------------------------------------
        subj_s = str(cur.get("subject_id") or "")
        unit_s = str(cur.get("unit_id") or cur.get("eduteria_section") or "")
        mode_title = MODE_TITLES.get(str(qstate.get("mode", "")), str(qstate.get("mode", "")))

        mock = qstate["mode"] in {"FULL_150_MOCK", "RECONSTRUCTED_MOCK"}
        with st.container(key="exam_header"):
            tb_l, tb_t, tb_p, tb_f = st.columns([2.4, 1.6, 1, 1.5], vertical_alignment="center",wrap=False)
            tb_l.html(f'<strong>Question {idx + 1} of {n_tot}</strong>'
                      f'<span class="ef-mode"> &middot; {html.escape(mode_title)}</span>')
        with tb_t:
            timer = compute_timer_status(qstate)
            budget = timer["budget_sec"] or 0
            outstanding = sum(
                str(item["question_id"]) not in qstate["answers"] for item in qs
            )
            show_pace = not mock and budget and store.get_setting("practice_pace", "0") == "1"
            tone = {"warn": " ef-timer-warn", "crit": " ef-timer-crit"}.get(timer["tier"], "")
            st.html(
                f'<div class="ef-timer-chip{tone}" data-ef-clock data-elapsed="{timer["elapsed_sec"]}" '
                f'data-budget="{budget}" data-paused="{int(bool(qstate.get("paused")))}">'
                f'{html.escape(timer["display"])}</div>'
                + (f'<div class="ef-timer-pace" data-ef-outstanding="{outstanding}"></div>' if show_pace else "")
                + """
                <script>
                (() => {
                    const clock = document.querySelector('[data-ef-clock]');
                    clearInterval(window.efExamClock);
                    if (!clock || clock.dataset.paused === '1') return;
                    const started = performance.now();
                    const elapsed = Number(clock.dataset.elapsed);
                    const budget = Number(clock.dataset.budget);
                    const pace = document.querySelector('[data-ef-outstanding]');
                    const tick = () => {
                        if (!clock.isConnected) { clearInterval(window.efExamClock); return; }
                        const total = elapsed + (performance.now() - started) / 1000;
                        const seconds = Math.max(0, budget ? budget - total : total);
                        const minutes = String(Math.floor(seconds / 60)).padStart(2, '0');
                        const rest = String(Math.floor(seconds % 60)).padStart(2, '0');
                        const fraction = budget ? seconds / budget : 1;
                        clock.classList.toggle('ef-timer-crit', fraction < .05);
                        clock.classList.toggle('ef-timer-warn', fraction >= .05 && fraction < .20);
                        clock.textContent = budget && !seconds ? 'Time up' : minutes + ':' + rest + (budget ? ' left' : '');
                        if (pace) {
                            const count = Number(pace.dataset.efOutstanding);
                            pace.textContent = count ? Math.floor(seconds / count) + ' s per unanswered question' : 'Every question has a response';
                        }
                    };
                    tick();
                    window.efExamClock = setInterval(tick, 1000);
                })();
                </script>
                """, unsafe_allow_javascript=True,
            )

        def _pause() -> None:
            _flush_time()
            _force_draft_save()
            qstate["paused"] = True
            qstate["pause_started_ts"] = time.time()

        tb_p.button("Pause", key=f"pause_{sid_sess}", width="stretch", on_click=_pause)

        # Always-visible submit entry point (opens the review/confirm screen).
        # Previously labelled "Review", and the bottom action only became
        # "Review test" on the last question — users hunting for Submit
        # could not find it until the end.
        def _open_review() -> None:
            _force_draft_save()
            qstate["reviewing"] = True

        tb_f.button("Review & submit", key=f"finish_top_{sid_sess}", width="stretch", disabled=qstate.get("paused",False), on_click=_open_review)
        if qstate.get("paused"):
            _pause_screen()
            return
        if qstate.get("reviewing"):
            _review_submission()
            return

        # ------------------------------------------------------------------
        # 2-Column CBT Workspace (72% Question Stage | 28% Palette Rail)
        # ------------------------------------------------------------------
        with st.container(key="exam_workspace"):
            col_stage, col_rail = st.columns([0.70, 0.30], gap="medium")

        with col_stage:
            marked_list = qstate.setdefault("marked", [])
            is_marked = qid in marked_list
            is_bookmarked = qid in qstate.get("bookmarked", [])

            with st.container(border=True, key="question_card"):
                s_top_l, s_top_r = st.columns([3, 1.3], vertical_alignment="center", wrap=False)
                status = store.save_status() if hasattr(store, "save_status") else "Saved"
                if st.session_state.get("_draft_sig") != _sig and status != "Save failed":
                    status = "Save pending"
                if st.session_state.get("_draft_failed"):
                    status = "Save failed"
                if status == "Save failed":
                    if st.button("Retry save"):
                        st.session_state.pop("_draft_sig", None)
                        _force_draft_save()
                        st.rerun()
                s_top_l.caption(f"Question {idx+1} of {n_tot} · {status}")
                s_top_l.caption(
                    f"{'Practice' if qstate['feedback_mode'] else 'Timed test'} · "
                    f"{'5 options — E is a real choice' if sub_e else '4 options · E = skip (0 marks)'}"
                )
                def _toggle_bookmark() -> None:
                    if is_bookmarked:
                        if qid in qstate["bookmarked"]:
                            qstate["bookmarked"].remove(qid)
                        store.upsert_vault_item(qid, bookmarked=False)
                    else:
                        qstate["bookmarked"].append(qid)
                        store.upsert_vault_item(qid, bookmarked=True)

                s_top_r.button(
                    "Saved for revision" if is_bookmarked else "Save for revision",
                    icon=":material/bookmark_added:" if is_bookmarked else ":material/bookmark:",
                    key=f"fbmk_{sid_sess}_{qid}",
                    width="stretch", on_click=_toggle_bookmark)

                _lang_pref = store.get_setting("stem_language", "Both") if hasattr(store, "get_setting") else "Both"
                if _lang_pref not in {"English", "Hindi", "Both"}:
                    _lang_pref = "Both"
                _lang_pick = qstate.get("language", _lang_pref)
                if cur.get("stem_hi"):
                    _lang_pick = (
                        st.segmented_control(
                            "Question language",
                            ["English", "Hindi", "Both"],
                            default=qstate.get("languages", {}).get(qid, _lang_pick),
                            key=f"lang_{sid_sess}_{qid}",
                            help="Options stay in English (the paper's language).",
                        )
                        or _lang_pref
                    )
                qstate.setdefault("languages", {})[qid] = _lang_pick if cur.get("stem_hi") else "English"
                if cur.get("subject_id") == "CURRENT_AFFAIRS":
                    if cur.get("is_72nd_ca_counterpart"):
                        st.caption(f"Current affairs · Event {cur.get('ca_event_date', '')}")
                    else:
                        st.caption(f"Historical question · Answer as of the {cur.get('exam_cycle')} exam")
                if _lang_pick in {"English", "Both"} or not cur.get("stem_hi"):
                    if stem_has_markdown_table(cur["stem_en"]):
                        with st.container(key="stem_table"):
                            st.markdown(str(cur["stem_en"]))
                    else:
                        st.html(f"<div class='ef-stem'>{format_question_stem_html(cur['stem_en'])}</div>")
                if cur.get("stem_hi") and _lang_pick in {"Hindi", "Both"}:
                    st.html(f"<div class='ef-stem-hi'>{html.escape(str(cur['stem_hi']))}</div>")
                elif _lang_pick == "Hindi" and not cur.get("stem_hi"):
                    st.caption("Hindi version isn't available for this question — showing English.")
                elim_set = set(qstate["eliminated"].get(qid, []))
                prev_ans = qstate["answers"].get(qid)
                checked_set = set(qstate.get("checked", []))
                show_rev = bool(qstate["feedback_mode"]) and qid in checked_set
                cor_opt = str(cur["correct_option"]).strip().upper()

                # Tactile Option Cards A-D (and substantive E)
                opt_keys = ["A", "B", "C", "D", "E"] if sub_e else ["A", "B", "C", "D"]
                skip_value = "SKIP" if sub_e else "E"
                is_skip_sel = prev_ans == skip_value
                if not native_controls and not show_rev:
                    def handle_choice(action):
                        if not still_current() or qid in qstate.get("checked", []):
                            return
                        value = action.get("value")
                        if action.get("type") == "navigate":
                            if type(value) is int and value in (idx - 1, idx + 1) and 0 <= value < n_tot:
                                _go_to(value)
                            return
                        receipt = action.get("receipt")
                        if (action.get("type") != "choices" or not isinstance(value, dict)
                                or not isinstance(receipt, str) or not 1 <= len(receipt) <= 64):
                            return
                        receipts = qstate.setdefault("choice_receipts", {})
                        if receipts.get(qid) == receipt:
                            return
                        if action.get("base") != receipts.get(qid):
                            return
                        letter, strikes = value.get("selected"), value.get("struck")
                        if letter is not None and letter not in [*opt_keys, skip_value]:
                            return
                        if not isinstance(strikes, list) or any(k not in opt_keys for k in strikes):
                            return
                        if letter is not None:
                            _select_option(letter)
                        qstate["eliminated"][qid] = sorted(set(strikes))
                        receipts[qid] = receipt
                        _force_draft_save()

                    exam_controls(f"choices_{sid_sess}", {
                        "context": context,
                        "options": [{"letter": letter, "text": str(cur.get(f"option_{letter.lower()}", ""))}
                                    for letter in opt_keys],
                        "selected": prev_ans,
                        "struck": sorted(elim_set),
                        "skip": skip_value,
                        "scratch": bool(qstate["feedback_mode"]) and not mock,
                        "receipt": qstate.get("choice_receipts", {}).get(qid),
                        "save_status": status,
                    }, handle_choice)
                else:
                    for opt_k in opt_keys:
                        txt = str(cur.get(f"option_{opt_k.lower()}", ""))
                        is_struck = opt_k in elim_set
                        is_sel = prev_ans == opt_k

                        state_tokens = ["opt_row"]
                        if show_rev:
                            if opt_k == cor_opt:
                                state_tokens.append("opt_cor")
                            elif is_sel:
                                state_tokens.append("opt_wrg")
                            else:
                                state_tokens.append("opt_idle")
                        elif is_sel:
                            state_tokens.append("opt_sel")
                        else:
                            state_tokens.append("opt_idle")
                        if is_struck and not show_rev:
                            state_tokens.append("opt_strk")

                        opt_lbl = f"**{opt_k}.** " + (f"~~{txt}~~" if is_struck and not show_rev else txt)
                        if show_rev:
                            status = "Correct answer" if opt_k == cor_opt else ""
                            if is_sel:
                                status = "Your answer · Correct" if opt_k == cor_opt else "Your answer · Incorrect"
                            tone = "correct" if opt_k == cor_opt else ("incorrect" if is_sel else "neutral")
                            badge = f"<small>{status}</small>" if status else ""
                            st.html(f'<div class="ef-reviewed {tone}"><b>{opt_k}</b>'
                                    f'<span>{html.escape(txt)}</span>{badge}</div>')
                            continue
                        r_pick, r_strike = st.columns([.90, .10], vertical_alignment="center", gap="small", wrap=False)
                        with r_pick:
                            with st.container(key=f"{'_'.join(state_tokens)}_{sid_sess}_{qid}_{opt_k}"):
                                st.button(
                                    opt_lbl,
                                    key=f"pick_{sid_sess}_{qid}_{opt_k}", disabled=show_rev,
                                    width="stretch", on_click=_select_option, args=(opt_k,))
                        with r_strike:
                            with st.container(key=f"opt_strike_btn_{sid_sess}_{qid}_{opt_k}"):
                                st.button(
                                    "↶" if is_struck else "⊘",
                                    key=f"strike_{sid_sess}_{qid}_{opt_k}", disabled=show_rev,
                                    help=f"Cross out Option {opt_k} as eliminated (tap Undo to restore)",
                                    width="stretch", on_click=_toggle_strike, args=(opt_k,))

                    # Explicit Unattempted / Skip Control
                    if not sub_e:
                        is_skip_sel = prev_ans == "E"
                        e_cls = "skip_control_selected" if is_skip_sel else "skip_control_idle"
                        with st.container(key=f"{e_cls}_{sid_sess}_{qid}_E"):
                            st.button(
                                "**E.** Skip (0 marks)",
                                key=f"pick_{sid_sess}_{qid}_E", disabled=show_rev,
                                width="stretch", on_click=_select_option, args=("E",))
                    else:
                        is_skip_sel = prev_ans == "SKIP"
                        e_cls = "skip_control_selected" if is_skip_sel else "skip_control_idle"
                        with st.container(key=f"{e_cls}_{sid_sess}_{qid}_SKIP"):
                            st.button(
                                "Skip / Leave Unattempted (0 marks)",
                                key=f"skip5_{sid_sess}_{qid}", disabled=show_rev,
                                width="stretch", on_click=_select_option, args=("SKIP",))

                if show_rev:
                    if is_skip_sel:
                        st.caption("Explicitly skipped · 0 marks")
                    solution(cur, attempted_ids=set(qstate["answers"]) | set(qstate["visited"]))

                # Inline Confidence & Action Bar
                if not mock and not show_rev and store.get_setting("focus_mode","0") != "1":
                    conf_cur = qstate["confidences"].get(qid, "NONE")
                    conf_pick = st.pills("Confidence (optional)", list(CONF_LABELS.values()),
                                         default=CONF_LABELS.get(conf_cur), key=f"conf_{sid_sess}_{qid}",
                                         help=GLOSSARY["confidence"])
                    qstate["confidences"][qid] = LABEL_TO_CONF.get(conf_pick, "NONE")

                with st.container(key="exam_actions"):
                    ab1, ab2, ab3, ab4 = st.columns([.85, 1.2, .9, 1.35], vertical_alignment="center",wrap=False)
                    def _clear_answer() -> None:
                        qstate["answers"].pop(qid, None)
                        _force_draft_save()

                    ab1.button("Clear", disabled=show_rev or qid not in qstate["answers"], key=f"clr_{sid_sess}_{qid}", width="stretch", on_click=_clear_answer)

                    def _toggle_mark() -> None:
                        if is_marked:
                            marked_list.remove(qid)
                            if qid in qstate["flagged"]:
                                qstate["flagged"].remove(qid)
                        else:
                            marked_list.append(qid)
                            if qid not in qstate["flagged"]:
                                qstate["flagged"].append(qid)
                        _force_draft_save()

                    ab2.button(
                        "Marked" if is_marked else "Mark for this test",
                        type="primary" if is_marked else "secondary",
                        key=f"mrk_{sid_sess}_{qid}",
                        width="stretch", on_click=_toggle_mark)

                    ab3.button("← Prev", disabled=(idx == 0), key=f"prev_{sid_sess}_{qid}", width="stretch", on_click=_go_to, args=(idx - 1,))

                    if qstate["feedback_mode"] and not show_rev:
                        def _check_answer() -> None:
                            _force_draft_save()
                            qstate.setdefault("checked", []).append(qid)

                        ab4.button("Check Answer", disabled=qid not in qstate["answers"], key=f"chk_{sid_sess}_{qid}", type="primary", width="stretch", on_click=_check_answer)
                    else:
                        def _advance() -> None:
                            _flush_time()
                            _force_draft_save()
                            if idx >= n_tot - 1:
                                qstate["reviewing"] = True
                            else:
                                qstate["q_idx"] = idx + 1
                                qstate["focus_question"] = True

                        ab4.button("Review & Submit" if idx >= n_tot - 1 else "Next →", key=f"next_{sid_sess}_{qid}", type="primary", width="stretch", on_click=_advance)

                if store.get_setting("shortcuts", "1") == "1":
                    fifth = "choose E" if sub_e else "skip"
                    st.caption(f"1–4 / A–D choose · 5 / E {fifth} · M mark · ← → navigate")

                # Instant Feedback Drawer
                if show_rev:
                    sel_cur = qstate["answers"].get(qid, "")
                    out_lbl, delta_v = score_response(
                        sel_cur,
                        cur["correct_option"],
                        qstate["enforce_blank"],
                        option_e_is_substantive=sub_e,
                    )
                    if out_lbl == "CORRECT":
                        guessed = st.checkbox("I guessed", value=qstate["confidences"].get(qid) == "GUESS",
                                              key=f"guessed_{sid_sess}_{qid}")
                        if guessed:
                            qstate["confidences"][qid] = "GUESS"
                        elif qstate["confidences"].get(qid) == "GUESS":
                            qstate["confidences"][qid] = "NONE"
                    st.caption(f"{subject_label(subj_s,master)} · {unit_label(unit_s)}")
                    if qstate["mode"] == "MISTAKE_REDRILL" and out_lbl == "CORRECT":
                        ratings = qstate.setdefault("recall", {})
                        pick = st.segmented_control("How difficult was recall?", ["Again","Hard","Good","Easy"],
                                                    default=ratings.get(qid,"Good"),key=f"recall_{sid_sess}_{qid}")
                        ratings[qid] = pick or "Good"
                        st.caption("Again · tomorrow    Hard · 2 days    Good · 3 or 7 days    Easy · 5 or 10 days. Three successful stages complete review.")
                    if out_lbl != "CORRECT":
                        retry = st.radio("Retry · unscored",opt_keys,index=None,key=f"retry_{sid_sess}_{qid}",
                                         horizontal=True)
                        if retry:
                            st.caption("Correct on retry" if retry == cor_opt else "Try again")
                    rv2 = st
                    if out_lbl != "CORRECT":
                        rv1, rv2 = st.columns([1.25, 1.95])
                        cur_err = qstate["error_tags"].get(qid, "NONE")
                        err_pick = rv1.pills(
                            "Error tag",
                            list(ERROR_TAG_LABELS.values()),
                            selection_mode="single",
                            default=ERROR_TAG_LABELS.get(cur_err),
                            key=f"err_{sid_sess}_{qid}",
                        )
                        new_err = LABEL_TO_ERR.get(err_pick, "NONE") if err_pick else "NONE"
                        if new_err != cur_err:
                            qstate["error_tags"][qid] = new_err
                            store.upsert_vault_item(qid, error_tag=new_err)

                    cur_note = qstate["notes"].get(qid, "")
                    new_note = rv2.text_area("Personal flash note", value=cur_note, key=f"note_{sid_sess}_{qid}", height=68)
                    if new_note != cur_note:
                        qstate["notes"][qid] = new_note
                        store.upsert_vault_item(qid, personal_note=new_note)

                    render_fix_classification_popover(
                        cur, qstate, store, key_prefix=f"er_fix_{sid_sess}", rerun_fragment=True
                    )

                if show_rev and subj_s == "CURRENT_AFFAIRS":
                    with st.expander("Current affairs · Related updates"):
                        scope_tag = "Bihar" if cur.get("is_bihar_context") else "National-Intl"
                        old_tag = " · Older Cycle — Pattern Focus" if _cycle_num(cur.get("exam_cycle")) < 70 else ""
                        st.info(
                            f"**CA Pattern Lens** — {unit_label(cur.get('unit_id') or 'CA_GENERAL')} · "
                            f"{scope_tag} · {cycle_label(cur.get('exam_cycle'))}{old_tag}"
                        )
                        ca_l, ca_r = st.columns([3.0, 1.1], vertical_alignment="bottom")
                        cur_ca = qstate["ca_notes"].get(qid, "")
                        new_ca = ca_l.text_area(
                            "72nd BPSC (2026-27) Update Hook",
                            value=cur_ca,
                            placeholder="e.g., 2026-27 Union/Bihar Budget figure, latest winner, new rank...",
                            key=f"canote_{sid_sess}_{qid}",
                            height=68,
                        )
                        if ca_r.button("Save 2026-27 Update", key=f"cabtn_{sid_sess}_{qid}", width="stretch"):
                            qstate["ca_notes"][qid] = new_ca
                            store.upsert_vault_item(qid, ca_update_note=new_ca, is_ca_update_hook=True)
                            st.success("Saved 2026-27 CA update hook to ledger.")

                        if resolve_gemini_api_key():
                            if st.button("Fetch 2026-27 Update (Google Search)", key=f"cag_btn_{sid_sess}_{qid}"):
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
                                if st.button("Save AI Update to Hook", key=f"casave_{sid_sess}_{qid}"):
                                    qstate["ca_notes"][qid] = prev_u["updated_2026_27_fact"]
                                    store.upsert_vault_item(qid, ca_update_note=prev_u["updated_2026_27_fact"], is_ca_update_hook=True)
                                    st.success("Saved AI 2026-27 update to ledger.")
                        else:
                            st.caption("Add `GEMINI_API_KEY` in Settings / Streamlit Secrets to unlock Google Search CA updates.")

        # ------------------------------------------------------------------
        # RIGHT: 5-State Question Palette Rail (28%)
        # ------------------------------------------------------------------
        with col_rail, st.container(key="question_drawer"):
            states = list(_palette_states(qs, qstate))
            counts = Counter(states)
            answered = counts["ANSWERED"] + counts["ANSWERED_MARKED"]
            skipped = counts["SKIPPED"]
            marked_total = len(set(marked_list))
            with st.expander(f"Questions · {idx+1}/{n_tot}", expanded=default_pal_exp, key=f"navigator_{sid_sess}"):
                st.caption(f"{answered} answered · {marked_total} marked · {skipped} skipped · {counts['NOT_VISITED']} to visit")
                visible = []
                if not native_controls:
                    def handle_palette(action):
                        index = action.get("value")
                        if (still_current() and action.get("type") == "navigate"
                                and type(index) is int and 0 <= index < n_tot and index != idx):
                            _go_to(index)

                    marked_ids = set(marked_list)
                    exam_controls(f"palette_{sid_sess}", {
                        "context": context,
                        "current": idx,
                        "questions": [
                            {"index": qi, "status": state, "marked": iqid in marked_ids,
                             "blank": iqid not in qstate["answers"]}
                            for qi, (item, state) in enumerate(zip(qs, states))
                            for iqid in [str(item["question_id"])]
                        ],
                    }, handle_palette)
                else:
                    category = st.segmented_control("Show questions", ["All", "Unanswered", "Marked", "Skipped"],
                                                    default="All", key=f"filter_{sid_sess}") or "All"
                    remaining = [i for i, state in enumerate(states) if state == "NOT_VISITED"]
                    if remaining:
                        target = next((i for i in remaining if i > idx), remaining[0])
                        st.button("Jump to next unvisited", icon=":material/arrow_forward:", key=f"next_unseen_{sid_sess}",
                                  help=f"Jump to question {target + 1}", on_click=_go_to, args=(target,))
                    visible = [
                        qi for qi, item in enumerate(qs)
                        if category == "All"
                        or (category == "Unanswered" and str(item["question_id"]) not in qstate["answers"])
                        or (category == "Skipped" and states[qi] == "SKIPPED")
                        or (category == "Marked" and str(item["question_id"]) in marked_list)
                    ]
                    if len(visible) > 25:
                        pages = [visible[i:i + 25] for i in range(0, len(visible), 25)]
                        range_key = f"pal_range_{sid_sess}"
                        location = (sid_sess, idx, category)
                        if st.session_state.get("_palette_location") != location:
                            st.session_state[range_key] = visible.index(idx) // 25 if idx in visible else 0
                        elif st.session_state.get(range_key, 0) >= len(pages):
                            st.session_state[range_key] = len(pages) - 1
                        page = st.selectbox("Question range", range(len(pages)), key=range_key,
                                            format_func=lambda i: f"Q{pages[i][0]+1} – Q{pages[i][-1]+1}")
                        visible = pages[page]
                    st.session_state["_palette_location"] = (sid_sess, idx, category)
                    if not visible:
                        st.caption(f"No {category.lower()} questions.")
                    with st.container(key="pal_grid", border=False, horizontal=True, gap="small"):
                        for qi in visible:
                            state = states[qi]
                            current = "_cur" if qi == idx else ""
                            if state == "SKIPPED" and str(qs[qi]["question_id"]) in marked_list:
                                current += "_flag"
                            tile_key = f"pal_{PALETTE_CODE_MAP[state]}{current}_{sid_sess}_{qi}"
                            st.button(f"{qi+1}", key=tile_key, width="stretch", on_click=_go_to, args=(qi,))
            # Always-visible submit in the palette rail (in addition to the
            # header button) — submission must never require reaching Q-last.
            st.button("Review & submit", key=f"submit_pal_{sid_sess}", type="secondary", width="stretch", on_click=_open_review)

        # Streamlit reuses identical HTML across fragment runs, even after replacing tiles.
        signature = hash((sid_sess, idx, tuple(states), tuple(visible), tuple(marked_list)))
        focus = "true" if qstate.pop("focus_question", False) else "false"
        st.html("""<script>
        // Palette revision SIGNATURE
        requestAnimationFrame(() => {
          const drawer = document.querySelector('.st-key-question_drawer details');
          const query = matchMedia('(max-width:767px)');
          const mobile = query.matches;
          if (!window.efPaletteResize) {
            window.efPaletteResize = event => {
              const panel = document.querySelector('.st-key-question_drawer details[open]');
              if (panel && event.matches) panel.querySelector('summary').click();
            };
            query.addEventListener('change', window.efPaletteResize);
          }
          if (drawer && mobile && (!drawer.dataset.ready || FOCUS)) {
            if (drawer.open) drawer.querySelector('summary').click();
            drawer.dataset.ready = '1';
          }
          document.querySelectorAll('.st-key-pal_grid button').forEach(button => {
            const tile = button.closest('[class*="st-key-pal_"]:not(.st-key-pal_grid)');
            if (!tile) return;
            const name = tile.className;
            const current = name.includes('_cur_');
            const state = name.includes('pal_ans') ? 'answered' : name.includes('pal_skip') ? 'skipped' :
                          name.includes('pal_nv') ? 'unvisited' : 'unanswered';
            const flag = name.includes('mrk_') || name.includes('_flag_');
            button.setAttribute('aria-current', String(current));
            button.setAttribute('aria-label', 'Question ' + button.textContent + ', ' + state + (flag ? ', marked' : ''));
          });
          if (FOCUS) {
            const stem = document.querySelector('.st-key-question_card :is(.ef-stem,.ef-stem-hi,.st-key-stem_table)');
            if (stem) {
              stem.tabIndex = -1;
              stem.focus({preventScroll:true});
              stem.scrollIntoView({block:'nearest'});
            }
          }
        });
        </script>""".replace("FOCUS", focus).replace("SIGNATURE", str(signature)), unsafe_allow_javascript=True)

    _runner_fragment()
