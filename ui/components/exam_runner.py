"""
ui/components/exam_runner.py
WP38.4: Authentic CBT Exam Focus Runner with Sticky Exam Topbar,
Pause & Submit @st.dialog Modals, Formatted Stem Card, Tactile Option Cards
with Strike-Through & Deselect, 5-State Question Palette, and Safe Keyboard Shortcuts.
"""

from __future__ import annotations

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
from ui.components.report_card import (
    ERROR_TAG_LABELS,
    LABEL_TO_ERR,
    build_wp40_metadata_badges,
    render_fix_classification_popover,
    render_report_card,
)
from ui.labels import GLOSSARY, booklet_label, cycle_label, subject_label, unit_label

MODE_TITLES = {
    "DAILY_SUBJECT_DRILL": "Subject Sprint",
    "SAME_DAY_TWO_SUBJECT": "Same-Day 2-Subject Check",
    "DAILY_MIXED_CAPSULE": "Evening Mixed Capsule",
    "CA_PATTERN_LAB": "72nd CA Pattern Lab",
    "FULL_150_MOCK": "Full 150-Q CBT Mock",
    "MISTAKE_REDRILL": "Mistake Vault Re-Drill",
    "WEAK_UNIT_SNIPER": "Weak-Unit Sniper",
    "DISTRACTOR_WATCHLIST": "Distractor Watchlist",
}

CONF_LABELS = {"SURE": "Sure", "FIFTY_FIFTY": "50-50", "GUESS": "Guess"}
LABEL_TO_CONF = {v: k for k, v in CONF_LABELS.items()}

PALETTE_CODE_MAP = {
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


def preview_explanation(text: Any, limit: int = 700) -> Tuple[str, bool]:
    """First ~limit chars of an explanation (sentence-boundary cut) + flag.

    Some bank explanations are whole booklet chunks (4k-18k chars). The UI
    shows this preview and offers the full text behind an expander instead
    of pushing the next question a full screen down.
    """
    full = str(text or "").strip()
    if len(full) <= limit:
        return full, False
    cut = full.rfind(". ", 0, limit)
    if cut < limit // 2:
        cut = limit
    return full[:cut].rstrip() + " …", True


def resolve_palette_state(qid: str, qstate: Dict[str, Any]) -> str:
    """
    Resolves exact 5-state CBT palette state for a question ID:
      - ANSWERED_MARKED
      - MARKED
      - ANSWERED
      - UNANSWERED (visited & blank)
      - NOT_VISITED
    """
    ans = str(qstate.get("answers", {}).get(qid, "") or "").strip()
    is_answered = ans != ""
    marked_set = set(str(x) for x in (qstate.get("marked") or qstate.get("flagged") or []))
    is_marked = qid in marked_set
    visited_set = set(str(x) for x in (qstate.get("visited") or []))
    is_visited = qid in visited_set

    if is_answered and is_marked:
        return "ANSWERED_MARKED"
    if is_marked:
        return "MARKED"
    if is_answered:
        return "ANSWERED"
    if is_visited:
        return "UNANSWERED"
    return "NOT_VISITED"


def palette_state_counts(qs: List[Dict[str, Any]], qstate: Dict[str, Any]) -> Dict[str, int]:
    """Counts questions across all 5 palette states."""
    counts = {"ANSWERED": 0, "UNANSWERED": 0, "MARKED": 0, "ANSWERED_MARKED": 0, "NOT_VISITED": 0}
    for q in qs:
        st_name = resolve_palette_state(str(q["question_id"]), qstate)
        counts[st_name] += 1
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

    if has_list:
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
    if mode == "FULL_150_MOCK":
        budget_sec = 7200.0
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
        display = f"{t_str} / -{int(rem_s // 60):02d}:{int(rem_s % 60):02d}"

    return {"elapsed_sec": elapsed_s, "display": display, "tier": tier}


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
                if (e.ctrlKey || e.metaKey || e.altKey) return;

                const k = (e.key || '').toLowerCase();
                const btns = Array.from(document.querySelectorAll('button'));
                const optMap = {'1': 'A.', 'a': 'A.', '2': 'B.', 'b': 'B.', '3': 'C.', 'c': 'C.', '4': 'D.', 'd': 'D.', '5': 'E.', 'e': 'E.'};

                if (k in optMap) {
                    const pfx = optMap[k];
                    let target = btns.find(b => b.innerText && b.innerText.trim().startsWith(pfx));
                    if (!target && pfx === 'E.') {
                        target = btns.find(b => b.innerText && b.innerText.trim().startsWith('Skip / Leave Unattempted'));
                    }
                    if (target && !target.disabled) {
                        e.preventDefault();
                        target.click();
                    }
                } else if (k === 'm') {
                    const mrk = btns.find(b => b.innerText && (b.innerText.includes('Mark for Review') || b.innerText.includes('Marked for Review')));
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
            const syncNav = function() {
                const inExam = !!document.querySelector('.ef-cbt-stage-marker');
                document.querySelectorAll('[data-testid="stTopNav"], [data-testid="stNavigation"], header[data-testid="stHeader"]').forEach(function(el) {
                    el.style.display = inExam ? 'none' : '';
                });
            };
            const obs = new MutationObserver(syncNav);
            obs.observe(document.body, {childList: true, subtree: true});
            syncNav();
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
            render_report_card(qstate, store, master)
            return

        inject_keyboard_shortcuts()
        inject_exam_safety_js()
        st.html("<span class='ef-cbt-stage-marker' style='display:none'></span>")

        # Resuming a restored draft: freeze the clock while the app was closed.
        _away_since = qstate.pop("draft_saved_ts", None)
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

        # Mark current question as visited
        visited_list = qstate.setdefault("visited", [])
        if qid not in visited_list:
            visited_list.append(qid)

        # Draft autosave: persist whenever answers/navigation actually change,
        # so a tablet refresh or accidental close never loses a test.
        _sig = (
            sid_sess,
            len(qstate.get("answers") or {}),
            int(qstate.get("q_idx", 0)),
            len(qstate.get("marked") or []),
            len(qstate.get("eliminated") or {}),
        )
        if st.session_state.get("_draft_sig") != _sig and hasattr(store, "save_draft_session"):
            try:
                _draft_copy = {k: v for k, v in qstate.items() if k not in {"summary"}}
                _draft_copy["draft_saved_ts"] = time.time()
                store.save_draft_session(_draft_copy)
                st.session_state["_draft_sig"] = _sig
            except Exception:
                pass  # autosave must never break the exam itself

        def _flush_time() -> None:
            if qstate.get("paused"):
                return
            dt_q = time.time() - float(qstate.get("q_enter_ts", time.time()))
            qstate["q_times"][qid] = qstate["q_times"].get(qid, 0.0) + max(0.0, dt_q)
            qstate["q_enter_ts"] = time.time()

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
            sync_to_mock_logs(store, mock_logs_path)
            qstate["final_elapsed_sec"] = t_stat["elapsed_sec"]
            qstate["submitted"] = True
            try:
                store.clear_draft_session()
            except Exception:
                pass
            st.session_state.pop("_draft_sig", None)
            st.session_state.pop("active_session", None)
            st.rerun()

        @st.dialog("Session Paused")
        def _pause_dialog() -> None:
            st.info("Timer is paused and the active question is hidden. Take a breather and resume when ready.")
            if st.button("Resume Test", type="primary", width="stretch", key=f"dlg_resume_{sid_sess}"):
                p_start = qstate.get("pause_started_ts")
                if p_start:
                    qstate["paused_accum_sec"] = float(qstate.get("paused_accum_sec", 0.0)) + max(0.0, time.time() - float(p_start))
                qstate["paused"] = False
                qstate["pause_started_ts"] = None
                qstate["q_enter_ts"] = time.time()
                st.rerun()
            st.caption("Answers are autosaved as a draft — leaving this page will not lose them.")
            if st.button("Discard unfinished test", key=f"dlg_discard_{sid_sess}", width="stretch"):
                try:
                    store.clear_draft_session()
                except Exception:
                    pass
                st.session_state.pop("_draft_sig", None)
                st.session_state.pop("wp31_quiz", None)
                st.session_state.pop("active_session", None)
                st.rerun()

        @st.dialog("Submit Test Summary")
        def _submit_dialog() -> None:
            sc = build_submit_summary_counts(qstate)
            c1, c2 = st.columns(2)
            c1.metric("Answered", sc["answered"])
            c2.metric("Skipped (0 marks)", sc["skipped_0"])
            c3, c4 = st.columns(2)
            c3.metric("Marked for Review", sc["marked_for_review"])
            c4.metric("Unanswered Blank", sc["unanswered_blank"])

            if qstate.get("enforce_blank") and sc["unanswered_blank"] > 0:
                st.warning(
                    f"**{sc['unanswered_blank']}** unanswered blank question(s) will incur a **-1/3 blank penalty** "
                    f"(-{sc['unanswered_blank'] / 3.0:.2f} marks). Cancel and mark Option E / Skip to avoid penalty."
                )
            elif sc["unanswered_blank"] > 0:
                st.info(f"You have **{sc['unanswered_blank']}** unanswered question(s) (no blank penalty in this mode).")

            b_conf, b_canc = st.columns(2)
            if b_conf.button("Confirm & Submit", type="primary", width="stretch", key=f"dlg_sub_{sid_sess}"):
                _commit_submission()
            if b_canc.button("Return to Test", width="stretch", key=f"dlg_canc_{sid_sess}"):
                st.rerun()

        # ------------------------------------------------------------------
        # Sticky Exam Topbar
        # ------------------------------------------------------------------
        subj_s = str(cur.get("subject_id") or "")
        unit_s = str(cur.get("unit_id") or cur.get("eduteria_section") or "")
        mode_title = MODE_TITLES.get(str(qstate.get("mode", "")), str(qstate.get("mode", "")))

        _briefs = {b["unit_id"]: b for b in (master.get("unit_intelligence_briefs") or [])} if isinstance(master, dict) else {}
        badges = [
            f"<span class='ef-badge ef-badge-accent'>{html.escape(mode_title)}</span>",
            f"<span class='ef-badge ef-mono'>Q {idx + 1} / {n_tot}</span>",
            f"<span class='ef-badge'>{html.escape(cycle_label(cur.get('exam_cycle', '')))}</span>",
            f"<span class='ef-badge'>{html.escape(subject_label(subj_s, master if isinstance(master, dict) else None))}</span>",
        ]
        if unit_s and unit_s != subj_s:
            badges.append(f"<span class='ef-badge'>{html.escape(unit_label(unit_s, _briefs))}</span>")
        if cur.get("is_distractor_watchlist"):
            badges.append("<span class='ef-badge ef-badge-warn'>WATCHLIST</span>")
        if cur.get("is_72nd_ca_counterpart"):
            badges.append("<span class='ef-badge ef-badge-violet'>72nd Updated (2026–27)</span>")
        badges.extend(build_wp40_metadata_badges(cur))

        tb_l, tb_t, tb_p, tb_f = st.columns([3.2, 1.1, 0.7, 0.9], vertical_alignment="center")
        tb_l.html(f"<div class='ef-badge-row'>{''.join(badges)}</div>")

        with tb_t:
            @st.fragment(run_every=None if (qstate.get("submitted") or qstate.get("paused")) else 1)
            def _live_timer_chip() -> None:
                ts = compute_timer_status(qstate)
                cls = "ef-timer-chip"
                if ts["tier"] == "warn":
                    cls += " ef-timer-warn"
                elif ts["tier"] == "crit":
                    cls += " ef-timer-crit"
                st.html(f"<div class='{cls}'>⏱ {html.escape(ts['display'])}</div>")

            _live_timer_chip()

        if tb_p.button("Pause", key=f"pause_{sid_sess}", width="stretch"):
            _flush_time()
            qstate["paused"] = True
            qstate["pause_started_ts"] = time.time()
            # No direct dialog call here: the `if paused` block below opens it
            # exactly once (calling it twice raises a duplicate-dialog error).

        if tb_f.button("Finish Test", type="primary", key=f"finish_top_{sid_sess}", width="stretch"):
            _submit_dialog()

        if qstate.get("paused"):
            _pause_dialog()
            return

        # ------------------------------------------------------------------
        # 2-Column CBT Workspace (72% Question Stage | 28% Palette Rail)
        # ------------------------------------------------------------------
        col_stage, col_rail = st.columns([0.72, 0.28], gap="large")

        with col_stage:
            marked_list = qstate.setdefault("marked", [])
            is_marked = qid in marked_list
            is_bookmarked = qid in qstate.get("bookmarked", [])

            with st.container(border=True):
                s_top_l, s_top_r = st.columns([4.0, 1.2], vertical_alignment="center")
                s_top_l.caption(
                    f"Question {idx + 1} of {n_tot} · "
                    f"{'5 options — E is a real choice' if sub_e else '4 options · E = skip (0 marks)'}"
                )
                if s_top_r.button(
                    "Bookmarked" if is_bookmarked else "Bookmark",
                    icon=":material/bookmark_added:" if is_bookmarked else ":material/bookmark:",
                    key=f"fbmk_{sid_sess}_{qid}",
                    width="stretch",
                ):
                    if is_bookmarked:
                        if qid in qstate["bookmarked"]:
                            qstate["bookmarked"].remove(qid)
                        store.upsert_vault_item(qid, bookmarked=False)
                    else:
                        qstate["bookmarked"].append(qid)
                        store.upsert_vault_item(qid, bookmarked=True)
                    st.rerun(scope="fragment")

                _lang_pref = store.get_setting("stem_language", "Both") if hasattr(store, "get_setting") else "Both"
                if _lang_pref not in {"English", "Hindi", "Both"}:
                    _lang_pref = "Both"
                _lang_pick = _lang_pref
                if cur.get("stem_hi"):
                    _lang_pick = (
                        st.segmented_control(
                            "Question language",
                            ["English", "Hindi", "Both"],
                            default=_lang_pref,
                            key=f"lang_{sid_sess}_{qid}",
                            help="Options stay in English (the paper's language).",
                        )
                        or _lang_pref
                    )
                if _lang_pick in {"English", "Both"}:
                    st.html(f"<div class='ef-stem'>{format_question_stem_html(cur['stem_en'])}</div>")
                if cur.get("stem_hi") and _lang_pick in {"Hindi", "Both"}:
                    st.html(f"<div class='ef-stem-hi'>{html.escape(str(cur['stem_hi']))}</div>")
                elif _lang_pick == "Hindi" and not cur.get("stem_hi"):
                    st.caption("Hindi version isn't available for this question — showing English.")
                if cur.get("is_72nd_ca_counterpart") and cur.get("ca_source_url"):
                    src_u = str(cur["ca_source_url"]).strip()
                    rep_q = str(cur.get("replaced_question_id") or "").strip()
                    rep_note = f" (replaces `{rep_q}`)" if rep_q else ""
                    st.caption(f"72nd BPSC Verified Source{rep_note}: [{src_u}]({src_u})")

                elim_set = set(qstate["eliminated"].get(qid, []))
                prev_ans = qstate["answers"].get(qid)
                checked_set = set(qstate.get("checked", []))
                show_rev = bool(qstate["feedback_mode"]) and (qid in qstate["answers"] or qid in checked_set)
                cor_opt = str(cur["correct_option"]).strip().upper()

                # Tactile Option Cards A-D (and substantive E)
                opt_keys = ["A", "B", "C", "D", "E"] if sub_e else ["A", "B", "C", "D"]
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
                    if is_struck:
                        state_tokens.append("opt_strk")

                    opt_lbl = f"{opt_k}. ~~{txt}~~" if is_struck else f"{opt_k}. {txt}"
                    r_pick, r_strike = st.columns([0.84, 0.16], vertical_alignment="center")
                    with r_pick:
                        with st.container(key=f"{'_'.join(state_tokens)}_{sid_sess}_{qid}_{opt_k}"):
                            if st.button(
                                opt_lbl,
                                key=f"pick_{sid_sess}_{qid}_{opt_k}",
                                width="stretch",
                            ):
                                if is_sel:
                                    qstate["answers"].pop(qid, None)
                                else:
                                    qstate["answers"][qid] = opt_k
                                st.rerun(scope="fragment")
                    with r_strike:
                        with st.container(key=f"opt_strike_btn_{sid_sess}_{qid}_{opt_k}"):
                            if st.button(
                                "Undo" if is_struck else "⊘ Strike",
                                key=f"strike_{sid_sess}_{qid}_{opt_k}",
                                help=f"Cross out Option {opt_k} as eliminated (tap Undo to restore)",
                                width="stretch",
                            ):
                                if is_struck:
                                    elim_set.discard(opt_k)
                                else:
                                    elim_set.add(opt_k)
                                qstate["eliminated"][qid] = sorted(elim_set)
                                st.rerun(scope="fragment")

                # Explicit Unattempted / Skip Control
                if not sub_e:
                    is_skip_sel = prev_ans == "E"
                    e_cls = "opt_row_opt_sel" if is_skip_sel else "opt_row_opt_idle"
                    with st.container(key=f"{e_cls}_{sid_sess}_{qid}_E"):
                        if st.button(
                            "E. Leave Unattempted / Skip (0 marks)",
                            key=f"pick_{sid_sess}_{qid}_E",
                            width="stretch",
                        ):
                            if is_skip_sel:
                                qstate["answers"].pop(qid, None)
                            else:
                                qstate["answers"][qid] = "E"
                            st.rerun(scope="fragment")
                else:
                    is_skip_sel = prev_ans == "SKIP"
                    e_cls = "opt_row_opt_sel" if is_skip_sel else "opt_row_opt_idle"
                    with st.container(key=f"{e_cls}_{sid_sess}_{qid}_SKIP"):
                        if st.button(
                            "Skip / Leave Unattempted (0 marks)",
                            key=f"skip5_{sid_sess}_{qid}",
                            width="stretch",
                        ):
                            if is_skip_sel:
                                qstate["answers"].pop(qid, None)
                            else:
                                qstate["answers"][qid] = "SKIP"
                            st.rerun(scope="fragment")

                # Inline Confidence & Action Bar
                conf_cur = qstate["confidences"].get(qid, "NONE")
                conf_pick = st.pills(
                    "Confidence (optional)",
                    list(CONF_LABELS.values()),
                    selection_mode="single",
                    default=CONF_LABELS.get(conf_cur) if conf_cur in CONF_LABELS else None,
                    key=f"conf_{sid_sess}_{qid}",
                    help=GLOSSARY["confidence"],
                )
                qstate["confidences"][qid] = LABEL_TO_CONF.get(conf_pick, "NONE") if conf_pick else "NONE"

                with st.container(key="exam_actions"):
                    ab1, ab2, ab3, ab4 = st.columns([0.9, 1.25, 0.95, 1.3], vertical_alignment="center")
                    if ab1.button("Clear", disabled=(qid not in qstate["answers"]), key=f"clr_{sid_sess}_{qid}", width="stretch"):
                        qstate["answers"].pop(qid, None)
                        st.rerun(scope="fragment")

                    if ab2.button(
                        "Marked for Review" if is_marked else "Mark for Review",
                        type="primary" if is_marked else "secondary",
                        key=f"mrk_{sid_sess}_{qid}",
                        width="stretch",
                    ):
                        if is_marked:
                            marked_list.remove(qid)
                            if qid in qstate["flagged"]:
                                qstate["flagged"].remove(qid)
                        else:
                            marked_list.append(qid)
                            if qid not in qstate["flagged"]:
                                qstate["flagged"].append(qid)
                        st.rerun(scope="fragment")

                    if ab3.button("← Prev", disabled=(idx == 0), key=f"prev_{sid_sess}", width="stretch"):
                        _flush_time()
                        qstate["q_idx"] = max(0, idx - 1)
                        st.rerun(scope="fragment")

                    if qstate["feedback_mode"] and not show_rev:
                        if ab4.button("Check Answer", key=f"chk_{sid_sess}", type="primary", width="stretch"):
                            qstate.setdefault("checked", []).append(qid)
                            st.rerun(scope="fragment")
                    else:
                        if ab4.button("Save & Next →", disabled=(idx >= n_tot - 1), key=f"next_{sid_sess}", type="primary", width="stretch"):
                            _flush_time()
                            qstate["q_idx"] = min(n_tot - 1, idx + 1)
                            st.rerun(scope="fragment")

                st.caption("Shortcuts: `1–4` / `A–D` pick · `5` / `E` skip · `M` mark · `←` / `→` / `Enter` navigate")

                # Instant Feedback Drawer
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
                        f"**{out_lbl}** ({delta_v:+.2f}) · Official: **{cur['correct_option']}** · "
                        f"{booklet_label(cur.get('booklet_refs', ''))}"
                    )
                    if cur.get("explanation_text"):
                        _expl_prev, _expl_trunc = preview_explanation(cur["explanation_text"])
                        st.caption(f"**Explanation:** {_expl_prev}")
                        if _expl_trunc:
                            with st.expander("Show full explanation"):
                                st.write(str(cur["explanation_text"]))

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

                if qstate["mode"] == "CA_PATTERN_LAB" or (subj_s == "CURRENT_AFFAIRS" and show_rev):
                    with st.container(border=True):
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
        with col_rail:
            with st.container(border=True):
                counts = palette_state_counts(qs, qstate)
                answered_total = counts["ANSWERED"] + counts["ANSWERED_MARKED"]
                st.progress(answered_total / max(1, n_tot), text=f"Progress: {answered_total} / {n_tot}")

                st.html(
                    "<div class='ef-pal-legend'>"
                    f"<div class='ef-pal-leg-item'><span class='ef-dot ef-dot-ans'></span> Answered ({counts['ANSWERED']})</div>"
                    f"<div class='ef-pal-leg-item'><span class='ef-dot ef-dot-ansmrk'></span> Answered + marked ({counts['ANSWERED_MARKED']})</div>"
                    f"<div class='ef-pal-leg-item'><span class='ef-dot ef-dot-mrk'></span> Marked ({counts['MARKED']})</div>"
                    f"<div class='ef-pal-leg-item'><span class='ef-dot ef-dot-unans'></span> Seen, blank ({counts['UNANSWERED']})</div>"
                    f"<div class='ef-pal-leg-item'><span class='ef-dot ef-dot-nv'></span> Not visited ({counts['NOT_VISITED']})</div>"
                    "</div>"
                )

                with st.expander(f"Question Palette ({answered_total}/{n_tot})", expanded=default_pal_exp):
                    with st.container(key="pal_grid"):
                        # Row-major grid (1,2,3… left→right, top→bottom) so visual
                        # order and screen-reader/DOM order agree.
                        for _row_start in range(0, n_tot, 5):
                            _row_cols = st.columns(5, gap="small")
                            for _off in range(5):
                                qi = _row_start + _off
                                if qi >= n_tot:
                                    break
                                q_k = str(qs[qi]["question_id"])
                                p_state = resolve_palette_state(q_k, qstate)
                                p_code = PALETTE_CODE_MAP[p_state]
                                cur_tag = "_cur" if qi == idx else ""
                                with _row_cols[_off]:
                                    with st.container(key=f"pal_{p_code}{cur_tag}_{sid_sess}_{qi}"):
                                        if st.button(
                                            f"{qi + 1}",
                                            key=f"dot_{sid_sess}_{qi}",
                                            help=f"Q{qi + 1}: {p_state.replace('_', ' ').title()}",
                                            width="stretch",
                                        ):
                                            _flush_time()
                                            qstate["q_idx"] = qi
                                            st.rerun(scope="fragment")

                st.write("")
                if st.button("Review & submit…", type="primary", key=f"sub_rail_{sid_sess}", width="stretch"):
                    _submit_dialog()

    _runner_fragment()
