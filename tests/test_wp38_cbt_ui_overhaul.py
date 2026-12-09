"""
tests/test_wp38_cbt_ui_overhaul.py
WP38 Verification: 5-state palette state machine, stem & option formatting,
keyboard shortcut input-focus guard, report card helpers, and headless 5-page smoke tests.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd

import app
from core.practice.attempt_store import AttemptStore, score_response
from core.practice.question_bank import load_practice_bundle
from ui.components.exam_runner import (
    build_submit_summary_counts,
    compute_timer_status,
    format_question_stem_html,
    inject_keyboard_shortcuts,
    new_quiz_state,
    palette_state_counts,
    resolve_palette_state,
)
from ui.components.report_card import build_subject_breakdown_df, filter_solution_indices

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_questions_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "question_id": "71st_Q1",
            "exam_cycle": "71st",
            "is_pre_66th": False,
            "subject_id": "HISTORY",
            "unit_id": "HIS_REFORMS_PRESS_EDUCATION",
            "subtopic_id": "HIS_REF_SOCIO_RELIGIOUS",
            "stem_en": "Consider the following statements: 1. Raja Ram Mohan Roy founded Brahmo Samaj. 2. It opposed idol worship. Select the correct answer:",
            "stem_hi": "",
            "option_a": "1 only",
            "option_b": "2 only",
            "option_c": "Both 1 and 2",
            "option_d": "Neither 1 nor 2",
            "option_e": "Skip / Unattempted (0 marks)",
            "correct_option": "C",
            "explanation_text": "Founded in 1828.",
            "booklet_refs": "MODERN_UDAAN p.14",
        },
        {
            "question_id": "66th_Q2",
            "exam_cycle": "66th",
            "is_pre_66th": False,
            "subject_id": "POLITY",
            "unit_id": "POL_CONSTITUTION_RIGHTS",
            "subtopic_id": "POL_CON_FUNDAMENTAL_RIGHTS",
            "stem_en": "Match List-I with List-II: List-I A. Art 14 B. Art 19 List-II 1. Equality 2. Freedom",
            "stem_hi": "",
            "option_a": "A-1, B-2",
            "option_b": "A-2, B-1",
            "option_c": "Both",
            "option_d": "None",
            "option_e": "None of the above / More than one of the above",
            "correct_option": "A",
            "explanation_text": "Article 14 covers equality.",
            "booklet_refs": "POLITY_UDAAN p.22",
        },
        {
            "question_id": "70th_Q3",
            "exam_cycle": "70th",
            "is_pre_66th": False,
            "subject_id": "ECONOMY",
            "unit_id": "ECO_FISCAL_PLANNING",
            "subtopic_id": "ECO_FIS_TAXATION_GST",
            "stem_en": "Which tax was subsumed into GST?",
            "stem_hi": "",
            "option_a": "VAT",
            "option_b": "Income Tax",
            "option_c": "Customs Duty",
            "option_d": "Stamp Duty",
            "option_e": "Skip / Unattempted (0 marks)",
            "correct_option": "A",
            "explanation_text": "State VAT was subsumed.",
            "booklet_refs": "ECONOMY_QRB p.18",
        },
    ])


def test_wp38_five_state_palette_transitions():
    qdf = _sample_questions_df()
    qs = new_quiz_state("DAILY_MIXED_CAPSULE", "ALL", qdf, feedback=False, blank_pen=True)

    # Initial state: Q1 visited & blank -> UNANSWERED; Q2 & Q3 -> NOT_VISITED
    assert resolve_palette_state("71st_Q1", qs) == "UNANSWERED"
    assert resolve_palette_state("66th_Q2", qs) == "NOT_VISITED"
    assert resolve_palette_state("70th_Q3", qs) == "NOT_VISITED"

    # Answer Q1 -> ANSWERED; mark Q1 -> ANSWERED_MARKED
    qs["answers"]["71st_Q1"] = "C"
    assert resolve_palette_state("71st_Q1", qs) == "ANSWERED"
    qs["marked"].append("71st_Q1")
    assert resolve_palette_state("71st_Q1", qs) == "ANSWERED_MARKED"

    # Clear response on Q1 -> MARKED; unmark Q1 -> UNANSWERED
    qs["answers"].pop("71st_Q1", None)
    assert resolve_palette_state("71st_Q1", qs) == "MARKED"
    qs["marked"].remove("71st_Q1")
    assert resolve_palette_state("71st_Q1", qs) == "UNANSWERED"

    # Visit Q2 (5-option) and skip via SKIP -> ANSWERED in palette, counted as skipped_0 in submit summary
    qs["visited"].append("66th_Q2")
    qs["answers"]["66th_Q2"] = "SKIP"
    assert resolve_palette_state("66th_Q2", qs) == "ANSWERED"

    # Visit Q3 (4-option) and skip via Option E -> ANSWERED in palette, skipped_0 in submit summary
    qs["visited"].append("70th_Q3")
    qs["answers"]["70th_Q3"] = "E"
    assert resolve_palette_state("70th_Q3", qs) == "ANSWERED"

    counts = palette_state_counts(qs["questions"], qs)
    assert counts == {"ANSWERED": 2, "UNANSWERED": 1, "MARKED": 0, "ANSWERED_MARKED": 0, "NOT_VISITED": 0}

    sub_counts = build_submit_summary_counts(qs)
    assert sub_counts == {"total": 3, "answered": 0, "skipped_0": 2, "marked_for_review": 0, "unanswered_blank": 1}


def test_wp38_stem_formatter_timer_and_keyboard_guard():
    qdf = _sample_questions_df()
    orig_stem_1 = str(qdf.iloc[0]["stem_en"])
    orig_stem_2 = str(qdf.iloc[1]["stem_en"])

    html_1 = format_question_stem_html(orig_stem_1)
    assert "ef-stem-sub" in html_1
    assert "1. Raja Ram Mohan Roy" in html_1
    assert "2. It opposed idol worship." in html_1

    html_2 = format_question_stem_html(orig_stem_2)
    assert "ef-stem-sub" in html_2
    assert "List-I" in html_2 and "List-II" in html_2

    # Ensure XSS escaping works and underlying stem / answer key stay untouched
    xss_html = format_question_stem_html("<script>alert(1)</script>")
    assert "<script>" not in xss_html and "&lt;script&gt;" in xss_html
    assert str(qdf.iloc[0]["stem_en"]) == orig_stem_1
    assert str(qdf.iloc[0]["correct_option"]) == "C"

    # Verify keyboard shortcut JS guards against input/textarea/select focus
    src = inspect.getsource(inject_keyboard_shortcuts)
    assert "tag === 'input' || tag === 'textarea' || tag === 'select'" in src
    assert "isContentEditable" in src

    # Timer status check (warn/crit thresholds for timed capsule)
    qs = new_quiz_state("DAILY_MIXED_CAPSULE", "ALL", qdf, feedback=False, blank_pen=True)
    # Budget for 3 Qs = max(600, 3*48) = 600s
    t0 = qs["start_ts"]
    assert compute_timer_status(qs, now_ts=t0 + 60)["tier"] == "normal"
    assert compute_timer_status(qs, now_ts=t0 + 500)["tier"] == "warn"
    assert compute_timer_status(qs, now_ts=t0 + 580)["tier"] == "crit"


def test_wp38_report_card_filters_and_subject_breakdown():
    qdf = _sample_questions_df()
    qs = new_quiz_state("DAILY_SUBJECT_DRILL", "ALL", qdf, feedback=True, blank_pen=False)
    qs["answers"]["71st_Q1"] = "C"  # Correct
    qs["answers"]["66th_Q2"] = "B"  # Wrong (substantive E paper)
    qs["answers"]["70th_Q3"] = "E"  # Skipped (4-opt paper)
    qs["marked"].append("66th_Q2")

    assert filter_solution_indices(qs["questions"], qs, "All") == [0, 1, 2]
    assert filter_solution_indices(qs["questions"], qs, "Correct") == [0]
    assert filter_solution_indices(qs["questions"], qs, "Wrong") == [1]
    assert filter_solution_indices(qs["questions"], qs, "Skipped") == [2]
    assert filter_solution_indices(qs["questions"], qs, "Marked") == [1]

    bdf = build_subject_breakdown_df(qs["questions"], qs)
    assert set(bdf["Subject"]) == {"HISTORY", "POLITY", "ECONOMY"}
    hist_row = bdf[bdf["Subject"] == "HISTORY"].iloc[0]
    assert hist_row["Correct"] == 1 and hist_row["Net"] == 1.0


def test_wp38_headless_5page_imports_and_smoke(tmp_path: Path):
    from streamlit.testing.v1 import AppTest
    import ui.components.exam_runner
    import ui.components.report_card
    import ui.page_ledger
    import ui.page_mistake_vault
    import ui.page_settings
    import ui.page_syllabus_ref
    import ui.page_test_studio
    import ui.styles

    # Cold-start + populated AttemptStore smoke checks
    cold_store = AttemptStore(json_path=tmp_path / "cold.json", github_token="", github_repo="")
    assert cold_store.load_attempts_df().empty
    assert cold_store.load_vault_df().empty

    pb = load_practice_bundle(REPO_ROOT)
    assert pb["ready"] is True
    qdf = pb["bank_df"].head(3).copy()
    pop_store = AttemptStore(json_path=tmp_path / "pop.json", github_token="", github_repo="")
    rows = []
    for i, (_, q) in enumerate(qdf.iterrows()):
        cor = str(q["correct_option"])
        sel = cor if i == 0 else ("B" if cor != "B" else "A")
        out_l, _ = score_response(sel, cor, enforce_blank_penalty=False)
        rows.append({
            "attempt_id": f"POP_{i:03d}",
            "question_id": q["question_id"],
            "exam_cycle": q["exam_cycle"],
            "subject_id": q["subject_id"],
            "unit_id": q["unit_id"],
            "subtopic_id": q["subtopic_id"],
            "selected_option": sel,
            "correct_option": cor,
            "outcome": out_l,
        })
    pop_store.save_session_attempts("POP_1", "DAILY_SUBJECT_DRILL", rows)
    assert len(pop_store.load_attempts_df()) == 3
    assert len(pop_store.load_vault_df()) == 2

    payload = app.build_studio_payloads(REPO_ROOT)
    assert payload["ready"] is True

    # AppTest cold-start boot + launch Evening Capsule + enter Exam Focus Mode
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert len(at.exception) == 0, f"WP38 AppTest boot raised: {at.exception}"
    assert len(at.sidebar.number_input) == 0

    cap_btns = [b for b in at.button if "Evening Capsule" in (b.label or "")]
    assert len(cap_btns) == 1
    cap_btns[0].click().run()
    assert len(at.exception) == 0, f"WP38 Evening Capsule runner raised: {at.exception}"
    assert "wp31_quiz" in at.session_state
    assert "active_session" in at.session_state
