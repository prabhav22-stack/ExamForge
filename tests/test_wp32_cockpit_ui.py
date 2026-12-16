"""
tests/test_wp32_cockpit_ui.py
WP32 Verification: Dynamic optimum daily target, DAILY_MIXED_CAPSULE subject-weighted mixer,
and 4-page headless cockpit AppTest (including 1-click preset launch).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from core.practice.analytics import compute_optimal_daily_target, select_questions
from core.practice.question_bank import load_practice_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp32_optimal_daily_target():
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]
    assert len(bank) >= 150

    # 40 days before 2027-01-17 -> 2026-12-08
    res_40 = compute_optimal_daily_target(bank, pd.DataFrame(), pd.DataFrame(), exam_date=date(2027, 1, 17), today="2026-12-08")
    assert res_40["days_remaining"] == 40
    assert 40 <= res_40["recommended_daily_qs"] <= 55

    # Fewer days remaining -> higher daily target (capped at 150)
    res_15 = compute_optimal_daily_target(bank, pd.DataFrame(), pd.DataFrame(), exam_date=date(2027, 1, 17), today="2027-01-02")
    assert res_15["recommended_daily_qs"] > res_40["recommended_daily_qs"]
    assert res_15["recommended_daily_qs"] <= 150

    # Due reviews increase required daily target
    vault_due = pd.DataFrame([
        {"question_id": str(bank.iloc[i]["question_id"]), "review_stage": 0, "next_review_date": "2026-12-01"}
        for i in range(40)
    ])
    res_due = compute_optimal_daily_target(bank, pd.DataFrame(), vault_due, exam_date=date(2027, 1, 17), today="2026-12-08")
    assert res_due["due_review_count"] == 40
    assert res_due["recommended_daily_qs"] >= res_40["recommended_daily_qs"]


def test_wp32_daily_mixed_capsule_distribution():
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]

    due_qids = [str(bank.iloc[i]["question_id"]) for i in range(5)]
    vault_df = pd.DataFrame([
        {"question_id": qid, "review_stage": 0, "next_review_date": "2026-12-01", "bookmarked": False}
        for qid in due_qids
    ])

    cap = select_questions(
        bank_df=bank,
        attempts_df=pd.DataFrame(),
        vault_df=vault_df,
        mode="DAILY_MIXED_CAPSULE",
        n_questions=35,
        unseen_first=True,
        seed=42,
        today="2026-12-08",
    )
    assert len(cap) == 35
    assert cap["question_id"].is_unique
    # All 5 due questions included (5 <= 35 // 4 = 8)
    assert set(due_qids).issubset(set(cap["question_id"].astype(str)))
    # Multiple subjects represented proportionally
    subj_counts = cap["subject_id"].value_counts()
    assert len(subj_counts) >= 5


def test_wp32_headless_cockpit_and_quick_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path / "personal"))
    from streamlit.testing.v1 import AppTest
    app = pytest.importorskip("app", reason="Legacy Streamlit app archived to archive/streamlit/")
    import ui.page_ledger
    import ui.page_mistake_vault
    import ui.page_syllabus_ref
    import ui.page_test_studio
    import ui.styles

    payload = app.build_studio_payloads(REPO_ROOT)
    assert payload["ready"] is True

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert len(at.exception) == 0, f"Initial cockpit raised: {at.exception}"

    # Click 1-click Evening Mixed Capsule launcher
    capsule_btns = [b for b in at.button if "Mixed Capsule" in (b.label or "") or "Evening Capsule" in (b.label or "")]
    assert len(capsule_btns) == 1
    capsule_btns[0].click().run()
    assert len(at.exception) == 0, f"Mixed Capsule launch raised: {at.exception}"
    assert "wp31_quiz" in at.session_state
    assert at.session_state["wp31_quiz"]["mode"] == "DAILY_MIXED_CAPSULE"
    assert len(at.session_state["wp31_quiz"]["questions"]) >= 20
