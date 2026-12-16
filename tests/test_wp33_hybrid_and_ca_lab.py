"""
tests/test_wp33_hybrid_and_ca_lab.py
WP33 Verification: 60/40 Hybrid Routine, Final-15-Days Auto-Taper,
Special Current Affairs Pattern Lab (recency-first, 2026-27 update hooks, ledger hygiene),
backward compatibility with older pyq_ledger.json, and headless AppTest.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from core.practice.analytics import (
    _cycle_num,
    compute_daily_routine_plan,
    compute_today_split_progress,
    select_ca_pattern_questions,
    select_questions,
)
from core.practice.attempt_store import AttemptStore, score_response, sync_to_mock_logs
from core.practice.question_bank import load_practice_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp33_hybrid_split_and_taper(tmp_path: Path):
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]

    # 1. SAME_DAY_TWO_SUBJECT exact 10 + 10 split
    q20 = select_questions(
        bank_df=bank,
        attempts_df=pd.DataFrame(),
        mode="SAME_DAY_TWO_SUBJECT",
        filters={"subjects": ["HISTORY", "POLITY"]},
        n_questions=20,
        unseen_first=True,
        seed=42,
    )
    assert len(q20) == 20
    assert q20["question_id"].is_unique
    vc = q20["subject_id"].value_counts()
    assert int(vc["HISTORY"]) == 10
    assert int(vc["POLITY"]) == 10

    # 2. Final-15-Days Auto-Taper
    p40 = compute_daily_routine_plan(today="2026-12-08", exam_date=date(2027, 1, 17), optimal_daily_qs=50)
    assert p40["days_remaining"] == 40
    assert p40["phase"] == "HYBRID_60_40"
    assert p40["same_day_target"] == 20
    assert p40["mixed_target"] == 30

    p12 = compute_daily_routine_plan(today="2027-01-05", exam_date=date(2027, 1, 17), optimal_daily_qs=50)
    assert p12["days_remaining"] == 12
    assert p12["phase"] == "FINAL_TAPER_MIXED"
    assert p12["same_day_target"] == 0
    assert p12["mixed_target"] == 50


def test_wp33_ca_pattern_lab_and_ledger_hygiene(tmp_path: Path):
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]

    # Recency-first across all cycles
    ca_all = select_ca_pattern_questions(
        bank_df=bank,
        attempts_df=pd.DataFrame(),
        recency="All Cycles (47th-71st)", today="2026-12-12",
        scope="All CA",
        n_questions=25,
    )
    assert len(ca_all) > 0
    assert (ca_all["subject_id"] == "CURRENT_AFFAIRS").all()
    cyc_nums = [_cycle_num(c) for c in ca_all["exam_cycle"]]
    assert cyc_nums == sorted(cyc_nums, reverse=True)

    # Bihar-Context CA Only + Unit filter
    ca_bih = select_ca_pattern_questions(
        bank_df=bank,
        attempts_df=pd.DataFrame(),
        recency="All Cycles (47th-71st)", today="2026-12-12",
        scope="Bihar-Context CA Only",
        ca_units=["CA_BIHAR_STATE"],
        n_questions=15,
    )
    assert len(ca_bih) > 0
    assert (ca_bih["is_bihar_context"].astype(bool)).all()
    assert (ca_bih["unit_id"] == "CA_BIHAR_STATE").all()

    # Ledger hygiene: CA_PATTERN_LAB sets exclude_from_score_pace=True and does not enter mock_logs.csv
    ledger_p = tmp_path / "pyq_ledger.json"
    store = AttemptStore(json_path=ledger_p, github_token="", github_repo="")

    ca_rows = []
    for i, (_, q) in enumerate(ca_bih.head(5).iterrows()):
        cor = str(q["correct_option"])
        sel = "B" if cor != "B" else "A"
        out_l, _ = score_response(sel, cor, enforce_blank_penalty=False)
        ca_rows.append({
            "attempt_id": f"CA1_{i:03d}",
            "question_id": q["question_id"],
            "exam_cycle": q["exam_cycle"],
            "subject_id": q["subject_id"],
            "unit_id": q["unit_id"],
            "subtopic_id": q["subtopic_id"],
            "selected_option": sel,
            "correct_option": cor,
            "outcome": out_l,
        })
    store.save_session_attempts("CA1", "CA_PATTERN_LAB", ca_rows)
    store.upsert_vault_item(str(ca_bih.iloc[0]["question_id"]), ca_update_note="2026-27 Bihar Budget updated figure")

    sess_df = store.load_sessions_df()
    assert bool(sess_df.iloc[0]["exclude_from_score_pace"]) is True

    vault_df = store.load_vault_df()
    assert bool(vault_df[vault_df["question_id"] == str(ca_bih.iloc[0]["question_id"])].iloc[0]["is_ca_update_hook"]) is True

    mock_csv = tmp_path / "mock_logs.csv"
    synced = sync_to_mock_logs(store, mock_csv)
    assert synced.empty

    split = compute_today_split_progress(sess_df, store.load_attempts_df())
    assert split["ca_lab_done"] == len(ca_rows)
    assert split["total_done"] == len(ca_rows)


def test_wp33_backward_compatible_old_ledger_and_apptest(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path / "personal"))
    from streamlit.testing.v1 import AppTest

    old_ledger = tmp_path / "old_ledger.json"
    old_ledger.write_text(
        json.dumps({
            "sessions": [{
                "session_id": "OLD_1",
                "mode": "DAILY_SUBJECT_DRILL",
                "subject_filter": "HISTORY",
                "started_at": "2026-12-07T10:00:00+00:00",
                "completed_at": "2026-12-07T10:15:00+00:00",
                "total_questions": 1,
                "attempted": 1,
                "correct": 1,
                "wrong": 0,
                "skipped_e": 0,
                "blank_penalized": 0,
                "net_score": 1.0,
                "scaled_150_score": 150.0,
                "duration_sec": 60.0,
            }],
            "attempts": [],
            "mistake_vault": [{
                "question_id": "71st_Q1",
                "bookmarked": True,
                "personal_note": "Old note",
                "error_tag": "NONE",
                "review_stage": 1,
                "next_review_date": "2026-12-10",
                "last_outcome": "WRONG",
                "updated_at": "2026-12-07T10:15:00+00:00",
            }],
            "user_settings": {"daily_q_target": "50"},
        }),
        encoding="utf-8",
    )
    store = AttemptStore(json_path=old_ledger, github_token="", github_repo="")
    s_df = store.load_sessions_df()
    v_df = store.load_vault_df()
    assert bool(s_df.iloc[0]["exclude_from_score_pace"]) is False
    assert bool(v_df.iloc[0]["is_ca_update_hook"]) is False
    assert v_df.iloc[0]["ca_update_note"] == ""

    app = pytest.importorskip("app", reason="Legacy Streamlit app archived to archive/streamlit/")
    payload = app.build_studio_payloads(REPO_ROOT)
    assert payload["ready"] is True

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert len(at.exception) == 0, f"WP33 Cockpit raised: {at.exception}"

    ca_btns = [b for b in at.button if "CA Pattern Lab" in (b.label or "")]
    assert len(ca_btns) == 1
    ca_btns[0].click().run()
    assert len(at.exception) == 0, f"CA Pattern Lab launch raised: {at.exception}"
    assert at.session_state["wp31_quiz"]["mode"] == "CA_PATTERN_LAB"
