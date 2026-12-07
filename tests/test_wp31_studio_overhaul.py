"""
tests/test_wp31_studio_overhaul.py
WP31 Verification: Unified PYQ Bank + watchlist matching, Dual-backend AttemptStore,
spaced-repetition transitions, pacing radar, streak/coverage, and 4-page headless UI smoke.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import app
from core.portfolio_optimisation.mock_tracker import load_or_init_mock_logs, update_proficiency_from_mocks
from core.practice.analytics import (
    compute_confidence_ev_audit,
    compute_pacing_radar,
    compute_streak_and_coverage,
    select_questions,
    update_spaced_review,
)
from core.practice.attempt_store import AttemptStore, score_response, sync_to_mock_logs
from core.practice.question_bank import load_practice_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp31_bank_and_watchlist_matching():
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]
    assert len(bank) > 1000
    assert "is_distractor_watchlist" in bank.columns
    assert int(bank["is_distractor_watchlist"].sum()) > 0
    assert (bank["explanation_text"].str.len() > 0).any()


def test_wp31_dual_backend_spaced_review_and_sync(tmp_path: Path):
    db_path = tmp_path / "wp31.sqlite"
    store = AttemptStore(db_url="", sqlite_path=db_path)
    assert store.backend_label == "Local SQLite"
    assert store.is_postgres is False

    # Verify Postgres parameterized SQL builder syntax without requiring live Postgres server
    pg_dummy = AttemptStore.__new__(AttemptStore)
    pg_dummy.is_postgres = True
    pg_dummy.ph = "%s"
    sql_pg = pg_dummy._upsert_sql("user_settings", ["key", "value"], "key")
    assert "%s, %s" in sql_pg and "ON CONFLICT (key) DO UPDATE SET" in sql_pg

    # Spaced repetition transitions: wrong -> +1d stage 0, correct 0->1 (+3d), 1->2 (+7d), 2->3 (mastered)
    today = "2026-12-07"
    d0 = date.fromisoformat(today)
    assert update_spaced_review({"review_stage": 2}, "WRONG", today=today) == (0, (d0 + timedelta(days=1)).isoformat())
    assert update_spaced_review({"review_stage": 0}, "CORRECT", today=today) == (1, (d0 + timedelta(days=3)).isoformat())
    assert update_spaced_review({"review_stage": 1}, "CORRECT", today=today) == (2, (d0 + timedelta(days=7)).isoformat())
    assert update_spaced_review({"review_stage": 2}, "CORRECT", today=today) == (3, "9999-12-31")

    # Scoring + session persistence + vault + sync_to_mock_logs
    pb = load_practice_bundle(REPO_ROOT)
    q10 = select_questions(pb["bank_df"], pd.DataFrame(), mode="DAILY_SUBJECT_DRILL", n_questions=10, seed=42)
    rows = []
    for i, (_, q) in enumerate(q10.iterrows()):
        cor = str(q["correct_option"])
        sel = cor if i < 6 else ("B" if cor != "B" else "A")
        out_l, _ = score_response(sel, cor, enforce_blank_penalty=True)
        rows.append({
            "attempt_id": f"S1_{i:03d}",
            "question_id": q["question_id"],
            "exam_cycle": q["exam_cycle"],
            "subject_id": q["subject_id"],
            "unit_id": q["unit_id"],
            "subtopic_id": q["subtopic_id"],
            "selected_option": sel,
            "correct_option": cor,
            "outcome": out_l,
            "confidence_tag": "SURE" if i < 6 else "GUESS",
            "error_tag": "CONCEPT_TRAP" if out_l == "WRONG" else "NONE",
            "time_spent_sec": 60.0 if i >= 6 else 8.0,
        })
    sm = store.save_session_attempts("S1", "DAILY_SUBJECT_DRILL", rows, duration_sec=400.0, subject_filter="ALL")
    assert abs(sm["net_score"] - (6.0 - 4.0 / 3.0)) < 1e-3

    vault = store.load_vault_df()
    assert len(vault) == 4  # 4 wrong answers added to Mistake Vault

    mock_csv = tmp_path / "mock_logs.csv"
    sync_to_mock_logs(store, mock_csv)
    loaded = load_or_init_mock_logs(mock_csv)
    assert not loaded.isna().any().any()

    master = json.loads((REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    uids = [u["unit_id"] for u in master["unit_forecast"]["units"]]
    usubjs = [u["subject_id"] for u in master["unit_forecast"]["units"]]
    prep_df = pd.read_csv(REPO_ROOT / "data" / "personal" / "prep_state.csv")
    upd = update_proficiency_from_mocks(prep_df, loaded, np.ones((20, len(uids))), uids, usubjs)
    assert not np.isnan(upd["updated_eta_curr"]).any()


def test_wp31_analytics_pacing_and_streak():
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]
    today = date.today().isoformat()
    yday = (date.today() - timedelta(days=1)).isoformat()

    syn_att = pd.DataFrame([
        {"question_id": bank.iloc[0]["question_id"], "unit_id": "HIS_ANCIENT", "outcome": "WRONG", "confidence_tag": "GUESS", "time_spent_sec": 65.0, "created_at": f"{today}T10:00:00"},
        {"question_id": bank.iloc[1]["question_id"], "unit_id": "HIS_ANCIENT", "outcome": "WRONG", "confidence_tag": "GUESS", "time_spent_sec": 60.0, "created_at": f"{today}T10:01:00"},
        {"question_id": bank.iloc[2]["question_id"], "unit_id": "GEO_INDIAN", "outcome": "WRONG", "confidence_tag": "SURE", "time_spent_sec": 8.0, "created_at": f"{yday}T09:00:00"},
        {"question_id": bank.iloc[3]["question_id"], "unit_id": "GEO_INDIAN", "outcome": "CORRECT", "confidence_tag": "SURE", "time_spent_sec": 30.0, "created_at": f"{yday}T09:01:00"},
    ])
    ev = compute_confidence_ev_audit(syn_att)
    guess_row = ev[ev["confidence_tag"] == "GUESS"].iloc[0]
    assert bool(guess_row["below_25pct_breakeven"]) is True

    radar = compute_pacing_radar(syn_att)
    assert "HIS_ANCIENT" in set(radar["time_trap_units"]["unit_id"])
    assert radar["rushed_mistake_count"] == 1

    sc = compute_streak_and_coverage(bank, syn_att, daily_target=30, today=today)
    assert sc["today_qs"] == 2
    assert sc["streak_days"] == 2


def test_wp31_headless_4page_studio_and_apptest():
    from streamlit.testing.v1 import AppTest
    import ui.page_ledger
    import ui.page_mistake_vault
    import ui.page_syllabus_ref
    import ui.page_test_studio

    payload = app.build_studio_payloads(REPO_ROOT)
    assert payload["ready"] is True
    assert len(payload["bank_df"]) > 1000

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert len(at.exception) == 0, f"AppTest raised exceptions: {at.exception}"
