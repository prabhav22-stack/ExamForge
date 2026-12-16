"""
tests/test_wp30_pyq_tester.py
WP30 Verification: Unified PYQ Bank integrity, +1/-1/3/Option-E scoring math,
SQLite persistence & mock_logs.csv sync, analytics, and headless 8-tab smoke test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.portfolio_optimisation.mock_tracker import load_or_init_mock_logs, update_proficiency_from_mocks
from core.practice.analytics import (
    compute_confidence_ev_audit,
    compute_score_summary,
    compute_unit_diagnostics,
    select_adaptive_questions,
)
from core.practice.attempt_store import (
    NEG_PENALTY,
    load_attempts_df,
    load_sessions_df,
    save_session_attempts,
    score_response,
    sync_to_mock_logs,
)
from core.practice.question_bank import VALID_OPTIONS, load_practice_bundle, load_unified_question_bank

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp30_question_bank_integrity():
    proc = REPO_ROOT / "data" / "processed"
    bank = load_unified_question_bank(
        proc / "bpsc_classified_corpus.csv",
        proc / "eduteria_pyq_reference.parquet",
        proc / "72ND_BPSC_FORECAST_MASTER.json",
        include_pre66=True,
    )
    assert len(bank) > 1000, f"Expected > 1000 valid questions, got {len(bank)}"
    assert bank["correct_option"].isin(VALID_OPTIONS).all()
    assert (bank["stem_en"].str.len() > 0).all()
    assert (bank["option_a"].str.len() > 0).any()
    post66 = bank[~bank["is_pre_66th"].astype(bool)]
    assert (post66["booklet_refs"].str.len() > 0).all()
    assert (post66["unit_id"].str.len() > 0).all()


def test_wp30_scoring_and_option_e_math():
    assert score_response("A", "A", enforce_blank_penalty=True) == ("CORRECT", 1.0)
    out_w, val_w = score_response("B", "A", enforce_blank_penalty=True)
    assert out_w == "WRONG" and abs(val_w + NEG_PENALTY) < 1e-9

    assert score_response("E", "E") == ("CORRECT", 1.0)
    assert score_response("SKIP", "E") == ("SKIPPED_E", 0.0)
    assert score_response("E", "A", enforce_blank_penalty=True) == ("SKIPPED_E", 0.0)
    out_b1, val_b1 = score_response("", "A", enforce_blank_penalty=True)
    assert out_b1 == "BLANK_PENALTY" and abs(val_b1 + NEG_PENALTY) < 1e-9
    assert score_response("", "A", enforce_blank_penalty=False) == ("SKIPPED_E", 0.0)


def test_wp30_sqlite_persistence_analytics_and_mock_sync(tmp_path: Path):
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]
    master = json.loads((REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))

    q20 = select_adaptive_questions(bank, pd.DataFrame(), mode="TOPIC_PRACTICE", n_questions=20, seed=42)
    assert len(q20) == 20

    att_rows = []
    tags = ["SURE", "FIFTY_FIFTY", "GUESS"]
    for i, (_, q) in enumerate(q20.iterrows()):
        cor = str(q["correct_option"])
        if i < 10:
            sel = cor
        elif i < 15:
            sel = "B" if cor != "B" else "A"
        elif i < 18:
            sel = "SKIP"
        else:
            sel = ""
        out_lbl, _ = score_response(sel, cor, enforce_blank_penalty=True)
        att_rows.append({
            "attempt_id": f"SES_TEST_{i:03d}",
            "question_id": q["question_id"],
            "exam_cycle": q["exam_cycle"],
            "subject_id": q["subject_id"],
            "unit_id": q["unit_id"],
            "subtopic_id": q["subtopic_id"],
            "selected_option": sel,
            "correct_option": cor,
            "outcome": out_lbl,
            "confidence_tag": tags[i % 3],
            "error_tag": "FACT_GAP" if out_lbl in {"WRONG", "BLANK_PENALTY"} else "NONE",
            "time_spent_sec": 45.0,
        })

    db_path = tmp_path / "pyq_attempts.sqlite"
    mock_csv = tmp_path / "mock_logs.csv"
    res_s = save_session_attempts(db_path, "SES_TEST", "TOPIC_PRACTICE", att_rows, duration_sec=900.0)
    assert res_s["correct"] == 10
    assert res_s["wrong"] == 5
    assert res_s["skipped_e"] == 3
    assert res_s["blank_penalized"] == 2
    assert abs(res_s["net_score"] - (10.0 - 7.0 / 3.0)) < 1e-3

    s_df = load_sessions_df(db_path)
    a_df = load_attempts_df(db_path)
    assert len(s_df) == 1 and len(a_df) == 20

    sc_sum = compute_score_summary(a_df)
    assert abs(sc_sum["net_score"] - (10.0 - 7.0 / 3.0)) < 1e-3

    udiag = compute_unit_diagnostics(a_df, master)
    assert len(udiag) == 43
    assert (udiag["attempted"] > 0).any()

    ev = compute_confidence_ev_audit(a_df)
    assert set(ev["confidence_tag"]) == {"SURE", "FIFTY_FIFTY", "GUESS", "NONE"}

    synced_df = sync_to_mock_logs(db_path, mock_csv)
    assert not synced_df.empty
    loaded_mocks = load_or_init_mock_logs(mock_csv)
    assert not loaded_mocks.isna().any().any()

    # Feed into mock_tracker.update_proficiency_from_mocks cleanly
    unit_ids = [u["unit_id"] for u in master["unit_forecast"]["units"]]
    unit_subjects = [u["subject_id"] for u in master["unit_forecast"]["units"]]
    prep_df = pd.read_csv(REPO_ROOT / "data" / "personal" / "prep_state.csv")
    mc_dummy = np.ones((50, len(unit_ids)), dtype=float)
    upd = update_proficiency_from_mocks(prep_df, loaded_mocks, mc_dummy, unit_ids, unit_subjects)
    assert len(upd["updated_eta_curr"]) == len(unit_ids)
    assert not np.isnan(upd["updated_eta_curr"]).any()


def test_wp30_headless_8tab_smoke():
    app = pytest.importorskip("app", reason="Legacy Streamlit app archived to archive/streamlit/")
    bundle = app.load_portal_bundle(REPO_ROOT)
    assert bundle["ready"] is True
    payloads = app.build_tab_payloads(bundle)
    assert len(payloads) == 6
    pb = load_practice_bundle(REPO_ROOT)
    assert pb["ready"] is True
    assert len(pb["bank_df"]) > 1000
