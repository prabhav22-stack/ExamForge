"""
tests/test_wp35_diagnostics_backend.py
WP35 Verification: Recency-weighted Empirical-Bayes mastery, 43-unit & 134-subtopic focus ranking,
prescription card generation, and FastAPI REST endpoint contract tests.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.api import app as fastapi_app
from backend.diagnostics import compute_shrunk_mastery
from backend.schemas import (
    DiagnosticsSummaryResponse,
    FocusActionPlan,
    HealthResponse,
    SubtopicFocusRow,
    UnitMasteryRow,
)
from backend.service import DiagnosticService
from core.practice.question_bank import load_practice_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp35_shrunk_mastery_and_recency_math():
    today = "2026-12-08"
    d_today = date.fromisoformat(today)
    old_dt = (d_today - timedelta(days=28)).isoformat()

    # 1. Shrinkage on n=1: 0/1 and 1/1 never hit extreme 0.0 or 1.0
    df_n1 = pd.DataFrame([
        {"unit_id": "U_ZERO", "outcome": "WRONG", "error_tag": "NONE", "time_spent_sec": 30.0, "created_at": f"{today}T10:00:00"},
        {"unit_id": "U_ONE", "outcome": "CORRECT", "error_tag": "NONE", "time_spent_sec": 30.0, "created_at": f"{today}T10:00:00"},
    ])
    res_n1 = compute_shrunk_mastery(df_n1, "unit_id", ["U_ZERO", "U_ONE"], prior_strength=4.0, today=today)
    assert 0.0 < res_n1["U_ZERO"]["shrunk_mastery"] < 0.50
    assert 0.50 < res_n1["U_ONE"]["shrunk_mastery"] < 1.0

    # 2. Recency decay: recent CORRECT + old WRONG > old CORRECT + recent WRONG
    df_rec = pd.DataFrame([
        {"unit_id": "U_IMPROVING", "outcome": "WRONG", "error_tag": "NONE", "time_spent_sec": 25.0, "created_at": f"{old_dt}T10:00:00"},
        {"unit_id": "U_IMPROVING", "outcome": "CORRECT", "error_tag": "NONE", "time_spent_sec": 25.0, "created_at": f"{today}T10:00:00"},
        {"unit_id": "U_DECLINING", "outcome": "CORRECT", "error_tag": "NONE", "time_spent_sec": 25.0, "created_at": f"{old_dt}T10:00:00"},
        {"unit_id": "U_DECLINING", "outcome": "WRONG", "error_tag": "NONE", "time_spent_sec": 25.0, "created_at": f"{today}T10:00:00"},
    ])
    res_rec = compute_shrunk_mastery(df_rec, "unit_id", ["U_IMPROVING", "U_DECLINING"], prior_strength=4.0, half_life_days=14.0, today=today)
    assert res_rec["U_IMPROVING"]["shrunk_mastery"] > res_rec["U_DECLINING"]["shrunk_mastery"]


def test_wp35_unit_subtopic_ranking_and_prescriptions():
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]
    proc = REPO_ROOT / "data" / "processed"
    master = json.loads((proc / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    audit = json.loads((proc / "round3_audit_report.json").read_text(encoding="utf-8"))

    # Pick real questions from the top 2 units with non-empty subtopics
    post = bank[(~bank["is_pre_66th"].astype(bool)) & (bank["subtopic_id"].astype(str) != "")].copy()
    top_uids = post["unit_id"].value_counts().index[:2].tolist()
    u1_id, u2_id = str(top_uids[0]), str(top_uids[1])
    u1_rows = post[post["unit_id"] == u1_id].head(3)
    u2_rows = post[post["unit_id"] == u2_id].head(3)
    assert len(u1_rows) == 3 and len(u2_rows) == 3

    today = "2026-12-08"
    att_list = []
    for _, q in u1_rows.iterrows():
        att_list.append({
            "attempt_id": f"A_{q['question_id']}",
            "session_id": "S_SYN",
            "question_id": q["question_id"],
            "exam_cycle": q["exam_cycle"],
            "subject_id": q["subject_id"],
            "unit_id": q["unit_id"],
            "subtopic_id": q["subtopic_id"],
            "selected_option": "B",
            "correct_option": q["correct_option"],
            "outcome": "WRONG",
            "confidence_tag": "GUESS",
            "error_tag": "FACT_GAP",
            "time_spent_sec": 35.0,
            "created_at": f"{today}T10:00:00",
        })
    for _, q in u2_rows.iterrows():
        att_list.append({
            "attempt_id": f"A_{q['question_id']}",
            "session_id": "S_SYN",
            "question_id": q["question_id"],
            "exam_cycle": q["exam_cycle"],
            "subject_id": q["subject_id"],
            "unit_id": q["unit_id"],
            "subtopic_id": q["subtopic_id"],
            "selected_option": "C",
            "correct_option": q["correct_option"],
            "outcome": "WRONG",
            "confidence_tag": "GUESS",
            "error_tag": "SILLY_MISTAKE",
            "time_spent_sec": 8.0,  # rushed mistake < 12s
            "created_at": f"{today}T10:05:00",
        })

    att_df = pd.DataFrame(att_list)
    sess_df = pd.DataFrame([{"session_id": "S_SYN", "mode": "DAILY_SUBJECT_DRILL", "completed_at": f"{today}T10:10:00"}])
    vault_df = pd.DataFrame(columns=["question_id", "bookmarked", "personal_note", "error_tag", "review_stage", "next_review_date", "last_outcome", "updated_at", "ca_update_note", "is_ca_update_hook"])

    svc = DiagnosticService(bank, att_df, sess_df, vault_df, master, audit, today=today)
    plan = svc.get_action_plan(top_units=5, top_subtopics=10)

    top_unit_ids = {u.unit_id for u in plan.top_units[:2]}
    assert top_unit_ids == {u1_id, u2_id}

    fix_now_subs = {s.subtopic_id for s in svc.get_subtopic_focus_table(bucket="FIX_NOW")}
    expected_subs = set(u1_rows["subtopic_id"].astype(str)).union(set(u2_rows["subtopic_id"].astype(str)))
    assert expected_subs.issubset(fix_now_subs)

    cats = {c.category for c in plan.prescriptions}
    assert "SYLLABUS_LEAK" in cats
    assert "GUESSING_EV" in cats
    assert "PACING" in cats


def test_wp35_fastapi_endpoints():
    client = TestClient(fastapi_app)

    r_h = client.get("/v1/health")
    assert r_h.status_code == 200
    HealthResponse(**r_h.json())

    r_sum = client.get("/v1/diagnostics/summary")
    assert r_sum.status_code == 200
    summary = DiagnosticsSummaryResponse(**r_sum.json())
    assert len(summary.unit_focus) == 43
    assert len(summary.subtopic_focus) == 134

    r_u = client.get("/v1/diagnostics/units")
    assert r_u.status_code == 200
    assert len([UnitMasteryRow(**x) for x in r_u.json()]) == 43

    r_st = client.get("/v1/diagnostics/subtopics", params={"subject_id": "HISTORY"})
    assert r_st.status_code == 200
    st_rows = [SubtopicFocusRow(**x) for x in r_st.json()]
    assert len(st_rows) > 0 and all(r.subject_id == "HISTORY" for r in st_rows)

    r_ap = client.get("/v1/prescriptions/action-plan")
    assert r_ap.status_code == 200
    FocusActionPlan(**r_ap.json())
