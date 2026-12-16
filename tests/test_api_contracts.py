"""Phase 2 & 3 API contract tests:
- Study Tutor modes, unified /v1/ai/ask, sprints, matrices, timelines, stateful TeachBackState
- Agentic Controls (/v1/ai/actions/execute)
- SSE Streaming (/v1/ai/guide/stream)
- Phase 3 analytics (BehavioralClusterRow, MarkEvRow / mark_ev_table), confidence-weighted SRS,
  /v1/revision/retests, /v1/revision/flashcards, subtopic_id drill, and zero-LLM cleanroom checks.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import workspace_service as ws
from backend.api import app
from backend.study_schemas import (
    AgenticActionResult,
    ChronologicalTimeline,
    ComparisonMatrix,
    GuideResponse,
    StudySprintPlan,
    TeachBackState,
)
from core.practice.attempt_store import AttemptStore


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_unified_ask_and_study_sprint_matrix_timeline_teachback(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("backend.ai_coach.resolve_gemini_api_key", lambda: "")
    store = AttemptStore(json_path=tmp_path / "tutor_modes.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)

    # Stub GeminiCoach used by /v1/ai/guide & /v1/ai/ask
    import backend.ai_coach as ai_mod

    class _StubCoach:
        is_configured = True
        fast_model = "stub-fast"
        deep_model = "stub-deep"

        def __init__(self, store=None, **kwargs):
            self.store = store

        def _call_text(self, prompt: str, model: str) -> str:
            return json.dumps({
                "reply": "Good recall of Champaran 1917! Next: who invited Gandhi to Champaran?",
                "score_pct": 65.0,
                "mastery_level": 2,
                "covered_concepts": ["Champaran 1917", "Tinkathia system"],
                "missing_concepts": ["Raj Kumar Shukla"],
                "misconceptions": [],
                "mastery_achieved": False,
                "next_prompt": "Who persuaded Gandhi at the 1916 Lucknow Congress to visit Champaran?",
            })

        def _call_structured(self, prompt: str, schema, model: str, use_search: bool = False):
            name = schema.__name__
            if name == "ComparisonMatrix":
                return ComparisonMatrix(
                    title="Brahmo Samaj vs Arya Samaj",
                    columns=["Brahmo Samaj", "Arya Samaj"],
                    rows=[{"aspect": "Founder", "cells": ["Raja Ram Mohan Roy", "Swami Dayananda Saraswati"], "exam_trap": "1828 vs 1875"}],
                ), []
            if name == "ChronologicalTimeline":
                return ChronologicalTimeline(
                    title="Gandhian Movements",
                    events=[{"date": "1917", "title": "Champaran Satyagraha", "detail": "First civil disobedience in India"}],
                ), []
            if name == "Deck":
                return SimpleNamespace(cards=[SimpleNamespace(front="Tinkathia share?", back="3/20th indigo")]), []
            if name == "Research":
                return SimpleNamespace(answer="Bihar Budget 2026-27 priorities."), [{"url": "https://state.bihar.gov.in", "title": "Bihar Gov"}]
            if name == "GuidePlan":
                return SimpleNamespace(action="notes", text="Concise revision notes grounded in booklets.", topic="Polity", phrases=[], count=0), []
            return SimpleNamespace(indices=[0, 1]), []

        def ask_ledger(self, question, chat_history, full_report, action_plan, vault):
            return "Focus on Polity and Modern History first."

    monkeypatch.setattr(ai_mod, "GeminiCoach", _StubCoach)
    client = TestClient(app)

    # 1. Unified /v1/ai/ask backwards-compatible alias
    r_ask = client.post("/api/v1/ai/ask", json={"question": "What should I focus on?", "mode": "My progress"})
    assert r_ask.status_code == 200, r_ask.text
    assert r_ask.json()["answer"]

    # 2. Time-boxed Guided Study Sprint
    r_sprint = client.post("/api/v1/ai/guide", json={"question": "I have 45 minutes for Indian Polity", "mode": "Auto", "source": "Both"})
    assert r_sprint.status_code == 200, r_sprint.text
    g_sprint = GuideResponse.model_validate(r_sprint.json())
    assert g_sprint.sprint is not None
    sprint = StudySprintPlan.model_validate(g_sprint.sprint)
    assert sprint.total_minutes == 45
    assert len(sprint.steps) >= 2

    # 3. Stateful Teach-Back Turn Progression
    state_t1 = TeachBackState(topic="Champaran Satyagraha", turn=1, mastery_level=0)
    r_tb = client.post(
        "/api/v1/ai/guide",
        json={
            "question": "Champaran 1917 was against Tinkathia indigo cultivation.",
            "mode": "Teach back",
            "teach_back_state": state_t1.model_dump(),
        },
    )
    assert r_tb.status_code == 200, r_tb.text
    g_tb = GuideResponse.model_validate(r_tb.json())
    assert g_tb.teach_back is not None
    assert g_tb.teach_back.turn >= 2
    assert g_tb.teach_back.mastery_level >= 1

    # 4. SSE Streaming endpoint
    r_stream = client.post(
        "/api/v1/ai/guide/stream",
        json={"question": "Give me notes on Fundamental Rights", "mode": "Notes", "source": "Both"},
    )
    assert r_stream.status_code == 200, r_stream.text
    assert "text/event-stream" in r_stream.headers.get("content-type", "")
    events = _parse_sse_events(r_stream.text)
    event_names = [e[0] for e in events]
    assert "status" in event_names
    assert "done" in event_names
    done_payload = next(data for name, data in events if name == "done")
    GuideResponse.model_validate(done_payload)


def test_agentic_actions_execute_endpoint(tmp_path: Path, monkeypatch):
    store = AttemptStore(json_path=tmp_path / "actions.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    client = TestClient(app)

    q0 = str(ws.get_pyq_bank().iloc[0]["question_id"])

    # 1. VAULT_ADD
    r_vault = client.post("/api/v1/ai/actions/execute", json={
        "action_id": "act_1",
        "type": "VAULT_ADD",
        "payload": {"question_ids": [q0], "personal_note": "Added by Tutor"},
    })
    assert r_vault.status_code == 200, r_vault.text
    assert AgenticActionResult.model_validate(r_vault.json()).ok is True
    assert q0 in set(store.load_vault_df()["question_id"].astype(str))

    # 2. SCHEDULE_RETEST
    r_ret = client.post("/api/v1/ai/actions/execute", json={
        "action_id": "act_2",
        "type": "SCHEDULE_RETEST",
        "payload": {"topic_label": "Modern History", "question_ids": [q0], "days_from_now": 2},
    })
    assert r_ret.status_code == 200, r_ret.text
    assert AgenticActionResult.model_validate(r_ret.json()).ok is True
    assert len(store.list_scheduled_retests()) == 1

    # 3. SAVE_FLASHCARDS
    r_fc = client.post("/api/v1/ai/actions/execute", json={
        "action_id": "act_3",
        "type": "SAVE_FLASHCARDS",
        "payload": {"cards": [{"card_id": "FC_1", "card_type": "CONTRAST_QA", "front": "1929 Lahore?", "back": "Purna Swaraj", "unit_id": "HIS_MOD"}]},
    })
    assert r_fc.status_code == 200, r_fc.text
    assert AgenticActionResult.model_validate(r_fc.json()).ok is True
    assert len(store.list_saved_flashcards()) == 1

    # 4. UPDATE_PREFS
    r_pref = client.post("/api/v1/ai/actions/execute", json={
        "action_id": "act_4",
        "type": "UPDATE_PREFS",
        "payload": {"daily_target": 65},
    })
    assert r_pref.status_code == 200, r_pref.text
    assert AgenticActionResult.model_validate(r_pref.json()).ok is True
    assert (store.get_setting("daily_q_target", "") or store.get_setting("daily_target", "")) == "65"


def test_phase3_behavioral_clusters_ev_calibration_srs_and_revision_routes(tmp_path: Path, monkeypatch):
    from backend.error_analyser import compute_error_forensics
    from core.practice.analytics import update_spaced_review

    store = AttemptStore(json_path=tmp_path / "phase3.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)

    # Confidence-weighted SRS transitions
    v_sure_wrong = update_spaced_review([], "Q1", "WRONG", "2026-12-16", confidence_tag="SURE")
    assert v_sure_wrong[0]["review_stage"] == 0 and v_sure_wrong[0]["next_review_date"] == "2026-12-17"

    v_guess_ok = update_spaced_review([], "Q2", "CORRECT", "2026-12-16", confidence_tag="GUESS")
    assert v_guess_ok[0]["review_stage"] == 0 and v_guess_ok[0]["next_review_date"] == "2026-12-16"

    v_5050_ok = update_spaced_review([], "Q3", "CORRECT", "2026-12-16", confidence_tag="FIFTY_FIFTY")
    assert v_5050_ok[0]["next_review_date"] == "2026-12-18"

    v_sure_ok = update_spaced_review([], "Q4", "CORRECT", "2026-12-16", confidence_tag="SURE")
    assert v_sure_ok[0]["next_review_date"] == "2026-12-19"

    # Behavioral Mistake Clustering + EV Calibration
    bank = pd.DataFrame([
        {"question_id": "Q1", "subject_id": "HISTORY", "unit_id": "U1", "subtopic_id": "S1", "exam_cycle": "71st", "question_format": "NEGATIVE_STEM", "correct_option": "A"},
        {"question_id": "Q2", "subject_id": "POLITY", "unit_id": "U2", "subtopic_id": "S2", "exam_cycle": "70th", "question_format": "SINGLE_FACT", "correct_option": "B"},
    ])
    attempts = pd.DataFrame([
        {"question_id": "Q1", "session_id": "S1", "subject_id": "HISTORY", "unit_id": "U1", "subtopic_id": "S1", "exam_cycle": "71st", "selected_option": "B", "correct_option": "A", "outcome": "WRONG", "confidence_tag": "SURE", "error_tag": "CONCEPT_TRAP", "time_spent_sec": 9.0, "created_at": "2026-12-15T10:00:00", "struck_options": ["A"]},
        {"question_id": "Q2", "session_id": "S1", "subject_id": "POLITY", "unit_id": "U2", "subtopic_id": "S2", "exam_cycle": "70th", "selected_option": "B", "correct_option": "B", "outcome": "CORRECT", "confidence_tag": "SURE", "error_tag": "NONE", "time_spent_sec": 30.0, "created_at": "2026-12-15T10:01:00", "struck_options": []},
    ])
    forensics = compute_error_forensics(attempts, bank)
    assert hasattr(forensics, "behavioral_clusters")
    assert hasattr(forensics, "mark_ev_table")
    cluster_ids = {c.cluster_id for c in forensics.behavioral_clusters}
    assert {"RUSHED_MISS", "SURE_MISS", "NEGATIVE_STEM", "PREMATURE_ELIMINATION"}.intersection(cluster_ids)
    assert any(row.breakeven_accuracy == pytest.approx(0.25) for row in forensics.mark_ev_table)

    # Revision Retests & Flashcards REST API + Subtopic drill
    client = TestClient(app)
    r_post_ret = client.post("/api/v1/revision/retests", json={"topic_label": "Polity", "question_ids": ["71st_Q1"], "scheduled_for": "2026-12-18"})
    assert r_post_ret.status_code == 200, r_post_ret.text
    assert len(client.get("/api/v1/revision/retests").json()["items"]) == 1

    r_post_fc = client.post("/api/v1/revision/flashcards", json={"cards": [{"card_id": "FC_API_1", "card_type": "CLOZE", "front": "{{c1::Article 356}} President Rule", "back": "Polity"}]})
    assert r_post_fc.status_code == 200, r_post_fc.text
    assert len(client.get("/api/v1/revision/flashcards").json()["items"]) == 1
    assert client.delete("/api/v1/revision/flashcards/FC_API_1").status_code == 200

    # Subtopic-level drill start
    pyq = ws.get_pyq_bank()
    sample_sub = str(pyq.loc[pyq["subtopic_id"].astype(str) != "", "subtopic_id"].iloc[0])
    r_sub = client.post("/api/v1/practice/session/start", json={"pool": "PYQ", "subtopic_id": sample_sub, "count": 3, "timed": False})
    assert r_sub.status_code == 200, r_sub.text
    qs = r_sub.json()["questions"]
    assert qs and all(q["subtopic_id"] == sample_sub for q in qs)
