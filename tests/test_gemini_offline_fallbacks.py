"""Tests ensuring ExamForge works without Gemini and when Gemini API calls fail."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.ai_coach import GeminiCoach
from backend.ai_schemas import SessionMicroDebrief
from backend.api import app


class _StatusError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def test_404_model_not_found_falls_through_fallback_chain():
    coach = GeminiCoach(api_key="test-key", backoff_base_sec=0.0)
    called_models = []

    def _fake_generate(model, contents, config):
        called_models.append(model)
        if model == "gemini-4-hydrogen":
            raise _StatusError("404 NOT_FOUND: model not found", status_code=404)
        return SimpleNamespace(
            parsed=SessionMicroDebrief(
                headline_verdict="OK",
                biggest_leak="None",
                pacing_and_guessing_note="On pace",
                next_15min_action="Review",
            ),
            text="",
            candidates=[],
        )

    coach.client = SimpleNamespace(models=SimpleNamespace(generate_content=_fake_generate))
    res, _ = coach._call_structured("prompt", SessionMicroDebrief, "gemini-4-hydrogen")
    assert res.headline_verdict == "OK"
    assert called_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]


def test_401_auth_error_does_not_retry_other_models():
    coach = GeminiCoach(api_key="bad-key", backoff_base_sec=0.0)
    called_models = []

    def _fake_generate(model, contents, config):
        called_models.append(model)
        raise _StatusError("401 UNAUTHENTICATED: API key not valid", status_code=401)

    coach.client = SimpleNamespace(models=SimpleNamespace(generate_content=_fake_generate))
    try:
        coach._call_structured("prompt", SessionMicroDebrief, "gemini-4-hydrogen")
        assert False, "Expected RuntimeError on 401"
    except RuntimeError as exc:
        assert "non-transient" in str(exc).lower()
    assert called_models == ["gemini-4-hydrogen"]


def test_ai_endpoints_return_200_without_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(app)

    r_brief = client.post("/v1/ai/executive-brief")
    assert r_brief.status_code == 200
    assert "offline mode" in r_brief.json()["readiness_headline"].lower()

    r_autopsy = client.post("/v1/ai/mistake-autopsy")
    assert r_autopsy.status_code == 200
    assert "elimination_forensics" in r_autopsy.json()

    r_sheet = client.post("/v1/ai/comparative-sheet", json={"subject_id": "HISTORY"})
    assert r_sheet.status_code == 200
    assert "offline" in r_sheet.json()["title"].lower()

    r_guide = client.post(
        "/v1/ai/guide",
        json={"question": "Explain Quit India Movement 1942", "mode": "Auto", "source": "Both"},
    )
    assert r_guide.status_code == 200
    assert r_guide.json()["kind"] in {"notes", "answer", "test"}


def test_ai_endpoints_fallback_when_gemini_raises_429(monkeypatch):
    client = TestClient(app)
    failing_coach = MagicMock()
    failing_coach.is_configured = True
    failing_coach.generate_executive_brief.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
    failing_coach.run_mistake_autopsy.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
    failing_coach.synthesize_comparative_sheet.side_effect = RuntimeError("404 NOT_FOUND")
    failing_coach._call_structured.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")

    with patch("backend.api._get_coach", return_value=failing_coach):
        r_brief = client.post("/v1/ai/executive-brief")
        assert r_brief.status_code == 200
        assert "offline mode" in r_brief.json()["readiness_headline"].lower()

        r_autopsy = client.post("/v1/ai/mistake-autopsy")
        assert r_autopsy.status_code == 200
        assert "elimination_forensics" in r_autopsy.json()

        r_sheet = client.post("/v1/ai/comparative-sheet", json={"subject_id": "POLITY"})
        assert r_sheet.status_code == 200
        assert "offline" in r_sheet.json()["title"].lower()

    with patch("backend.api._build_tutor_coach", return_value=failing_coach):
        r_guide = client.post(
            "/v1/ai/guide",
            json={"question": "Explain 1857 revolt in Bihar", "mode": "Auto", "source": "Both"},
        )
        assert r_guide.status_code == 200
        body = r_guide.json()
        assert body["kind"] == "notes"
        assert body["answer"].strip()


def test_build_offline_session_debrief_computes_metrics():
    debrief = GeminiCoach.build_offline_session_debrief(
        {"mode": "Timed Drill"},
        [
            {"question_id": "Q1", "outcome": "CORRECT", "time_sec": 30},
            {"question_id": "Q2", "outcome": "WRONG", "error_tag": "FACT_GAP", "time_sec": 20},
            {"question_id": "Q3", "outcome": "BLANK_PENALTY", "time_sec": 10},
        ],
        {},
    )
    assert "1/3 correct" in debrief.headline_verdict
    assert "FACT_GAP" in debrief.biggest_leak
    assert "20.0s/Q" in debrief.pacing_and_guessing_note
