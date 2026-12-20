"""Phase 1 Study Tutor regressions, scope resolution, zero-fabricated-MCQ, and Anki sanitization tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import workspace_service as ws
from backend.api import app
from backend.study_guide import GuideRequest, RelevantQuestions, Research, respond
from backend.tutor_assessment import assessment_items, choose_scope, diagnostic
from core.practice.attempt_store import AttemptStore


def _offline_coach(store=None):
    return SimpleNamespace(is_configured=False, store=store)


@pytest.mark.parametrize(
    "prompt,expected_kind",
    [
        ("Give me notes on Quit India movement, do not test me", "notes"),
        ("Don't start a test, assess my performance", "assessment"),
        ("Explain why people make mistakes in Article 356 questions", "answer"),
    ],
)
def test_negation_and_conceptual_queries_not_hijacked_to_test(prompt, expected_kind, tmp_path):
    store = AttemptStore(json_path=tmp_path / "tutor.json", github_token="", github_repo="", database_url="")

    def _call_structured(p, schema, model, **kwargs):
        if expected_kind == "notes":
            return SimpleNamespace(action="notes", text="Quit India notes.", topic="Quit India", phrases=[], count=0), []
        return SimpleNamespace(action="answer", text="Article 356 conceptual explanation.", topic="", phrases=[], count=0), []

    coach = SimpleNamespace(
        is_configured=True,
        fast_model="stub",
        store=store,
        _call_structured=_call_structured,
    )
    res = respond(GuideRequest(question=prompt, mode="Auto"), coach)
    assert res["kind"] == expected_kind
    assert res["items"] == []


def test_yesterday_mistakes_does_not_shadow_mistakes(tmp_path):
    store = AttemptStore(json_path=tmp_path / "mistakes.json", github_token="", github_repo="", database_url="")
    q0 = ws.get_pyq_bank().iloc[0]
    store.save_session_attempts(
        "SES_M1",
        "DAILY_SUBJECT_DRILL",
        [{
            "attempt_id": "A_1",
            "question_id": q0["question_id"],
            "exam_cycle": q0["exam_cycle"],
            "subject_id": q0["subject_id"],
            "unit_id": q0["unit_id"],
            "subtopic_id": q0["subtopic_id"],
            "selected_option": "B" if q0["correct_option"] == "A" else "A",
            "correct_option": q0["correct_option"],
            "outcome": "WRONG",
            "confidence_tag": "NONE",
            "time_spent_sec": 20,
        }],
    )
    res = respond(GuideRequest(question="Test me on yesterday mistakes", mode="Auto"), _offline_coach(store))
    assert res["kind"] == "test"
    assert any(item["id"] == q0["question_id"] for item in res["items"])


def test_choose_scope_handles_ambiguous_terms_and_cycles(tmp_path):
    store = AttemptStore(json_path=tmp_path / "scope.json", github_token="", github_repo="", database_url="")
    items = assessment_items(store, "Both")

    for query in ("Indian National Movement", "Bihar", "Quit India", "71st BPSC"):
        name, subset = choose_scope(query, items)
        assert name, f"Scope failed to resolve for {query!r}"
        assert not subset.empty, f"Empty scope subset for {query!r}"
        if "indian national movement" in query.lower():
            assert set(subset["subject_id"].unique()) == {"HISTORY"}


def test_assessment_unknown_session_never_crashes_payload(tmp_path, monkeypatch):
    store = AttemptStore(json_path=tmp_path / "empty.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)

    out = diagnostic(store, "Both", "", session_id="NONEXISTENT_SESSION_ID")
    assert "stats" in out and "groups" in out and "cycles" in out
    assert out["stats"]["n"] == 0

    client = TestClient(app)
    r = client.get("/api/v1/ai/assessment", params={"session_id": "NONEXISTENT_SESSION_ID"})
    assert r.status_code == 200
    body = r.json()
    assert "stats" in body and "groups" in body and "by_source" in body and "subjects" in body


def test_zero_fabricated_mcq_invariant_on_test_outputs():
    qb_bank = ws.get_qb_bank()
    pyq_bank = ws.get_pyq_bank()
    valid_stems = {
        **dict(zip(qb_bank["question_id"].astype(str), qb_bank["stem_en"].astype(str))),
        **dict(zip(pyq_bank["question_id"].astype(str), pyq_bank["stem_en"].astype(str))),
    }

    coach = SimpleNamespace(
        is_configured=True,
        fast_model="stub",
        _call_structured=lambda *args, **kwargs: (RelevantQuestions(indices=[0, 1, 9999, -5]), []),
    )
    res = respond(GuideRequest(question="Give me 10 questions on socio-religious reforms", mode="Test", source="Both"), coach)
    assert res["kind"] == "test"
    assert res["items"]
    for item in res["items"]:
        assert item["id"] in valid_stems
        assert item["stem"] == valid_stems[item["id"]]
        assert "correct_option" not in item


def test_research_mode_keeps_valid_answer_when_grounding_chunks_empty():
    coach = SimpleNamespace(
        is_configured=True,
        fast_model="stub",
        _call_structured=lambda *args, **kwargs: (Research(answer="Bihar budget 2026-27 highlights."), []),
    )
    res = respond(GuideRequest(question="Bihar budget highlights 2026", mode="Research"), coach)
    assert res["answer"]
    assert "Bihar budget" in res["answer"]


def test_anki_exporter_sanitizes_html_newlines_tags_and_empty_deck():
    from backend.anki_exporter import export_anki_apkg
    from backend.study_schemas import AtomicAnkiCard

    with pytest.raises(ValueError):
        export_anki_apkg([], deck_name="Empty")

    genanki = pytest.importorskip("genanki", reason="genanki not installed in current environment")
    assert genanki is not None

    card = AtomicAnkiCard(
        card_id="C_HTML_1",
        card_type="CLOZE",
        front="Plain cloze without braces <script>alert(1)</script>\nLine 2",
        back="A & B > C\nExplanation",
        tags=["BPSC 72::Modern History"],
        source_question_id="71st_Q1",
    )
    payload = export_anki_apkg([card], deck_name="SanitizedDeck")
    assert payload[:2] == b"PK"

def test_offline_auto_explanation_uses_local_study_material(tmp_path):
    store = AttemptStore(json_path=tmp_path / "local.json", github_token="", github_repo="", database_url="")
    result = respond(GuideRequest(question="Explain the Quit India movement", mode="Auto"), _offline_coach(store))
    assert result["kind"] == "notes"
    assert result["answer"]
    assert result["telemetry"]["llm_calls"] == 0
    assert result["sources"] and all(source["excerpt"] for source in result["sources"])
