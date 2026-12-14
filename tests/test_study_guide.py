from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend import workspace_service as ws
from backend.api import app
from backend.study_guide import GuideRequest, RelevantQuestions, respond


def test_guide_launch(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.ai_coach.resolve_gemini_api_key", lambda: "")
    store = ws.AttemptStore(json_path=tmp_path / "guide.json", database_url="", github_token="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    client = TestClient(app)
    for query in ("Give me 10 questions on Indian independence movement 1929-1942",
                  "Quiz me on socio-religious reform movements"):
        response = client.post("/api/v1/ai/guide", json={"question": query})
        assert response.is_success
        data = response.json()
        ids = [item["id"] for item in data["items"][:10]]
        assert len(set(ids)) == 10
        assert all(i.startswith("QB_") for i in ids)
        assert all("correct_option" not in item for item in data["items"])
        result = client.post("/api/v1/practice/session/start", json={
            "mode": "TARGETED_DRILL", "question_ids": ids, "pool": "QB",
            "timed": True, "feedback": False,
        }).json()
        assert not result["instant_feedback"]
        assert result["duration_limit_sec"] > 0
        assert set(ids) == {q["question_id"] for q in result["questions"]}


def test_only_valid_ranked_indices():
    coach = SimpleNamespace(is_configured=True, fast_model="test",
        _call_structured=lambda *args: (RelevantQuestions(indices=[1, 1, -1, 500]), []))
    result = respond(GuideRequest(question="Test me on socio religious reforms"), coach)
    assert len(result["items"]) == 1


def test_no_matches_no_substitution():
    coach = SimpleNamespace(is_configured=False)
    result = respond(GuideRequest(question="nonexistentxyz", mode="Test"), coach)
    assert result["items"] == []


def test_diagnostic_before_and_after_submission(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.ai_coach.resolve_gemini_api_key", lambda: "")
    store = ws.AttemptStore(json_path=tmp_path / "assessment.json", database_url="", github_token="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    client = TestClient(app)
    request = {"mode": "Assess", "question": "Assess my Modern History strength", "source": "Both"}
    first = client.post("/api/v1/ai/guide", json=request).json()["assessment"]
    assert first["answer"] == "Modern History"
    assert first["stats"]["n"] == 0 and first["stats"]["low"] is None
    ids = first["ids"]
    assert len(ids) == len(set(ids)) == 39
    session = client.post("/api/v1/practice/session/start", json={
        "question_ids": ids, "timed": True, "feedback": False, "mode": "DIAGNOSTIC",
    }).json()
    questions = session.pop("questions")
    answers = []
    for i, q in enumerate(questions):
        key = q["correct_option"]
        pick = key if i > 1 else ("B" if key == "A" else "A")
        answers.append(dict(question_id=q["question_id"], option_order=q["option_order"],
                            selected_option=pick, time_spent_sec=60 if i < 2 else 25, confidence_tag="SURE"))
    assert client.post("/api/v1/practice/session/submit", json=dict(**session, answers=answers)).is_success
    result = client.get("/api/v1/ai/assessment", params={"session_id": session["session_id"]}).json()
    assert result["stats"]["sure"] == 2
    assert result["timing"]["WRONG"]["median"] == 60
    assert result["timing"]["CORRECT"]["median"] == 25
    next_set = client.post("/api/v1/ai/guide", json=request).json()["assessment"]
    assert not set(next_set["ids"]).intersection(ids)
    assert len(next_set["ids"]) < len(ids)
    retry = client.post("/api/v1/ai/guide", json={"question": "Retry confident errors"}).json()
    assert len(retry["items"]) == 2


def test_search_fails_closed_without_links():
    coach = SimpleNamespace(is_configured=True, fast_model="test",
                            _call_structured=lambda *args, **kwargs: (SimpleNamespace(answer="unverified"), []))
    result = respond(GuideRequest(question="latest news", mode="Research"), coach)
    assert "unverified" not in result["answer"]


def test_quota_fallback():
    def exhausted(*args):
        raise RuntimeError("429")
    coach = SimpleNamespace(is_configured=True, fast_model="test", _call_structured=exhausted)
    result = respond(GuideRequest(question="socio religious reforms", mode="Test"), coach)
    assert result["items"] and "Local keyword" in result["answer"]

def test_modern_history_sparse_report(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.ai_coach.resolve_gemini_api_key", lambda: "")
    store = ws.AttemptStore(json_path=tmp_path / "modern.json", database_url="", github_token="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    client = TestClient(app)
    bank = ws.get_pyq_bank()
    ids = bank.loc[bank.subtopic_id.eq("HIS_GAN_QUIT_INDIA_42"), "question_id"].tolist()[:2]
    session = client.post("/api/v1/practice/session/start", json={"question_ids": ids}).json()
    questions = session.pop("questions")
    answers = [dict(question_id=q["question_id"], option_order=q["option_order"],
                    selected_option=q["correct_option"], time_spent_sec=9) for q in questions]
    assert client.post("/api/v1/practice/session/submit", json=dict(**session, answers=answers)).is_success
    result = client.post("/api/v1/ai/guide", json={
        "question": "How's my performance in Modern History so far?", "source": "Both"
    }).json()["assessment"]
    assert result["stats"]["correct"] == 2
    assert len(result["groups"]) == 1
    assert len(result["focus"]) == 3
    assert all(row["n"] == 0 and row["appearances"] >= 5 for row in result["focus"])
    assert all(set(ids).isdisjoint(row["practice"]) for row in result["focus"])
    assert len(result["ids"]) == 37


def test_custom_test_before_assessment_and_restore(tmp_path, monkeypatch):
    store = ws.AttemptStore(json_path=tmp_path / "session.json", database_url="", github_token="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    client = TestClient(app)
    query = "Give me a custom test of 30 questions on Modern History subtopic Indian national movement 1929-1942, assess my performance in that and tell me my weaknesses and what I need to focus on"
    for mode, source in [("Auto", "QB"), ("Assess", "Both"), ("Test", "Both")]:
        result = respond(GuideRequest(question=query, mode=mode, source=source), SimpleNamespace(is_configured=True))
        assert result["kind"] == "test" and result["limit"] == 30
        assert result["diagnostic"] and result["start_now"]
        ids = [q["id"] for q in result["items"][:30]]
        assert len(set(ids)) == 30
        assert not {"QB_ET-0480", "QB_ET-1802"}.intersection(ids)
    base = "/api/v1/practice/session/"
    old = dict(session_id="old", question_ids=ids[:2], marked=[ids[0]], answers={ids[0]: "A"},
               current_index=1, option_orders={ids[0]: "BACD"})
    assert client.post(base+"draft", json=old).is_success
    request = dict(mode="DIAGNOSTIC", question_ids=ids, timed=True, feedback=False)
    conflict = client.post(base+"start", json=request)
    assert conflict.status_code == 409 and conflict.headers["X-Saved-Session"] == "old"
    request.update(keep_session_id="old")
    session = client.post(base+"start", json=request).json()
    assert len(session["questions"]) == 30 and session["duration_limit_sec"] == 1440
    assert client.post(base+"start", json=request).status_code == 409
    assert client.post(base+"draft", json=old).status_code == 409
    assert client.get(base+"resume").json()["session_id"] == session["session_id"]
    session["question_ids"] = ids
    assert client.post(base+"draft", json=session).is_success
    answers = [dict(question_id=q["question_id"], option_order=q["option_order"],
                    selected_option="B" if q["correct_option"] == "A" else "A", time_spent_sec=25)
               for q in session.pop("questions")]
    assert client.post(base+"submit", json=dict(**session, answers=answers)).is_success
    restored = client.get(base+"resume").json()["resume"]
    for key in old:
        assert restored[key] == old[key]
    report = client.get("/api/v1/ai/assessment", params={"session_id": session["session_id"]}).json()
    assert report["stats"]["n"] == 30 and len(report["groups"]) >= 5
    assert any("Quit India" in row["topic"] for row in report["groups"])
