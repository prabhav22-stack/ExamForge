"""Tests for the FastAPI workspace endpoints powering the Next.js frontend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend import workspace_service as ws
from backend.api import app
from core.practice.attempt_store import AttemptStore


def test_catalogue_matches_filtered_draws_without_ledger_access(tmp_path, monkeypatch):
    ws._practice_filters_for_day.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(ws, "get_store", lambda: (_ for _ in ()).throw(AssertionError("read ledger")))
        catalogue = ws.get_practice_filters()
        assert ws.get_practice_filters() is catalogue

    store = AttemptStore(json_path=tmp_path / "practice.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    for pool in ("PYQ", "QB"):
        rows = catalogue[pool.lower() + "_counts"]
        assert sum(r[4] for r in rows) == sum(s["count"] for s in catalogue[pool.lower() + "_subjects"])
        sid, branch, unit, facet, total, watch = next(
            r for r in rows if 0 < r[4] < 150 and (pool == "QB" or 0 < r[5] < r[4])
        )
        scope = dict(subjects=[sid], branches=[branch], units=[unit], count=150)
        if pool == "PYQ":
            scope.update(exam_cycle=facet)
            selected = ws.start_practice_session(pool=pool, watchlist_only=True, **scope)
            assert len(selected["questions"]) == watch
        else:
            scope.update(difficulty=facet.upper())
        assert len(ws.start_practice_session(pool=pool, **scope)["questions"]) == total

    client = TestClient(app)
    start = "/api/v1/practice/session/start"
    assert client.post(start, json={"units": ["missing-unit"]}).status_code == 422
    timed = dict(pool="PYQ", mode="DAILY_MIXED_CAPSULE", timed=True, count=7)
    assert client.post(start, json=timed).json()["duration_limit_sec"] == 600
    custom = client.post(start, json={**timed, "duration_minutes": 6}).json()
    assert len(custom["questions"]) == 7
    assert custom["duration_limit_sec"] == 360


def test_workspace_api_end_to_end(tmp_path: Path, monkeypatch):
    isolated_store = AttemptStore(
        json_path=tmp_path / "ledger.json",
        github_token="",
        github_repo="",
        database_url="",
    )
    monkeypatch.setattr(ws, "_STORE_CACHE", isolated_store)

    client = TestClient(app)

    # 1. Overview (both /v1 and /api/v1 prefix)
    r_ov = client.get("/api/v1/workspace/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["pyq_bank_size"] > 0
    assert ov["qb_bank_size"] > 0
    assert len(ov["activity_7d"]) == 7

    # 2. Practice filters
    r_flt = client.get("/api/v1/practice/filters")
    assert r_flt.status_code == 200
    flt = r_flt.json()
    assert len(flt["pyq_subjects"]) > 0
    assert len(flt["qb_subjects"]) > 0

    # 3. Start + Submit session
    r_start = client.post(
        "/api/v1/practice/session/start",
        json={"pool": "PYQ", "count": 3, "timed": False},
    )
    assert r_start.status_code == 200
    sess = r_start.json()
    assert len(sess["questions"]) == 3

    q0 = sess["questions"][0]
    r_sub = client.post(
        "/api/v1/practice/session/submit",
        json={
            "session_id": sess["session_id"],
            "mode": sess["mode"],
            "subject_filter": "ALL",
            "duration_sec": 45,
            "answers": [
                {
                    "question_id": q0["question_id"],
                    "selected_option": q0["correct_option"],
                    "correct_option": q0["correct_option"],
                    "confidence_tag": "SURE",
                    "time_spent_sec": 15,
                }
            ],
        },
    )
    assert r_sub.status_code == 200
    assert r_sub.json()["summary"]["correct"] == 1

    # 4. Performance focus (PYQ, QB, CA)
    for pool in ("PYQ", "QB", "CA"):
        r_perf = client.get("/api/v1/performance/focus", params={"pool": pool, "level": "unit"})
        assert r_perf.status_code == 200
        assert r_perf.json()["pool"] == pool

    # 5. Vault upsert & read
    r_up = client.post(
        "/api/v1/revision/vault/upsert",
        json={"question_id": q0["question_id"], "bookmarked": True, "personal_note": "Check dates"},
    )
    assert r_up.status_code == 200
    r_v = client.get("/api/v1/revision/vault", params={"filter_kind": "bookmarked"})
    assert r_v.status_code == 200
    assert r_v.json()["counts"]["bookmarked"] >= 1

    # 6. QB facts, syllabus priorities, and settings
    assert client.get("/api/v1/qb/facts", params={"q": "Bihar"}).status_code == 200
    response = client.get("/api/v1/syllabus/priorities", params={"level": "unit"})
    assert response.status_code == 200
    syllabus = response.json()
    units = syllabus["units"]
    assert [u["priority_rank"] for u in units] == list(range(1, len(units)+1))
    assert units == sorted(units, key=lambda u: (-u["priority_score"], -u["probability"], u["unit_id"]))
    for subject in syllabus["subjects"]:
        group = [u for u in units if u["subject_id"] == subject["subject_id"]]
        assert [u["subject_priority_rank"] for u in group] == list(range(1, len(group)+1))
    for unit in units:
        assert abs(unit["priority_score"] - unit["mean"] - unit["probability"]) < 1e-9
        assert unit["playable"] >= 0
    validation = syllabus["appearance_validation"]["unit"]
    assert [r["cycle"] for r in validation["priority_replay"]] == syllabus["cycles"][1:]
    assert all(len(r["units"]) == validation["budget"] for r in validation["priority_replay"])
    model = syllabus["paper_model"]
    assert model["model"] == "blend" and model["version"] == 4
    assert model["v4"]["draws"] == 50000
    assert model["classification"]["all"]["subject_id"]["scored"] == 859
    assert "panel" in model["folds"][0]["subtopic"]
    assert model["forecast"]["subtopic"].keys() == model["mastery"]["subtopic"].keys()
    assert len(model["folds"]) == 5
    assert "mastery" not in ws.get_master_priorities()["paper_model"]
    r_set = client.post("/api/v1/settings", json={"daily_target": 60})
    assert r_set.status_code == 200
    assert r_set.json()["daily_target"] == 60


def test_review_recovery_and_qb_exports(tmp_path, monkeypatch):
    import io
    import zipfile
    import backend.study_synthesizer as study

    monkeypatch.setattr(study, "resolve_gemini_api_key", lambda: "")
    def reopen():
        ledger = AttemptStore(json_path=tmp_path / "test.json", github_token="", database_url="")
        monkeypatch.setattr(ws, "_STORE_CACHE", ledger)
        return ledger

    reopen()
    client = TestClient(app)
    base = "/api/v1/practice/session"
    session = client.post(base + "/start", json={"pool":"QB", "count":5, "shuffle_options":True}).json()
    questions = session.pop("questions")
    ids = [q["question_id"] for q in questions]
    orders = {q["question_id"]:q["option_order"] for q in questions}
    draft = dict(**session, question_ids=ids, option_orders=orders, answers={ids[0]:"B"},
                 marked=[ids[1]], current_index=1, elapsed_sec=23, rough_work={ids[1]:"123"})
    assert client.post(base + "/draft", json=draft).is_success
    store = reopen()
    recovered = client.get(base + "/resume").json()
    assert recovered["resume"]["rough_work"] == draft["rough_work"]
    assert recovered["questions"][0]["options"] == questions[0]["options"]
    response = client.post("/api/v1/review/reflection", json={
        "question_id":ids[0], "session_id":session["session_id"], "language":"English",
        "order":orders[ids[0]], "problem":"Garbled text", "field":"Option D",
    })
    assert response.is_success
    assert any(key.startswith("issue_") for key in store._doc["user_settings"])
    answers = [dict(question_id=q["question_id"], option_order=q["option_order"],
                    selected_option=q["correct_option"]) for q in questions]
    result = client.post(base + "/submit", json=dict(**session, answers=answers)).json()
    assert result["summary"]["correct"] == len(questions)
    assert not reopen().load_draft_session()
    bundle = client.post("/api/v1/study/synthesize", json={"question_ids":[ids[0],"68th_Q150"]}).json()
    assert bundle["markdown"] and bundle["cards"]
    assert ids[0] in bundle["source_question_ids"]
    deck = client.post("/api/v1/study/export-apkg", json={"cards":bundle["cards"]})
    assert "collection.anki2" in zipfile.ZipFile(io.BytesIO(deck.content)).namelist()


def test_timed_mix_50_proportional_subject_ratios(tmp_path, monkeypatch):
    from collections import Counter
    from fastapi.testclient import TestClient
    from backend.api import app

    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    client = TestClient(app)

    resp = client.post(
        "/api/v1/practice/session/start",
        json={"mode": "DAILY_MIXED_CAPSULE", "pool": "PYQ", "timed": True},
    )
    assert resp.status_code == 200
    questions = resp.json()["questions"]
    assert len(questions) == 50

    counts = Counter(q["subject_id"] for q in questions)
    # The December refresh fills the full CA allocation at the existing subject weights.
    assert counts == {
        "HISTORY": 11,
        "SCIENCE": 9,
        "CURRENT_AFFAIRS": 12,
        "GEOGRAPHY": 5,
        "POLITY": 4,
        "BIHAR_SPECIAL": 4,
        "MENTAL_ABILITY": 3,
        "ECONOMY": 2,
    }


def test_updated_ca_session(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend.api import app
    from backend import workspace_service as ws
    from core.practice.attempt_store import AttemptStore

    store = AttemptStore(json_path=tmp_path / "ledger.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    response = TestClient(app).post("/api/v1/practice/session/start", json={
        "pool": "CA", "mode": "CA_PATTERN_LAB", "count": 30, "shuffle_options": True,
    })
    assert response.status_code == 200
    questions = response.json()["questions"]
    assert len(questions) == len({q["question_id"] for q in questions}) == 30
    assert all(q["subject_id"] == "CURRENT_AFFAIRS" and q["ca_source_url"] for q in questions)


def test_mini_mock_qb_50_proportional_subject_ratios(tmp_path, monkeypatch):
    from collections import Counter
    from fastapi.testclient import TestClient
    from backend.api import app

    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    client = TestClient(app)

    resp = client.post(
        "/api/v1/practice/session/start",
        json={"mode": "QB_MINI_MOCK", "pool": "QB", "timed": True},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["mode"] == "QB_MINI_MOCK"
    assert payload["pool"] == "QB"
    assert payload["timed"] is True
    assert payload["enforce_blank_penalty"] is True
    questions = payload["questions"]
    assert len(questions) == 50
    import backend.workspace_service as workspace_service

    qb_ids = set(workspace_service.get_qb_bank()["question_id"].astype(str))
    assert all(str(q["question_id"]) in qb_ids for q in questions)

    counts = Counter(q["subject_id"] for q in questions)
    assert counts == {
        "HISTORY": 15,
        "SCIENCE": 14,
        "GEOGRAPHY": 7,
        "POLITY": 5,
        "BIHAR_SPECIAL": 6,
        "ECONOMY": 3,
    }
