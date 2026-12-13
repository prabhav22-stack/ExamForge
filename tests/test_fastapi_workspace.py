"""Tests for the FastAPI workspace endpoints powering the Next.js frontend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend import workspace_service as ws
from backend.api import app
from core.practice.attempt_store import AttemptStore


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
    assert client.get("/api/v1/syllabus/priorities", params={"level": "unit"}).status_code == 200
    r_set = client.post("/api/v1/settings", json={"daily_target": 60})
    assert r_set.status_code == 200
    assert r_set.json()["daily_target"] == 60
