"""Phase 1 infrastructure, health, CORS, storage fallback, and GeminiCoach reliability tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import workspace_service as ws
from backend.api import app
from core.practice.attempt_store import AttemptStore


def test_health_shallow_and_deep_contract(tmp_path: Path, monkeypatch):
    store = AttemptStore(json_path=tmp_path / "health.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    client = TestClient(app)

    r_fast = client.get("/api/v1/health", params={"deep": "false"})
    assert r_fast.status_code == 200
    fast = r_fast.json()
    for key in (
        "status",
        "backend_mode",
        "bank_size",
        "attempt_count",
        "session_count",
        "db_configured",
        "db_connected",
        "pg_version",
        "pg_error",
        "gemini_configured",
        "qb_bank_size",
        "runtime_bank_precompiled",
        "concept_graph_cached",
        "region",
        "uptime_sec",
        "latency_ms",
    ):
        assert key in fast, f"Missing HealthResponse field: {key}"
    assert fast["status"] == "ok"
    assert isinstance(fast["latency_ms"], (int, float))
    assert fast["latency_ms"] >= 0

    r_deep = client.get("/api/v1/health", params={"deep": "true"})
    assert r_deep.status_code == 200
    deep = r_deep.json()
    assert deep["bank_size"] > 0
    assert deep["qb_bank_size"] > 0
    assert deep["db_configured"] is False
    assert deep["db_connected"] is False


def test_cors_allows_vercel_previews_and_rejects_untrusted_origins():
    client = TestClient(app)
    for origin in ("http://localhost:3000", "https://examforge-git-main-demo.vercel.app"):
        res = client.options(
            "/api/v1/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert res.headers.get("access-control-allow-origin") == origin

    bad = client.options(
        "/api/v1/health",
        headers={
            "Origin": "https://evil-domain.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert bad.headers.get("access-control-allow-origin") != "https://evil-domain.example.com"


def test_attempt_store_read_only_fs_fallback(tmp_path: Path, monkeypatch):
    """Writing to an unwritable local path must fall back cleanly (e.g. /tmp) without crashing."""
    blocked_path = tmp_path / "readonly" / "pyq_ledger.json"
    orig_mkdir = Path.mkdir

    def fake_mkdir(self, *args, **kwargs):
        if "readonly" in str(self):
            raise OSError(30, "Read-only file system")
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fake_mkdir)
    store = AttemptStore(json_path=blocked_path, github_token="", github_repo="", database_url="")
    store.set_setting("daily_target", "55")
    assert store.get_setting("daily_target") == "55"


def test_attempt_store_postgres_transient_error_does_not_poison_config(tmp_path: Path, monkeypatch):
    """A transient cold-start Postgres error must not permanently clear _pg_url / is_postgres."""
    import core.practice.attempt_store as store_mod

    calls = {"n": 0}

    class _FakeCursor:
        def __init__(self, row):
            self._row = row

        def execute(self, *args, **kwargs):
            return None

        def fetchone(self):
            return self._row

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _FakeConn:
        closed = False
        broken = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def cursor(self):
            return _FakeCursor(({"sessions": [], "attempts": [], "mistake_vault": [], "user_settings": {}}, 1))

        def commit(self):
            return None

        def close(self):
            self.closed = True

    def flaky_connect(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise TimeoutError("cold start PG timeout")
        return _FakeConn()

    monkeypatch.setattr(store_mod, "_pg_connect", flaky_connect)
    store = AttemptStore(
        json_path=tmp_path / "fallback.json",
        github_token="",
        github_repo="",
        database_url="postgresql://user:pass@localhost:5432/examforge",
    )
    # _configured_pg_url must remain configured so subsequent operations can recover.
    assert getattr(store, "_configured_pg_url", None) is not None
    assert store.is_postgres is False
    assert store.maybe_recover_postgres(cooldown_sec=0.0) is True
    assert store.is_postgres is True


def test_staging_explanation_overlay_and_serialization(tmp_path: Path, monkeypatch):
    from core.practice.question_bank import load_qb_practice_bank

    staging_path = tmp_path / "question_explanations_staging.parquet"
    qb = load_qb_practice_bank(Path(__file__).resolve().parent.parent)
    sample_qid = str(qb.iloc[0]["question_id"])
    pd.DataFrame([
        {
            "question_id": sample_qid,
            "explanation_text": "Verified staging explanation.",
            "explanation_structured_json": json.dumps({
                "core_answer": "Verified core answer.",
                "key_facts": ["Fact 1"],
                "option_elimination": ["B is wrong"],
                "memory_hook": "Hook",
            }),
            "explanation_source": "staging_gemini",
            "has_verified_explanation": True,
        }
    ]).to_parquet(staging_path, index=False)

    monkeypatch.setenv("EXAMFORGE_EXPLANATIONS_STAGING_PATH", str(staging_path))
    overlaid = load_qb_practice_bank(Path(__file__).resolve().parent.parent)
    row = overlaid[overlaid["question_id"] == sample_qid].iloc[0].to_dict()
    ser = ws._serialize_question(row)
    assert "explanation_source" in ser
    assert "has_verified_explanation" in ser


def test_gemini_coach_fenced_json_and_400_no_fallback_cascade(monkeypatch):
    from backend.ai_coach import GeminiCoach
    from backend.study_guide import GuidePlan

    monkeypatch.setattr("backend.ai_coach.resolve_gemini_api_key", lambda: "test-key")
    coach = GeminiCoach(api_key="test-key")

    class _BadRequestErr(Exception):
        status_code = 400

    tried = []

    def fail_400(model, **kwargs):
        tried.append(model)
        raise _BadRequestErr("400 INVALID_ARGUMENT")

    coach.client = SimpleNamespace(models=SimpleNamespace(generate_content=fail_400))
    with pytest.raises(Exception):
        coach._call_structured("test", GuidePlan, coach.fast_model)
    # Non-transient 400 must fail fast without cascading across every fallback model.
    assert len(tried) == 1

    fenced = '```json\n{"action":"answer","text":"Clean answer","topic":"","phrases":[],"count":0}\n```'
    coach.client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text=fenced, candidates=[]))
    )
    parsed, _ = coach._call_structured("test", GuidePlan, coach.fast_model)
    assert parsed.text == "Clean answer"
