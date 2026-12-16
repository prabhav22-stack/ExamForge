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
import pytest

from core.portfolio_optimisation.mock_tracker import load_or_init_mock_logs, update_proficiency_from_mocks
from core.practice.analytics import (
    compute_confidence_ev_audit,
    compute_pacing_radar,
    compute_streak_and_coverage,
    select_questions,
    update_spaced_review,
)
from core.practice.attempt_store import AttemptStore, is_substantive_option_e, score_response, sync_to_mock_logs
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
    json_path = tmp_path / "wp31.json"
    store = AttemptStore(json_path=json_path, github_token="", github_repo="")
    assert store.backend_label == "Local JSON"
    assert store.is_github is False
    assert json_path.exists()

    # Verify GitHubLedgerClient branch auto-creation, sha tracking, 409 retry, and commit-on-write
    from core.practice.github_store import GitHubLedgerClient
    import base64
    import urllib.error

    calls = []
    state = {"branch_exists": False, "sha": None, "content": None, "force_409_once": True}

    def fake_request(self_cli, method, endpoint, payload=None):
        calls.append((method, endpoint))
        if method == "GET" and endpoint.startswith("/repos/owner/repo/git/ref/heads/ledger-data"):
            if not state["branch_exists"]:
                raise urllib.error.HTTPError("https://api.github.com" + endpoint, 404, "Not Found", {}, None)
            return {"object": {"sha": "branch_sha_1"}}
        if method == "GET" and endpoint == "/repos/owner/repo":
            return {"default_branch": "main"}
        if method == "GET" and endpoint == "/repos/owner/repo/git/ref/heads/main":
            return {"object": {"sha": "main_sha_0"}}
        if method == "POST" and endpoint == "/repos/owner/repo/git/refs":
            assert payload["ref"] == "refs/heads/ledger-data"
            state["branch_exists"] = True
            return {"ref": "refs/heads/ledger-data"}
        if method == "GET" and endpoint.startswith("/repos/owner/repo/contents/ledger/pyq_ledger.json"):
            if state["content"] is None:
                raise urllib.error.HTTPError("https://api.github.com" + endpoint, 404, "Not Found", {}, None)
            return {"sha": state["sha"], "content": state["content"]}
        if method == "PUT" and endpoint == "/repos/owner/repo/contents/ledger/pyq_ledger.json":
            assert payload["branch"] == "ledger-data"
            if state["force_409_once"]:
                state["force_409_once"] = False
                raise urllib.error.HTTPError("https://api.github.com" + endpoint, 409, "Conflict", {}, None)
            state["sha"] = "file_sha_2" if state["sha"] else "file_sha_1"
            state["content"] = payload["content"]
            return {"content": {"sha": state["sha"]}}
        raise AssertionError(f"Unexpected GitHub call: {method} {endpoint}")

    orig_req = GitHubLedgerClient._request
    GitHubLedgerClient._request = fake_request
    try:
        gh_store = AttemptStore(github_token="tok_123", github_repo="owner/repo", github_branch="ledger-data")
        assert gh_store.is_github is True
        assert gh_store.backend_label == "GitHub (owner/repo@ledger-data)"
        # Init only reads, never commits
        assert not any(m == "PUT" for m, _ in calls)

        # Vault note update triggers commit + branch creation + 409 retry.
        # (GitHub-backed writes flush in a background thread now — clicks
        # must not block on API latency — so join it before asserting.)
        gh_store.upsert_vault_item("71st_Q1", bookmarked=True, personal_note="Check Art 356")
        gh_store.flush_pending()
        assert state["branch_exists"] is True
        assert state["sha"] == "file_sha_1"
        decoded = json.loads(base64.b64decode(state["content"]).decode("utf-8"))
        assert decoded["mistake_vault"][0]["personal_note"] == "Check Art 356"

        # Manual sync commits updated sha
        new_sha = gh_store.push_sync("Manual sync test")
        assert new_sha == "file_sha_2"
    finally:
        GitHubLedgerClient._request = orig_req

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
        # Production scoring passes the substantive-E flag (pre-68th 5-option
        # papers have a real Option E); without it, correct=E reads as a skip.
        out_l, _ = score_response(
            sel, cor, enforce_blank_penalty=True,
            option_e_is_substantive=is_substantive_option_e(q.get("option_e", "")),
        )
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


def test_wp31_headless_4page_studio_and_apptest(tmp_path, monkeypatch):
    # Isolated tmp ledger: AppTest must never read/pollute the real ledger
    # (a leftover draft from another AppTest hides launch buttons).
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path / "personal"))
    from streamlit.testing.v1 import AppTest
    app = pytest.importorskip("app", reason="Legacy Streamlit app archived to archive/streamlit/")
    import ui.page_ledger
    import ui.page_mistake_vault
    import ui.page_syllabus_ref
    import ui.page_test_studio

    payload = app.build_studio_payloads(REPO_ROOT)
    assert payload["ready"] is True
    assert len(payload["bank_df"]) > 1000

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert len(at.exception) == 0, f"AppTest raised exceptions: {at.exception}"
