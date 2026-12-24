"""
core/practice/attempt_store.py
WP31.2: Cloud-Safe Dual-Backend Attempt Ledger:
  1. GitHub Private Branch (`ledger/pyq_ledger.json` on `ledger-data` branch) when
     GITHUB_TOKEN & GITHUB_REPO are configured in st.secrets or os.environ.
  2. Local JSON Fallback (`data/personal/pyq_ledger.json`) when offline.
Plus closed-loop sync to data/personal/mock_logs.csv.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import re
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from core.portfolio_optimisation.mock_tracker import MOCK_COLUMNS
from core.practice.github_store import (
    DEFAULT_LEDGER_BRANCH,
    GitHubLedgerClient,
    empty_ledger_doc,
    merge_ledger_docs,
    normalize_ledger_doc,
)

NEG_PENALTY = 1.0 / 3.0

SESSION_COLS = [
    "session_id", "mode", "subject_filter", "started_at", "completed_at", "total_questions",
    "attempted", "correct", "wrong", "skipped_e", "blank_penalized", "net_score", "scaled_150_score", "duration_sec",
    "exclude_from_score_pace",
]
ATTEMPT_COLS = [
    "attempt_id", "session_id", "question_id", "exam_cycle", "subject_id",
    "unit_id", "subtopic_id", "selected_option", "correct_option", "outcome",
    "confidence_tag", "error_tag", "time_spent_sec", "created_at", "struck_options",
]
VAULT_COLS = [
    "question_id", "bookmarked", "personal_note", "error_tag",
    "review_stage", "next_review_date", "last_outcome", "updated_at",
    "ca_update_note", "is_ca_update_hook",
]


def is_substantive_option_e(option_e: Any) -> bool:
    """Returns True for pre-68th 5-option papers where Option E is a real graded choice."""
    txt = str(option_e or "").strip().lower()
    if not txt:
        return False
    return not (txt.startswith("skip") or txt.startswith("unattempted"))


def score_response(
    selected_option: Optional[str],
    correct_option: str,
    enforce_blank_penalty: bool = True,
    option_e_is_substantive: bool = False,
) -> Tuple[str, float]:
    """
    Authentic BPSC 4-option (-1/3) + Option E / 5-option scoring:
      - Correct (A-D, or substantive E on pre-68th): +1.0
      - Wrong (A-D, or substantive E on pre-68th): -1/3
      - Explicit Skip ("SKIP", or "E" on 4-option papers): 0.0
      - Blank at submission/expiry: -1/3 if enforce_blank_penalty else 0.0
    """
    sel = (selected_option or "").strip().upper()
    cor = (correct_option or "").strip().upper()

    if sel in {"SKIP", "UNATTEMPTED"}:
        return ("SKIPPED_E", 0.0)
    # A keyed E is necessarily substantive, even for older callers without metadata.
    option_e_is_substantive = option_e_is_substantive or cor == "E"
    if sel == "E" and not option_e_is_substantive:
        return ("SKIPPED_E", 0.0)
    valid_picks = {"A", "B", "C", "D", "E"} if option_e_is_substantive else {"A", "B", "C", "D"}
    if sel == "" or sel not in valid_picks:
        if enforce_blank_penalty:
            return ("BLANK_PENALTY", -NEG_PENALTY)
        return ("SKIPPED_E", 0.0)
    if sel == cor:
        return ("CORRECT", 1.0)
    return ("WRONG", -NEG_PENALTY)


def _read_secret_or_env(key: str, default: str = "") -> str:
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        sec_val = st.secrets.get(key, "")
        if sec_val:
            return str(sec_val).strip()
    except Exception:
        pass
    return default


def resolve_github_config() -> Tuple[Optional[str], Optional[str], str]:
    """Reads GITHUB_TOKEN, GITHUB_REPO, and optional GITHUB_LEDGER_BRANCH from env or st.secrets."""
    tok = _read_secret_or_env("GITHUB_TOKEN", "")
    repo = _read_secret_or_env("GITHUB_REPO", "")
    branch = _read_secret_or_env("GITHUB_LEDGER_BRANCH", DEFAULT_LEDGER_BRANCH) or DEFAULT_LEDGER_BRANCH
    return (tok or None, repo or None, branch)


def resolve_database_url() -> Optional[str]:
    """Postgres URL from DATABASE_URL env/secret (never hardcode credentials)."""
    url = _read_secret_or_env("DATABASE_URL", "")
    if url:
        return url
    try:
        import streamlit as st

        for section in ("postgres", "neon", "supabase"):
            conn = st.secrets.get("connections", {}).get(section, {})  # type: ignore[attr-defined]
            if isinstance(conn, dict) and conn.get("url"):
                return str(conn["url"]).strip()
    except Exception:
        pass
    return None


def _pg_connect(url: str):
    """Real psycopg connection with connect + statement timeout. Isolated so tests can fake the transport."""
    import psycopg

    return psycopg.connect(url, connect_timeout=10, options="-c statement_timeout=8000")


def _default_ledger_path() -> Path:
    """Resolve writable default JSON ledger path (Vercel read-only FS safe)."""
    personal_dir = os.environ.get("EXAMFORGE_PERSONAL_DIR", "").strip()
    if personal_dir:
        return Path(personal_dir) / "pyq_ledger.json"
    if os.environ.get("VERCEL"):
        return Path(tempfile.gettempdir()) / "examforge_ledger.json"
    return Path("data/personal/pyq_ledger.json")


def _sanitize_pg_error(exc: Exception) -> str:
    msg = re.sub(r"://[^/@:]+:[^/@]+@", "://***:***@", str(exc))
    return f"{type(exc).__name__}: {msg[:240]}"


_PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS examforge_ledger (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    doc JSONB NOT NULL,
    version BIGINT NOT NULL DEFAULT 1,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


class _PgConflict(Exception):
    pass


class AttemptStore:
    """Ledger over Postgres (DATABASE_URL; Supabase/Neon), else GitHub
    `ledger-data` branch (cloud), else local JSON file (offline). The
    in-memory `_doc` model is shared: Postgres stores it as a versioned
    JSONB row, so writes are single-row UPDATEs (~tens of ms) instead of
    whole-file GitHub Contents API commits (seconds)."""

    def __init__(
        self,
        json_path: Optional[Path] = None,
        github_token: Optional[str] = None,
        github_repo: Optional[str] = None,
        github_branch: Optional[str] = None,
        sqlite_path: Optional[Path] = None,
        database_url: Optional[str] = None,
    ):
        env_tok, env_repo, env_branch = resolve_github_config()
        tok = env_tok if github_token is None else (github_token.strip() or None)
        repo = env_repo if github_repo is None else (github_repo.strip() or None)
        branch = (github_branch or env_branch or DEFAULT_LEDGER_BRANCH).strip()

        # Explicit local-only construction (github_token=""/github_repo="")
        # also disables Postgres unless a URL was passed explicitly — this
        # protects tests/preview from ever touching the production DB.
        explicit_local = github_token is not None and not str(github_token).strip()
        if database_url is None:
            pg_url = "" if explicit_local else (resolve_database_url() or "")
        else:
            pg_url = database_url.strip()

        if json_path is not None:
            self.json_path = Path(json_path)
        elif sqlite_path is not None:
            self.json_path = Path(sqlite_path).with_suffix(".json")
        else:
            self.json_path = _default_ledger_path()

        self._configured_pg_url: Optional[str] = pg_url or None
        self._pg_url: Optional[str] = pg_url or None
        self.is_postgres = bool(pg_url)
        self._pg_version = 0
        self._pg_conn: Any = None
        self._pg_last_sync_mono: float = 0.0
        self._pg_last_retry_mono: float = 0.0
        self._pg_lock = threading.RLock()
        self.github_client: Optional[GitHubLedgerClient] = (
            GitHubLedgerClient(repo=repo, token=tok, branch=branch) if (tok and repo) else None
        )
        self.is_github = bool(tok and repo) and not self.is_postgres
        if self.is_postgres:
            self.backend_label = "Postgres (DATABASE_URL)"
        elif self.is_github:
            self.backend_label = f"GitHub ({repo}@{branch})"
        else:
            self.backend_label = "Local JSON"
        self._doc: Dict[str, Any] = empty_ledger_doc()
        self._sha: Optional[str] = None
        # Deferred-commit state (GitHub backend): bursty writes (draft
        # autosaves, vault/settings/AI-cache updates) mark the doc dirty and
        # a single background thread PUTs a coalesced snapshot, so clicks
        # never block on GitHub API latency. Submit/push_sync commit sync.
        self._dirty = False
        self._commit_lock = threading.Lock()
        self._flush_thread: Optional[threading.Thread] = None
        self._pg_error: Optional[str] = None
        try:
            self.reload()
        except Exception as exc:
            if not self.is_postgres:
                raise
            # DB unreachable/misconfigured on startup: fall back temporarily so the
            # app stays responsive, while keeping _configured_pg_url for recovery.
            self._pg_error = _sanitize_pg_error(exc)
            self._pg_last_retry_mono = time.monotonic()
            self.is_postgres = False
            self.is_github = self.github_client is not None
            self.backend_label = "GitHub (fallback)" if self.is_github else "Local JSON (fallback)"
            self.reload()

    # -- Postgres backend (single versioned JSONB row) --------------------
    @staticmethod
    def _pg_jsonb(doc: Dict[str, Any]):
        try:
            from psycopg.types.json import Jsonb

            return Jsonb(doc)
        except Exception:
            return json.dumps(doc, ensure_ascii=False)

    def _run_pg(self, fn):
        """Run a DB callback under _pg_lock, reusing the psycopg connection when open;
        reconnects with bounded backoff on stale/transient socket or connect failures."""
        with self._pg_lock:
            url = self._pg_url or self._configured_pg_url or ""
            for attempt in range(2):
                conn = self._pg_conn
                reused = conn is not None and not getattr(conn, "closed", False) and not getattr(conn, "broken", False)
                try:
                    if not reused:
                        conn = _pg_connect(url)
                        self._pg_conn = conn
                    res = fn(conn)
                    self._pg_last_sync_mono = time.monotonic()
                    return res
                except _PgConflict:
                    raise
                except Exception:
                    try:
                        if self._pg_conn is conn and conn is not None and hasattr(conn, "close"):
                            conn.close()
                    except Exception:
                        pass
                    self._pg_conn = None
                    if attempt == 0:
                        if not reused:
                            time.sleep(0.05)
                        continue
                    raise

    def maybe_recover_postgres(self, cooldown_sec: float = 15.0) -> bool:
        """Re-promote a transiently failed Postgres store once DB connectivity returns."""
        if self.is_postgres or not self._configured_pg_url:
            return self.is_postgres
        with self._pg_lock:
            if self.is_postgres:
                return True
            now = time.monotonic()
            if (now - self._pg_last_retry_mono) < cooldown_sec:
                return False
            self._pg_last_retry_mono = now
            self._pg_url = self._configured_pg_url
            try:
                remote_doc, remote_version = self._pg_load_or_seed()
                local_doc = normalize_ledger_doc(self._doc)
                if local_doc.get("sessions") or local_doc.get("attempts") or local_doc.get("mistake_vault") or local_doc.get("user_settings"):
                    merged = merge_ledger_docs(remote_doc, local_doc)
                    if merged != remote_doc:
                        remote_version = self._pg_save(merged, remote_version)
                        remote_doc = merged
                self._doc = remote_doc
                self._pg_version = remote_version
                self.is_postgres = True
                self.is_github = False
                self._pg_error = None
                self.backend_label = "Postgres (DATABASE_URL)"
                return True
            except Exception as exc:
                self._pg_error = _sanitize_pg_error(exc)
                self.is_postgres = False
                return False

    def _pg_load_or_seed(self) -> Tuple[Dict[str, Any], int]:
        """Load (doc, version); fast-path 1-query SELECT when table/row already exist."""
        def _op(conn):
            with conn:
                with conn.cursor() as cur:
                    try:
                        cur.execute("SELECT doc, version FROM examforge_ledger WHERE id = 1")
                        row = cur.fetchone()
                        if row is not None:
                            doc = normalize_ledger_doc(row[0] if isinstance(row[0], dict) else json.loads(row[0]))
                            return doc, int(row[1])
                    except Exception:
                        conn.rollback()
                    cur.execute(_PG_SCHEMA_SQL)
                    cur.execute(
                        "INSERT INTO examforge_ledger (id, doc, version) VALUES (1, %s::jsonb, 1) "
                        "ON CONFLICT (id) DO NOTHING",
                        (self._pg_jsonb(empty_ledger_doc()),),
                    )
                    fresh = cur.rowcount == 1
                    cur.execute("SELECT doc, version FROM examforge_ledger WHERE id = 1")
                    row = cur.fetchone()
                    doc = normalize_ledger_doc(row[0] if isinstance(row[0], dict) else json.loads(row[0]))
                    version = int(row[1])
                    if fresh:
                        seed = self._seed_doc_for_postgres()
                        if seed is not None:
                            cur.execute(
                                "UPDATE examforge_ledger SET doc = %s::jsonb, version = version + 1, "
                                "updated_at = now() WHERE id = 1",
                                (self._pg_jsonb(seed),),
                            )
                            doc, version = seed, version + 1
            return doc, version
        return self._run_pg(_op)

    def _seed_doc_for_postgres(self) -> Optional[Dict[str, Any]]:
        """One-time migration source: GitHub ledger, else local JSON file."""
        if self.github_client is not None:
            try:
                doc, _sha = self.github_client.load_ledger()
                if doc.get("sessions") or doc.get("attempts") or doc.get("mistake_vault") or doc.get("user_settings"):
                    return normalize_ledger_doc(doc)
            except Exception:
                pass
        try:
            if self.json_path.exists():
                doc = normalize_ledger_doc(json.loads(self.json_path.read_text(encoding="utf-8")))
                if doc.get("sessions") or doc.get("attempts") or doc.get("mistake_vault"):
                    return doc
        except Exception:
            pass
        return None

    def _pg_save(self, doc: Dict[str, Any], expected_version: int) -> int:
        def _op(conn):
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE examforge_ledger SET doc = %s::jsonb, version = version + 1, "
                        "updated_at = now() WHERE id = 1 AND version = %s RETURNING version",
                        (self._pg_jsonb(doc), expected_version),
                    )
                    row = cur.fetchone()
                    if row is None:
                        raise _PgConflict("ledger version conflict")
                    return int(row[0])
        return self._run_pg(_op)

    def _commit_postgres(self) -> str:
        try:
            self._pg_version = self._pg_save(self._doc, self._pg_version)
        except _PgConflict:
            remote_doc, remote_version = self._pg_load_or_seed()
            self._doc = merge_ledger_docs(remote_doc, self._doc)
            self._pg_version = self._pg_save(self._doc, remote_version)
        return str(self._pg_version)

    def _write_local_json(self, doc: Dict[str, Any], *, indent: int = 2) -> None:
        payload = json.dumps(doc, indent=indent, ensure_ascii=False)
        try:
            self.json_path.parent.mkdir(parents=True, exist_ok=True)
            self.json_path.write_text(payload, encoding="utf-8")
        except OSError:
            fallback = Path(tempfile.gettempdir()) / "examforge_ledger.json"
            if self.json_path != fallback:
                self.json_path = fallback
                self.json_path.parent.mkdir(parents=True, exist_ok=True)
                self.json_path.write_text(payload, encoding="utf-8")
            else:
                raise

    def reload(self) -> Dict[str, Any]:
        if self.is_postgres:
            with self._pg_lock:
                self._doc, self._pg_version = self._pg_load_or_seed()
                return self._doc
        if self.is_github and self.github_client is not None:
            self._doc, self._sha = self.github_client.load_ledger()
        else:
            if self.json_path.exists():
                raw = json.loads(self.json_path.read_text(encoding="utf-8"))
                self._doc = normalize_ledger_doc(raw)
            else:
                self._doc = empty_ledger_doc()
                self._write_local_json(self._doc)
        return self._doc

    def _commit(self, message: str) -> Optional[str]:
        """Synchronous commit (submit / explicit sync). Waits for any
        in-flight background flush first so SHAs/versions cannot diverge."""
        self.flush_pending()
        self._doc = normalize_ledger_doc(self._doc)
        if self.is_postgres:
            with self._pg_lock:
                result = self._commit_postgres()
            with self._commit_lock:
                self._dirty = False
            return result
        if self.is_github and self.github_client is not None:
            self._sha = self.github_client.save_ledger(self._doc, sha=self._sha, message=message)
            with self._commit_lock:
                self._dirty = False
            return self._sha
        self._write_local_json(self._doc)
        with self._commit_lock:
            self._dirty = False
        return None

    def _commit_deferred(self, message: str) -> Optional[str]:
        """Non-blocking commit for bursty writes. Local JSON writes are
        already instant (kept synchronous); on GitHub the dirty doc is
        PUT by a background thread, coalescing bursts into one commit."""
        if not self.is_github or self.github_client is None:
            return self._commit(message=message)
        with self._commit_lock:
            self._dirty = True
            if self._flush_thread is not None and self._flush_thread.is_alive():
                return None
            self._flush_thread = threading.Thread(
                target=self._flush_worker, args=(message,), daemon=True, name="examforge-ledger-flush"
            )
            self._flush_thread.start()
        return None

    def save_status(self) -> str:
        with self._commit_lock:
            if self._flush_thread and self._flush_thread.is_alive():
                return "Save pending"
            return "Save failed" if self._dirty else "Saved"

    def _flush_worker(self, message: str) -> None:
        while True:
            with self._commit_lock:
                if not self._dirty:
                    self._flush_thread = None
                    return
                self._dirty = False
                snapshot = copy.deepcopy(self._doc)
                sha = self._sha
            try:
                new_sha = self.github_client.save_ledger(snapshot, sha=sha, message=message)  # type: ignore[union-attr]
            except Exception:
                with self._commit_lock:
                    self._flush_thread = None
                    self._dirty = True  # retry on the next deferred write
                return
            with self._commit_lock:
                if new_sha:
                    self._sha = new_sha
            # Loop: flush again if more writes landed during the PUT.

    def flush_pending(self, timeout: float = 30.0) -> None:
        """Join the background flush thread (tests / sync-commit ordering)."""
        thread = self._flush_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def push_sync(self, message: str = "Manual ExamForge ledger sync") -> Optional[str]:
        """Explicitly commits the current ledger state to GitHub (or local JSON)."""
        return self._commit(message=message)

    def save_session_attempts(
        self,
        session_id: str,
        mode: str,
        attempt_rows: List[Dict[str, Any]],
        duration_sec: float = 0.0,
        subject_filter: str = "ALL",
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        exclude_from_score_pace: Optional[bool] = None,
    ) -> Dict[str, Any]:
        from core.practice.analytics import update_spaced_review

        now_iso = completed_at or datetime.now(timezone.utc).isoformat()
        start_iso = started_at or now_iso
        today_str = now_iso[:10]
        excl_pace = (str(mode).upper() == "CA_PATTERN_LAB") if exclude_from_score_pace is None else bool(exclude_from_score_pace)

        correct_c = sum(1 for r in attempt_rows if r["outcome"] == "CORRECT")
        wrong_c = sum(1 for r in attempt_rows if r["outcome"] == "WRONG")
        skip_c = sum(1 for r in attempt_rows if r["outcome"] == "SKIPPED_E")
        blank_c = sum(1 for r in attempt_rows if r["outcome"] == "BLANK_PENALTY")
        attempted_c = correct_c + wrong_c
        n_tot = len(attempt_rows)
        net_score = float(correct_c) - NEG_PENALTY * float(wrong_c + blank_c)
        scaled_150 = (net_score * 150.0 / float(n_tot)) if n_tot > 0 else 0.0

        sess_rec = {
            "session_id": str(session_id),
            "mode": str(mode),
            "subject_filter": str(subject_filter),
            "started_at": start_iso,
            "completed_at": now_iso,
            "total_questions": int(n_tot),
            "attempted": int(attempted_c),
            "correct": int(correct_c),
            "wrong": int(wrong_c),
            "skipped_e": int(skip_c),
            "blank_penalized": int(blank_c),
            "net_score": round(net_score, 4),
            "scaled_150_score": round(scaled_150, 2),
            "duration_sec": round(float(duration_sec), 2),
            "exclude_from_score_pace": bool(excl_pace),
        }

        sessions = [s for s in self._doc["sessions"] if str(s.get("session_id")) != str(session_id)]
        sessions.append(sess_rec)
        self._doc["sessions"] = sessions

        attempts = [a for a in self._doc["attempts"] if str(a.get("session_id")) != str(session_id)]
        vault_map = {str(v["question_id"]): dict(v) for v in self._doc["mistake_vault"]}

        for idx, r in enumerate(attempt_rows):
            aid = str(r.get("attempt_id") or f"{session_id}_{idx:03d}")
            qid = str(r["question_id"])
            out_str = str(r["outcome"])
            attempts.append({
                "attempt_id": aid,
                "session_id": str(session_id),
                "question_id": qid,
                "exam_cycle": str(r.get("exam_cycle", "")),
                "subject_id": str(r.get("subject_id", "")),
                "unit_id": str(r.get("unit_id", "")),
                "subtopic_id": str(r.get("subtopic_id", "")),
                "option_order": str(r.get("option_order") or "ABCD"),
                "selected_option": str(r.get("selected_option", "")),
                "correct_option": str(r["correct_option"]),
                "outcome": out_str,
                "confidence_tag": str(r.get("confidence_tag", "NONE")),
                "error_tag": str(r.get("error_tag", "NONE")),
                "time_spent_sec": round(float(r.get("time_spent_sec", 0.0)), 2),
                "created_at": str(r.get("created_at") or now_iso),
                "struck_options": [str(x) for x in (r.get("struck_options") or [])],
            })

            guessed = out_str == "CORRECT" and r.get("confidence_tag") == "GUESS"
            if guessed or out_str in {"WRONG", "BLANK_PENALTY"} or qid in vault_map or r.get("recall"):
                prev_v = vault_map.get(qid, {"review_stage": 0, "bookmarked": False, "personal_note": "", "error_tag": "NONE"})
                sr_kwargs: Dict[str, Any] = {"today": today_str, "recall": r.get("recall", "")}
                if "confidence_tag" in inspect.signature(update_spaced_review).parameters:
                    sr_kwargs["confidence_tag"] = str(r.get("confidence_tag", "NONE"))
                new_stage, next_dt = update_spaced_review(prev_v, out_str, **sr_kwargs)
                if guessed and "confidence_tag" not in sr_kwargs:
                    new_stage, next_dt = 0, today_str
                err_t = str(r.get("error_tag", "NONE"))
                if err_t == "NONE":
                    err_t = str(prev_v.get("error_tag", "NONE"))
                vault_map[qid] = {
                    "question_id": qid,
                    "bookmarked": bool(prev_v.get("bookmarked", False)),
                    "personal_note": str(prev_v.get("personal_note", "")),
                    "error_tag": err_t,
                    "review_stage": int(new_stage),
                    "next_review_date": next_dt,
                    "last_outcome": out_str,
                    "updated_at": now_iso,
                    "ca_update_note": str(prev_v.get("ca_update_note", "")),
                    "is_ca_update_hook": bool(prev_v.get("is_ca_update_hook", False)),
                }

        self._doc["attempts"] = attempts
        self._doc["mistake_vault"] = list(vault_map.values())
        # Save the result and retire only its own draft in a single ledger revision.
        self._migrate_drafts()
        self._doc["user_settings"].pop("_test_draft:" + str(session_id), None)
        self._commit(message=f"Submit session {session_id} ({mode})")

        return {
            "session_id": session_id,
            "total_questions": n_tot,
            "attempted": attempted_c,
            "correct": correct_c,
            "wrong": wrong_c,
            "skipped_e": skip_c,
            "blank_penalized": blank_c,
            "net_score": round(net_score, 4),
            "scaled_150_score": round(scaled_150, 2),
        }

    def upsert_vault_item(
        self,
        question_id: str,
        bookmarked: Optional[bool] = None,
        personal_note: Optional[str] = None,
        error_tag: Optional[str] = None,
        review_stage: Optional[int] = None,
        next_review_date: Optional[str] = None,
        last_outcome: Optional[str] = None,
        ca_update_note: Optional[str] = None,
        is_ca_update_hook: Optional[bool] = None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        vault_map = {str(v["question_id"]): dict(v) for v in self._doc["mistake_vault"]}
        cur_row = vault_map.get(question_id, {})

        ca_note_val = str(cur_row.get("ca_update_note", "")) if ca_update_note is None else str(ca_update_note)
        if is_ca_update_hook is not None:
            ca_hook_val = bool(is_ca_update_hook)
        else:
            ca_hook_val = bool(cur_row.get("is_ca_update_hook", False)) or bool(ca_note_val.strip())

        vault_map[question_id] = {
            "question_id": str(question_id),
            "bookmarked": bool(cur_row.get("bookmarked", False)) if bookmarked is None else bool(bookmarked),
            "personal_note": str(cur_row.get("personal_note", "")) if personal_note is None else str(personal_note),
            "error_tag": str(cur_row.get("error_tag", "NONE")) if error_tag is None else str(error_tag),
            "review_stage": int(cur_row.get("review_stage", 0)) if review_stage is None else int(review_stage),
            "next_review_date": str(cur_row.get("next_review_date") or now_iso[:10]) if next_review_date is None else str(next_review_date),
            "last_outcome": str(cur_row.get("last_outcome") or "NONE") if last_outcome is None else str(last_outcome),
            "updated_at": now_iso,
            "ca_update_note": ca_note_val,
            "is_ca_update_hook": ca_hook_val,
        }
        self._doc["mistake_vault"] = list(vault_map.values())
        self._commit_deferred(message=f"Update Mistake Vault {question_id}")

    def mark_vault_mastered(self, question_id: str) -> None:
        self.upsert_vault_item(question_id, review_stage=3, next_review_date="9999-12-31")

    # -- Scheduled Retests & Saved Flashcards (Phase 2/3) -----------------
    def list_scheduled_retests(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = [dict(r) for r in (self._doc.get("scheduled_retests") or []) if isinstance(r, dict)]
        if status is not None and str(status).strip():
            want = str(status).strip().lower()
            rows = [r for r in rows if str(r.get("status") or "pending").strip().lower() == want]
        return sorted(rows, key=lambda r: (str(r.get("scheduled_for") or ""), str(r.get("updated_at") or "")))

    def upsert_scheduled_retest(self, retest: Dict[str, Any]) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        rid = str(retest.get("retest_id") or f"RET_{uuid.uuid4().hex[:10]}")
        existing = [dict(r) for r in (self._doc.get("scheduled_retests") or []) if isinstance(r, dict)]
        prev = next((r for r in existing if str(r.get("retest_id")) == rid), {})
        qids = [str(q) for q in (retest.get("question_ids") if retest.get("question_ids") is not None else prev.get("question_ids") or []) if str(q).strip()]
        entry: Dict[str, Any] = {
            **prev,
            **retest,
            "retest_id": rid,
            "topic_label": str(retest.get("topic_label") if retest.get("topic_label") is not None else prev.get("topic_label", "")),
            "unit_id": str(retest.get("unit_id") if retest.get("unit_id") is not None else prev.get("unit_id", "")),
            "question_ids": qids,
            "scheduled_for": str(retest.get("scheduled_for") if retest.get("scheduled_for") is not None else prev.get("scheduled_for") or now_iso[:10]),
            "status": str(retest.get("status") if retest.get("status") is not None else prev.get("status") or "pending"),
            "source": str(retest.get("source") if retest.get("source") is not None else prev.get("source") or "tutor"),
            "created_at": str(prev.get("created_at") or retest.get("created_at") or now_iso),
            "updated_at": now_iso,
        }
        updated = [r for r in existing if str(r.get("retest_id")) != rid]
        updated.append(entry)
        self._doc["scheduled_retests"] = updated
        self._commit_deferred(message=f"Upsert scheduled retest {rid}")
        return dict(entry)

    def delete_scheduled_retest(self, retest_id: str) -> bool:
        rid = str(retest_id)
        existing = [dict(r) for r in (self._doc.get("scheduled_retests") or []) if isinstance(r, dict)]
        filtered = [r for r in existing if str(r.get("retest_id")) != rid]
        if len(filtered) == len(existing):
            return False
        self._doc["scheduled_retests"] = filtered
        self._commit_deferred(message=f"Delete scheduled retest {rid}")
        return True

    def list_saved_flashcards(self, unit_id: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = [dict(c) for c in (self._doc.get("saved_flashcards") or []) if isinstance(c, dict)]
        if unit_id is not None and str(unit_id).strip() and str(unit_id).upper() != "ALL":
            want = str(unit_id).strip()
            rows = [c for c in rows if str(c.get("unit_id") or "").strip() == want]
        return sorted(rows, key=lambda c: str(c.get("updated_at") or ""), reverse=True)

    def upsert_saved_flashcards(self, cards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not cards:
            return []
        now_iso = datetime.now(timezone.utc).isoformat()
        card_map = {
            str(c["card_id"]): dict(c)
            for c in (self._doc.get("saved_flashcards") or [])
            if isinstance(c, dict) and c.get("card_id")
        }
        saved_out: List[Dict[str, Any]] = []
        for raw in cards:
            if not isinstance(raw, dict):
                continue
            cid = str(raw.get("card_id") or f"FC_{uuid.uuid4().hex[:10]}")
            prev = card_map.get(cid, {})
            tags_raw = raw.get("tags") if raw.get("tags") is not None else prev.get("tags") or []
            entry: Dict[str, Any] = {
                **prev,
                **raw,
                "card_id": cid,
                "card_type": str(raw.get("card_type") if raw.get("card_type") is not None else prev.get("card_type") or "BASIC"),
                "front": str(raw.get("front") if raw.get("front") is not None else prev.get("front", "")),
                "back": str(raw.get("back") if raw.get("back") is not None else prev.get("back", "")),
                "tags": [str(t) for t in tags_raw if str(t).strip()],
                "source_question_id": str(raw.get("source_question_id") if raw.get("source_question_id") is not None else prev.get("source_question_id", "")),
                "unit_id": str(raw.get("unit_id") if raw.get("unit_id") is not None else prev.get("unit_id", "")),
                "review_stage": int(raw.get("review_stage") if raw.get("review_stage") is not None else prev.get("review_stage", 0) or 0),
                "next_review_date": str(raw.get("next_review_date") if raw.get("next_review_date") is not None else prev.get("next_review_date") or now_iso[:10]),
                "created_at": str(prev.get("created_at") or raw.get("created_at") or now_iso),
                "updated_at": now_iso,
            }
            card_map[cid] = entry
            saved_out.append(dict(entry))
        if saved_out:
            self._doc["saved_flashcards"] = list(card_map.values())
            self._commit_deferred(message=f"Save {len(saved_out)} tutor flashcards")
        return saved_out

    def delete_saved_flashcard(self, card_id: str) -> bool:
        cid = str(card_id)
        existing = [dict(c) for c in (self._doc.get("saved_flashcards") or []) if isinstance(c, dict)]
        filtered = [c for c in existing if str(c.get("card_id")) != cid]
        if len(filtered) == len(existing):
            return False
        self._doc["saved_flashcards"] = filtered
        self._commit_deferred(message=f"Delete saved flashcard {cid}")
        return True

    def update_attempt_error_tag(self, attempt_id: str, error_tag: str) -> None:
        updated = False
        for a in self._doc["attempts"]:
            if str(a.get("attempt_id")) == str(attempt_id):
                a["error_tag"] = str(error_tag)
                updated = True
        if updated:
            self._commit_deferred(message=f"Tag attempt {attempt_id} -> {error_tag}")

    def get_setting(self, key: str, default: str = "") -> str:
        return str(self._doc["user_settings"].get(str(key), default))

    def set_settings(self, changes: Dict[str, str]) -> None:
        """Persist a settings form in one ledger revision."""
        if changes:
            self._doc["user_settings"].update(changes)
            self._commit_deferred(message="Update study preferences")

    def refresh_postgres(self) -> None:
        """Fetch only newer revisions committed by another worker."""
        if not self.is_postgres:
            return
        def _op(conn):
            with conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT doc, version FROM examforge_ledger WHERE id = 1 AND version > %s",
                                   (self._pg_version,))
                    row = cursor.fetchone()
                    if row and int(row[1]) > self._pg_version:
                        self._doc = normalize_ledger_doc(row[0] if isinstance(row[0], dict) else json.loads(row[0]))
                        self._pg_version = int(row[1])
        with self._pg_lock:
            self._run_pg(_op)

    def set_setting(self, key: str, value: str) -> None:
        self._doc["user_settings"][str(key)] = str(value)
        self._commit_deferred(message=f"Update setting {key}")

    def save_draft_session(self, draft: Dict[str, Any], *, keep_id: Optional[str] = None) -> None:
        """Persist an unfinished exam session so a refresh/close never loses it.

        Stored as JSON inside user_settings (survives local JSON and GitHub
        ledger backends). Callers should throttle: only save when the answer
        signature changes, not on every timer tick. On the GitHub backend
        each save is a full-ledger API commit, so the runner additionally
        rate-limits saves (see exam_runner autosave). Questions are stored
        ID-only — resume rehydrates full records from the bank by ID — which
        keeps the committed payload small even for 150-question mocks.
        """
        import json as _json

        slim = dict(draft)
        slim["questions"] = [
            {"question_id": str(q.get("question_id"))} if isinstance(q, dict) else {"question_id": str(q)}
            for q in (draft.get("questions") or [])
        ]
        settings = self._doc["user_settings"]
        sid = str(slim["session_id"])
        if keep_id and (self.load_draft_session() or {}).get("session_id") != keep_id:
            raise ValueError("Saved session changed. Please retry.")
        key = "_test_draft:" + sid
        if settings.get(key) == "" or any(s.get("session_id") == sid for s in self._doc.get("sessions", [])):
            raise ValueError("This session was already completed or discarded.")
        self._migrate_drafts()
        settings[key] = _json.dumps(slim, ensure_ascii=False, default=str)
        self._commit_deferred(message="Autosave unfinished exam session")

    def plan_exposures(self):
        prior = self.get_setting("_plan_exposures", "").split()
        return set(prior).union(qid for draw in self.load_recent_draws() for qid in draw)

    def record_question_draws(self, question_ids: List[str], plan=False) -> None:
        """Record one session's drawn question IDs (WP43.4 exposure tracking).

        Kept as the last 20 draws in user_settings so the randomizer can
        balance impressions/cooldowns even for abandoned tests. Deferred
        commit: durability rides the next autosave/submit flush.
        """
        try:
            draws = json.loads(self.get_setting("_recent_draws_json", "") or "[]")
            if not isinstance(draws, list):
                draws = []
        except Exception:
            draws = []
        if plan:
            # Retain even discarded plan sets after the general 20-draw cooldown expires.
            ids = set(self.get_setting("_plan_exposures", "").split()).union(question_ids)
            self._doc["user_settings"]["_plan_exposures"] = " ".join(sorted(ids))
        draws.append([str(q) for q in question_ids])
        self._doc["user_settings"]["_recent_draws_json"] = json.dumps(draws[-20:])
        self._commit_deferred(message="Record session question draws")

    def get_study_artifact(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """WP44 study synthesis cache lookup (Postgres doc or GitHub JSON)."""
        cache = self._doc.get("study_artifacts_cache") or {}
        entry = cache.get(str(cache_key)) if isinstance(cache, dict) else None
        return dict(entry) if isinstance(entry, dict) else None

    def put_study_artifact(self, cache_key: str, payload: Dict[str, Any]) -> None:
        cache = dict(self._doc.get("study_artifacts_cache") or {})
        entry = dict(payload)
        entry.setdefault("cached_at", datetime.now(timezone.utc).isoformat())
        cache[str(cache_key)] = entry
        self._doc["study_artifacts_cache"] = cache
        self._commit_deferred(message="Cache study artifact")

    def load_recent_draws(self) -> List[List[str]]:
        try:
            draws = json.loads(self.get_setting("_recent_draws_json", "") or "[]")
            return [[str(q) for q in d] for d in draws if isinstance(d, list)] if isinstance(draws, list) else []
        except Exception:
            return []

    def _migrate_drafts(self):
        """Upgrade both legacy slots only when the next write succeeds."""
        import json
        settings = self._doc["user_settings"]
        for key in ("_draft_session_json", "_parked_session_json"):
            if not settings.get(key):
                continue
            try:
                draft = json.loads(settings[key])
                if draft.get("questions") and draft.get("session_id"):
                    settings.setdefault("_test_draft:" + draft["session_id"], settings[key])
                    settings[key] = ""
            except (ValueError, AttributeError, TypeError):
                continue

    def draft_sessions(self):
        import json
        settings = self._doc.get("user_settings", {})
        done = {s.get("session_id") for s in self._doc.get("sessions", [])}
        result = {}
        for key in ("_draft_session_json", "_parked_session_json",
                    *(k for k in settings if k.startswith("_test_draft:"))):
            if not settings.get(key):
                continue
            try:
                draft = json.loads(settings[key])
                sid = draft.get("session_id")
                if sid and sid not in done and draft.get("questions") and settings.get("_test_draft:" + sid) != "":
                    result[sid] = draft
            except (ValueError, AttributeError, TypeError):
                continue
        return sorted(result.values(), key=lambda d: float(d.get("draft_saved_ts") or 0), reverse=True)

    def load_draft_session(self, session_id=None) -> Optional[Dict[str, Any]]:
        return next((d for d in self.draft_sessions()
                     if session_id is None or d["session_id"] == session_id), None)

    def clear_draft_session(self, session_id=None) -> None:
        self._migrate_drafts()
        sid = session_id or (self.load_draft_session() or {}).get("session_id")
        if not sid:
            return
        key = "_test_draft:" + sid
        settings = self._doc["user_settings"]
        if settings.get(key):
            # Completed IDs are already in the ledger. Only explicit discards
            # need a tombstone to block delayed autosaves and remote retries.
            if any(s.get("session_id") == sid for s in self._doc.get("sessions", [])):
                settings.pop(key)
            else:
                settings[key] = ""
            self._commit(message="Clear exam draft")

    def save_classification_override(
        self,
        question_id: str,
        subject_id: str,
        unit_id: str,
        subtopic_id: str,
        note: str = "",
    ) -> Dict[str, Any]:
        """Persist a user taxonomy classification override for a question_id."""
        now_iso = datetime.now(timezone.utc).isoformat()
        qid = str(question_id)
        entry = {
            "subject_id": str(subject_id),
            "unit_id": str(unit_id),
            "subtopic_id": str(subtopic_id),
            "note": str(note or ""),
            "updated_at": now_iso,
        }
        overrides = dict(self._doc.get("user_classification_overrides", {}))
        overrides[qid] = entry
        self._doc["user_classification_overrides"] = overrides
        self._commit_deferred(message=f"Override classification {qid}")
        return dict(entry)

    def get_classification_overrides(self) -> Dict[str, Dict[str, Any]]:
        """Return all stored user classification overrides keyed by question_id."""
        raw = self._doc.get("user_classification_overrides", {})
        if not isinstance(raw, dict):
            return {}
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}

    def compute_ledger_fingerprint(self) -> str:
        n_att = len(self._doc.get("attempts", []))
        sessions = self._doc.get("sessions", [])
        latest_sid = str(sessions[-1].get("session_id", "")) if sessions else ""
        vault = self._doc.get("mistake_vault", [])
        latest_v = max((str(v.get("updated_at", "")) for v in vault), default="")
        raw = f"{n_att}|{latest_sid}|{latest_v}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def get_ai_cache(self, feature_name: str, fingerprint: str) -> Optional[Dict[str, Any]]:
        cache = self._doc.get("ai_coach_cache", {})
        entry = cache.get(str(feature_name))
        if isinstance(entry, dict) and entry.get("fingerprint") == fingerprint:
            return entry
        return None

    def set_ai_cache(self, feature_name: str, fingerprint: str, payload: Dict[str, Any]) -> None:
        cache = dict(self._doc.get("ai_coach_cache", {}))
        cache[str(feature_name)] = {
            "fingerprint": fingerprint,
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        }
        self._doc["ai_coach_cache"] = cache
        self._commit_deferred(message=f"Cache AI Coach {feature_name}")

    def clear_ai_cache(self) -> None:
        self._doc["ai_coach_cache"] = {}
        self._commit_deferred(message="Clear AI Coach cache")

    def get_ai_usage_today(self) -> int:
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        raw = self.get_setting("ai_usage_log", "")
        if not raw:
            return 0
        try:
            data = json.loads(raw)
            return int(data.get(today_str, 0))
        except Exception:
            return 0

    def increment_ai_usage_today(self) -> int:
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        raw = self.get_setting("ai_usage_log", "")
        try:
            data = json.loads(raw) if raw else {}
        except Exception:
            data = {}
        data[today_str] = int(data.get(today_str, 0)) + 1
        self._doc["user_settings"]["ai_usage_log"] = json.dumps(data)
        self._commit_deferred(message="Log AI Coach usage")
        return int(data[today_str])

    def load_sessions_df(self) -> pd.DataFrame:
        rows = self._doc.get("sessions", [])
        if not rows:
            return pd.DataFrame(columns=SESSION_COLS)
        df = pd.DataFrame(rows)
        for c in SESSION_COLS:
            if c not in df.columns:
                df[c] = False if c == "exclude_from_score_pace" else None
        df["exclude_from_score_pace"] = df["exclude_from_score_pace"].fillna(False).astype(bool)
        return df[SESSION_COLS].sort_values("started_at", ascending=True).reset_index(drop=True)

    def load_attempts_df(self, *, with_order=False) -> pd.DataFrame:
        rows = self._doc.get("attempts", [])
        if not rows:
            return pd.DataFrame(columns=ATTEMPT_COLS)
        df = pd.DataFrame(rows)
        for c in ATTEMPT_COLS:
            if c not in df.columns:
                df[c] = [[] for _ in range(len(df))] if c == "struck_options" else None
        df["struck_options"] = df["struck_options"].apply(lambda x: list(x) if isinstance(x, list) else [])
        columns = ATTEMPT_COLS + (["option_order"] if with_order and "option_order" in df else [])
        return df[columns].sort_values("created_at", ascending=True).reset_index(drop=True)

    def load_vault_df(self) -> pd.DataFrame:
        rows = self._doc.get("mistake_vault", [])
        if not rows:
            return pd.DataFrame(columns=VAULT_COLS)
        df = pd.DataFrame(rows)
        for c in VAULT_COLS:
            if c not in df.columns:
                if c == "is_ca_update_hook":
                    df[c] = False
                elif c == "ca_update_note":
                    df[c] = ""
                else:
                    df[c] = None
        df["bookmarked"] = df["bookmarked"].fillna(False).astype(bool)
        df["is_ca_update_hook"] = df["is_ca_update_hook"].fillna(False).astype(bool)
        df["ca_update_note"] = df["ca_update_note"].fillna("").astype(str)
        return df[VAULT_COLS].sort_values("updated_at", ascending=False).reset_index(drop=True)

    def export_ledger_csv_bytes(self) -> bytes:
        return self.load_attempts_df().to_csv(index=False).encode("utf-8")

    def export_full_ledger_json_bytes(self) -> bytes:
        return json.dumps(normalize_ledger_doc(self._doc), indent=2, ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Backward-compatible module-level helpers (used by WP30 tests & callers)
# ---------------------------------------------------------------------------
def _local_store(path: Path) -> AttemptStore:
    return AttemptStore(json_path=Path(path).with_suffix(".json"), github_token="", github_repo="")


def init_db(path: Path) -> None:
    _local_store(path)


def create_session(path: Path, mode: str, total_questions: int, session_id: Optional[str] = None, started_at: Optional[str] = None) -> str:
    store = _local_store(path)
    sid = session_id or f"SES_{uuid.uuid4().hex[:12]}"
    ts = started_at or datetime.now(timezone.utc).isoformat()
    sessions = [s for s in store._doc["sessions"] if str(s.get("session_id")) != sid]
    sessions.append({
        "session_id": sid,
        "mode": str(mode),
        "subject_filter": "ALL",
        "started_at": ts,
        "completed_at": None,
        "total_questions": int(total_questions),
        "attempted": 0,
        "correct": 0,
        "wrong": 0,
        "skipped_e": 0,
        "blank_penalized": 0,
        "net_score": 0.0,
        "scaled_150_score": 0.0,
        "duration_sec": 0.0,
    })
    store._doc["sessions"] = sessions
    store._commit(message=f"Create session {sid}")
    return sid


def save_session_attempts(
    path: Path,
    session_id: str,
    mode: str,
    attempt_rows: List[Dict[str, Any]],
    duration_sec: float = 0.0,
    started_at: Optional[str] = None,
    completed_at: Optional[str] = None,
) -> Dict[str, Any]:
    return _local_store(path).save_session_attempts(
        session_id=session_id,
        mode=mode,
        attempt_rows=attempt_rows,
        duration_sec=duration_sec,
        started_at=started_at,
        completed_at=completed_at,
    )


def update_attempt_error_tag(path: Path, attempt_id: str, error_tag: str) -> None:
    _local_store(path).update_attempt_error_tag(attempt_id, error_tag)


def load_sessions_df(path: Path) -> pd.DataFrame:
    return _local_store(path).load_sessions_df()


def load_attempts_df(path: Path) -> pd.DataFrame:
    return _local_store(path).load_attempts_df()


def sync_to_mock_logs(store_or_path: Union[AttemptStore, Path], mock_logs_csv_path: Path) -> pd.DataFrame:
    store = store_or_path if isinstance(store_or_path, AttemptStore) else _local_store(store_or_path)
    sessions_df = store.load_sessions_df()
    attempts_df = store.load_attempts_df()

    def _safe_write_mock_csv(df: pd.DataFrame, target: Path) -> None:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(target, index=False)
        except OSError:
            fallback = Path(tempfile.gettempdir()) / target.name
            fallback.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(fallback, index=False)

    if sessions_df.empty or attempts_df.empty:
        empty = pd.DataFrame(columns=MOCK_COLUMNS)
        _safe_write_mock_csv(empty, mock_logs_csv_path)
        return empty

    comp_sessions = sessions_df[
        sessions_df["completed_at"].notna()
        & (~sessions_df["exclude_from_score_pace"].fillna(False).astype(bool))
    ].set_index("session_id")
    att = attempts_df[
        attempts_df["session_id"].isin(comp_sessions.index)
        & (attempts_df["unit_id"].fillna("").astype(str).str.strip() != "")
    ].copy()

    rows: List[Dict[str, Any]] = []
    for (sid, uid), grp in att.groupby(["session_id", "unit_id"]):
        dt_str = str(comp_sessions.loc[sid, "completed_at"])[:10]
        tot = int(len(grp))
        cor = int((grp["outcome"] == "CORRECT").sum())
        wrg = int((grp["outcome"].isin(["WRONG", "BLANK_PENALTY"])).sum())
        att_cnt = int((grp["outcome"].isin(["CORRECT", "WRONG"])).sum())
        rows.append({
            "mock_id": str(sid),
            "date": dt_str,
            "scope_type": "unit",
            "scope_id": str(uid),
            "total_qs": tot,
            "attempted": att_cnt,
            "correct": cor,
            "wrong": wrg,
        })

    out = pd.DataFrame(rows, columns=MOCK_COLUMNS)
    _safe_write_mock_csv(out, mock_logs_csv_path)
    return out
