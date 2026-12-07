"""
core/practice/attempt_store.py
WP30.1: Persistent SQLite Attempt Ledger & Closed-Loop Sync to data/personal/mock_logs.csv.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from core.portfolio_optimisation.mock_tracker import MOCK_COLUMNS


NEG_PENALTY = 1.0 / 3.0


def score_response(
    selected_option: Optional[str],
    correct_option: str,
    enforce_blank_penalty: bool = True,
) -> Tuple[str, float]:
    """
    Authentic BPSC 4-option (-1/3) + Option E scoring:
      - Correct (A-D matching key): +1.0
      - Wrong (A-D not matching key): -1/3
      - Explicit Option E: 0.0
      - Blank at submission/expiry: -1/3 if enforce_blank_penalty else 0.0
    """
    sel = (selected_option or "").strip().upper()
    cor = (correct_option or "").strip().upper()

    if sel == "E":
        return ("SKIPPED_E", 0.0)
    if sel == "" or sel not in {"A", "B", "C", "D"}:
        if enforce_blank_penalty:
            return ("BLANK_PENALTY", -NEG_PENALTY)
        return ("SKIPPED_E", 0.0)
    if sel == cor:
        return ("CORRECT", 1.0)
    return ("WRONG", -NEG_PENALTY)


def init_db(sqlite_path: Path) -> None:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(sqlite_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                total_questions INTEGER NOT NULL,
                attempted INTEGER NOT NULL DEFAULT 0,
                correct INTEGER NOT NULL DEFAULT 0,
                wrong INTEGER NOT NULL DEFAULT 0,
                skipped_e INTEGER NOT NULL DEFAULT 0,
                blank_penalized INTEGER NOT NULL DEFAULT 0,
                net_score REAL NOT NULL DEFAULT 0.0,
                duration_sec REAL NOT NULL DEFAULT 0.0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attempts (
                attempt_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                exam_cycle TEXT,
                subject_id TEXT,
                unit_id TEXT,
                subtopic_id TEXT,
                selected_option TEXT,
                correct_option TEXT NOT NULL,
                outcome TEXT NOT NULL,
                confidence_tag TEXT NOT NULL DEFAULT 'NONE',
                error_tag TEXT NOT NULL DEFAULT 'NONE',
                time_spent_sec REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            )
            """
        )
        conn.commit()


def create_session(
    sqlite_path: Path,
    mode: str,
    total_questions: int,
    session_id: Optional[str] = None,
    started_at: Optional[str] = None,
) -> str:
    init_db(sqlite_path)
    sid = session_id or f"SES_{uuid.uuid4().hex[:12]}"
    ts = started_at or datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(sqlite_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO sessions (session_id, mode, started_at, total_questions)
            VALUES (?, ?, ?, ?)
            """,
            (sid, str(mode), ts, int(total_questions)),
        )
        conn.commit()
    return sid


def save_session_attempts(
    sqlite_path: Path,
    session_id: str,
    mode: str,
    attempt_rows: List[Dict[str, Any]],
    duration_sec: float = 0.0,
    started_at: Optional[str] = None,
    completed_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Persists a completed session and all its attempts atomically."""
    init_db(sqlite_path)
    now_iso = completed_at or datetime.now(timezone.utc).isoformat()
    start_iso = started_at or now_iso

    correct_c = sum(1 for r in attempt_rows if r["outcome"] == "CORRECT")
    wrong_c = sum(1 for r in attempt_rows if r["outcome"] == "WRONG")
    skip_c = sum(1 for r in attempt_rows if r["outcome"] == "SKIPPED_E")
    blank_c = sum(1 for r in attempt_rows if r["outcome"] == "BLANK_PENALTY")
    attempted_c = correct_c + wrong_c
    net_score = float(correct_c) - NEG_PENALTY * float(wrong_c + blank_c)

    with sqlite3.connect(sqlite_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO sessions (
                session_id, mode, started_at, completed_at, total_questions,
                attempted, correct, wrong, skipped_e, blank_penalized, net_score, duration_sec
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                str(mode),
                start_iso,
                now_iso,
                len(attempt_rows),
                attempted_c,
                correct_c,
                wrong_c,
                skip_c,
                blank_c,
                round(net_score, 4),
                round(float(duration_sec), 2),
            ),
        )
        conn.execute("DELETE FROM attempts WHERE session_id = ?", (session_id,))
        for idx, r in enumerate(attempt_rows):
            aid = str(r.get("attempt_id") or f"{session_id}_{idx:03d}")
            conn.execute(
                """
                INSERT INTO attempts (
                    attempt_id, session_id, question_id, exam_cycle, subject_id,
                    unit_id, subtopic_id, selected_option, correct_option, outcome,
                    confidence_tag, error_tag, time_spent_sec, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    session_id,
                    str(r["question_id"]),
                    str(r.get("exam_cycle", "")),
                    str(r.get("subject_id", "")),
                    str(r.get("unit_id", "")),
                    str(r.get("subtopic_id", "")),
                    str(r.get("selected_option", "")),
                    str(r["correct_option"]),
                    str(r["outcome"]),
                    str(r.get("confidence_tag", "NONE")),
                    str(r.get("error_tag", "NONE")),
                    round(float(r.get("time_spent_sec", 0.0)), 2),
                    str(r.get("created_at") or now_iso),
                ),
            )
        conn.commit()

    return {
        "session_id": session_id,
        "total_questions": len(attempt_rows),
        "attempted": attempted_c,
        "correct": correct_c,
        "wrong": wrong_c,
        "skipped_e": skip_c,
        "blank_penalized": blank_c,
        "net_score": round(net_score, 4),
    }


def update_attempt_error_tag(sqlite_path: Path, attempt_id: str, error_tag: str) -> None:
    if not sqlite_path.exists():
        return
    with sqlite3.connect(sqlite_path) as conn:
        conn.execute("UPDATE attempts SET error_tag = ? WHERE attempt_id = ?", (str(error_tag), str(attempt_id)))
        conn.commit()


def load_sessions_df(sqlite_path: Path) -> pd.DataFrame:
    if not sqlite_path.exists():
        return pd.DataFrame(columns=[
            "session_id", "mode", "started_at", "completed_at", "total_questions",
            "attempted", "correct", "wrong", "skipped_e", "blank_penalized", "net_score", "duration_sec",
        ])
    with sqlite3.connect(sqlite_path) as conn:
        return pd.read_sql_query("SELECT * FROM sessions ORDER BY started_at ASC", conn)


def load_attempts_df(sqlite_path: Path) -> pd.DataFrame:
    if not sqlite_path.exists():
        return pd.DataFrame(columns=[
            "attempt_id", "session_id", "question_id", "exam_cycle", "subject_id",
            "unit_id", "subtopic_id", "selected_option", "correct_option", "outcome",
            "confidence_tag", "error_tag", "time_spent_sec", "created_at",
        ])
    with sqlite3.connect(sqlite_path) as conn:
        return pd.read_sql_query("SELECT * FROM attempts ORDER BY created_at ASC", conn)


def sync_to_mock_logs(sqlite_path: Path, mock_logs_csv_path: Path) -> pd.DataFrame:
    """
    Aggregates completed sessions from SQLite by (session_id, unit_id) into the exact
    schema expected by core/portfolio_optimisation/mock_tracker.py (`mock_logs.csv`).
    """
    sessions_df = load_sessions_df(sqlite_path)
    attempts_df = load_attempts_df(sqlite_path)

    mock_logs_csv_path.parent.mkdir(parents=True, exist_ok=True)
    if sessions_df.empty or attempts_df.empty:
        empty = pd.DataFrame(columns=MOCK_COLUMNS)
        empty.to_csv(mock_logs_csv_path, index=False)
        return empty

    comp_sessions = sessions_df[sessions_df["completed_at"].notna()].set_index("session_id")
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
    out.to_csv(mock_logs_csv_path, index=False)
    return out
