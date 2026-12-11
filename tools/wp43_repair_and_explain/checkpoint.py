"""SQLite checkpointing for WP43 offline LLM passes (resumable, no re-spend)."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_CHECKPOINT = Path("data/personal/wp43_repair_checkpoint.sqlite")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    task TEXT NOT NULL,
    question_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    model TEXT,
    created_at REAL NOT NULL,
    PRIMARY KEY (task, question_id)
)
"""


def init_db(path: Path = DEFAULT_CHECKPOINT) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(_SCHEMA)
        conn.commit()
    return path


def get_cached(path: Path, task: str, question_id: str) -> Optional[Dict[str, Any]]:
    init_db(path)
    with sqlite3.connect(path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM results WHERE task = ? AND question_id = ?", (task, str(question_id))
        ).fetchone()
    return json.loads(row[0]) if row else None


def put_cached(path: Path, task: str, question_id: str, payload: Dict[str, Any], model: str = "") -> None:
    init_db(path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO results (task, question_id, payload_json, model, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (task, str(question_id), json.dumps(payload, ensure_ascii=False, default=str), model, time.time()),
        )
        conn.commit()


def count_cached(path: Path, task: str) -> int:
    init_db(path)
    with sqlite3.connect(path) as conn:
        row = conn.execute("SELECT COUNT(*) FROM results WHERE task = ?", (task,)).fetchone()
    return int(row[0]) if row else 0
