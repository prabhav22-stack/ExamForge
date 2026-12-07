"""
core/practice/attempt_store.py
WP31.2: Cloud-Safe Dual-Backend Attempt Ledger (Supabase PostgreSQL + Local SQLite Fallback)
and closed-loop sync to data/personal/mock_logs.csv.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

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


def resolve_supabase_db_url() -> Optional[str]:
    """Checks st.secrets (gracefully ignoring missing secrets.toml) and os.environ for SUPABASE_DB_URL."""
    env_url = os.environ.get("SUPABASE_DB_URL", "").strip()
    if env_url:
        return env_url
    try:
        import streamlit as st

        sec_val = st.secrets.get("SUPABASE_DB_URL", "")
        if sec_val:
            return str(sec_val).strip()
    except Exception:
        pass
    return None


class AttemptStore:
    """Unified repository over PostgreSQL (Supabase) when SUPABASE_DB_URL is set, else local SQLite."""

    def __init__(self, db_url: Optional[str] = None, sqlite_path: Optional[Path] = None):
        self.db_url = db_url if db_url is not None else resolve_supabase_db_url()
        self.sqlite_path = sqlite_path or Path("data/personal/pyq_attempts.sqlite")
        self.is_postgres = bool(self.db_url)
        self.backend_label = "Cloud Postgres" if self.is_postgres else "Local SQLite"
        self.ph = "%s" if self.is_postgres else "?"
        self.init_db()

    def _connect(self):
        if self.is_postgres:
            import psycopg2

            return psycopg2.connect(self.db_url)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.sqlite_path)

    def init_db(self) -> None:
        bool_type = "BOOLEAN" if self.is_postgres else "INTEGER"
        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                subject_filter TEXT DEFAULT 'ALL',
                started_at TEXT NOT NULL,
                completed_at TEXT,
                total_questions INTEGER NOT NULL,
                attempted INTEGER NOT NULL DEFAULT 0,
                correct INTEGER NOT NULL DEFAULT 0,
                wrong INTEGER NOT NULL DEFAULT 0,
                skipped_e INTEGER NOT NULL DEFAULT 0,
                blank_penalized INTEGER NOT NULL DEFAULT 0,
                net_score REAL NOT NULL DEFAULT 0.0,
                scaled_150_score REAL NOT NULL DEFAULT 0.0,
                duration_sec REAL NOT NULL DEFAULT 0.0
            )
            """,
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
            """,
            f"""
            CREATE TABLE IF NOT EXISTS mistake_vault (
                question_id TEXT PRIMARY KEY,
                bookmarked {bool_type} NOT NULL DEFAULT 0,
                personal_note TEXT NOT NULL DEFAULT '',
                error_tag TEXT NOT NULL DEFAULT 'NONE',
                review_stage INTEGER NOT NULL DEFAULT 0,
                next_review_date TEXT,
                last_outcome TEXT,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS user_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """,
        ]
        with self._connect() as conn:
            cur = conn.cursor()
            for stmt in ddl_statements:
                cur.execute(stmt)
            # Safe additive migrations for older SQLite DBs created in WP30
            if not self.is_postgres:
                cur.execute("PRAGMA table_info(sessions)")
                cols = {r[1] for r in cur.fetchall()}
                if "subject_filter" not in cols:
                    cur.execute("ALTER TABLE sessions ADD COLUMN subject_filter TEXT DEFAULT 'ALL'")
                if "scaled_150_score" not in cols:
                    cur.execute("ALTER TABLE sessions ADD COLUMN scaled_150_score REAL NOT NULL DEFAULT 0.0")
            conn.commit()

    def _upsert_sql(self, table: str, cols: List[str], pk_col: str) -> str:
        p = self.ph
        placeholders = ", ".join([p] * len(cols))
        col_list = ", ".join(cols)
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != pk_col)
        return f"INSERT INTO {table} ({col_list}) VALUES ({placeholders}) ON CONFLICT ({pk_col}) DO UPDATE SET {updates}"

    def save_session_attempts(
        self,
        session_id: str,
        mode: str,
        attempt_rows: List[Dict[str, Any]],
        duration_sec: float = 0.0,
        subject_filter: str = "ALL",
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        from core.practice.analytics import update_spaced_review

        now_iso = completed_at or datetime.now(timezone.utc).isoformat()
        start_iso = started_at or now_iso
        today_str = now_iso[:10]

        correct_c = sum(1 for r in attempt_rows if r["outcome"] == "CORRECT")
        wrong_c = sum(1 for r in attempt_rows if r["outcome"] == "WRONG")
        skip_c = sum(1 for r in attempt_rows if r["outcome"] == "SKIPPED_E")
        blank_c = sum(1 for r in attempt_rows if r["outcome"] == "BLANK_PENALTY")
        attempted_c = correct_c + wrong_c
        n_tot = len(attempt_rows)
        net_score = float(correct_c) - NEG_PENALTY * float(wrong_c + blank_c)
        scaled_150 = (net_score * 150.0 / float(n_tot)) if n_tot > 0 else 0.0

        existing_vault = self.load_vault_df()
        vault_map = {str(r["question_id"]): dict(r) for _, r in existing_vault.iterrows()} if not existing_vault.empty else {}

        p = self.ph
        with self._connect() as conn:
            cur = conn.cursor()
            s_cols = [
                "session_id", "mode", "subject_filter", "started_at", "completed_at", "total_questions",
                "attempted", "correct", "wrong", "skipped_e", "blank_penalized", "net_score", "scaled_150_score", "duration_sec",
            ]
            cur.execute(
                self._upsert_sql("sessions", s_cols, "session_id"),
                (
                    session_id, str(mode), str(subject_filter), start_iso, now_iso, n_tot,
                    attempted_c, correct_c, wrong_c, skip_c, blank_c,
                    round(net_score, 4), round(scaled_150, 2), round(float(duration_sec), 2),
                ),
            )
            cur.execute(f"DELETE FROM attempts WHERE session_id = {p}", (session_id,))
            a_cols = [
                "attempt_id", "session_id", "question_id", "exam_cycle", "subject_id",
                "unit_id", "subtopic_id", "selected_option", "correct_option", "outcome",
                "confidence_tag", "error_tag", "time_spent_sec", "created_at",
            ]
            a_sql = f"INSERT INTO attempts ({', '.join(a_cols)}) VALUES ({', '.join([p] * len(a_cols))})"
            for idx, r in enumerate(attempt_rows):
                aid = str(r.get("attempt_id") or f"{session_id}_{idx:03d}")
                cur.execute(
                    a_sql,
                    (
                        aid, session_id, str(r["question_id"]), str(r.get("exam_cycle", "")),
                        str(r.get("subject_id", "")), str(r.get("unit_id", "")), str(r.get("subtopic_id", "")),
                        str(r.get("selected_option", "")), str(r["correct_option"]), str(r["outcome"]),
                        str(r.get("confidence_tag", "NONE")), str(r.get("error_tag", "NONE")),
                        round(float(r.get("time_spent_sec", 0.0)), 2), str(r.get("created_at") or now_iso),
                    ),
                )
                # Update mistake_vault spaced review state for wrong/blank or previously tracked items
                qid = str(r["question_id"])
                out_str = str(r["outcome"])
                if out_str in {"WRONG", "BLANK_PENALTY"} or qid in vault_map:
                    prev_v = vault_map.get(qid, {"review_stage": 0, "bookmarked": 0, "personal_note": "", "error_tag": "NONE"})
                    new_stage, next_dt = update_spaced_review(prev_v, out_str, today=today_str)
                    bmk = bool(prev_v.get("bookmarked", False)) if self.is_postgres else int(bool(prev_v.get("bookmarked", False)))
                    err_t = str(r.get("error_tag", "NONE"))
                    if err_t == "NONE":
                        err_t = str(prev_v.get("error_tag", "NONE"))
                    v_cols = ["question_id", "bookmarked", "personal_note", "error_tag", "review_stage", "next_review_date", "last_outcome", "updated_at"]
                    cur.execute(
                        self._upsert_sql("mistake_vault", v_cols, "question_id"),
                        (qid, bmk, str(prev_v.get("personal_note", "")), err_t, new_stage, next_dt, out_str, now_iso),
                    )
            conn.commit()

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
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        vdf = self.load_vault_df()
        cur_row = {}
        if not vdf.empty and question_id in set(vdf["question_id"].astype(str)):
            cur_row = vdf[vdf["question_id"].astype(str) == question_id].iloc[0].to_dict()

        bmk_val = bool(cur_row.get("bookmarked", False)) if bookmarked is None else bool(bookmarked)
        bmk_db = bmk_val if self.is_postgres else int(bmk_val)
        note_val = str(cur_row.get("personal_note", "")) if personal_note is None else str(personal_note)
        err_val = str(cur_row.get("error_tag", "NONE")) if error_tag is None else str(error_tag)
        stg_val = int(cur_row.get("review_stage", 0)) if review_stage is None else int(review_stage)
        nrd_val = str(cur_row.get("next_review_date") or now_iso[:10]) if next_review_date is None else str(next_review_date)
        lo_val = str(cur_row.get("last_outcome") or "NONE") if last_outcome is None else str(last_outcome)

        v_cols = ["question_id", "bookmarked", "personal_note", "error_tag", "review_stage", "next_review_date", "last_outcome", "updated_at"]
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                self._upsert_sql("mistake_vault", v_cols, "question_id"),
                (question_id, bmk_db, note_val, err_val, stg_val, nrd_val, lo_val, now_iso),
            )
            conn.commit()

    def mark_vault_mastered(self, question_id: str) -> None:
        self.upsert_vault_item(question_id, review_stage=3, next_review_date="9999-12-31")

    def update_attempt_error_tag(self, attempt_id: str, error_tag: str) -> None:
        p = self.ph
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(f"UPDATE attempts SET error_tag = {p} WHERE attempt_id = {p}", (str(error_tag), str(attempt_id)))
            conn.commit()

    def get_setting(self, key: str, default: str = "") -> str:
        p = self.ph
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(f"SELECT value FROM user_settings WHERE key = {p}", (str(key),))
            row = cur.fetchone()
            return str(row[0]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(self._upsert_sql("user_settings", ["key", "value"], "key"), (str(key), str(value)))
            conn.commit()

    def _query_df(self, sql: str, default_cols: List[str]) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(sql, conn)
        return df if not df.empty else pd.DataFrame(columns=default_cols)

    def load_sessions_df(self) -> pd.DataFrame:
        return self._query_df(
            "SELECT * FROM sessions ORDER BY started_at ASC",
            [
                "session_id", "mode", "subject_filter", "started_at", "completed_at", "total_questions",
                "attempted", "correct", "wrong", "skipped_e", "blank_penalized", "net_score", "scaled_150_score", "duration_sec",
            ],
        )

    def load_attempts_df(self) -> pd.DataFrame:
        return self._query_df(
            "SELECT * FROM attempts ORDER BY created_at ASC",
            [
                "attempt_id", "session_id", "question_id", "exam_cycle", "subject_id",
                "unit_id", "subtopic_id", "selected_option", "correct_option", "outcome",
                "confidence_tag", "error_tag", "time_spent_sec", "created_at",
            ],
        )

    def load_vault_df(self) -> pd.DataFrame:
        df = self._query_df(
            "SELECT * FROM mistake_vault ORDER BY updated_at DESC",
            ["question_id", "bookmarked", "personal_note", "error_tag", "review_stage", "next_review_date", "last_outcome", "updated_at"],
        )
        if not df.empty:
            df["bookmarked"] = df["bookmarked"].astype(bool)
        return df

    def export_ledger_csv_bytes(self) -> bytes:
        return self.load_attempts_df().to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Backward-compatible module-level helpers (used by WP30 tests & callers)
# ---------------------------------------------------------------------------
def init_db(sqlite_path: Path) -> None:
    AttemptStore(db_url="", sqlite_path=sqlite_path)


def create_session(sqlite_path: Path, mode: str, total_questions: int, session_id: Optional[str] = None, started_at: Optional[str] = None) -> str:
    store = AttemptStore(db_url="", sqlite_path=sqlite_path)
    sid = session_id or f"SES_{uuid.uuid4().hex[:12]}"
    ts = started_at or datetime.now(timezone.utc).isoformat()
    with store._connect() as conn:
        conn.cursor().execute(
            "INSERT OR REPLACE INTO sessions (session_id, mode, started_at, total_questions) VALUES (?, ?, ?, ?)",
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
    return AttemptStore(db_url="", sqlite_path=sqlite_path).save_session_attempts(
        session_id=session_id,
        mode=mode,
        attempt_rows=attempt_rows,
        duration_sec=duration_sec,
        started_at=started_at,
        completed_at=completed_at,
    )


def update_attempt_error_tag(sqlite_path: Path, attempt_id: str, error_tag: str) -> None:
    if sqlite_path.exists():
        AttemptStore(db_url="", sqlite_path=sqlite_path).update_attempt_error_tag(attempt_id, error_tag)


def load_sessions_df(sqlite_path: Path) -> pd.DataFrame:
    if not sqlite_path.exists():
        return AttemptStore(db_url="", sqlite_path=sqlite_path).load_sessions_df()
    return AttemptStore(db_url="", sqlite_path=sqlite_path).load_sessions_df()


def load_attempts_df(sqlite_path: Path) -> pd.DataFrame:
    return AttemptStore(db_url="", sqlite_path=sqlite_path).load_attempts_df()


def sync_to_mock_logs(store_or_path: Union[AttemptStore, Path], mock_logs_csv_path: Path) -> pd.DataFrame:
    store = store_or_path if isinstance(store_or_path, AttemptStore) else AttemptStore(db_url="", sqlite_path=store_or_path)
    sessions_df = store.load_sessions_df()
    attempts_df = store.load_attempts_df()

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
