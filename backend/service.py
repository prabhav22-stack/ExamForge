"""
backend/service.py
WP35.2: Pure-Python DiagnosticService facade shared by Streamlit (in-process) and FastAPI (REST).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from backend.diagnostics import (
    compute_guessing_ev_report,
    compute_pacing_and_fatigue,
    rank_subtopic_focus,
    rank_unit_focus,
)
from backend.prescriptions import generate_prescriptions
from backend.schemas import (
    DiagnosticsSummaryResponse,
    FocusActionPlan,
    SubtopicFocusRow,
    UnitMasteryRow,
)


class DiagnosticService:
    """In-process diagnostic & prescription service with zero external HTTP/LLM calls."""

    def __init__(
        self,
        bank_df: pd.DataFrame,
        attempts_df: pd.DataFrame,
        sessions_df: pd.DataFrame,
        vault_df: pd.DataFrame,
        master_json: Dict[str, Any],
        audit_json: Optional[Dict[str, Any]] = None,
        today: Optional[str] = None,
    ):
        self.bank_df = bank_df if bank_df is not None else pd.DataFrame()
        self.attempts_df = attempts_df if attempts_df is not None else pd.DataFrame()
        self.sessions_df = sessions_df if sessions_df is not None else pd.DataFrame()
        self.vault_df = vault_df if vault_df is not None else pd.DataFrame()
        self.master_json = master_json or {}
        self.audit_json = audit_json or {}
        self.today = today

        self._unit_rows = rank_unit_focus(
            attempts_df=self.attempts_df,
            sessions_df=self.sessions_df,
            master_json=self.master_json,
            audit_json=self.audit_json,
            today=self.today,
        )
        self._subtopic_rows = rank_subtopic_focus(
            bank_df=self.bank_df,
            attempts_df=self.attempts_df,
            vault_df=self.vault_df,
            unit_rows=self._unit_rows,
            master_json=self.master_json,
            today=self.today,
        )
        self._guessing_report = compute_guessing_ev_report(self.attempts_df)
        self._pacing_report = compute_pacing_and_fatigue(self.attempts_df, self.sessions_df)
        self._prescriptions = generate_prescriptions(
            unit_rows=self._unit_rows,
            guessing_report=self._guessing_report,
            pacing_report=self._pacing_report,
        )

    def get_unit_focus_table(self) -> List[UnitMasteryRow]:
        return list(self._unit_rows)

    def get_subtopic_focus_table(
        self,
        bucket: Optional[str] = None,
        subject_id: Optional[str] = None,
    ) -> List[SubtopicFocusRow]:
        rows = self._subtopic_rows
        if bucket and bucket != "ALL":
            rows = [r for r in rows if r.bucket == bucket]
        if subject_id and subject_id != "ALL":
            rows = [r for r in rows if r.subject_id == subject_id]
        return list(rows)

    def get_action_plan(self, top_units: int = 5, top_subtopics: int = 10) -> FocusActionPlan:
        return FocusActionPlan(
            top_units=self._unit_rows[: max(1, int(top_units))],
            top_subtopics=self._subtopic_rows[: max(1, int(top_subtopics))],
            prescriptions=self._prescriptions,
        )

    def get_full_report(self) -> DiagnosticsSummaryResponse:
        uniq = (
            int(self.attempts_df["question_id"].astype(str).nunique())
            if not self.attempts_df.empty
            else 0
        )
        return DiagnosticsSummaryResponse(
            total_bank_qs=int(len(self.bank_df)),
            total_attempts=int(len(self.attempts_df)),
            unique_solved_qs=uniq,
            total_sessions=int(len(self.sessions_df)),
            unit_focus=self._unit_rows,
            subtopic_focus=self._subtopic_rows,
            guessing_ev=self._guessing_report,
            pacing_fatigue=self._pacing_report,
            action_plan=self.get_action_plan(),
        )
