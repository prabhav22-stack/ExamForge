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
from backend.ca_theme_analyser import _active_bank, compute_ca_theme_analysis
from backend.error_analyser import compute_error_forensics, enrich_attempts
from backend.error_schemas import (
    CAThemeAnalysisReport,
    ErrorDrivenFocusResponse,
    ErrorForensicsSummary,
    SubtopicFocusRecommendation,
    UnitFocusRecommendation,
)
from backend.focus_recommender import (
    compute_subtopic_focus_recommendations,
    compute_unit_focus_recommendations,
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
        if "backtests" in self.master_json:
            from core.practice.analytics import eligible_questions
            self.bank_df = eligible_questions(self.bank_df, today)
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
        self._wp42_cache: Dict[str, Any] = {}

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

    # ------------------------------------------------------------------
    # WP42: Error forensics, mistake-driven focus & CA theme analysis
    # ------------------------------------------------------------------
    def get_error_forensics(
        self,
        days_window: Optional[int] = None,
        subject_id: Optional[str] = None,
    ) -> ErrorForensicsSummary:
        key = f"forensics|{days_window}|{subject_id}"
        if key not in self._wp42_cache:
            self._wp42_cache[key] = compute_error_forensics(
                attempts_df=self.attempts_df,
                bank_df=self.bank_df,
                today=self.today,
                days_window=days_window,
                subject_id=subject_id,
            )
        return self._wp42_cache[key]

    def get_ca_theme_analysis(self) -> CAThemeAnalysisReport:
        if "ca_themes" not in self._wp42_cache:
            self._wp42_cache["ca_themes"] = compute_ca_theme_analysis(
                attempts_df=self.attempts_df,
                bank_df=self.bank_df,
                vault_df=self.vault_df,
                today=self.today,
            )
        return self._wp42_cache["ca_themes"]

    def get_mistake_driven_focus(
        self,
        top_units: int = 8,
        top_subtopics: int = 15,
        subject_id: Optional[str] = None,
    ) -> ErrorDrivenFocusResponse:
        key = f"focus|{top_units}|{top_subtopics}|{subject_id}"
        if key in self._wp42_cache:
            return self._wp42_cache[key]

        units = compute_unit_focus_recommendations(
            attempts_df=self.attempts_df,
            bank_df=self.bank_df,
            vault_df=self.vault_df,
            unit_rows=self._unit_rows,
            today=self.today,
            top_n=int(top_units),
            subject_id=subject_id,
        )
        subtopics = compute_subtopic_focus_recommendations(
            attempts_df=self.attempts_df,
            bank_df=self.bank_df,
            vault_df=self.vault_df,
            master_json=self.master_json,
            unit_rows=self._unit_rows,
            today=self.today,
            top_n=int(top_subtopics),
            subject_id=subject_id,
        )
        ca_report = self.get_ca_theme_analysis()

        # Next-session prescription: 20-Q Error Fix Drill (top unit/subtopic
        # drill ids, severity order) + 15-Q CA Theme Drill (top CA theme).
        error_ids: List[str] = []
        seen: set = set()
        for src in (units[:2], subtopics[:2]):
            for rec in src:
                for qid in getattr(rec, "drill_question_ids", []) or []:
                    if qid not in seen:
                        error_ids.append(qid); seen.add(qid)
        error_ids = error_ids[:20]
        ca_top = ca_report.top_ca_themes_to_focus[0] if ca_report.top_ca_themes_to_focus else None
        ca_ids = list(ca_top.drill_question_ids[:15]) if ca_top else []
        next_rx = {
            "error_fix_drill": {
                "label": "Error Fix Drill (20 Qs)",
                "n_questions": len(error_ids),
                "question_ids": error_ids,
                "top_unit_id": units[0].unit_id if units else "",
                "top_subtopic_id": subtopics[0].subtopic_id if subtopics else "",
            },
            "ca_theme_drill": {
                "label": "CA Theme Drill (15 Qs)",
                "n_questions": len(ca_ids),
                "question_ids": ca_ids,
                "top_theme_id": ca_top.theme_id if ca_top else "",
                "top_theme_label": ca_top.theme_label if ca_top else "",
            },
        }

        resp = ErrorDrivenFocusResponse(
            forensics=self.get_error_forensics(subject_id=subject_id),
            top_focus_units=units,
            top_focus_subtopics=subtopics,
            ca_theme_report=ca_report,
            next_session_prescription=next_rx,
        )
        self._wp42_cache[key] = resp
        return resp

    def get_targeted_drill_ids(
        self,
        target_type: str,
        target_id: str,
        limit: int = 15,
    ) -> List[str]:
        """Exact ready-to-launch question IDs for a unit/subtopic/CA theme/format."""
        ttype = str(target_type or "").strip().lower()
        tid = str(target_id or "").strip()
        lim = max(1, int(limit))

        if ttype == "unit":
            for rec in compute_unit_focus_recommendations(
                self.attempts_df, self.bank_df, self.vault_df, self._unit_rows,
                today=self.today, top_n=43,
            ):
                if rec.unit_id == tid:
                    return list(rec.drill_question_ids[:lim])
            return []
        if ttype == "subtopic":
            for rec in compute_subtopic_focus_recommendations(
                self.attempts_df, self.bank_df, self.vault_df, self.master_json,
                self._unit_rows, today=self.today, top_n=500,
            ):
                if rec.subtopic_id == tid:
                    return list(rec.drill_question_ids[:lim])
            return []
        if ttype == "ca_theme":
            report = self.get_ca_theme_analysis()
            for row in report.themes:
                if row.theme_id == tid:
                    return list(row.drill_question_ids[:lim])
            return []
        if ttype == "format_trap":
            enriched = enrich_attempts(self.attempts_df, self.bank_df)
            ids: List[str] = []
            seen: set = set()
            if not enriched.empty:
                wrong = enriched[
                    (enriched["question_format"].fillna("").astype(str) == tid)
                    & enriched["outcome"].fillna("").astype(str).str.upper().isin(["WRONG", "BLANK_PENALTY"])
                ]
                for qid in wrong["question_id"].astype(str):
                    if qid not in seen:
                        ids.append(qid); seen.add(qid)
            if len(ids) < lim and not self.bank_df.empty and "question_format" in self.bank_df.columns:
                solved = set(self.attempts_df["question_id"].astype(str)) if not self.attempts_df.empty else set()
                _active = _active_bank(self.bank_df)
                _active_q = set(_active["question_id"].astype(str)) if not _active.empty else set()
                ids = [q for q in ids if q in _active_q] if _active_q else ids
                pool = _active[_active["question_format"].fillna("").astype(str) == tid]
                for qid in pool["question_id"].astype(str):
                    if qid not in seen and qid not in solved:
                        ids.append(qid); seen.add(qid)
                        if len(ids) >= lim:
                            break
            return ids[:lim]
        return []

    # ------------------------------------------------------------------
    # WP44: connected-concept graph (zero-LLM PPR) + study synthesis
    # ------------------------------------------------------------------
    def _concept_graph(self):
        if getattr(self, "_wp44_graph", None) is None:
            from core.practice.analytics import playable_questions
            from core.practice.concept_graph import load_or_build

            self._wp44_graph = load_or_build(playable_questions(self.bank_df))
        return self._wp44_graph

    def _attempted_and_mastered(self):
        attempted = set(self.attempts_df["question_id"].astype(str)) if not self.attempts_df.empty else set()
        mastered = set()
        if not self.vault_df.empty and "review_stage" in self.vault_df.columns:
            mastered = set(self.vault_df.loc[self.vault_df["review_stage"] >= 3, "question_id"].astype(str))
        return attempted, mastered

    def get_connected_concepts(self, question_id: str, top_k: int = 8) -> Dict[str, Any]:
        from core.practice.concept_graph import query_connected_concepts

        graph = self._concept_graph()
        if str(question_id) not in graph.index_of:
            raise ValueError(f"Question {question_id} not in concept graph")
        attempted, mastered = self._attempted_and_mastered()
        wrong_rows = []
        if not self.attempts_df.empty:
            wrong_rows = self.attempts_df.to_dict("records")
        result = query_connected_concepts(
            graph, question_id, attempts=wrong_rows, top_k=int(top_k),
            attempted_ids=attempted, mastered_ids=mastered,
        )
        return result.to_dict()

    def get_mistake_cluster(
        self, subject_id: Optional[str] = None, days_window: int = 14, top_k: int = 8
    ) -> Dict[str, Any]:
        from datetime import date as _date
        from datetime import timedelta as _td

        from core.practice.concept_graph import query_connected_concepts, severity_weights

        if self.attempts_df.empty:
            return {"seed_question_ids": [], "direct_connected_pyqs": [],
                    "possible_adjacent_angles": [], "shared_booklet_refs": []}
        att = self.attempts_df.copy()
        wrong = att[att["outcome"].astype(str).str.upper().isin(["WRONG", "BLANK_PENALTY"])]
        if subject_id and not self.bank_df.empty and "subject_id" in self.bank_df.columns:
            subj_map = dict(zip(self.bank_df["question_id"].astype(str), self.bank_df["subject_id"].astype(str)))
            wrong = wrong[wrong["question_id"].astype(str).map(subj_map) == subject_id]
        if days_window and "created_at" in wrong.columns:
            today = _date.fromisoformat(str(self.today)[:10]) if self.today else _date.today()
            cutoff = (today - _td(days=int(days_window))).isoformat()
            recent = wrong[wrong["created_at"].astype(str).str[:10] >= cutoff]
            if not recent.empty:
                wrong = recent
        rows = wrong.to_dict("records")
        sev = severity_weights(rows)
        seed_ids = [q for q, _w in sorted(sev.items(), key=lambda kv: -kv[1])[:12]]
        if not seed_ids:
            return {"seed_question_ids": [], "direct_connected_pyqs": [],
                    "possible_adjacent_angles": [], "shared_booklet_refs": []}
        graph = self._concept_graph()
        attempted, mastered = self._attempted_and_mastered()
        result = query_connected_concepts(
            graph, seed_ids, attempts=rows, top_k=int(top_k),
            attempted_ids=attempted, mastered_ids=mastered,
        )
        return result.to_dict()

    def synthesize_study(
        self,
        question_ids: Optional[List[str]] = None,
        subject_id: Optional[str] = None,
        days_window: int = 14,
        store: Any = None,
    ) -> Dict[str, Any]:
        from backend.study_synthesizer import StudySynthesizer, artifact_cache_key

        if question_ids:
            seed_ids = [str(q) for q in question_ids]
        else:
            cluster_pre = self.get_mistake_cluster(subject_id=subject_id, days_window=days_window)
            seed_ids = list(cluster_pre.get("seed_question_ids") or [])
        if not seed_ids:
            raise ValueError("No errored questions to synthesise from")
        cache_key = artifact_cache_key(seed_ids)
        if store is not None and hasattr(store, "get_study_artifact"):
            cached = store.get_study_artifact(cache_key)
            if cached:
                return cached
        bank_by_id = {str(r["question_id"]): dict(r) for _, r in self.bank_df.iterrows()} if not self.bank_df.empty else {}
        seed_rows = [bank_by_id[q] for q in seed_ids if q in bank_by_id]
        if not seed_rows:
            raise ValueError("None of the seed questions exist in the bank")
        from core.practice.concept_graph import query_connected_concepts

        graph = self._concept_graph()
        attempted, mastered = self._attempted_and_mastered()
        wrong_rows = self.attempts_df.to_dict("records") if not self.attempts_df.empty else []
        cluster = query_connected_concepts(
            graph, seed_ids, attempts=wrong_rows, top_k=8,
            attempted_ids=attempted, mastered_ids=mastered,
        )
        error_tags: Dict[str, str] = {}
        if not self.vault_df.empty and "question_id" in self.vault_df.columns:
            for _, v in self.vault_df.iterrows():
                if str(v.get("error_tag") or "") not in ("", "NONE"):
                    error_tags[str(v["question_id"])] = str(v.get("error_tag"))
        bundle = StudySynthesizer().synthesize(seed_rows, cluster, bank_by_id, error_tags)
        bundle.cache_key = cache_key
        payload = bundle.model_dump()
        if store is not None and hasattr(store, "put_study_artifact"):
            store.put_study_artifact(cache_key, payload)
        return payload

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
