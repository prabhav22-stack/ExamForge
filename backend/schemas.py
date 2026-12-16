"""
backend/schemas.py
WP35.1: Pydantic v2 response models for the PYQ Diagnostic & Prescription Backend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


MasteryTier = Literal["UNMEASURED", "CRITICAL_LEAK", "NEEDS_WORK", "DEVELOPING", "SOLID"]
SubtopicBucket = Literal["FIX_NOW", "TEST_NEXT", "ON_TRACK"]
SeverityLevel = Literal["HIGH", "MEDIUM", "POSITIVE"]
PrescriptionCategory = Literal["SYLLABUS_LEAK", "GUESSING_EV", "PACING", "OPTION_E", "BLINDSPOT"]


class UnitMasteryRow(BaseModel):
    unit_id: str
    subject_id: str
    unit_name: str = ""
    attempts: int = 0
    correct: int = 0
    wrong: int = 0
    skipped_e: int = 0
    effective_attempts: float = 0.0
    raw_accuracy: float = 0.0
    shrunk_mastery: float = 0.5
    ci_low_80: float = 0.0
    ci_high_80: float = 1.0
    net_bleed: float = 0.0
    avg_sec_per_q: float = 0.0
    expected_72nd_q: float = 0.0
    recoverable_marks: float = 0.0
    mastery_tier: MasteryTier = "UNMEASURED"
    blindspot_priority: str = ""
    reliability_class: str = "N/A"
    dominant_error_tag: str = "NONE"
    booklet_refs: str = "EXTERNAL_PREP"


class SubtopicFocusRow(BaseModel):
    subtopic_id: str
    unit_id: str
    subject_id: str
    subtopic_name: str = ""
    bank_pyq_count: int = 0
    solved: int = 0
    wrong_count: int = 0
    net_bleed: float = 0.0
    shrunk_mastery: float = 0.5
    unresolved_vault_count: int = 0
    focus_score: float = 0.0
    bucket: SubtopicBucket = "ON_TRACK"
    booklet_refs: str = "EXTERNAL_PREP"


class GuessingTierRow(BaseModel):
    confidence_tag: str
    attempted: int = 0
    correct: int = 0
    wrong: int = 0
    accuracy_pct: float = 0.0
    net_ev_per_q: float = 0.0
    below_25pct_breakeven: bool = False
    recoverable_by_skip_e: float = 0.0


class GuessingEVReport(BaseModel):
    tiers: List[GuessingTierRow] = Field(default_factory=list)
    total_recoverable_by_skip_e: float = 0.0
    blank_penalized_count: int = 0
    blank_marks_lost: float = 0.0


class TimeTrapUnit(BaseModel):
    unit_id: str
    attempted: int
    accuracy_pct: float
    avg_sec_per_q: float


class PacingFatigueReport(BaseModel):
    time_trap_units: List[TimeTrapUnit] = Field(default_factory=list)
    rushed_mistake_count: int = 0
    rushed_error_rate_pct: float = 0.0
    fatigue_delta_pct: Optional[float] = None
    sessions_analyzed_for_fatigue: int = 0


class PrescriptionCard(BaseModel):
    card_id: str
    severity: SeverityLevel
    category: PrescriptionCategory
    title: str
    evidence_metric: str
    recommended_action: str
    booklet_refs: str = ""
    drill_payload: Dict[str, Any] = Field(default_factory=dict)


class FocusActionPlan(BaseModel):
    top_units: List[UnitMasteryRow] = Field(default_factory=list)
    top_subtopics: List[SubtopicFocusRow] = Field(default_factory=list)
    prescriptions: List[PrescriptionCard] = Field(default_factory=list)


class DiagnosticsSummaryResponse(BaseModel):
    total_bank_qs: int
    total_attempts: int
    unique_solved_qs: int
    total_sessions: int
    unit_focus: List[UnitMasteryRow]
    subtopic_focus: List[SubtopicFocusRow]
    guessing_ev: GuessingEVReport
    pacing_fatigue: PacingFatigueReport
    action_plan: FocusActionPlan


class HealthResponse(BaseModel):
    status: str = "ok"
    backend_mode: str
    bank_size: int
    attempt_count: int
    session_count: int
    db_configured: bool = False
    db_connected: bool = False
    pg_version: Optional[int] = None
    pg_error: Optional[str] = None
    gemini_configured: bool = False
    qb_bank_size: int = 0
    runtime_bank_precompiled: bool = False
    concept_graph_cached: bool = False
    region: str = ""
    uptime_sec: float = 0.0
    latency_ms: float = 0.0
