"""
backend/error_schemas.py
WP42.1: Typed Pydantic v2 schemas for PYQ Error Forensics, mistake-driven
unit/subtopic focus recommendations, and the Current Affairs theme analyser.

100% deterministic / zero-LLM: these models only describe computed tables.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field

ErrorTag = Literal["FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS", "UNCLASSIFIED"]
ConfidenceTag = Literal["SURE", "FIFTY_FIFTY", "GUESS", "NONE"]
SubtopicFocusBucket = Literal["MISTAKE_HOTSPOTS", "HIGH_DENSITY_UNTESTED", "ON_TRACK"]
CATier = Literal["NO_FRESH_QUESTIONS", "CRITICAL_THEME", "HIGH_FOCUS", "BLINDSPOT_UNTOUCHED", "ON_TRACK"]


class ErrorTagRow(BaseModel):
    error_tag: str
    count: int = 0
    pct_of_errors: float = 0.0
    marks_lost: float = 0.0


class ConfidenceMistakeRow(BaseModel):
    confidence_tag: str
    attempted: int = 0
    correct: int = 0
    wrong: int = 0
    accuracy_pct: float = 0.0
    net_ev_per_q: float = 0.0


class FormatErrorRow(BaseModel):
    question_format: str
    attempted: int = 0
    wrong: int = 0
    error_rate: float = 0.0
    avg_sec_per_q: float = 0.0
    flag_reason: str = ""


class EliminationForensicsSummary(BaseModel):
    premature_correct_eliminations: int = 0
    premature_question_ids: List[str] = Field(default_factory=list)
    fifty_fifty_miss_count: int = 0
    fifty_fifty_conversion_rate: float = 0.0


class RepeatConceptLeak(BaseModel):
    repeat_cluster_id: str
    repeat_cycle_count: int = 0
    repeat_cycles: str = ""
    unit_id: str = ""
    subtopic_id: str = ""
    question_ids: List[str] = Field(default_factory=list)


class BehavioralClusterRow(BaseModel):
    cluster_id: str
    label: str
    count: int = 0
    marks_lost: float = 0.0
    question_ids: List[str] = Field(default_factory=list)
    recommended_fix: str = ""


class MarkEvRow(BaseModel):
    tier: str
    attempted: int = 0
    correct: int = 0
    wrong: int = 0
    accuracy: float = 0.0
    expected_mark_yield: float = 0.0
    breakeven_accuracy: float = 0.25
    should_skip_e: bool = False
    net_gain_vs_skip_e: float = 0.0


class ErrorForensicsSummary(BaseModel):
    total_attempts: int = 0
    total_wrong: int = 0
    total_blank_penalized: int = 0
    total_skipped_e: int = 0
    total_negative_bleed: float = 0.0
    overall_error_rate_pct: float = 0.0
    error_tag_breakdown: List[ErrorTagRow] = Field(default_factory=list)
    confidence_mistake_matrix: List[ConfidenceMistakeRow] = Field(default_factory=list)
    overconfident_sure_misses: int = 0
    recoverable_option_e_marks: float = 0.0
    format_error_profile: List[FormatErrorRow] = Field(default_factory=list)
    elimination_forensics: EliminationForensicsSummary = Field(default_factory=EliminationForensicsSummary)
    repeat_concept_leaks: List[RepeatConceptLeak] = Field(default_factory=list)
    behavioral_clusters: List[BehavioralClusterRow] = Field(default_factory=list)
    mark_ev_table: List[MarkEvRow] = Field(default_factory=list)


class UnitFocusRecommendation(BaseModel):
    subject_id: str
    unit_id: str
    mistake_severity_score: float = 0.0
    focus_score: float = 0.0
    shrunk_mastery: float = 0.5
    wrong_count: int = 0
    repeat_miss_count: int = 0
    sure_miss_count: int = 0
    net_bleed: float = 0.0
    unresolved_vault_count: int = 0
    dominant_error_tag: str = "NONE"
    dominant_format_trap: str = ""
    expected_72nd_q: float = 0.0
    reliability_class: str = "N/A"
    booklet_refs: str = "EXTERNAL_PREP"
    why_focus: str = ""
    study_action: str = ""
    drill_question_ids: List[str] = Field(default_factory=list)


class SubtopicFocusRecommendation(BaseModel):
    subject_id: str
    unit_id: str
    subtopic_id: str
    mistake_severity_score: float = 0.0
    focus_score: float = 0.0
    shrunk_mastery: float = 0.5
    wrong_count: int = 0
    repeat_miss_count: int = 0
    sure_miss_count: int = 0
    net_bleed: float = 0.0
    unresolved_vault_count: int = 0
    dominant_error_tag: str = "NONE"
    dominant_format_trap: str = ""
    bank_pyq_count: int = 0
    reliability_class: str = "N/A"
    booklet_refs: str = "EXTERNAL_PREP"
    bucket: SubtopicFocusBucket = "ON_TRACK"
    why_focus: str = ""
    study_action: str = ""
    drill_question_ids: List[str] = Field(default_factory=list)


class CAThemeFocusRow(BaseModel):
    theme_id: str
    theme_label: str = ""
    attempted: int = 0
    correct: int = 0
    wrong: int = 0
    skipped_e: int = 0
    error_rate: float = 0.0
    shrunk_mastery: float = 0.5
    net_bleed: float = 0.0
    sure_misses: int = 0
    unresolved_vault_count: int = 0
    ca_update_hooks_logged: int = 0
    bank_72nd_counterpart_count: int = 0
    bank_recent_69_71_count: int = 0
    priority_score: float = 0.0
    priority_tier: CATier = "ON_TRACK"
    recommended_action: str = ""
    drill_question_ids: List[str] = Field(default_factory=list)


class CASplitRow(BaseModel):
    segment: str
    attempted: int = 0
    correct: int = 0
    wrong: int = 0
    skipped_e: int = 0
    accuracy_pct: float = 0.0
    error_rate: float = 0.0
    net_bleed: float = 0.0


class CAThemeAnalysisReport(BaseModel):
    themes: List[CAThemeFocusRow] = Field(default_factory=list)
    bihar_vs_national_split: Dict[str, CASplitRow] = Field(default_factory=dict)
    era_split: Dict[str, CASplitRow] = Field(default_factory=dict)
    top_ca_themes_to_focus: List[CAThemeFocusRow] = Field(default_factory=list)


class ErrorDrivenFocusResponse(BaseModel):
    forensics: ErrorForensicsSummary = Field(default_factory=ErrorForensicsSummary)
    top_focus_units: List[UnitFocusRecommendation] = Field(default_factory=list)
    top_focus_subtopics: List[SubtopicFocusRecommendation] = Field(default_factory=list)
    ca_theme_report: CAThemeAnalysisReport = Field(default_factory=CAThemeAnalysisReport)
    next_session_prescription: Dict[str, Any] = Field(default_factory=dict)


class DrillIdsResponse(BaseModel):
    target_type: str
    target_id: str
    limit: int = 15
    count: int = 0
    question_ids: List[str] = Field(default_factory=list)
