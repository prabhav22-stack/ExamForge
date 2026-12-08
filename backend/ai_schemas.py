"""
backend/ai_schemas.py
WP36.1: Strict Pydantic v2 response schemas for the Gemini AI Diagnostic Coach.
"""

from __future__ import annotations

from typing import Dict, List, Literal
from pydantic import BaseModel, Field


PatternType = Literal[
    "NEGATIVE_STEM_TRAP",
    "CHRONOLOGY_MIXUP",
    "CONCEPT_CONFUSION",
    "BIHAR_VS_NATIONAL_MIXUP",
    "DISTRACTOR_BAIT",
    "PREMATURE_ELIMINATION",
    "FACT_GAP",
]


class StrengthItem(BaseModel):
    unit_or_theme: str
    evidence_metric: str
    retention_cadence: str


class WeaknessItem(BaseModel):
    unit_id: str
    subtopic_focus: str
    root_cause: str
    exact_booklet_pages: str
    expected_mark_recovery: str
    concrete_48h_action: str


class StopDoingHabit(BaseModel):
    habit: str
    measured_bleed: str
    replacement_rule: str


class TomorrowPairPlan(BaseModel):
    subject_a: str
    subject_b: str
    rationale: str
    recommended_split: str


class ExecutivePrescriptionBrief(BaseModel):
    readiness_headline: str
    strengths_to_protect: List[StrengthItem] = Field(default_factory=list)
    priority_weaknesses: List[WeaknessItem] = Field(default_factory=list)
    stop_doing_habit: StopDoingHabit
    tomorrow_study_pair: TomorrowPairPlan


class CognitiveErrorCluster(BaseModel):
    cluster_name: str
    pattern_type: PatternType
    frequency: int
    question_ids: List[str] = Field(default_factory=list)
    why_it_happens: str
    fix_rule: str


class EliminationForensics(BaseModel):
    premature_correct_eliminations: str
    fifty_fifty_diagnosis: str
    option_e_advice: str
    recurring_distractor_patterns: List[str] = Field(default_factory=list)


class MistakeAutopsyReport(BaseModel):
    clusters: List[CognitiveErrorCluster] = Field(default_factory=list)
    elimination_forensics: EliminationForensics


class ComparativeCheatSheet(BaseModel):
    title: str
    subject_id: str
    comparison_columns: List[str] = Field(default_factory=list)
    comparison_rows: List[List[str]] = Field(default_factory=list)
    memory_hooks: List[str] = Field(default_factory=list)
    high_risk_traps: List[str] = Field(default_factory=list)
    source_question_ids: List[str] = Field(default_factory=list)


class CAMirrorUpdate(BaseModel):
    archetype_label: str
    what_bpsc_actually_tests: str
    updated_2026_27_fact: str
    confidence_note: Literal["VERIFIED_SEARCH", "NEEDS_MANUAL_CHECK"] = "NEEDS_MANUAL_CHECK"
    sources: List[Dict[str, str]] = Field(default_factory=list)


class TrapTwinQuestion(BaseModel):
    stem: str
    option_a: str
    option_b: str
    option_c: str
    option_d: str
    correct_option: Literal["A", "B", "C", "D"]
    explanation: str
    trap_design_note: str


class TrapTwinSet(BaseModel):
    source_question_id: str
    tested_concept: str
    variants: List[TrapTwinQuestion] = Field(default_factory=list)


class SessionMicroDebrief(BaseModel):
    headline_verdict: str
    biggest_leak: str
    pacing_and_guessing_note: str
    next_15min_action: str
