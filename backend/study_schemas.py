"""WP44.2: Pydantic schemas for study synthesis (notes + atomic Anki cards)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ConfusableComparisonTable(BaseModel):
    columns: List[str] = Field(default_factory=lambda: ["Concept", "Correct focus", "Confusable distractor", "Why it traps"])
    rows: List[List[str]] = Field(default_factory=list)


class ConnectedPyqLink(BaseModel):
    question_id: str
    exam_cycle: str = ""
    connection_reason: str = ""
    one_line_takeaway: str = ""


class PossibleAngle(BaseModel):
    angle_title: str
    why_likely: str = ""
    key_fact_to_remember: str = ""
    origin_tag: Literal["DISTRACTOR_BRIDGE", "TWO_HOP_GRAPH", "ADJACENT_CONCEPT"] = "TWO_HOP_GRAPH"


class RevisionNotePacket(BaseModel):
    title: str
    subject_id: str = ""
    unit_ids: List[str] = Field(default_factory=list)
    booklet_refs: List[str] = Field(default_factory=list)
    core_distillate: List[str] = Field(default_factory=list)
    confusable_comparison_table: ConfusableComparisonTable = Field(default_factory=ConfusableComparisonTable)
    connected_pyq_links: List[ConnectedPyqLink] = Field(default_factory=list)
    possible_72nd_angles: List[PossibleAngle] = Field(default_factory=list)
    memory_hooks: List[str] = Field(default_factory=list)


class AtomicAnkiCard(BaseModel):
    card_id: str
    card_type: Literal["CLOZE", "CONTRAST_QA", "TRAP_ALERT"]
    front: str
    back: str
    tags: List[str] = Field(default_factory=list)
    source_question_id: str = ""


class StudySynthesisBundle(BaseModel):
    packet: RevisionNotePacket
    cards: List[AtomicAnkiCard] = Field(default_factory=list)
    generation_mode: Literal["GEMINI_SYNTHESIZED", "DETERMINISTIC_FALLBACK"] = "DETERMINISTIC_FALLBACK"
    generated_at: str = ""
    source_question_ids: List[str] = Field(default_factory=list)
    cache_key: str = ""


class _LlmBundle(BaseModel):
    """LLM-facing payload (mode/timestamps are filled in code, not by the model)."""

    packet: RevisionNotePacket
    cards: List[AtomicAnkiCard] = Field(default_factory=list)
