"""Pydantic schemas for WP43 offline reconstruction/explanation passes."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Reconstruction(BaseModel):
    reconstructed_stem: str
    option_a: str
    option_b: str
    option_c: str
    option_d: str
    option_e: Optional[str] = None
    official_answer: str
    source_url: str = ""
    verification_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: Literal["RECONSTRUCTED_VERIFIED", "UNRECOVERABLE_QUARANTINE"]

    @field_validator("official_answer")
    @classmethod
    def _answer_letter(cls, v: str) -> str:
        v = str(v or "").strip().upper()
        if v not in {"A", "B", "C", "D", "E"}:
            raise ValueError("official_answer must be A/B/C/D/E")
        return v


class StructuredExplanation(BaseModel):
    core_answer: str
    key_facts: List[str] = Field(default_factory=list, min_length=1, max_length=6)
    option_elimination: List[str] = Field(default_factory=list)
    memory_hook: Optional[str] = None


class ExplanationItem(StructuredExplanation):
    question_id: str


class ExplanationBatch(BaseModel):
    explanations: List[ExplanationItem]
