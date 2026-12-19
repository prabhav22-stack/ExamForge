"""WP44.2: Pydantic schemas for study synthesis (notes + atomic Anki cards)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

TutorMode = Literal["Auto", "Assess", "Notes", "Test", "Teach back", "Flashcards", "Research", "My progress"]
TutorBankSource = Literal["QB", "PYQ", "Both"]
AttemptStatusFilter = Literal["ALL", "UNSEEN", "WRONG", "CONFIDENT_ERROR", "LUCKY_GUESS", "BOOKMARKED", "DUE"]


class BlueprintSubjectSlice(BaseModel):
    subject_id: str
    subject_name: str = ""
    count: int = Field(ge=1, le=150)
    branch_ids: List[str] = Field(default_factory=list)
    unit_ids: List[str] = Field(default_factory=list)
    subtopic_ids: List[str] = Field(default_factory=list)
    excluded_branch_ids: List[str] = Field(default_factory=list)


class TestBlueprint(BaseModel):
    blueprint_id: str
    title: str
    total_count: int = Field(ge=1, le=150)
    requested_count: int = Field(default=10, ge=1, le=150)
    available_pool_size: int = 0
    source: TutorBankSource = "Both"
    exam_cycles: List[str] = Field(default_factory=list)
    attempt_status: AttemptStatusFilter = "ALL"
    include_ca_links: bool = False
    timed: bool = False
    duration_min: int = 0
    negative_marking: bool = False
    slices: List[BlueprintSubjectSlice] = Field(default_factory=list)
    excluded_subject_ids: List[str] = Field(default_factory=list)
    excluded_branch_ids: List[str] = Field(default_factory=list)
    candidate_ids: List[str] = Field(default_factory=list)
    locked_ids: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class SprintStep(BaseModel):
    step_id: str
    kind: Literal["READ_NOTES", "DRILL", "TEACH_BACK", "REVIEW"]
    title: str
    duration_min: int = Field(ge=1, le=180)
    prompt_or_ids: Union[List[str], str] = ""
    done: bool = False


class StudySprintPlan(BaseModel):
    sprint_id: str
    title: str
    total_minutes: int = Field(ge=1, le=240)
    steps: List[SprintStep] = Field(default_factory=list)


SprintPlan = StudySprintPlan


class MatrixRow(BaseModel):
    aspect: str
    cells: List[str] = Field(default_factory=list)
    exam_trap: Optional[str] = None


class ComparisonMatrix(BaseModel):
    title: str
    columns: List[str] = Field(default_factory=list)
    rows: List[MatrixRow] = Field(default_factory=list)


class TimelineEvent(BaseModel):
    date: str
    title: str
    detail: str
    ca_link_qid: Optional[str] = None


class ChronologicalTimeline(BaseModel):
    title: str
    events: List[TimelineEvent] = Field(default_factory=list)


class TeachBackState(BaseModel):
    topic: str
    turn: int = 1
    score_pct: float = 0.0
    mastery_level: int = Field(default=0, ge=0, le=3)
    covered_concepts: List[str] = Field(default_factory=list)
    missing_concepts: List[str] = Field(default_factory=list)
    misconceptions: List[str] = Field(default_factory=list)
    mastery_achieved: bool = False
    next_prompt: str = ""
    booklet_refs: List[str] = Field(default_factory=list)
    pyq_traps: List[str] = Field(default_factory=list)


class AgenticActionProposal(BaseModel):
    action_id: str
    type: Literal["VAULT_ADD", "SCHEDULE_RETEST", "EXPORT_APKG", "UPDATE_PREFS", "SAVE_FLASHCARDS"]
    label: str = ""
    summary: str = ""
    payload: Dict[str, Any] = Field(default_factory=dict)
    status: Literal["pending", "applied", "dismissed"] = "pending"


class AgenticActionResult(BaseModel):
    action_id: str
    type: str
    ok: bool
    message: str
    data: Dict[str, Any] = Field(default_factory=dict)


class TutorTelemetry(BaseModel):
    request_id: str = ""
    intent: str = ""
    latency_ms: float = 0.0
    llm_calls: int = 0
    models_tried: List[str] = Field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: str = ""
    rag_chunks_used: int = 0
    cache_hit: bool = False


class GuideRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1200)
    context: str = Field(default="", max_length=3000)
    mode: TutorMode = "Auto"
    source: TutorBankSource = "QB"
    language: Literal["en", "hi", "both"] = "both"
    teach_back_state: Optional[TeachBackState] = None
    session_id: Optional[str] = None
    question_id: Optional[str] = None
    action: Optional[str] = None


class GuideStreamEvent(BaseModel):
    type: Literal[
        "status",
        "token",
        "blueprint",
        "sprint",
        "matrix",
        "timeline",
        "cards",
        "items",
        "assessment",
        "teach_back",
        "action",
        "sources",
        "done",
        "error",
    ]
    data: Any


class BilingualRagHit(BaseModel):
    chunk_id: str
    source_type: Literal["booklet", "pyq_anchor", "qb_fact", "bank_explanation"]
    title: str
    citation: str = ""
    snippet: str
    unit_id: str = ""
    pyq_cycles: List[str] = Field(default_factory=list)
    question_id: str = ""
    score: float = 0.0


class GuideResponse(BaseModel):
    kind: str
    answer: str
    items: List[Dict[str, Any]] = Field(default_factory=list)
    limit: int = 0
    diagnostic: bool = False
    start_now: bool = False
    assessment: Optional[Dict[str, Any]] = None
    cards: List[Dict[str, Any]] = Field(default_factory=list)
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    blueprint: Optional[TestBlueprint] = None
    sprint: Optional[StudySprintPlan] = None
    matrix: Optional[ComparisonMatrix] = None
    timeline: Optional[ChronologicalTimeline] = None
    teach_back: Optional[TeachBackState] = None
    actions: List[AgenticActionProposal] = Field(default_factory=list)
    telemetry: Optional[TutorTelemetry] = None
    language: Literal["en", "hi", "both"] = "both"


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
