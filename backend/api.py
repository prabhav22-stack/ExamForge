"""
backend/api.py
WP35.2 + Next.js Workspace API: FastAPI REST layer exposing ExamForge over HTTP.
Run locally with: uvicorn backend.api:app --reload --port 8000
"""

from __future__ import annotations

from pathlib import Path
import os
from time import perf_counter, time
import json
from uuid import uuid4
from datetime import datetime, timezone, timedelta
from typing import Literal
from typing import Any, Dict, List, Optional

from backend.study_guide import (
    GuideRequest,
    execute_tutor_action,
    rebuild_test_blueprint,
    respond,
    stream_respond,
)
from backend.study_schemas import AgenticActionProposal, AgenticActionResult, TestBlueprint
from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from backend.ai_schemas import (
    CAMirrorUpdate,
    ComparativeCheatSheet,
    ExecutivePrescriptionBrief,
    MistakeAutopsyReport,
    TrapTwinSet,
)
from backend.error_schemas import (
    CAThemeAnalysisReport,
    DrillIdsResponse,
    ErrorDrivenFocusResponse,
    ErrorForensicsSummary,
)
from backend.schemas import (
    DiagnosticsSummaryResponse,
    FocusActionPlan,
    HealthResponse,
    SubtopicFocusRow,
    UnitMasteryRow,
)
from backend.service import DiagnosticService
from backend import routine
from backend.workspace_service import (
    _has_gemini_api_key,
    delete_saved_flashcard,
    delete_scheduled_retest,
    get_master_priorities,
    get_qb_bank,
    _find_questions_by_ids,
    get_performance_focus,
    get_performance_trends,
    get_practice_filters,
    get_pyq_bank,
    get_revision_vault,
    get_settings_payload,
    get_store,
    get_syllabus_priorities,
    get_target_score_plan,
    get_current_readiness,
    get_workspace_overview,
    list_saved_flashcards,
    list_scheduled_retests,
    search_qb_facts,
    search_questions,
    start_practice_session,
    resume_practice_session,
    submit_practice_session,
    update_settings_payload,
    upsert_saved_flashcards,
    upsert_scheduled_retest,
)

ROOT = Path(__file__).resolve().parent.parent
_APP_START_TIME = time()

app = FastAPI(title="ExamForge API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"^https://.*\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()


def _load_service(extra_ids=()) -> tuple[DiagnosticService, str, dict]:
    store = get_store()
    bank_df = get_pyq_bank()
    qb_ids = [q for q in extra_ids if q.startswith("QB_")]
    if qb_ids:
        import pandas as pd
        qb = get_qb_bank()
        bank_df = pd.concat([bank_df, qb[qb.question_id.isin(qb_ids)]], ignore_index=True).astype(object).fillna("")
    attempts_df = store.load_attempts_df()
    sessions_df = store.load_sessions_df()
    vault_df = store.load_vault_df()
    master_json = get_master_priorities()
    backend_mode = store.backend_label if store is not None else "Unavailable"
    pb = {
        "ready": True,
        "bank_df": bank_df,
        "attempts_df": attempts_df,
        "sessions_df": sessions_df,
        "vault_df": vault_df,
        "store": store,
    }
    svc = DiagnosticService(
        bank_df=bank_df,
        attempts_df=attempts_df,
        sessions_df=sessions_df,
        vault_df=vault_df,
        master_json=master_json,
        audit_json={},
    )
    return svc, backend_mode, pb


def _get_coach(store):
    from backend.ai_coach import GeminiCoach

    return GeminiCoach(store=store, deep_model=store.get_setting("ai_deep_model", ""),
                       fast_model=store.get_setting("ai_fast_model", ""))


def _require_coach(store):
    coach = _get_coach(store)
    if not coach.is_configured:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured.")
    return coach


@router.get("/v1/health", response_model=HealthResponse)
def get_health(deep: bool = Query(default=False)) -> HealthResponse:
    from core.practice.concept_graph import is_concept_graph_cached
    from core.practice.precompiled_bank import is_precompiled_bank_fresh

    t0 = perf_counter()
    store = get_store()
    db_configured = bool(getattr(store, "_configured_pg_url", None))
    if deep and db_configured and not store.is_postgres:
        store.maybe_recover_postgres(cooldown_sec=0.0)

    if deep:
        bank_df = get_pyq_bank()
        qb_df = get_qb_bank()
        bank_size = int(len(bank_df))
        qb_size = int(len(qb_df))
        cg_cached = is_concept_graph_cached(bank_df)
    else:
        bank_df = get_pyq_bank() if get_pyq_bank.cache_info().currsize > 0 else None
        qb_df = get_qb_bank() if get_qb_bank.cache_info().currsize > 0 else None
        bank_size = int(len(bank_df)) if bank_df is not None else 0
        qb_size = int(len(qb_df)) if qb_df is not None else 0
        cg_cached = is_concept_graph_cached(bank_df)

    attempt_count = int(len(store.load_attempts_df()))
    session_count = int(len(store.load_sessions_df()))
    region = os.environ.get("VERCEL_REGION", "").strip() or "local"

    return HealthResponse(
        status="ok",
        backend_mode=store.backend_label,
        bank_size=bank_size,
        attempt_count=attempt_count,
        session_count=session_count,
        db_configured=db_configured,
        db_connected=bool(store.is_postgres),
        pg_version=getattr(store, "_pg_version", None) if store.is_postgres else None,
        pg_error=getattr(store, "_pg_error", None),
        gemini_configured=_has_gemini_api_key(),
        qb_bank_size=qb_size,
        runtime_bank_precompiled=is_precompiled_bank_fresh(ROOT),
        concept_graph_cached=cg_cached,
        region=region,
        uptime_sec=round(max(0.0, time() - _APP_START_TIME), 2),
        latency_ms=round((perf_counter() - t0) * 1000.0, 2),
    )


# ---------------------------------------------------------------------------
# Workspace / Practice / Performance / Revision / Syllabus / Settings (Next.js)
# ---------------------------------------------------------------------------

@router.get("/v1/workspace/overview")
def api_workspace_overview() -> dict:
    return get_workspace_overview()


@router.get("/v1/practice/filters")
def api_practice_filters() -> dict:
    return get_practice_filters()


@router.get("/v1/practice/search")
def api_practice_search(
    q: str = Query(default=""),
    source: str = Query(default="PYQs and QB"),
) -> dict:
    return search_questions(query=q, source=source)


@router.get("/v1/practice/plan")
def practice_plan() -> dict:
    store = get_store()
    study = {d["day"]: store.get_setting("bpsc72_study_" + str(d["day"])).split()
             for d in routine.DAYS}
    drafts = [
        dict(id=d["session_id"], mode=d.get("mode", "Practice"), subject=d.get("subject_filter", "ALL"),
             current=d.get("q_idx", 0)+1, total=len(d["questions"]),
             answered=sum(v not in (None, "", "SKIP") for v in d.get("answers", {}).values()),
             saved=d.get("draft_saved_ts"), elapsed=d.get("elapsed_sec", 0),
             limit=d.get("duration_limit_sec", 0) if d.get("timed") else 0)
        for d in store.draft_sessions()
    ]
    return dict(days=routine.DAYS, today=routine.today(), records=routine.history(store), drafts=drafts,
                study=study, themes=routine.tracker())


class StudyChecklist(BaseModel):
    done: list[str]


@router.post("/v1/practice/plan/{day}/study")
def save_study(day: int, req: StudyChecklist) -> dict:
    if not 1 <= day <= len(routine.DAYS):
        raise HTTPException(422, "Invalid plan day")
    available = [routine.subject(name) for name, _ in routine.DAYS[day - 1]["slots"]]
    if not set(req.done).issubset(available):
        raise HTTPException(422, "Choose subjects scheduled for this day")
    store = get_store()
    done = [s for s in available if s in req.done]
    store.set_setting(f"bpsc72_study_{day}", " ".join(done))
    store.flush_pending()
    return {"done": done}


@router.get("/v1/practice/ledger/{session_id}")
def practice_ledger(session_id: str) -> list:
    return routine.history(get_store(), session_id)


class StartSessionRequest(BaseModel):
    plan_day: Optional[int] = None
    plan_slot: Optional[int] = None
    keep_session_id: Optional[str] = None
    mode: str = "LEARN"
    pool: str = "PYQ"
    subject_id: Optional[str] = None
    subjects: Optional[List[str]] = None
    branches: Optional[List[str]] = None
    unit_id: Optional[str] = None
    units: Optional[List[str]] = None
    subtopic_id: Optional[str] = None
    subtopics: List[str] = Field(default_factory=list)
    exam_cycle: Optional[str] = None
    ca_scope: Optional[str] = None
    difficulty: Optional[str] = None
    question_ids: Optional[List[str]] = None
    count: Optional[int] = None
    timed: bool = False
    duration_minutes: Optional[int] = None
    shuffle_options: Optional[bool] = None
    unseen_first: Optional[bool] = None
    enforce_blank_penalty: Optional[bool] = None
    feedback: Optional[bool] = None
    watchlist_only: bool = False


@router.post("/v1/practice/session/start")
def api_practice_session_start(req: StartSessionRequest, background_tasks: BackgroundTasks) -> dict:
    draft = get_store().load_draft_session()
    if req.keep_session_id and (not draft or draft["session_id"] != req.keep_session_id):
        raise HTTPException(409, "Your saved session changed. Please try starting again.")
    if req.plan_day is not None:
        from backend.workspace_service import get_pyq_bank, get_qb_bank, eligible_questions
        store = get_store()
        try:
            plan = routine.draw(req.plan_day, req.plan_slot if req.plan_slot is not None else -1,
                                req.count if req.count is not None else 25,
                                eligible_questions(get_pyq_bank()), get_qb_bank(),
                                store.load_attempts_df(), store.load_sessions_df(),
                                exposed=store.plan_exposures())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        session = start_practice_session(mode=plan["mode"], question_ids=plan["ids"],
            subject_id=plan["subject"], timed=plan["timed"], feedback=False,
            enforce_blank_penalty=plan["timed"],
            duration_minutes=15 if routine.DAYS[req.plan_day-1]["recall"] == "Test" else None,
            background_tasks=background_tasks)
        session["plan_matches"] = plan["matches"]
        session["plan_repeats"] = plan["repeats"]
    else:
        session = start_practice_session(**req.model_dump(exclude={"keep_session_id", "plan_day", "plan_slot"}), background_tasks=background_tasks)
    if not session["questions"] and not req.question_ids:
        raise HTTPException(422, "No questions match this selection. Try clearing a filter.")
    if req.question_ids:
        ids = [q["question_id"] for q in session["questions"]]
        if sorted(ids) != sorted(req.question_ids):
            raise HTTPException(422, "Some selected questions are unavailable. Please refresh your selection.")
    if req.keep_session_id:
        orders = {q["question_id"]: q["option_order"] for q in session["questions"]}
        initial = SaveDraftRequest(**{**session, "question_ids": list(orders), "option_orders": orders})
        _save_draft(initial, req.keep_session_id)
    return session


class SaveDraftRequest(BaseModel):
    session_id: str
    mode: str = "DAILY_SUBJECT_DRILL"
    pool: str = "PYQ"
    subject_filter: str = "ALL"
    question_ids: List[str] = []
    answers: Dict[str, Any] = {}
    marked: List[str] = []
    struck: Dict[str, List[str]] = {}
    confidence: Dict[str, str] = {}
    option_orders: Dict[str, str] = {}
    checked: List[str] = []
    visited: List[str] = []
    bookmarked: List[str] = []
    error_tags: Dict[str, str] = {}
    notes: Dict[str, str] = {}
    rough_work: Dict[str, str] = {}
    highlights: Dict[str, str] = {}
    q_times: Dict[str, float] = {}
    language: str = "Both"
    started_at: str = ""
    instant_feedback: bool = True
    timed: bool = False
    enforce_blank_penalty: bool = False
    current_index: int = 0
    elapsed_sec: float = 0.0
    duration_limit_sec: int = 0


@router.post("/v1/practice/session/draft")
def api_practice_save_draft(req: SaveDraftRequest) -> dict:
    return _save_draft(req)


def _save_draft(req: SaveDraftRequest, keep_id: Optional[str] = None) -> dict:
    store = get_store()
    existing = store.load_draft_session() if keep_id else None
    if keep_id and (not existing or existing["session_id"] != keep_id):
        raise HTTPException(409, "Saved session changed. Please retry.")
    draft = req.model_dump()
    if not 0 <= req.current_index < len(req.question_ids) or len(set(req.question_ids)) != len(req.question_ids):
        raise HTTPException(422, "Invalid question list or position.")
    now = time()
    draft.update(questions=req.question_ids, q_idx=req.current_index, confidences=req.confidence,
                 start_ts=now - req.elapsed_sec, q_enter_ts=now, draft_saved_ts=now,
                 paused=True, paused_accum_sec=0, pause_started_ts=now, submitted=False,
                 ca_notes={}, flagged=req.marked,
                 eliminated=req.struck, feedback_mode=req.instant_feedback, enforce_blank=req.enforce_blank_penalty)
    try:
        store.save_draft_session(draft, keep_id=keep_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    store.flush_pending()
    return {"saved": True, "session_id": req.session_id}


@router.get("/v1/practice/session/resume")
def api_resume_session(session_id: Optional[str] = None) -> dict:
    try:
        return resume_practice_session(session_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.delete("/v1/practice/session/draft")
def api_practice_clear_draft(session_id: Optional[str] = None) -> dict:
    store = get_store()
    store.clear_draft_session(session_id)
    return {"cleared": True}


class SubmitSessionRequest(BaseModel):
    session_id: str
    mode: str = "DAILY_SUBJECT_DRILL"
    subject_filter: str = "ALL"
    started_at: Optional[str] = None
    duration_sec: float = 0.0
    enforce_blank_penalty: Optional[bool] = None
    answers: List[Dict[str, Any]] = []


@router.post("/v1/practice/session/submit")
def api_practice_submit_session(req: SubmitSessionRequest) -> dict:
    try:
        return submit_practice_session(req.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/v1/performance/focus")
def api_performance_focus(
    pool: str = Query(default="PYQ", pattern="^(PYQ|QB|CA)$"),
    level: str = Query(default="unit", pattern="^(subject|branch|unit|subtopic)$"),
    subject_id: Optional[str] = Query(default=None),
    branch_id: Optional[str] = Query(default=None),
    historical: bool = Query(default=True),
) -> dict:
    return get_performance_focus(
        pool=pool, level=level, subject_id=subject_id, branch_id=branch_id, historical=historical
    )


@router.get("/v1/performance/trends")
def api_performance_trends() -> dict:
    return get_performance_trends()


@router.get("/v1/revision/vault")
def api_revision_vault(
    filter_kind: str = Query(default="due", pattern="^(due|bookmarked|notes|all)$"),
    subject_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict:
    return get_revision_vault(filter_kind=filter_kind, subject_id=subject_id, limit=limit, offset=offset)


class ScheduledRetestRequest(BaseModel):
    retest_id: Optional[str] = None
    topic_label: str = "Scheduled Retest"
    unit_id: str = ""
    question_ids: List[str] = Field(default_factory=list)
    scheduled_for: str = ""
    status: str = "scheduled"
    source: str = "manual"


@router.get("/v1/revision/retests")
def api_list_retests(status: Optional[str] = Query(default=None)) -> dict:
    return list_scheduled_retests(status=status)


@router.post("/v1/revision/retests")
def api_upsert_retest(req: ScheduledRetestRequest) -> dict:
    return upsert_scheduled_retest(req.model_dump(exclude_none=True))


@router.delete("/v1/revision/retests/{retest_id}")
def api_delete_retest(retest_id: str) -> dict:
    return delete_scheduled_retest(retest_id)


class SaveFlashcardsRequest(BaseModel):
    cards: List[Dict[str, Any]] = Field(default_factory=list)
    card_id: Optional[str] = None
    card_type: str = "CONTRAST_QA"
    front: Optional[str] = None
    back: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    source_question_id: str = ""
    unit_id: str = ""


@router.get("/v1/revision/flashcards")
def api_list_flashcards(unit_id: Optional[str] = Query(default=None)) -> dict:
    return list_saved_flashcards(unit_id=unit_id)


@router.post("/v1/revision/flashcards")
def api_upsert_flashcards(req: SaveFlashcardsRequest) -> dict:
    cards = list(req.cards)
    if not cards and req.front is not None and req.back is not None:
        cards = [{
            "card_id": req.card_id or f"FC_{uuid4().hex[:8]}",
            "card_type": req.card_type,
            "front": req.front,
            "back": req.back,
            "tags": req.tags,
            "source_question_id": req.source_question_id,
            "unit_id": req.unit_id,
        }]
    if not cards:
        raise HTTPException(422, "Provide at least one flashcard.")
    return upsert_saved_flashcards(cards)


@router.delete("/v1/revision/flashcards/{card_id}")
def api_delete_flashcard_by_path(card_id: str) -> dict:
    return delete_saved_flashcard(card_id)


@router.delete("/v1/revision/flashcards")
def api_delete_flashcard_by_query(card_id: str = Query(...)) -> dict:
    return delete_saved_flashcard(card_id)


class UpsertVaultRequest(BaseModel):
    question_id: str
    bookmarked: Optional[bool] = None
    personal_note: Optional[str] = None
    error_tag: Optional[str] = None
    ca_update_note: Optional[str] = None
    is_ca_update_hook: Optional[bool] = None
    mark_mastered: bool = False


@router.post("/v1/revision/vault/upsert")
def api_revision_vault_upsert(req: UpsertVaultRequest) -> dict:
    store = get_store()
    if req.mark_mastered:
        store.mark_vault_mastered(req.question_id)
    else:
        store.upsert_vault_item(
            question_id=req.question_id,
            bookmarked=req.bookmarked,
            personal_note=req.personal_note,
            error_tag=req.error_tag,
            ca_update_note=req.ca_update_note,
            is_ca_update_hook=req.is_ca_update_hook,
        )
    return {"updated": True, "question_id": req.question_id}


@router.get("/v1/qb/facts")
def api_qb_facts(
    q: str = Query(default=""),
    subject_id: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
    page: int = Query(default=0, ge=0),
) -> dict:
    return search_qb_facts(query=q, subject_id=subject_id, limit=limit, page=page)


@router.get("/v1/syllabus/readiness")
def api_current_readiness(accuracy: int = Query(default=90, ge=50, le=100)) -> dict:
    return get_current_readiness(accuracy)


@router.get("/v1/syllabus/score-plan")
def api_target_score_plan(
    hours: float = Query(default=100, ge=0, le=5000, multiple_of=.5),
    correct: int = Query(default=75, ge=0, le=150),
    skips: int = Query(default=0, ge=0, le=150),
    include_mocks: bool = True,
) -> dict:
    try:
        return get_target_score_plan(hours, correct, skips, include_mocks)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/v1/syllabus/priorities")
def api_syllabus_priorities(
    level: str = Query(default="unit", pattern="^(unit|subtopic)$"),
    subject_id: Optional[str] = Query(default=None),
    budget: Optional[int] = Query(default=None, ge=1),
) -> dict:
    return get_syllabus_priorities(level=level, subject_id=subject_id, budget=budget)


@router.get("/v1/settings")
def api_get_settings() -> dict:
    return get_settings_payload()


class UpdateSettingsRequest(BaseModel):
    daily_target: Optional[int] = None
    exam_date: Optional[str] = None
    default_unseen_first: Optional[bool] = None
    default_blank_penalty: Optional[bool] = None
    default_palette_expanded: Optional[bool] = None
    shuffle_options: Optional[bool] = None
    today_subjects: Optional[List[str]] = None
    display_name: Optional[str] = None
    font_scale: Optional[str] = None
    stem_language: Optional[str] = None
    reading_appearance: Optional[str] = None
    exam_density: Optional[str] = None
    shortcuts: Optional[bool] = None
    practice_pace: Optional[bool] = None
    focus_mode: Optional[bool] = None
    ai_deep_model: Optional[str] = None
    ai_fast_model: Optional[str] = None


@router.post("/v1/settings")
def api_update_settings(req: UpdateSettingsRequest) -> dict:
    return update_settings_payload(req.model_dump(exclude_none=True))


@router.post("/v1/settings/sync")
def api_settings_sync() -> dict:
    from datetime import datetime, timezone

    store = get_store()
    msg = store.push_sync()
    now_lbl = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    store.set_setting("last_sync_at", now_lbl)
    return {"status": msg or "ok", "save_status": store.save_status(), "last_sync_at": now_lbl}


@router.post("/v1/settings/clear-ai-cache")
def api_clear_ai_cache() -> dict:
    store = get_store()
    store.clear_ai_cache()
    return {"cleared": True}


@router.get("/v1/settings/export-ledger-json")
def api_export_ledger_json() -> Response:
    store = get_store()
    return Response(
        content=store.export_full_ledger_json_bytes(),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="pyq_ledger_backup.json"'},
    )


@router.get("/v1/settings/export-ledger-csv")
def api_export_ledger_csv() -> Response:
    store = get_store()
    return Response(
        content=store.export_ledger_csv_bytes(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="examforge_attempt_ledger.csv"'},
    )


# ---------------------------------------------------------------------------
# Diagnostics, Forensics, AI Coach, Concept Graph & Anki Export
# ---------------------------------------------------------------------------

@router.get("/v1/diagnostics/summary", response_model=DiagnosticsSummaryResponse)
def get_diagnostics_summary() -> DiagnosticsSummaryResponse:
    svc, _, _ = _load_service()
    return svc.get_full_report()


@router.get("/v1/diagnostics/units", response_model=List[UnitMasteryRow])
def get_diagnostics_units() -> List[UnitMasteryRow]:
    svc, _, _ = _load_service()
    return svc.get_unit_focus_table()


@router.get("/v1/diagnostics/subtopics", response_model=List[SubtopicFocusRow])
def get_diagnostics_subtopics(
    subject_id: Optional[str] = Query(default=None),
    bucket: Optional[str] = Query(default=None),
) -> List[SubtopicFocusRow]:
    svc, _, _ = _load_service()
    return svc.get_subtopic_focus_table(bucket=bucket, subject_id=subject_id)


@router.get("/v1/errors/forensics", response_model=ErrorForensicsSummary)
def get_error_forensics(
    days_window: Optional[int] = Query(default=None, ge=1, le=3650),
    subject_id: Optional[str] = Query(default=None),
) -> ErrorForensicsSummary:
    svc, _, _ = _load_service()
    return svc.get_error_forensics(days_window=days_window, subject_id=subject_id)


@router.get("/v1/errors/focus-recommendations", response_model=ErrorDrivenFocusResponse)
def get_focus_recommendations(
    top_units: int = Query(default=8, ge=1, le=43),
    top_subtopics: int = Query(default=15, ge=1, le=134),
    subject_id: Optional[str] = Query(default=None),
) -> ErrorDrivenFocusResponse:
    svc, _, _ = _load_service()
    return svc.get_mistake_driven_focus(
        top_units=top_units, top_subtopics=top_subtopics, subject_id=subject_id
    )


@router.get("/v1/errors/ca-themes", response_model=CAThemeAnalysisReport)
def get_ca_themes() -> CAThemeAnalysisReport:
    svc, _, _ = _load_service()
    return svc.get_ca_theme_analysis()


@router.get("/v1/errors/drill-ids", response_model=DrillIdsResponse)
def get_drill_ids(
    target_type: str = Query(..., pattern="^(unit|subtopic|ca_theme|format_trap)$"),
    target_id: str = Query(...),
    limit: int = Query(default=15, ge=1, le=150),
) -> DrillIdsResponse:
    svc, _, _ = _load_service()
    ids = svc.get_targeted_drill_ids(target_type=target_type, target_id=target_id, limit=limit)
    return DrillIdsResponse(
        target_type=target_type, target_id=target_id, limit=limit,
        count=len(ids), question_ids=ids,
    )


@router.get("/v1/prescriptions/action-plan", response_model=FocusActionPlan)
def get_action_plan(
    top_units: int = Query(default=5, ge=1, le=43),
    top_subtopics: int = Query(default=10, ge=1, le=134),
) -> FocusActionPlan:
    svc, _, _ = _load_service()
    return svc.get_action_plan(top_units=top_units, top_subtopics=top_subtopics)


class SubjectSheetRequest(BaseModel):
    subject_id: str = "HISTORY"
    regenerate: bool = False


class QuestionIdRequest(BaseModel):
    question_id: str
    user_wrong_pick: str = ""


class AskLedgerRequest(BaseModel):
    question: str
    chat_history: List[dict] = []


@router.post("/v1/ai/executive-brief", response_model=ExecutivePrescriptionBrief)
def post_ai_executive_brief(regenerate: bool = False) -> ExecutivePrescriptionBrief:
    from datetime import date
    from backend.ai_coach import GeminiCoach

    svc, _, pb = _load_service()
    summary = svc.get_full_report()
    action_plan = svc.get_action_plan()
    days_rem = max(1, (date(2027, 1, 17) - date.today()).days)
    coach = _get_coach(pb.get("store"))
    if coach.is_configured:
        try:
            return coach.generate_executive_brief(summary, action_plan, days_rem, regenerate=regenerate)
        except Exception:
            pass
    return GeminiCoach.build_offline_executive_brief(summary, action_plan, days_rem)


@router.post("/v1/ai/mistake-autopsy", response_model=MistakeAutopsyReport)
def post_ai_mistake_autopsy(regenerate: bool = False) -> MistakeAutopsyReport:
    from backend.ai_coach import GeminiCoach

    svc, _, pb = _load_service()
    att = svc.attempts_df
    missed = att[att["outcome"].isin(["WRONG", "BLANK_PENALTY"])].to_dict(orient="records") if not att.empty else []
    bank_lk = {str(r["question_id"]): dict(r) for _, r in svc.bank_df.iterrows()} if not svc.bank_df.empty else {}
    coach = _get_coach(pb.get("store"))
    if coach.is_configured:
        try:
            return coach.run_mistake_autopsy(missed, bank_lk, regenerate=regenerate)
        except Exception:
            pass
    return GeminiCoach.build_offline_mistake_autopsy(missed, bank_lk)


@router.post("/v1/ai/comparative-sheet", response_model=ComparativeCheatSheet)
def post_ai_comparative_sheet(req: SubjectSheetRequest) -> ComparativeCheatSheet:
    from backend.ai_coach import GeminiCoach

    svc, _, pb = _load_service()
    vdf = svc.vault_df
    merged = vdf.merge(svc.bank_df, on="question_id", how="left") if (not vdf.empty and not svc.bank_df.empty) else vdf
    items = merged[merged["subject_id"].astype(str) == req.subject_id].to_dict(orient="records") if (not merged.empty and "subject_id" in merged.columns) else []
    coach = _get_coach(pb.get("store"))
    if coach.is_configured:
        try:
            return coach.synthesize_comparative_sheet(items, req.subject_id, regenerate=req.regenerate)
        except Exception:
            pass
    return GeminiCoach.build_offline_comparative_sheet(items, req.subject_id)


@router.post("/v1/ai/ca-update", response_model=CAMirrorUpdate)
def post_ai_ca_update(req: QuestionIdRequest) -> CAMirrorUpdate:
    svc, _, pb = _load_service([req.question_id])
    coach = _require_coach(pb.get("store"))
    sub = svc.bank_df[svc.bank_df["question_id"].astype(str) == req.question_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Question {req.question_id} not found.")
    return coach.fetch_ca_2026_27_update(sub.iloc[0].to_dict())


@router.post("/v1/ai/trap-twins", response_model=TrapTwinSet)
def post_ai_trap_twins(req: QuestionIdRequest) -> TrapTwinSet:
    svc, _, pb = _load_service([req.question_id])
    coach = _require_coach(pb.get("store"))
    sub = svc.bank_df[svc.bank_df["question_id"].astype(str) == req.question_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Question {req.question_id} not found.")
    return coach.generate_trap_twins(sub.iloc[0].to_dict(), user_wrong_pick=req.user_wrong_pick)


@router.get("/v1/concepts/connected")
def get_connected_concepts(
    question_id: str = Query(...),
    top_k: int = Query(default=8, ge=1, le=30),
) -> dict:
    svc, _, _ = _load_service([question_id])
    try:
        return svc.get_connected_concepts(question_id, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/v1/concepts/mistake-cluster")
def get_mistake_cluster(
    subject_id: Optional[str] = Query(default=None),
    days_window: int = Query(default=14, ge=1, le=365),
    top_k: int = Query(default=8, ge=1, le=30),
) -> dict:
    svc, _, _ = _load_service()
    return svc.get_mistake_cluster(subject_id=subject_id, days_window=days_window, top_k=top_k)


class Reflection(BaseModel):
    question_id: str
    session_id: str
    language: str
    order: str
    field: str = ""
    problem: str = ""
    reason: str = ""


@router.post("/v1/review/reflection")
def record_reflection(req: Reflection):
    store = get_store()
    if req.problem:
        from core.practice.random_sampler import apply_option_order
        rows = _find_questions_by_ids([req.question_id])
        if rows.empty:
            raise HTTPException(404, "Question unavailable")
        row = apply_option_order(rows.iloc[0].to_dict(), req.order)
        issue_id = uuid4().hex
        report = dict(req.model_dump(), issue_id=issue_id, status="open",
                      reported_at=datetime.now(timezone.utc).isoformat(),
                      paper=row.get("exam_cycle"), number=row.get("q_num"),
                      booklet=row.get("booklet_set") or ("A" if row.get("booklet_keys") else ""),
                      stem=row.get("stem_en"), key=row.get("correct_option"),
                      options=[row.get("option_"+letter) for letter in "abcde"],
                      source=row.get("ca_source_url") or row.get("booklet_refs"))
        store.set_setting(f"issue_{req.session_id}_{req.question_id}_{req.field}_{issue_id}",
                          json.dumps(report, default=str))
    elif req.reason:
        store.set_setting(f"reason_{req.session_id}_{req.question_id}", req.reason)
    else:
        raise HTTPException(422, "Choose a reason or problem.")
    store.flush_pending()
    return {"saved": True}


@router.post("/v1/ai/debrief")
def session_debrief(session_id: str):
    from backend.ai_coach import GeminiCoach

    store = get_store()
    sessions = store.load_sessions_df()
    attempts = store.load_attempts_df()
    session = sessions[sessions.session_id.eq(session_id)]
    if session.empty:
        raise HTTPException(404, "Session unavailable")
    rows = attempts[attempts.session_id.eq(session_id)]
    bank = _find_questions_by_ids(rows.question_id.tolist())
    s_row = session.to_dict("records")[0]
    a_rows = rows.to_dict("records")
    b_map = bank.set_index("question_id").to_dict("index") if not bank.empty else {}
    coach = _get_coach(store)
    if coach.is_configured:
        try:
            return coach.debrief_session(s_row, a_rows, b_map)
        except Exception:
            pass
    return GeminiCoach.build_offline_session_debrief(s_row, a_rows, b_map)


class SynthesizeRequest(BaseModel):
    scope: Literal["Recent Errors", "Overdue & Repeated", "By Subject"] = "Recent Errors"
    question_ids: Optional[List[str]] = None
    subject_id: Optional[str] = None
    days_window: int = 14


@router.post("/v1/study/synthesize")
def post_study_synthesize(req: SynthesizeRequest) -> dict:
    ids = req.question_ids
    if not ids:
        store = get_store()
        attempts = store.load_attempts_df()
        misses = attempts[attempts.outcome.isin(["WRONG", "BLANK_PENALTY"])]
        if req.scope == "Recent Errors":
            cutoff = datetime.now(timezone.utc) - timedelta(days=req.days_window)
            misses = misses[misses.created_at.astype(str) >= cutoff.isoformat()]
        if req.scope == "By Subject":
            if not req.subject_id:
                raise HTTPException(422, "Choose a subject first.")
            misses = misses[misses.subject_id.eq(req.subject_id)]
        ids = misses.question_id[::-1].drop_duplicates().tolist()
        if req.scope == "Overdue & Repeated":
            counts = misses.question_id.value_counts()
            vault = store.load_vault_df()
            overdue = vault.next_review_date.fillna("").lt(datetime.now(timezone.utc).date().isoformat())
            ids = vault.loc[vault.review_stage.lt(3) & (overdue | vault.question_id.map(counts).ge(2)), "question_id"].tolist()
        if not ids:
            raise HTTPException(404, "No mistakes match this selection.")
    ids = ids[:12]
    svc, _, pb = _load_service(ids)
    try:
        from backend.anki_exporter import export_notes_markdown
        from backend.study_schemas import RevisionNotePacket
        bundle = svc.synthesize_study(
            question_ids=ids, subject_id=req.subject_id,
            days_window=req.days_window, store=pb.get("store"),
        )
        packet = RevisionNotePacket.model_validate(bundle["packet"])
        return {**bundle, "markdown": export_notes_markdown(packet)}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


class ExportApkgRequest(BaseModel):
    deck_name: str = "ExamForge Revision"
    cards: list = []


@router.post("/v1/study/export-apkg")
def post_study_export_apkg(req: ExportApkgRequest) -> Response:
    from backend.anki_exporter import export_anki_apkg
    from backend.study_schemas import AtomicAnkiCard

    try:
        cards = [AtomicAnkiCard.model_validate(c) for c in req.cards]
        payload = export_anki_apkg(cards, deck_name=req.deck_name)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Anki export failed: {type(exc).__name__}: {exc}")
    safe_name = "".join(ch if ch.isalnum() or ch in "-_ " else "-" for ch in req.deck_name).strip() or "examforge-deck"
    return Response(
        content=payload,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.apkg"'},
    )


def _build_tutor_coach(store):
    import backend.ai_coach as ai_coach_mod

    return ai_coach_mod.GeminiCoach(
        store=store,
        deep_model=store.get_setting("ai_deep_model", ""),
        fast_model=store.get_setting("ai_fast_model", ""),
    )


@router.post("/v1/ai/ask-ledger")
def post_ai_ask_ledger(req: AskLedgerRequest) -> dict:
    store = get_store()
    coach = _build_tutor_coach(store)
    guide_req = GuideRequest(
        question=req.question,
        context=json.dumps(req.chat_history[-6:], ensure_ascii=False) if req.chat_history else "",
        mode="My progress",
        source="Both",
    )
    res = respond(guide_req, coach)
    return {**res, "answer": res.get("answer", "")}


@router.post("/v1/ai/ask")
def post_ai_ask(req: GuideRequest) -> dict:
    store = get_store()
    coach = _build_tutor_coach(store)
    return respond(req, coach)


@router.get("/v1/ai/scopes")
def assessment_scopes(source: Literal["Both", "QB", "PYQ"] = "Both"):
    from backend.tutor_assessment import assessment_items, scope_labels
    options = scope_labels(assessment_items(get_store(), source))
    return sorted({name for _, _, name in options.values()})


@router.get("/v1/ai/assessment")
def assessment_report(session_id: str = Query(min_length=1, max_length=150)):
    from backend.tutor_assessment import diagnostic
    return diagnostic(get_store(), "Both", "", session_id)


@router.post("/v1/ai/test-blueprint/rebuild", response_model=TestBlueprint)
def post_rebuild_test_blueprint(bp: TestBlueprint) -> TestBlueprint:
    return rebuild_test_blueprint(bp, get_store())


@router.post("/v1/ai/actions/execute", response_model=AgenticActionResult)
def post_execute_tutor_action(action: AgenticActionProposal) -> AgenticActionResult:
    return execute_tutor_action(action, get_store())


@router.post("/v1/ai/guide/stream")
def study_guide_stream(req: GuideRequest) -> StreamingResponse:
    store = get_store()
    coach = _build_tutor_coach(store)
    return StreamingResponse(
        stream_respond(req, coach),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/v1/ai/guide")
def study_guide(req: GuideRequest):
    store = get_store()
    coach = _build_tutor_coach(store)
    try:
        return respond(req, coach)
    except ValueError as exc:
        if not coach.is_configured:
            raise HTTPException(503, "Choose Test to search by topic while Gemini is unavailable.") from exc
        raise HTTPException(502, "Could not interpret this request. Try rephrasing it.") from exc
    except RuntimeError as exc:
        if "429" in str(exc):
            raise HTTPException(429, "Gemini quota reached. Try a bank test or retry later.") from exc
        raise HTTPException(503, "Gemini could not respond. Please try again.") from exc


app.include_router(router)
app.include_router(router, prefix="/api")
