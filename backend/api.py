"""
backend/api.py
WP35.2: FastAPI REST layer exposing DiagnosticService over HTTP.
Run with: uvicorn backend.api:app --reload
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from backend.ai_coach import GeminiCoach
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
from core.practice.question_bank import load_practice_bundle

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="ExamForge PYQ Diagnostics API", version="1.0.0")


def _load_service() -> tuple[DiagnosticService, str, dict]:
    pb = load_practice_bundle(ROOT)
    proc = ROOT / "data" / "processed"
    master_p = proc / "72ND_BPSC_FORECAST_MASTER.json"
    audit_p = proc / "round3_audit_report.json"

    master_json = json.loads(master_p.read_text(encoding="utf-8")) if master_p.exists() else {}
    audit_json = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else {}

    store = pb.get("store")
    backend_mode = store.backend_label if store is not None else "Unavailable"
    svc = DiagnosticService(
        bank_df=pb["bank_df"],
        attempts_df=pb["attempts_df"],
        sessions_df=pb["sessions_df"],
        vault_df=pb["vault_df"],
        master_json=master_json,
        audit_json=audit_json,
    )
    return svc, backend_mode, pb


def _require_coach(store) -> GeminiCoach:
    coach = GeminiCoach(store=store)
    if not coach.is_configured:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured.")
    return coach


@app.get("/v1/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    svc, mode, _ = _load_service()
    return HealthResponse(
        status="ok",
        backend_mode=mode,
        bank_size=int(len(svc.bank_df)),
        attempt_count=int(len(svc.attempts_df)),
        session_count=int(len(svc.sessions_df)),
    )


@app.get("/v1/diagnostics/summary", response_model=DiagnosticsSummaryResponse)
def get_diagnostics_summary() -> DiagnosticsSummaryResponse:
    svc, _, _ = _load_service()
    return svc.get_full_report()


@app.get("/v1/diagnostics/units", response_model=List[UnitMasteryRow])
def get_diagnostics_units() -> List[UnitMasteryRow]:
    svc, _, _ = _load_service()
    return svc.get_unit_focus_table()


@app.get("/v1/diagnostics/subtopics", response_model=List[SubtopicFocusRow])
def get_diagnostics_subtopics(
    subject_id: Optional[str] = Query(default=None),
    bucket: Optional[str] = Query(default=None),
) -> List[SubtopicFocusRow]:
    svc, _, _ = _load_service()
    return svc.get_subtopic_focus_table(bucket=bucket, subject_id=subject_id)


@app.get("/v1/errors/forensics", response_model=ErrorForensicsSummary)
def get_error_forensics(
    days_window: Optional[int] = Query(default=None, ge=1, le=3650),
    subject_id: Optional[str] = Query(default=None),
) -> ErrorForensicsSummary:
    svc, _, _ = _load_service()
    return svc.get_error_forensics(days_window=days_window, subject_id=subject_id)


@app.get("/v1/errors/focus-recommendations", response_model=ErrorDrivenFocusResponse)
def get_focus_recommendations(
    top_units: int = Query(default=8, ge=1, le=43),
    top_subtopics: int = Query(default=15, ge=1, le=134),
    subject_id: Optional[str] = Query(default=None),
) -> ErrorDrivenFocusResponse:
    svc, _, _ = _load_service()
    return svc.get_mistake_driven_focus(
        top_units=top_units, top_subtopics=top_subtopics, subject_id=subject_id
    )


@app.get("/v1/errors/ca-themes", response_model=CAThemeAnalysisReport)
def get_ca_themes() -> CAThemeAnalysisReport:
    svc, _, _ = _load_service()
    return svc.get_ca_theme_analysis()


@app.get("/v1/errors/drill-ids", response_model=DrillIdsResponse)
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


@app.get("/v1/prescriptions/action-plan", response_model=FocusActionPlan)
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


@app.post("/v1/ai/executive-brief", response_model=ExecutivePrescriptionBrief)
def post_ai_executive_brief(regenerate: bool = False) -> ExecutivePrescriptionBrief:
    from datetime import date

    svc, _, pb = _load_service()
    coach = _require_coach(pb.get("store"))
    days_rem = max(1, (date(2027, 1, 17) - date.today()).days)
    return coach.generate_executive_brief(svc.get_full_report(), svc.get_action_plan(), days_rem, regenerate=regenerate)


@app.post("/v1/ai/mistake-autopsy", response_model=MistakeAutopsyReport)
def post_ai_mistake_autopsy(regenerate: bool = False) -> MistakeAutopsyReport:
    svc, _, pb = _load_service()
    coach = _require_coach(pb.get("store"))
    att = svc.attempts_df
    missed = att[att["outcome"].isin(["WRONG", "BLANK_PENALTY"])].to_dict(orient="records") if not att.empty else []
    bank_lk = {str(r["question_id"]): dict(r) for _, r in svc.bank_df.iterrows()} if not svc.bank_df.empty else {}
    return coach.run_mistake_autopsy(missed, bank_lk, regenerate=regenerate)


@app.post("/v1/ai/comparative-sheet", response_model=ComparativeCheatSheet)
def post_ai_comparative_sheet(req: SubjectSheetRequest) -> ComparativeCheatSheet:
    svc, _, pb = _load_service()
    coach = _require_coach(pb.get("store"))
    vdf = svc.vault_df
    merged = vdf.merge(svc.bank_df, on="question_id", how="left") if (not vdf.empty and not svc.bank_df.empty) else vdf
    items = merged[merged["subject_id"].astype(str) == req.subject_id].to_dict(orient="records") if (not merged.empty and "subject_id" in merged.columns) else []
    return coach.synthesize_comparative_sheet(items, req.subject_id, regenerate=req.regenerate)


@app.post("/v1/ai/ca-update", response_model=CAMirrorUpdate)
def post_ai_ca_update(req: QuestionIdRequest) -> CAMirrorUpdate:
    svc, _, pb = _load_service()
    coach = _require_coach(pb.get("store"))
    sub = svc.bank_df[svc.bank_df["question_id"].astype(str) == req.question_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Question {req.question_id} not found.")
    return coach.fetch_ca_2026_27_update(sub.iloc[0].to_dict())


@app.post("/v1/ai/trap-twins", response_model=TrapTwinSet)
def post_ai_trap_twins(req: QuestionIdRequest) -> TrapTwinSet:
    svc, _, pb = _load_service()
    coach = _require_coach(pb.get("store"))
    sub = svc.bank_df[svc.bank_df["question_id"].astype(str) == req.question_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Question {req.question_id} not found.")
    return coach.generate_trap_twins(sub.iloc[0].to_dict(), user_wrong_pick=req.user_wrong_pick)


# ---------------------------------------------------------------------------
# WP44: connected concepts (zero-LLM PPR) + study synthesis / Anki export
# ---------------------------------------------------------------------------

@app.get("/v1/concepts/connected")
def get_connected_concepts(
    question_id: str = Query(...),
    top_k: int = Query(default=8, ge=1, le=30),
) -> dict:
    svc, _, _ = _load_service()
    try:
        return svc.get_connected_concepts(question_id, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/v1/concepts/mistake-cluster")
def get_mistake_cluster(
    subject_id: Optional[str] = Query(default=None),
    days_window: int = Query(default=14, ge=1, le=365),
    top_k: int = Query(default=8, ge=1, le=30),
) -> dict:
    svc, _, _ = _load_service()
    return svc.get_mistake_cluster(subject_id=subject_id, days_window=days_window, top_k=top_k)


class SynthesizeRequest(BaseModel):
    question_ids: Optional[List[str]] = None
    subject_id: Optional[str] = None
    days_window: int = 14


@app.post("/v1/study/synthesize")
def post_study_synthesize(req: SynthesizeRequest) -> dict:
    svc, _, pb = _load_service()
    try:
        return svc.synthesize_study(
            question_ids=req.question_ids, subject_id=req.subject_id,
            days_window=req.days_window, store=pb.get("store"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


class ExportApkgRequest(BaseModel):
    deck_name: str = "ExamForge Revision"
    cards: list = []


@app.post("/v1/study/export-apkg")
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


@app.post("/v1/ai/ask-ledger")
def post_ai_ask_ledger(req: AskLedgerRequest) -> dict:
    svc, _, pb = _load_service()
    coach = _require_coach(pb.get("store"))
    vdf = svc.vault_df.head(10).to_dict(orient="records") if not svc.vault_df.empty else []
    ans = coach.ask_ledger(req.question, req.chat_history, svc.get_full_report(), svc.get_action_plan(), vdf)
    return {"answer": ans}
