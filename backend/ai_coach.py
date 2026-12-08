"""
backend/ai_coach.py
WP36.2: Isolated, button-triggered Gemini AI Diagnostic Coach using the official `google-genai` SDK.
Math stays 100% deterministic in DiagnosticService; Gemini handles semantic synthesis,
mistake clustering, Google Search-grounded 2026-27 CA updates, Trap Twins, and ledger Q&A.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from backend.ai_schemas import (
    CAMirrorUpdate,
    ComparativeCheatSheet,
    ExecutivePrescriptionBrief,
    MistakeAutopsyReport,
    SessionMicroDebrief,
    TrapTwinSet,
)
from backend.schemas import DiagnosticsSummaryResponse, FocusActionPlan
from core.practice.attempt_store import AttemptStore

T = TypeVar("T", bound=BaseModel)

DEFAULT_DEEP_MODEL = "gemini-4-hydrogen"
DEFAULT_FAST_MODEL = "gemini-3.5-flash-lite"
FALLBACK_CHAIN = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]


def resolve_gemini_api_key() -> Optional[str]:
    env_k = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_k:
        return env_k
    try:
        import streamlit as st

        sec_k = st.secrets.get("GEMINI_API_KEY", "")
        if sec_k:
            return str(sec_k).strip()
    except Exception:
        pass
    return None


def _extract_grounding_sources(response: Any) -> List[Dict[str, str]]:
    sources: List[Dict[str, str]] = []
    seen = set()
    try:
        cands = getattr(response, "candidates", None) or []
        for cand in cands:
            gm = getattr(cand, "grounding_metadata", None)
            chunks = getattr(gm, "grounding_chunks", None) or []
            for ch in chunks:
                web = getattr(ch, "web", None)
                if web:
                    url = str(getattr(web, "uri", "") or "").strip()
                    title = str(getattr(web, "title", "") or url).strip()
                    if url and url not in seen:
                        seen.add(url)
                        sources.append({"title": title, "url": url})
    except Exception:
        pass
    return sources


class GeminiCoach:
    """Stateless-math, structured Gemini AI Coach with fallback chain & ledger caching."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        deep_model: str = DEFAULT_DEEP_MODEL,
        fast_model: str = DEFAULT_FAST_MODEL,
        store: Optional[AttemptStore] = None,
    ):
        self.api_key = (api_key if api_key is not None else resolve_gemini_api_key()) or ""
        self.deep_model = deep_model or DEFAULT_DEEP_MODEL
        self.fast_model = fast_model or DEFAULT_FAST_MODEL
        self.store = store
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.client is not None)

    def _model_chain(self, preferred: str) -> List[str]:
        chain = [preferred] + [m for m in FALLBACK_CHAIN if m != preferred]
        return chain

    def _log_usage(self) -> None:
        if self.store is not None:
            try:
                self.store.increment_ai_usage_today()
            except Exception:
                pass

    def _call_structured(
        self,
        prompt: str,
        schema: Type[T],
        model: str,
        use_search: bool = False,
    ) -> Tuple[T, List[Dict[str, str]]]:
        if not self.is_configured:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        last_err: Optional[Exception] = None
        for m_name in self._model_chain(model):
            try:
                if use_search:
                    try:
                        cfg = types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema,
                            tools=[types.Tool(google_search=types.GoogleSearch())],
                            temperature=0.2,
                        )
                        resp = self.client.models.generate_content(model=m_name, contents=prompt, config=cfg)
                        sources = _extract_grounding_sources(resp)
                        parsed = resp.parsed if getattr(resp, "parsed", None) is not None else schema.model_validate_json(resp.text)
                        self._log_usage()
                        return parsed, sources
                    except Exception:
                        # 2-step grounded-text -> structured-parse fallback
                        cfg_search = types.GenerateContentConfig(
                            tools=[types.Tool(google_search=types.GoogleSearch())],
                            temperature=0.2,
                        )
                        r_txt = self.client.models.generate_content(model=m_name, contents=prompt, config=cfg_search)
                        sources = _extract_grounding_sources(r_txt)
                        parse_prompt = (
                            f"Convert the following grounded research into the required JSON schema:\n\n{r_txt.text}"
                        )
                        cfg_json = types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema,
                            temperature=0.1,
                        )
                        r_json = self.client.models.generate_content(model=m_name, contents=parse_prompt, config=cfg_json)
                        parsed = r_json.parsed if getattr(r_json, "parsed", None) is not None else schema.model_validate_json(r_json.text)
                        self._log_usage()
                        return parsed, sources
                else:
                    cfg = types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0.2,
                    )
                    resp = self.client.models.generate_content(model=m_name, contents=prompt, config=cfg)
                    parsed = resp.parsed if getattr(resp, "parsed", None) is not None else schema.model_validate_json(resp.text)
                    self._log_usage()
                    return parsed, []
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Gemini call failed across fallback chain: {last_err}")

    def _call_text(self, prompt: str, model: str) -> str:
        if not self.is_configured:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        last_err: Optional[Exception] = None
        for m_name in self._model_chain(model):
            try:
                resp = self.client.models.generate_content(
                    model=m_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.3),
                )
                self._log_usage()
                return str(resp.text or "").strip()
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Gemini chat failed across fallback chain: {last_err}")

    def generate_executive_brief(
        self,
        summary: DiagnosticsSummaryResponse,
        action_plan: FocusActionPlan,
        days_remaining: int,
        regenerate: bool = False,
    ) -> ExecutivePrescriptionBrief:
        fp = self.store.compute_ledger_fingerprint() if self.store is not None else ""
        if self.store is not None and not regenerate and fp:
            cached = self.store.get_ai_cache("executive_brief", fp)
            if cached and isinstance(cached.get("payload"), dict):
                return ExecutivePrescriptionBrief(**cached["payload"])

        payload = {
            "days_remaining": days_remaining,
            "total_bank_qs": summary.total_bank_qs,
            "unique_solved_qs": summary.unique_solved_qs,
            "total_attempts": summary.total_attempts,
            "top_units": [u.model_dump() for u in action_plan.top_units],
            "top_subtopics": [s.model_dump() for s in action_plan.top_subtopics],
            "guessing_ev": summary.guessing_ev.model_dump(),
            "pacing_fatigue": summary.pacing_fatigue.model_dump(),
            "deterministic_prescriptions": [p.model_dump() for p in action_plan.prescriptions],
        }
        prompt = (
            "You are ExamForge AI Coach for 72nd BPSC Prelims. "
            "Do NOT recalculate any numbers—cite ONLY the precomputed metrics in the JSON below.\n"
            "Produce a crisp, high-signal 3-day Executive Prescription Brief.\n"
            f"DATA:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        brief, _ = self._call_structured(prompt, ExecutivePrescriptionBrief, self.deep_model)
        if self.store is not None and fp:
            self.store.set_ai_cache("executive_brief", fp, brief.model_dump())
        return brief

    def run_mistake_autopsy(
        self,
        missed_attempts: List[Dict[str, Any]],
        bank_lookup: Dict[str, Dict[str, Any]],
        regenerate: bool = False,
    ) -> MistakeAutopsyReport:
        fp = self.store.compute_ledger_fingerprint() if self.store is not None else ""
        if self.store is not None and not regenerate and fp:
            cached = self.store.get_ai_cache("mistake_autopsy", fp)
            if cached and isinstance(cached.get("payload"), dict):
                return MistakeAutopsyReport(**cached["payload"])

        lean_items = []
        for a in missed_attempts[-30:]:
            qid = str(a.get("question_id", ""))
            q = bank_lookup.get(qid, {})
            lean_items.append({
                "question_id": qid,
                "subject_id": a.get("subject_id", ""),
                "unit_id": a.get("unit_id", ""),
                "stem": str(q.get("stem_en", ""))[:260],
                "selected_option": a.get("selected_option", ""),
                "correct_option": a.get("correct_option", ""),
                "struck_options": a.get("struck_options", []),
                "confidence_tag": a.get("confidence_tag", "NONE"),
                "error_tag": a.get("error_tag", "NONE"),
                "time_spent_sec": a.get("time_spent_sec", 0.0),
                "explanation": str(q.get("explanation_text", ""))[:240],
            })
        prompt = (
            "Analyze these latest missed/guessed BPSC PYQ attempts. "
            "Cluster cognitive mistake patterns and audit struck_options elimination habits.\n"
            f"ATTEMPTS:\n{json.dumps(lean_items, ensure_ascii=False)}"
        )
        report, _ = self._call_structured(prompt, MistakeAutopsyReport, self.deep_model)
        if self.store is not None and fp:
            self.store.set_ai_cache("mistake_autopsy", fp, report.model_dump())
        return report

    def synthesize_comparative_sheet(
        self,
        vault_items: List[Dict[str, Any]],
        subject_id: str,
        regenerate: bool = False,
    ) -> ComparativeCheatSheet:
        cache_key = f"comparative_sheet_{subject_id}"
        fp = self.store.compute_ledger_fingerprint() if self.store is not None else ""
        if self.store is not None and not regenerate and fp:
            cached = self.store.get_ai_cache(cache_key, fp)
            if cached and isinstance(cached.get("payload"), dict):
                return ComparativeCheatSheet(**cached["payload"])

        lean = [
            {
                "question_id": str(v.get("question_id", "")),
                "unit_id": str(v.get("unit_id", "")),
                "stem": str(v.get("stem_en", ""))[:240],
                "correct_option": str(v.get("correct_option", "")),
                "explanation": str(v.get("explanation_text", ""))[:260],
                "personal_note": str(v.get("personal_note", "")),
            }
            for v in vault_items[:15]
        ]
        prompt = (
            f"Synthesize a crisp comparative revision table and memory hooks for subject '{subject_id}' "
            f"from these unresolved BPSC Mistake Vault items:\n{json.dumps(lean, ensure_ascii=False)}"
        )
        sheet, _ = self._call_structured(prompt, ComparativeCheatSheet, self.deep_model)
        if self.store is not None and fp:
            self.store.set_ai_cache(cache_key, fp, sheet.model_dump())
        return sheet

    def fetch_ca_2026_27_update(self, question_row: Dict[str, Any]) -> CAMirrorUpdate:
        prompt = (
            "You are researching the 2026-27 / 72nd BPSC Prelims update for this historical Current Affairs PYQ.\n"
            f"Exam Cycle: {question_row.get('exam_cycle', '')}\n"
            f"Unit/Archetype: {question_row.get('unit_id', '')}\n"
            f"Question: {question_row.get('stem_en', '')}\n"
            f"Explanation: {question_row.get('explanation_text', '')}\n"
            "Use Google Search to find the verified 2026-27 counterpart fact (latest Budget/Survey figure, "
            "latest award winner, latest index rank, or Bihar scheme update) and identify what BPSC actually tests."
        )
        upd, sources = self._call_structured(prompt, CAMirrorUpdate, self.deep_model, use_search=True)
        if sources:
            upd.sources = sources
            upd.confidence_note = "VERIFIED_SEARCH"
        return upd

    def generate_trap_twins(self, question_row: Dict[str, Any], user_wrong_pick: str = "") -> TrapTwinSet:
        prompt = (
            "Create 2 to 3 authentic 4-option BPSC Prelims-style Trap Twin practice questions testing the same core concept "
            "from fresh angles (without copying the exact wording).\n"
            f"Source ID: {question_row.get('question_id', '')}\n"
            f"Stem: {question_row.get('stem_en', '')}\n"
            f"Correct Option: {question_row.get('correct_option', '')}\n"
            f"User Wrong Pick: {user_wrong_pick}\n"
            f"Explanation: {question_row.get('explanation_text', '')}"
        )
        twins, _ = self._call_structured(prompt, TrapTwinSet, self.deep_model)
        return twins

    def debrief_session(
        self,
        session_summary: Dict[str, Any],
        session_attempts: List[Dict[str, Any]],
        bank_lookup: Dict[str, Dict[str, Any]],
    ) -> SessionMicroDebrief:
        misses = [
            {
                "question_id": a.get("question_id"),
                "unit_id": a.get("unit_id"),
                "outcome": a.get("outcome"),
                "confidence_tag": a.get("confidence_tag"),
                "time_spent_sec": a.get("time_spent_sec"),
                "stem": str(bank_lookup.get(str(a.get("question_id", "")), {}).get("stem_en", ""))[:160],
            }
            for a in session_attempts
            if a.get("outcome") in {"WRONG", "BLANK_PENALTY"}
        ][:12]
        prompt = (
            "Give a concise, high-impact post-session micro-debrief using ONLY these exact session metrics:\n"
            f"SUMMARY: {json.dumps(session_summary, ensure_ascii=False)}\n"
            f"SAMPLE MISSES: {json.dumps(misses, ensure_ascii=False)}"
        )
        debrief, _ = self._call_structured(prompt, SessionMicroDebrief, self.fast_model)
        return debrief

    def ask_ledger(
        self,
        user_question: str,
        chat_history: List[Dict[str, str]],
        summary: DiagnosticsSummaryResponse,
        action_plan: FocusActionPlan,
        vault_top: List[Dict[str, Any]],
    ) -> str:
        ctx = {
            "total_bank_qs": summary.total_bank_qs,
            "unique_solved_qs": summary.unique_solved_qs,
            "total_attempts": summary.total_attempts,
            "top_units": [u.model_dump() for u in action_plan.top_units],
            "top_subtopics": [s.model_dump() for s in action_plan.top_subtopics],
            "guessing_ev": summary.guessing_ev.model_dump(),
            "pacing_fatigue": summary.pacing_fatigue.model_dump(),
            "vault_top": vault_top[:10],
        }
        hist_txt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in chat_history[-6:])
        prompt = (
            "You are ExamForge's grounded study advisor for 72nd BPSC Prelims. "
            "Answer strictly using the precomputed ledger metrics below—never invent or recalculate stats.\n"
            f"LEDGER CONTEXT:\n{json.dumps(ctx, ensure_ascii=False)}\n\n"
            f"CHAT HISTORY:\n{hist_txt}\n\nUSER QUESTION: {user_question}"
        )
        return self._call_text(prompt, self.deep_model)
