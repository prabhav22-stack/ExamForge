"""
backend/ai_coach.py
WP36.2: Isolated, button-triggered Gemini AI Diagnostic Coach using the official `google-genai` SDK.
Math stays 100% deterministic in DiagnosticService; Gemini handles semantic synthesis,
mistake clustering, Google Search-grounded 2026-27 CA updates, Trap Twins, and ledger Q&A.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from backend.ai_schemas import (
    CAMirrorUpdate,
    CognitiveErrorCluster,
    ComparativeCheatSheet,
    EliminationForensics,
    ExecutivePrescriptionBrief,
    MistakeAutopsyReport,
    SessionMicroDebrief,
    StopDoingHabit,
    StrengthItem,
    TomorrowPairPlan,
    TrapTwinSet,
    WeaknessItem,
)
from backend.schemas import DiagnosticsSummaryResponse, FocusActionPlan
from core.practice.attempt_store import AttemptStore

T = TypeVar("T", bound=BaseModel)

DEFAULT_DEEP_MODEL = os.environ.get("EXAMFORGE_GEMINI_DEEP_MODEL", "").strip() or "gemini-4-hydrogen"
DEFAULT_FAST_MODEL = os.environ.get("EXAMFORGE_GEMINI_FAST_MODEL", "").strip() or "gemini-3.5-flash-lite"
_ENV_FALLBACKS = [
    m.strip() for m in os.environ.get("EXAMFORGE_GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()
]
FALLBACK_CHAIN = _ENV_FALLBACKS or ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
FAST_FALLBACK_CHAIN = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
DEFAULT_TIMEOUT_MS = max(3000, int(os.environ.get("EXAMFORGE_GEMINI_TIMEOUT_MS", "10000") or "10000"))

_TRANSIENT_MARKERS = (
    "429", "500", "502", "503", "504",
    "resource_exhausted", "unavailable", "deadline_exceeded",
    "rate limit", "quota", "timed out", "timeout", "temporarily",
)
_AUTH_OR_BAD_REQ_MARKERS = (
    "401", "403", "api_key_invalid", "api key not valid",
    "permission_denied", "unauthenticated", "invalid_argument",
)


def _is_model_unavailable_error(exc: Exception) -> bool:
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code == 404:
        return True
    msg = f"{type(exc).__name__} {exc}".lower()
    return ("404" in msg) or ("not found" in msg and "model" in msg) or ("not supported for generatecontent" in msg)


def _is_non_transient_error(exc: Exception) -> bool:
    if _is_model_unavailable_error(exc):
        return False
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code in (400, 401, 403):
        return True
    msg = f"{type(exc).__name__} {exc}".lower()
    if any(tok in msg for tok in _TRANSIENT_MARKERS):
        return False
    return any(tok in msg for tok in _AUTH_OR_BAD_REQ_MARKERS)


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = f"{type(exc).__name__} {exc}".lower()
    return any(tok in msg for tok in _TRANSIENT_MARKERS)


def _extract_response_text(resp: Any) -> str:
    try:
        txt = getattr(resp, "text", None)
        if txt is not None:
            return str(txt).strip()
    except Exception:
        pass
    try:
        cands = getattr(resp, "candidates", None) or []
        parts_out: List[str] = []
        for cand in cands:
            content = getattr(cand, "content", None)
            for part in (getattr(content, "parts", None) or []):
                ptxt = getattr(part, "text", None)
                if ptxt:
                    parts_out.append(str(ptxt))
        return "\n".join(parts_out).strip()
    except Exception:
        return ""


def _strip_json_fences(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    fence = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", s, flags=re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return s


def _parse_schema_response(resp: Any, schema: Type[T]) -> T:
    parsed = getattr(resp, "parsed", None)
    if parsed is not None:
        if isinstance(parsed, schema):
            return parsed
        if isinstance(parsed, BaseModel):
            return schema.model_validate(parsed.model_dump())
        if isinstance(parsed, dict):
            return schema.model_validate(parsed)

    raw = _strip_json_fences(_extract_response_text(resp))
    if not raw:
        raise ValueError(f"Empty response text for schema {schema.__name__}")
    try:
        return schema.model_validate_json(raw)
    except Exception:
        first_obj = raw.find("{")
        last_obj = raw.rfind("}")
        if 0 <= first_obj < last_obj:
            return schema.model_validate_json(raw[first_obj : last_obj + 1])
        raise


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
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        backoff_base_sec: float = 0.25,
    ):
        self.api_key = (api_key if api_key is not None else resolve_gemini_api_key()) or ""
        self.deep_model = deep_model or DEFAULT_DEEP_MODEL
        self.fast_model = fast_model or DEFAULT_FAST_MODEL
        self.store = store
        self.timeout_ms = max(1000, int(timeout_ms))
        self.backoff_base_sec = max(0.0, float(backoff_base_sec))
        if self.api_key:
            try:
                self.client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(timeout=self.timeout_ms),
                )
            except TypeError:
                self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.client is not None)

    def _model_chain(self, preferred: str) -> List[str]:
        base_chain = FAST_FALLBACK_CHAIN if preferred == self.fast_model else FALLBACK_CHAIN
        chain = [preferred] + [m for m in base_chain if m != preferred]
        return chain

    def _sleep_backoff(self, attempt_idx: int) -> None:
        if self.backoff_base_sec <= 0:
            return
        delay = min(2.0, self.backoff_base_sec * (2 ** attempt_idx) + random.uniform(0.0, 0.1))
        time.sleep(delay)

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
        chain = self._model_chain(model)
        for idx, m_name in enumerate(chain):
            try:
                if use_search:
                    # Decouple GoogleSearch grounding from response_schema to avoid
                    # tool+JSON-schema conflicts and wasted fallback round-trips.
                    cfg_search = types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        temperature=0.2,
                    )
                    r_txt = self.client.models.generate_content(model=m_name, contents=prompt, config=cfg_search)
                    grounded_txt = _extract_response_text(r_txt)
                    parse_prompt = (
                        f"Convert the following grounded research into the required JSON schema:\n\n{grounded_txt}"
                    )
                    cfg_json = types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0.1,
                    )
                    r_json = self.client.models.generate_content(
                        model=m_name, contents=parse_prompt, config=cfg_json
                    )
                    sources = _extract_grounding_sources(r_txt)
                    for src in _extract_grounding_sources(r_json):
                        if all(s.get("url") != src.get("url") for s in sources):
                            sources.append(src)
                    parsed = _parse_schema_response(r_json, schema)
                    self._log_usage()
                    return parsed, sources
                else:
                    cfg = types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0.2,
                    )
                    resp = self.client.models.generate_content(model=m_name, contents=prompt, config=cfg)
                    parsed = _parse_schema_response(resp, schema)
                    self._log_usage()
                    return parsed, []
            except Exception as exc:
                last_err = exc
                if _is_non_transient_error(exc):
                    raise RuntimeError(f"Gemini non-transient error on {m_name}: {exc}") from exc
                if idx + 1 < len(chain) and _is_transient_error(exc):
                    self._sleep_backoff(idx)
                continue
        raise RuntimeError(f"Gemini call failed across fallback chain: {last_err}")

    def _call_text(self, prompt: str, model: str) -> str:
        if not self.is_configured:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        last_err: Optional[Exception] = None
        chain = self._model_chain(model)
        for idx, m_name in enumerate(chain):
            try:
                resp = self.client.models.generate_content(
                    model=m_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.3),
                )
                txt = _extract_response_text(resp)
                if not txt:
                    raise ValueError(f"Empty text response from {m_name}")
                self._log_usage()
                return txt
            except Exception as exc:
                last_err = exc
                if _is_non_transient_error(exc):
                    raise RuntimeError(f"Gemini non-transient error on {m_name}: {exc}") from exc
                if idx + 1 < len(chain) and _is_transient_error(exc):
                    self._sleep_backoff(idx)
                continue
        raise RuntimeError(f"Gemini chat failed across fallback chain: {last_err}")

    @staticmethod
    def build_offline_executive_brief(
        summary: DiagnosticsSummaryResponse,
        action_plan: FocusActionPlan,
        days_remaining: int,
    ) -> ExecutivePrescriptionBrief:
        """Deterministic offline fallback brief using precomputed DiagnosticService metrics."""
        top_u = action_plan.top_units[:2]
        weaknesses = [
            WeaknessItem(
                unit_id=u.unit_id,
                subtopic_focus=u.unit_name or u.unit_id,
                root_cause=f"Mastery {u.shrunk_mastery * 100:.0f}% across {u.attempts} attempts ({u.dominant_error_tag}).",
                exact_booklet_pages=u.booklet_refs or "EXTERNAL_PREP",
                expected_mark_recovery=f"+{u.recoverable_marks:.1f}",
                concrete_48h_action=f"Drill 15 targeted PYQs in {u.unit_name or u.unit_id}.",
            )
            for u in top_u
        ]
        subj_a = top_u[0].subject_id if len(top_u) >= 1 else "HISTORY"
        subj_b = next((u.subject_id for u in action_plan.top_units if u.subject_id != subj_a), "POLITY")
        return ExecutivePrescriptionBrief(
            readiness_headline=(
                f"{summary.unique_solved_qs}/{summary.total_bank_qs} PYQs solved with {days_remaining}d left (offline mode)."
            ),
            strengths_to_protect=[
                StrengthItem(
                    unit_or_theme=subj_a,
                    evidence_metric=f"{summary.total_attempts} total attempts logged",
                    retention_cadence="10-Q daily spaced check",
                )
            ],
            priority_weaknesses=weaknesses,
            stop_doing_habit=StopDoingHabit(
                habit="Low-confidence guessing under -1/3 negative marking",
                measured_bleed=f"-{summary.guessing_ev.blank_marks_lost:.2f} blank drag",
                replacement_rule="Use Option E skip whenever elimination is below 2 options.",
            ),
            tomorrow_study_pair=TomorrowPairPlan(
                subject_a=subj_a,
                subject_b=subj_b,
                rationale="Highest recoverable mark yield from deterministic focus ranker.",
                recommended_split="20 + 30 PYQs",
            ),
        )

    @staticmethod
    def build_offline_mistake_autopsy(
        missed_attempts: List[Dict[str, Any]],
        bank_lookup: Dict[str, Dict[str, Any]],
    ) -> MistakeAutopsyReport:
        """Deterministic offline mistake autopsy grouped by error/confidence cues."""
        buckets: Dict[str, List[str]] = {}
        rushed_qids: List[str] = []
        sure_wrong_qids: List[str] = []
        neg_stem_qids: List[str] = []
        fifty_fifty_qids: List[str] = []

        for row in missed_attempts:
            qid = str(row.get("question_id", ""))
            if not qid:
                continue
            b = bank_lookup.get(qid, {})
            stem = str(b.get("stem_en", "") or "").lower()
            conf = str(row.get("confidence_tag", "") or "").upper()
            err = str(row.get("error_tag", "") or "UNTAGGED").upper()
            try:
                t_sec = float(row.get("time_sec", 0.0) or 0.0)
            except Exception:
                t_sec = 0.0

            if any(k in stem for k in ("not ", "incorrect", "except", "wrong")):
                neg_stem_qids.append(qid)
            if conf == "SURE":
                sure_wrong_qids.append(qid)
            elif conf == "FIFTY_FIFTY":
                fifty_fifty_qids.append(qid)
            if 0 < t_sec < 15:
                rushed_qids.append(qid)

            buckets.setdefault(err, []).append(qid)

        clusters: List[CognitiveErrorCluster] = []
        if neg_stem_qids:
            clusters.append(
                CognitiveErrorCluster(
                    cluster_name="Negative-stem misreads (offline)",
                    pattern_type="NEGATIVE_STEM_TRAP",
                    frequency=len(neg_stem_qids),
                    question_ids=list(dict.fromkeys(neg_stem_qids))[:10],
                    why_it_happens="Stems with NOT/EXCEPT/INCORRECT invert the expected choice under time pressure.",
                    fix_rule="Underline the negation word before reading options A–D.",
                )
            )
        if sure_wrong_qids:
            clusters.append(
                CognitiveErrorCluster(
                    cluster_name="Overconfident misses (offline)",
                    pattern_type="CONCEPT_CONFUSION",
                    frequency=len(sure_wrong_qids),
                    question_ids=list(dict.fromkeys(sure_wrong_qids))[:10],
                    why_it_happens="Marked SURE on questions that still missed, pointing to a misconception or trap option.",
                    fix_rule="Re-check the distinguishing fact between your pick and the keyed option before moving on.",
                )
            )
        if rushed_qids:
            clusters.append(
                CognitiveErrorCluster(
                    cluster_name="Rushed under-15s misses (offline)",
                    pattern_type="DISTRACTOR_BAIT",
                    frequency=len(rushed_qids),
                    question_ids=list(dict.fromkeys(rushed_qids))[:10],
                    why_it_happens="Fast picks skipped option comparison and fell for familiar distractor phrasing.",
                    fix_rule="Pause for one full check of all four options before locking an answer.",
                )
            )
        if not clusters and buckets:
            for tag, qids in sorted(buckets.items(), key=lambda kv: -len(kv[1]))[:3]:
                clusters.append(
                    CognitiveErrorCluster(
                        cluster_name=f"{tag.replace('_', ' ').title()} cluster (offline)",
                        pattern_type="FACT_GAP",
                        frequency=len(qids),
                        question_ids=list(dict.fromkeys(qids))[:10],
                        why_it_happens=f"Grouped deterministically from {len(qids)} logged misses tagged {tag}.",
                        fix_rule="Review the linked verified explanations and schedule a short retest.",
                    )
                )

        return MistakeAutopsyReport(
            clusters=clusters,
            elimination_forensics=EliminationForensics(
                premature_correct_eliminations=(
                    f"{len(rushed_qids)} misses were answered in under 15s (offline mode)."
                    if rushed_qids
                    else "No under-15s rushed misses detected in the logged sample (offline mode)."
                ),
                fifty_fifty_diagnosis=(
                    f"{len(fifty_fifty_qids)} misses were marked 50-50."
                    if fifty_fifty_qids
                    else "No 50-50 misses logged yet."
                ),
                option_e_advice="Skip when fewer than two options are eliminated to avoid -1/3 drag.",
                recurring_distractor_patterns=[
                    f"{tag}: {len(qids)} misses"
                    for tag, qids in sorted(buckets.items(), key=lambda kv: -len(kv[1]))[:4]
                ],
            ),
        )

    @staticmethod
    def build_offline_comparative_sheet(
        vault_items: List[Dict[str, Any]],
        subject_id: str,
    ) -> ComparativeCheatSheet:
        """Deterministic offline comparison table built from Revision Vault items."""
        rows: List[List[str]] = []
        qids: List[str] = []
        for item in vault_items[:12]:
            qid = str(item.get("question_id", ""))
            if qid:
                qids.append(qid)
            unit = str(item.get("unit_id", "") or item.get("unit", "") or "-")
            stem = str(item.get("stem_en", "") or "").strip().replace("\n", " ")
            if len(stem) > 90:
                stem = stem[:87] + "..."
            ans = str(item.get("correct_option", "") or "-")
            err = str(item.get("error_tag", "") or item.get("last_outcome", "") or "-")
            rows.append([unit, stem or qid, ans, err])
        return ComparativeCheatSheet(
            title=f"{subject_id.replace('_', ' ').title()} Quick Review Sheet (Offline)",
            subject_id=subject_id,
            comparison_columns=["Unit", "Question Focus", "Key", "Tag"],
            comparison_rows=rows,
            memory_hooks=[
                "Compare adjacent items row-by-row to separate similar dates, acts, and names.",
            ],
            high_risk_traps=[
                "Built deterministically from your Revision Vault because Gemini is currently unavailable.",
            ],
            source_question_ids=qids,
        )

    @staticmethod
    def build_offline_session_debrief(
        session_row: Dict[str, Any],
        attempt_rows: List[Dict[str, Any]],
        bank_lookup: Dict[str, Dict[str, Any]],
    ) -> SessionMicroDebrief:
        """Deterministic offline debrief computed directly from session attempts."""
        total = len(attempt_rows)
        correct = sum(1 for r in attempt_rows if str(r.get("outcome", "")).upper() == "CORRECT")
        wrong = sum(1 for r in attempt_rows if str(r.get("outcome", "")).upper() == "WRONG")
        blank = sum(1 for r in attempt_rows if str(r.get("outcome", "")).upper() in {"BLANK", "BLANK_PENALTY", "SKIPPED"})
        times = []
        tag_counts: Dict[str, int] = {}
        for r in attempt_rows:
            try:
                t = float(r.get("time_sec", 0.0) or 0.0)
                if t > 0:
                    times.append(t)
            except Exception:
                pass
            if str(r.get("outcome", "")).upper() == "WRONG":
                tag = str(r.get("error_tag", "") or "UNTAGGED").upper()
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

        acc = (100.0 * correct / total) if total else 0.0
        avg_t = (sum(times) / len(times)) if times else 0.0
        top_tag = max(tag_counts.items(), key=lambda kv: kv[1])[0] if tag_counts else "NONE"
        mode = str(session_row.get("mode", "") or "Practice")

        return SessionMicroDebrief(
            headline_verdict=f"{correct}/{total} correct ({acc:.0f}% accuracy) in {mode} (offline debrief).",
            biggest_leak=(
                f"{wrong} wrong (top tag: {top_tag}) and {blank} skipped."
                if (wrong or blank)
                else "No wrong or skipped questions in this session."
            ),
            pacing_and_guessing_note=(
                f"Average pace: {avg_t:.1f}s/Q vs 48s target."
                if avg_t > 0
                else "Timing data not recorded for this session."
            ),
            next_15min_action=(
                f"Review the {wrong} missed question(s) and add repeat traps to the Revision Vault."
                if wrong
                else "Log a short timed drill on your weakest syllabus unit next."
            ),
        )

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
