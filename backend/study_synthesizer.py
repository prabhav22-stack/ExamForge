"""WP44.2: mistake-driven revision notes + atomic Anki card synthesizer.

Gemini path (button-triggered only, cached by callers in the ledger) with
a deterministic zero-LLM fallback built from WP43 structured explanations
+ PPR neighbours, so synthesis never hard-fails offline or on quota.
This is the sole WP44 module permitted to call Gemini (allowlisted in
tests/test_zero_llm_enforcement.py alongside backend/ai_coach.py).
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from backend.ai_coach import resolve_gemini_api_key
from backend.study_schemas import (
    AtomicAnkiCard,
    ConfusableComparisonTable,
    ConnectedPyqLink,
    PossibleAngle,
    RevisionNotePacket,
    StudySynthesisBundle,
    _LlmBundle,
)
from core.practice.concept_graph import ConceptClusterResult, _first_sentence, _structured

GEMINI_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite")


def artifact_cache_key(question_ids: Sequence[str], artifact_type: str = "synthesis_bundle") -> str:
    payload = f"{artifact_type}|{','.join(sorted({str(q) for q in question_ids}))}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:40]


def _tags_for(row: Mapping[str, Any], error_tag: str = "") -> List[str]:
    subject = str(row.get("subject_id") or "General").replace(" ", "_")
    unit = str(row.get("unit_id") or "General").replace(" ", "_")
    tags = [f"BPSC72::{subject}", f"BPSC72::{subject}::{unit}"]
    cycle = str(row.get("exam_cycle") or "")
    if cycle:
        tags.append(f"Source::{cycle}")
    tags.append(f"Error::{(error_tag or 'REVISION').replace(' ', '_')}")
    return tags


def _short(text: Any, limit: int = 110) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s[:limit] + ("…" if len(s) > limit else "")


class StudySynthesizer:
    """Grounds synthesis strictly in provided errored questions + PPR subgraph."""

    def __init__(self, client_factory: Optional[Callable] = None):
        self._client_factory = client_factory

    # -- public ------------------------------------------------------------
    def synthesize(
        self,
        seed_rows: Sequence[Mapping[str, Any]],
        cluster: ConceptClusterResult,
        bank_by_id: Mapping[str, Mapping[str, Any]],
        error_tags: Optional[Dict[str, str]] = None,
    ) -> StudySynthesisBundle:
        bundle = self._try_gemini(seed_rows, cluster, bank_by_id)
        if bundle is not None:
            return bundle
        return self.synthesize_deterministic(seed_rows, cluster, bank_by_id, error_tags or {})

    # -- Gemini path ---------------------------------------------------------
    def _make_client(self):
        if self._client_factory is not None:
            return self._client_factory()
        key = resolve_gemini_api_key()
        if not key:
            return None
        from google import genai

        return genai.Client(api_key=key)

    def _try_gemini(self, seed_rows, cluster, bank_by_id) -> Optional[StudySynthesisBundle]:
        self.last_error: Optional[str] = None
        try:
            client = self._make_client()
            if client is None:
                return None
            from google.genai import types

            prompt = self._build_prompt(seed_rows, cluster, bank_by_id)
            last_exc: Optional[Exception] = None
            for model in GEMINI_MODELS:
                try:
                    resp = client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json", response_schema=_LlmBundle
                        ),
                    )
                    llm = _LlmBundle.model_validate_json(getattr(resp, "text", "") or "")
                    return StudySynthesisBundle(
                        packet=llm.packet, cards=llm.cards,
                        generation_mode="GEMINI_SYNTHESIZED",
                        generated_at=datetime.now(timezone.utc).isoformat(),
                        source_question_ids=[str(r.get("question_id")) for r in seed_rows],
                    )
                except Exception as exc:  # quota / model unavailable -> next / fallback
                    last_exc = exc
                    self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def _build_prompt(self, seed_rows, cluster, bank_by_id) -> str:
        def _slim(row):
            structured = _structured(row)
            return {
                "question_id": str(row.get("question_id")),
                "subject_id": str(row.get("subject_id") or ""),
                "unit_id": str(row.get("unit_id") or ""),
                "exam_cycle": str(row.get("exam_cycle") or ""),
                "stem": _short(row.get("stem_en"), 400),
                "options": {k: str(row.get(f"option_{k}") or "")[:160] for k in "abcd"},
                "official_answer": str(row.get("correct_option") or ""),
                "booklet_refs": str(row.get("booklet_refs") or ""),
                "structured_explanation": structured,
            }

        payload = {
            "errored_questions": [_slim(r) for r in seed_rows],
            "direct_connected_pyqs": cluster.direct_connected_pyqs,
            "possible_adjacent_angles": cluster.possible_adjacent_angles,
            "shared_booklet_refs": cluster.shared_booklet_refs,
        }
        return (
            "Build a high-yield BPSC revision packet ONLY from the grounded data below "
            "(errored questions, their structured explanations, PPR-connected PYQs and "
            "adjacent angles, WP22 booklet refs). Do not invent facts beyond this data. "
            "core_distillate: 3-5 crisp takeaways fixing the exact misconceptions. "
            "confusable_comparison_table: side-by-side correct concept vs the distractors "
            "that caused errors. connected_pyq_links: reuse the direct_connected_pyqs given "
            "(question_id, exam_cycle, connection_reason from edge_reasons, one_line_takeaway). "
            "possible_72nd_angles: reuse/expand the angles given with origin_tag preserved. "
            "Cards: atomic 1-fact cards; CLOZE fronts use {{c1::answer}} syntax and stay "
            "under 35 words; CONTRAST_QA and TRAP_ALERT for confusable pairs; hierarchical "
            "tags BPSC72::{Subject}::{Unit}, Source::{cycle}, Error::{tag}; stable card_id "
            "as '<question_id>-<type>-<n>'.\nGrounded data:\n" + json.dumps(payload, ensure_ascii=False)[:12000]
        )

    # -- deterministic fallback ---------------------------------------------
    def synthesize_deterministic(
        self,
        seed_rows: Sequence[Mapping[str, Any]],
        cluster: ConceptClusterResult,
        bank_by_id: Mapping[str, Mapping[str, Any]],
        error_tags: Optional[Dict[str, str]] = None,
    ) -> StudySynthesisBundle:
        error_tags = error_tags or {}
        rows = [dict(r) for r in seed_rows]
        subjects = sorted({str(r.get("subject_id") or "") for r in rows if r.get("subject_id")})
        units = sorted({str(r.get("unit_id") or "") for r in rows if r.get("unit_id")})
        subject_label = subjects[0] if len(subjects) == 1 else "Multi-subject"

        distillate: List[str] = []
        hooks: List[str] = []
        table_rows: List[List[str]] = []
        cards: List[AtomicAnkiCard] = []
        for r in rows:
            qid = str(r.get("question_id"))
            structured = _structured(r)
            core = str(structured.get("core_answer") or "").strip()
            if core and core not in distillate:
                distillate.append(_first_sentence(core, 220))
            for fact in [str(f) for f in (structured.get("key_facts") or [])][:2]:
                if fact and fact not in distillate:
                    distillate.append(_first_sentence(fact, 200))
            if structured.get("memory_hook") and str(structured["memory_hook"]) not in hooks:
                hooks.append(str(structured["memory_hook"]))
            correct_text = str(r.get(f"option_{str(r.get('correct_option') or 'A').lower()}") or "")
            for elim in [str(e) for e in (structured.get("option_elimination") or [])][:3]:
                if elim:
                    table_rows.append([
                        _short(r.get("stem_en"), 70),
                        _short(correct_text or core, 90),
                        _short(elim, 110),
                        f"Distractor in {qid} ({r.get('exam_cycle') or ''})",
                    ])
            tags = _tags_for(r, error_tags.get(qid, ""))
            booklet = str(r.get("booklet_refs") or "")
            back_core = core or _first_sentence(r.get("stem_en") or "", 160)
            if core:
                cards.append(AtomicAnkiCard(
                    card_id=f"{qid}-CONTRAST_QA-1", card_type="CONTRAST_QA",
                    front=f"Why is “{_short(correct_text, 60)}” correct here? {_short(r.get('stem_en'), 120)}",
                    back=f"{_first_sentence(back_core, 220)}" + (f" · Booklet: {booklet}" if booklet else ""),
                    tags=tags, source_question_id=qid,
                ))
            elim_list = [str(e) for e in (structured.get("option_elimination") or []) if str(e).strip()]
            if elim_list:
                cards.append(AtomicAnkiCard(
                    card_id=f"{qid}-TRAP_ALERT-1", card_type="TRAP_ALERT",
                    front=f"Trap alert: {_short(elim_list[0], 140)} — why is this wrong in {qid}?",
                    back=f"{_first_sentence(elim_list[0], 220)}" + (f" · Booklet: {booklet}" if booklet else ""),
                    tags=tags, source_question_id=qid,
                ))

        links = [
            ConnectedPyqLink(
                question_id=str(d.get("question_id")),
                exam_cycle=str(d.get("exam_cycle") or ""),
                connection_reason="; ".join(d.get("edge_reasons") or []),
                one_line_takeaway=str(d.get("one_line_takeaway") or ""),
            )
            for d in cluster.direct_connected_pyqs[:5]
        ]
        angles = [
            PossibleAngle(
                angle_title=str(a.get("angle_title") or a.get("question_id") or ""),
                why_likely=str(a.get("why_likely") or ""),
                key_fact_to_remember=str(a.get("key_fact_to_remember") or ""),
                origin_tag=a.get("origin_tag") if a.get("origin_tag") in ("DISTRACTOR_BRIDGE", "TWO_HOP_GRAPH", "ADJACENT_CONCEPT") else "TWO_HOP_GRAPH",
            )
            for a in cluster.possible_adjacent_angles[:6]
        ]
        packet = RevisionNotePacket(
            title=f"Revision Notes — {subject_label.replace('_', ' ').title()} ({len(rows)} errored PYQ{'s' if len(rows) != 1 else ''})",
            subject_id=subject_label,
            unit_ids=units,
            booklet_refs=cluster.shared_booklet_refs,
            core_distillate=distillate[:5],
            confusable_comparison_table=ConfusableComparisonTable(rows=table_rows[:8]),
            connected_pyq_links=links,
            possible_72nd_angles=angles,
            memory_hooks=hooks[:5],
        )
        return StudySynthesisBundle(
            packet=packet, cards=cards,
            generation_mode="DETERMINISTIC_FALLBACK",
            generated_at=datetime.now(timezone.utc).isoformat(),
            source_question_ids=[str(r.get("question_id")) for r in rows],
        )
