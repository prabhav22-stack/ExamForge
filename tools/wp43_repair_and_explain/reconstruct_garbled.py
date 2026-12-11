"""WP43.2: online-grounded reconstruction of garbled PYQs (offline CLI only).

For each hard-fail row: live Google-Search-grounded Gemini reconstruction
against verified Indian exam PYQ archives, strict Pydantic schema, then a
post-reconstruction garble-gate verification. Anything not 100% verified
(confidence >= 0.85, zero hard errors, distinct options) is quarantined.
Groq is an ungrounded overflow second opinion whose confidence is capped
below the acceptance bar, so it can never silently pass the gate.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from core.practice.garble_gate import evaluate_question
from tools.wp43_repair_and_explain import checkpoint, llm_client
from tools.wp43_repair_and_explain.schemas import Reconstruction

TASK = "reconstruct"
_STOP = set(
    "the a an of in on is are was were be by for to and or which following what who whom when where how "
    "select correct answer using codes given below consider statements match list with".split()
)


def anchor_phrase(row: Mapping[str, Any]) -> str:
    """Cleanest 6–10 word search anchor from the broken stem/options."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]{2,}", str(row.get("stem_en") or ""))
    picked = [w for w in words if w.lower() not in _STOP]
    anchor = " ".join(picked[:10])
    if len(anchor.split()) < 4:  # fall back to the longest option text
        opts = [str(row.get(c) or "") for c in ("option_a", "option_b", "option_c", "option_d")]
        anchor = " ".join(max(opts, key=len).split()[:10])
    cycle = str(row.get("exam_cycle") or "")
    return f"{anchor} {cycle} BPSC".strip()


def build_prompt(row: Mapping[str, Any]) -> str:
    broken = {
        "question_id": str(row.get("question_id")),
        "exam_cycle": str(row.get("exam_cycle")),
        "stem": str(row.get("stem_en") or ""),
        "option_a": str(row.get("option_a") or ""),
        "option_b": str(row.get("option_b") or ""),
        "option_c": str(row.get("option_c") or ""),
        "option_d": str(row.get("option_d") or ""),
        "option_e": str(row.get("option_e") or ""),
        "recorded_answer": str(row.get("correct_option") or ""),
    }
    cycle = str(row.get("exam_cycle") or "")
    return (
        "You are reconstructing a garbled historical BPSC Prelims question. "
        f"Use Google Search to find this exact question ({cycle} BPSC) in verified Indian exam "
        "PYQ archives (BPSC official papers, EduTeria, Testbook, Drishti IAS, Prepp). "
        "Reconstruct the ORIGINAL question faithfully. Format instructions: "
        "Match-the-Following stems must be a real Markdown pipe table with columns "
        "'List-I' and 'List-II'; statement questions use clean newline-separated numbered "
        "statements (1. 2. 3.); match-code options must be formatted like 'a-3, b-1, c-4, d-2' "
        "and every option must be distinct. Include option_e ONLY for 47th-67th 5-option papers. "
        "Set official_answer from the verified source. If you cannot verify the exact question "
        "from a retrieved source, set status UNRECOVERABLE_QUARANTINE and confidence below 0.85.\n"
        f"Search anchor: {anchor_phrase(row)}\nBroken record:\n{json.dumps(broken, ensure_ascii=False)}"
    )


def _groq_overflow(row: Mapping[str, Any]) -> Optional[Reconstruction]:
    """Ungrounded second opinion via Groq chat API; confidence capped < 0.85."""
    key = llm_client.api_key("GROQ_API_KEY")
    if not key:
        return None
    try:
        import requests

        prompt = build_prompt(row) + "\nReturn ONLY a json object (valid json) with keys: reconstructed_stem, " \
            "option_a, option_b, option_c, option_d, option_e, official_answer, source_url, " \
            "verification_confidence, status."
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": llm_client.GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
            },
            timeout=60,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        rec = Reconstruction.model_validate_json(content)
        rec.verification_confidence = min(float(rec.verification_confidence), 0.84)
        if rec.verification_confidence < 0.85:
            rec.status = "UNRECOVERABLE_QUARANTINE"
        return rec
    except Exception:
        return None


def _candidate_row(rec: Reconstruction, base: Mapping[str, Any]) -> Dict[str, Any]:
    row = dict(base)
    row.update({
        "stem_en": rec.reconstructed_stem,
        "option_a": rec.option_a, "option_b": rec.option_b,
        "option_c": rec.option_c, "option_d": rec.option_d,
        "option_e": rec.option_e or "",
        "correct_option": rec.official_answer,
    })
    return row


def verify_reconstruction(rec: Reconstruction, base: Mapping[str, Any]) -> Dict[str, Any]:
    """Acceptance gate: verified status + confidence + zero hard errors."""
    candidate = _candidate_row(rec, base)
    gate_errors = evaluate_question(candidate).hard_errors
    accepted = bool(
        rec.status == "RECONSTRUCTED_VERIFIED"
        and float(rec.verification_confidence) >= 0.85
        and not gate_errors
    )
    return {
        "question_id": str(base.get("question_id")),
        "status": "RECONSTRUCTED_VERIFIED" if accepted else "UNRECOVERABLE_QUARANTINE",
        "verification_confidence": float(rec.verification_confidence),
        "source_url": rec.source_url or "",
        "official_answer": rec.official_answer,
        "reconstructed_stem": rec.reconstructed_stem,
        "option_a": rec.option_a, "option_b": rec.option_b,
        "option_c": rec.option_c, "option_d": rec.option_d,
        "option_e": rec.option_e or "",
        "gate_errors": gate_errors,
        "model_status": rec.status,
    }


def reconstruct_question(
    row: Mapping[str, Any],
    client: Any = None,
    checkpoint_path: Path = checkpoint.DEFAULT_CHECKPOINT,
    resume: bool = True,
) -> Dict[str, Any]:
    qid = str(row.get("question_id"))
    if resume:
        cached = checkpoint.get_cached(checkpoint_path, TASK, qid)
        if cached is not None:
            return cached

    rec: Optional[Reconstruction] = None
    model_used = ""
    try:
        if client is not None:
            rec = llm_client.call_gemini_structured(client, llm_client.RECONSTRUCT_MODELS[0],
                                                    build_prompt(row), Reconstruction, grounded=True)
            model_used = llm_client.RECONSTRUCT_MODELS[0]
        else:
            rec, model_used = llm_client.call_gemini_any_model(
                llm_client.RECONSTRUCT_MODELS, build_prompt(row), Reconstruction, grounded=True
            )
    except Exception:
        rec = _groq_overflow(row)
        model_used = llm_client.GROQ_MODEL if rec is not None else ""

    if rec is None:
        result = {
            "question_id": qid, "status": "UNRECOVERABLE_QUARANTINE",
            "verification_confidence": 0.0, "source_url": "", "official_answer": "",
            "reconstructed_stem": "", "option_a": "", "option_b": "", "option_c": "", "option_d": "",
            "option_e": "", "gate_errors": ["no_model_response"], "model_status": "",
        }
        return result  # not cached: a later resume may retry with quota restored

    result = verify_reconstruction(rec, row)
    # Cache only grounded (Gemini) outcomes. Groq overflow proposals are
    # confidence-capped quarantines by construction — caching them would
    # poison resume and block a later grounded retry for the same row.
    if model_used != llm_client.GROQ_MODEL:
        checkpoint.put_cached(checkpoint_path, TASK, qid, result, model=model_used)
    return result


def reconstruct_rows(
    rows: List[Mapping[str, Any]],
    client: Any = None,
    checkpoint_path: Path = checkpoint.DEFAULT_CHECKPOINT,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    return [reconstruct_question(r, client=client, checkpoint_path=checkpoint_path, resume=resume) for r in rows]
