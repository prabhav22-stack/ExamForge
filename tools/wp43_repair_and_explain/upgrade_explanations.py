"""WP43.3: bank-wide structured explanation upgrade (offline CLI only).

Batches of 12–15 questions with a byte-identical system prompt, SQLite
checkpointed. Clean rows reformat via the lite model; terse/garbled/
complex rows go to the full model. Output is validated against the
official answer and rendered to a Markdown fallback for explanation_text.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from core.practice.garble_gate import explanation_garble_flags
from tools.wp43_repair_and_explain import checkpoint, llm_client
from tools.wp43_repair_and_explain.schemas import ExplanationBatch, StructuredExplanation

TASK = "explain"

SYSTEM_PROMPT = (
    "You write crisp BPSC Prelims explanations. For EACH question return: core_answer "
    "(1-2 sentences on WHY the official answer is correct; never contradict it), "
    "key_facts (2-4 short high-yield bullets: exact year, Article, place, person, Bihar link), "
    "option_elimination (for Match-the-Following: the correct pair for each item; otherwise "
    "one line on what each key wrong option actually refers to), memory_hook (optional "
    "one-line mnemonic or trap alert). No OCR artifacts, no hyphen line-breaks, no copied "
    "neighbouring-question text. Plain factual Hindi-English exam style."
)
SYSTEM_PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]


def is_priority(row: Mapping[str, Any]) -> bool:
    """Garbled/terse/missing explanations are upgraded first (full model)."""
    text = str(row.get("explanation_text") or "").strip()
    return bool(explanation_garble_flags(row)) or len(text) < 200


def render_markdown(s: StructuredExplanation) -> str:
    parts = [f"## Core Answer\n{s.core_answer.strip()}"]
    facts = [f.strip() for f in s.key_facts if str(f).strip()]
    if facts:
        parts.append("## Key Exam Facts\n" + "\n".join(f"- {f}" for f in facts))
    elim = [e.strip() for e in s.option_elimination if str(e).strip()]
    if elim:
        parts.append("## Option Breakdown\n" + "\n".join(f"- {e}" for e in elim))
    if s.memory_hook and str(s.memory_hook).strip():
        parts.append(f"🧠 Memory hook — {str(s.memory_hook).strip()}")
    return "\n\n".join(parts)


_ANSWER_CONTRADICTION_RE = re.compile(
    r"(?:"
    r"\b(?:correct\s+(?:answer|option)|ans|answer)\s*(?:\.\s*|[:=\-]\s*|\s+is\s+)\(?([A-E])\)?"
    r"|\b(?:correct\s+(?:answer|option)|ans|answer)\s*\(([A-E])\)"
    r"|\boption\s*\(?([A-E])\)?\s+is\s+(?:the\s+)?(?:correct|right|true)\b"
    r")(?=$|[\s.,;):])",
    re.IGNORECASE,
)


def _has_answer_contradiction(official_answer: str, text: str) -> bool:
    ans = str(official_answer or "").strip().upper()
    if ans not in {"A", "B", "C", "D", "E"} or not text:
        return False
    m = _ANSWER_CONTRADICTION_RE.search(text)
    if not m:
        return False
    stated = next((g for g in m.groups() if g), "").upper()
    return bool(stated and stated != ans)


def _validate_item(row: Mapping[str, Any], s: StructuredExplanation) -> bool:
    if not str(s.core_answer or "").strip():
        return False
    if _has_answer_contradiction(str(row.get("correct_option") or ""), s.core_answer):
        return False
    blob = " ".join([s.core_answer, *s.key_facts, *s.option_elimination, s.memory_hook or ""])
    if re.search(r"[A-Za-z]-\s+[a-z]", blob):  # residual hyphen breaks
        return False
    if len([f for f in s.key_facts if str(f).strip()]) < 2:
        return False
    return True


def build_batch_prompt(rows: Sequence[Mapping[str, Any]]) -> str:
    items = []
    for r in rows:
        items.append({
            "question_id": str(r.get("question_id")),
            "stem": str(r.get("stem_en") or "")[:800],
            "options": {k: str(r.get(f"option_{k}") or "")[:300] for k in "abcde"},
            "official_answer": str(r.get("correct_option") or ""),
            "existing_explanation": str(r.get("explanation_text") or "")[:600],
        })
    return (
        f"{SYSTEM_PROMPT}\nDecide each item from its official_answer. Return JSON matching "
        f"the schema (prompt fingerprint {SYSTEM_PROMPT_HASH}).\nItems:\n"
        + json.dumps(items, ensure_ascii=False)
    )


def upgrade_batch(
    rows: Sequence[Mapping[str, Any]],
    client: Any = None,
    checkpoint_path: Path = checkpoint.DEFAULT_CHECKPOINT,
    resume: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Upgrade one batch; returns {qid: {structured, markdown, model}} for accepted items."""
    rows = list(rows)
    todo = []
    results: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        qid = str(r.get("question_id"))
        if resume:
            cached = checkpoint.get_cached(checkpoint_path, TASK, qid)
            if cached is not None:
                results[qid] = cached
                continue
        todo.append(r)
    if not todo:
        return results

    complex_batch = any(is_priority(r) for r in todo)
    model = llm_client.EXPLAIN_MODEL_COMPLEX if complex_batch else llm_client.EXPLAIN_MODEL_CLEAN
    prompt = build_batch_prompt(todo)
    try:
        if client is not None:
            batch = llm_client.call_gemini_structured(client, model, prompt, ExplanationBatch)
        else:
            models = (llm_client.EXPLAIN_MODEL_COMPLEX, llm_client.EXPLAIN_MODEL_CLEAN) if complex_batch \
                else (llm_client.EXPLAIN_MODEL_CLEAN, llm_client.EXPLAIN_MODEL_COMPLEX)
            batch, model = llm_client.call_gemini_any_model(models, prompt, ExplanationBatch)
    except Exception:
        return results  # uncached: resume retries these

    by_id = {str(e.question_id): e for e in batch.explanations}
    row_by_id = {str(r.get("question_id")): r for r in todo}
    for qid, item in by_id.items():
        base = row_by_id.get(qid)
        if base is None or not _validate_item(base, item):
            continue
        structured = item.model_dump(exclude={"question_id"})
        payload = {
            "question_id": qid,
            "structured": structured,
            "markdown": render_markdown(StructuredExplanation(**structured)),
            "model": model,
        }
        checkpoint.put_cached(checkpoint_path, TASK, qid, payload, model=model)
        results[qid] = payload
    return results


def prioritize(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Garbled/terse explanations first, then the rest (stable order)."""
    return sorted(rows, key=lambda r: (0 if is_priority(r) else 1, str(r.get("question_id"))))
