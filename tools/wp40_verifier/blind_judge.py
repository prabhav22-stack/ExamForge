"""
tools/wp40_verifier/blind_judge.py
WP40 Pass 1: Selective Blind LLM Adjudication & 3-Way Consensus.

Runs ONLY on:
- BORDERLINE_VERIFY & DISPUTED_VERIFY items from Direct ML Classifier
- Prior AI-reclassified rows
- Stratified n=100 (seed=42) sample of HIGH_CONF_DIRECT rows (for 95% Wilson CI)

Uses blind 15-Q batch prompt with Pydantic structured output:
- Primary: gemini-3.8-flash, Fallback: gemini-3.5-flash-lite
- Optional tiebreaker: Groq openai/gpt-oss-120b when GROQ_API_KEY is set
- Every predicted triple validated with validate_triple_safe()
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from tools.wp40_verifier import (
    load_taxonomy_lookup,
    resolve_gemini_api_key,
    resolve_groq_api_key,
    validate_triple_safe,
)
from tools.wp40_verifier.ca_fact_checker import (
    call_gemini_structured,
    create_genai_client,
)

BLIND_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]
GROQ_TIEBREAKER_MODEL = "openai/gpt-oss-120b"
PASS1_BATCH_SIZE = 15
HIGH_CONF_SAMPLE_SIZE = 100
HIGH_CONF_SAMPLE_SEED = 42
CONSENSUS_CONF_THRESHOLD = 0.80


class BlindClassificationItem(BaseModel):
    question_id: str
    subject_id: str
    unit_id: str
    subtopic_id: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    rationale: str = ""


class BlindClassificationBatch(BaseModel):
    classifications: List[BlindClassificationItem] = Field(default_factory=list)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Computes (rate, lower, upper) 95% Wilson score confidence interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(p, 6), round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def select_stratified_high_conf_sample(
    df: pd.DataFrame,
    ml_predictions: Dict[str, Any],
    n: int = HIGH_CONF_SAMPLE_SIZE,
    seed: int = HIGH_CONF_SAMPLE_SEED,
) -> List[str]:
    """Selects a stratified sample of size n (seed=42) from HIGH_CONF_DIRECT active rows."""
    rng = np.random.default_rng(seed)
    candidates: List[Tuple[str, str]] = []
    for row in df.to_dict(orient="records"):
        qid = str(row.get("question_id", ""))
        if not bool(row.get("is_active_practice", True)) or bool(row.get("is_pre_66th", False)):
            continue
        pred = ml_predictions.get(qid)
        if pred is None:
            continue
        bucket = getattr(pred, "route_bucket", None) or getattr(pred, "routing_bucket", "")
        if bucket == "HIGH_CONF_DIRECT":
            sid = str(getattr(pred, "subject_id", row.get("subject_id", "")))
            candidates.append((qid, sid))

    if len(candidates) <= n:
        return [qid for qid, _ in candidates]

    by_subj: Dict[str, List[str]] = {}
    for qid, sid in candidates:
        by_subj.setdefault(sid, []).append(qid)

    selected: List[str] = []
    total = len(candidates)
    # Proportional allocation with at least 1 per subject if available
    allocations: Dict[str, int] = {}
    for sid, qids in sorted(by_subj.items()):
        alloc = max(1, int(round(n * len(qids) / total)))
        allocations[sid] = min(alloc, len(qids))

    # Adjust to hit exact n
    while sum(allocations.values()) > n:
        largest = max(allocations, key=lambda k: allocations[k])
        if allocations[largest] > 1:
            allocations[largest] -= 1
        else:
            break
    while sum(allocations.values()) < n:
        avail = [s for s in allocations if allocations[s] < len(by_subj[s])]
        if not avail:
            break
        s_pick = max(avail, key=lambda s: len(by_subj[s]) - allocations[s])
        allocations[s_pick] += 1

    for sid, qids in sorted(by_subj.items()):
        k = allocations.get(sid, 0)
        if k > 0:
            idxs = rng.choice(len(qids), size=k, replace=False)
            for idx in sorted(idxs):
                selected.append(qids[int(idx)])
    return selected


def select_pass1_targets(
    df: pd.DataFrame,
    ml_predictions: Dict[str, Any],
    sample_n: int = HIGH_CONF_SAMPLE_SIZE,
    seed: int = HIGH_CONF_SAMPLE_SEED,
) -> Dict[str, Any]:
    """Partitions Pass 1 targets into routing buckets + prior AI-reclassified + stratified sample."""
    borderline_ids: List[str] = []
    disputed_ids: List[str] = []
    prior_ai_ids: List[str] = []

    for row in df.to_dict(orient="records"):
        qid = str(row.get("question_id", ""))
        if not bool(row.get("is_active_practice", True)) or bool(row.get("is_pre_66th", False)):
            continue
        disp = str(row.get("qa_disposition", "") or "").upper()
        if "RECLASSIF" in disp:
            prior_ai_ids.append(qid)

        pred = ml_predictions.get(qid)
        if pred is None:
            continue
        bucket = getattr(pred, "route_bucket", None) or getattr(pred, "routing_bucket", "")
        if bucket == "BORDERLINE_VERIFY":
            borderline_ids.append(qid)
        elif bucket == "DISPUTED_VERIFY":
            disputed_ids.append(qid)

    sample_ids = select_stratified_high_conf_sample(df, ml_predictions, n=sample_n, seed=seed)
    all_target_ids = list(dict.fromkeys(disputed_ids + borderline_ids + prior_ai_ids + sample_ids))
    return {
        "disputed_ids": disputed_ids,
        "borderline_ids": borderline_ids,
        "prior_ai_ids": prior_ai_ids,
        "high_conf_sample_ids": sample_ids,
        "all_target_ids": all_target_ids,
    }


def build_blind_prompt(compact_lookup_text: str) -> str:
    return (
        "You are an expert BPSC Prelims syllabus classifier. Classify each question blindly "
        "(without seeing any prior label) into an exact valid (subject_id, unit_id, subtopic_id) triple "
        "from the registry below, with confidence in [0.0, 1.0].\n\n"
        f"VALID REGISTRY (unit_id(subject_id): subtopic_ids):\n{compact_lookup_text}"
    )


def format_blind_batch(rows: Sequence[Dict[str, Any]]) -> str:
    blocks = []
    for r in rows:
        blocks.append(
            f"question_id: {r.get('question_id')}\n"
            f"stem_en: {r.get('stem_en')}\n"
            f"A: {r.get('option_a')} | B: {r.get('option_b')} | "
            f"C: {r.get('option_c')} | D: {r.get('option_d')}"
        )
    return "Classify these questions:\n\n" + "\n---\n".join(blocks)


def _call_groq_tiebreaker(
    row: Dict[str, Any],
    taxonomy: Dict[str, Any],
    groq_api_key: str,
) -> Optional[Dict[str, Any]]:
    """Optional Groq openai/gpt-oss-120b tiebreaker for split 3-way consensus."""
    if not groq_api_key:
        return None
    try:
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")
        sys_msg = build_blind_prompt(taxonomy["compact_lookup_text"])
        user_msg = (
            format_blind_batch([row])
            + '\n\nReturn strict JSON: {"question_id": "...", "subject_id": "...", '
            '"unit_id": "...", "subtopic_id": "...", "confidence": 0.85, "rationale": "..."}'
        )
        resp = client.chat.completions.create(
            model=GROQ_TIEBREAKER_MODEL,
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        data = json.loads(raw)
        item = BlindClassificationItem.model_validate(data)
        return {
            "question_id": item.question_id or str(row.get("question_id", "")),
            "subject_id": item.subject_id,
            "unit_id": item.unit_id,
            "subtopic_id": item.subtopic_id,
            "confidence": float(item.confidence),
            "rationale": item.rationale,
            "model_used": GROQ_TIEBREAKER_MODEL,
            "valid_triple": validate_triple_safe(item.subject_id, item.unit_id, item.subtopic_id, taxonomy),
        }
    except Exception:
        return None


def compute_three_way_consensus(
    orig_triple: Tuple[str, str, str],
    ml_triple: Tuple[str, str, str],
    ml_unit_prob: float,
    blind_triple: Tuple[str, str, str],
    blind_conf: float,
    taxonomy: Dict[str, Any],
    conf_threshold: float = CONSENSUS_CONF_THRESHOLD,
) -> Dict[str, Any]:
    """
    3-way consensus across Original vs Direct_ML vs Blind_Judge:
    - VERIFIED_UNANIMOUS: all 3 agree on valid triple
    - VERIFIED_CONSENSUS: 2/3 agree on valid triple AND supporting confidence >= 0.80
    - HUMAN_REVIEW_QUEUE: otherwise
    """
    o_valid = validate_triple_safe(*orig_triple, taxonomy=taxonomy)
    m_valid = validate_triple_safe(*ml_triple, taxonomy=taxonomy)
    b_valid = validate_triple_safe(*blind_triple, taxonomy=taxonomy)

    if orig_triple == ml_triple == blind_triple and o_valid:
        return {
            "consensus_status": "VERIFIED_UNANIMOUS",
            "final_triple": orig_triple,
            "needs_human_review": False,
        }

    if ml_triple == blind_triple and b_valid and float(blind_conf) >= conf_threshold:
        return {
            "consensus_status": "VERIFIED_CONSENSUS",
            "final_triple": blind_triple,
            "needs_human_review": False,
        }

    if orig_triple == ml_triple and o_valid and float(ml_unit_prob) >= conf_threshold:
        return {
            "consensus_status": "VERIFIED_CONSENSUS",
            "final_triple": orig_triple,
            "needs_human_review": False,
        }

    if orig_triple == blind_triple and o_valid and float(blind_conf) >= conf_threshold:
        return {
            "consensus_status": "VERIFIED_CONSENSUS",
            "final_triple": orig_triple,
            "needs_human_review": False,
        }

    # Disputed / low-confidence
    fallback_triple = orig_triple if o_valid else (ml_triple if m_valid else blind_triple)
    return {
        "consensus_status": "HUMAN_REVIEW_QUEUE",
        "final_triple": fallback_triple,
        "needs_human_review": True,
    }


def _chunk(items: Sequence[Any], size: int) -> List[List[Any]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def run_pass1_blind_judge(
    df: pd.DataFrame,
    ml_predictions: Dict[str, Any],
    taxonomy: Optional[Dict[str, Any]] = None,
    client: Optional[Any] = None,
    checkpoint_store: Optional[Any] = None,
    dry_run: bool = False,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs Pass 1 Blind Judge on selective routing buckets + stratified sample."""
    tax = taxonomy or load_taxonomy_lookup()
    targets = select_pass1_targets(df, ml_predictions)
    target_ids = targets["all_target_ids"]
    if limit is not None and limit > 0:
        target_ids = target_ids[:limit]

    row_by_id = {str(r.get("question_id", "")): r for r in df.to_dict(orient="records")}
    blind_results: Dict[str, Dict[str, Any]] = {}
    usage = {"prompt_tokens": 0, "candidate_tokens": 0, "cached_tokens": 0, "batches": 0}

    if dry_run:
        return {
            "targets": targets,
            "target_count": len(target_ids),
            "blind_results": blind_results,
            "consensus_results": {},
            "high_conf_wilson_ci": None,
            "usage": usage,
            "dry_run": True,
        }

    pending_rows: List[Dict[str, Any]] = []
    for qid in target_ids:
        if checkpoint_store is not None:
            cached = checkpoint_store.get_pass1_blind(qid)
            if cached is not None:
                blind_results[qid] = cached
                continue
        if qid in row_by_id:
            pending_rows.append(row_by_id[qid])

    if pending_rows:
        if client is None:
            api_key = resolve_gemini_api_key()
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY not found in os.environ or .streamlit/secrets.toml")
            client = create_genai_client(api_key)

        sys_prompt = build_blind_prompt(tax["compact_lookup_text"])
        for batch in _chunk(pending_rows, PASS1_BATCH_SIZE):
            prompt = format_blind_batch(batch)
            parsed, model_used, pt, ct, cached_t, _ = call_gemini_structured(
                client=client,
                prompt=prompt,
                schema=BlindClassificationBatch,
                models=BLIND_MODELS,
                system_instruction=sys_prompt,
                use_search=False,
            )
            usage["prompt_tokens"] += pt
            usage["candidate_tokens"] += ct
            usage["cached_tokens"] += cached_t
            usage["batches"] += 1

            for item in parsed.classifications:  # type: ignore[attr-defined]
                valid = validate_triple_safe(item.subject_id, item.unit_id, item.subtopic_id, tax)
                rec = {
                    "question_id": item.question_id,
                    "subject_id": item.subject_id,
                    "unit_id": item.unit_id,
                    "subtopic_id": item.subtopic_id,
                    "confidence": float(item.confidence),
                    "rationale": item.rationale,
                    "model_used": model_used,
                    "valid_triple": valid,
                }
                blind_results[item.question_id] = rec
                if checkpoint_store is not None:
                    checkpoint_store.save_pass1_blind(item.question_id, rec)

    # Compute 3-way consensus (+ optional Groq tiebreaker if key is set)
    groq_key = resolve_groq_api_key()
    consensus_results: Dict[str, Dict[str, Any]] = {}
    for qid in target_ids:
        row = row_by_id.get(qid, {})
        orig_triple = (
            str(row.get("subject_id", "") or ""),
            str(row.get("unit_id", "") or ""),
            str(row.get("subtopic_id", "") or ""),
        )
        pred = ml_predictions.get(qid)
        ml_triple = (
            str(getattr(pred, "subject_id", "") or ""),
            str(getattr(pred, "unit_id", "") or ""),
            str(getattr(pred, "subtopic_id", "") or ""),
        ) if pred is not None else orig_triple
        ml_prob = float(getattr(pred, "unit_prob", 0.0) or 0.0) if pred is not None else 0.0

        b = blind_results.get(qid, {})
        blind_triple = (
            str(b.get("subject_id", "") or ""),
            str(b.get("unit_id", "") or ""),
            str(b.get("subtopic_id", "") or ""),
        )
        blind_conf = float(b.get("confidence", 0.0) or 0.0)

        cons = compute_three_way_consensus(
            orig_triple=orig_triple,
            ml_triple=ml_triple,
            ml_unit_prob=ml_prob,
            blind_triple=blind_triple,
            blind_conf=blind_conf,
            taxonomy=tax,
        )

        # Optional Groq tiebreaker if split
        if cons["needs_human_review"] and groq_key and row:
            tb = _call_groq_tiebreaker(row, tax, groq_key)
            if tb and tb.get("valid_triple"):
                tb_triple = (tb["subject_id"], tb["unit_id"], tb["subtopic_id"])
                if tb_triple in {orig_triple, ml_triple, blind_triple} and tb["confidence"] >= CONSENSUS_CONF_THRESHOLD:
                    cons = {
                        "consensus_status": "VERIFIED_CONSENSUS",
                        "final_triple": tb_triple,
                        "needs_human_review": False,
                        "tiebreaker_model": tb["model_used"],
                    }
        consensus_results[qid] = cons

    # 95% Wilson CI on HIGH_CONF_DIRECT stratified sample
    sample_ids = [qid for qid in targets["high_conf_sample_ids"] if qid in consensus_results]
    sample_errors = 0
    for qid in sample_ids:
        row = row_by_id.get(qid, {})
        orig_unit = str(row.get("unit_id", "") or "")
        final_unit = consensus_results[qid]["final_triple"][1]
        if final_unit and orig_unit and final_unit != orig_unit:
            sample_errors += 1
    rate, lo, hi = wilson_ci(sample_errors, len(sample_ids))

    return {
        "targets": targets,
        "target_count": len(target_ids),
        "blind_results": blind_results,
        "consensus_results": consensus_results,
        "high_conf_wilson_ci": {
            "n": len(sample_ids),
            "errors": sample_errors,
            "error_rate": rate,
            "ci_95_low": lo,
            "ci_95_high": hi,
        },
        "usage": usage,
        "dry_run": False,
    }
