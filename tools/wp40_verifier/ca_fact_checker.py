"""
tools/wp40_verifier/ca_fact_checker.py
WP40 Pass 2: Grounded Fact-Check for 72nd BPSC CA Counterparts & Non-CA Key Overrides.

Uses Gemini (`gemini-3.8-flash`) with Google Search Grounding (`types.GoogleSearch()`)
and a 2-step search -> structured-JSON-parse fallback.
Dispositions: VERIFIED_PASS, VERIFIED_FIXED, QUARANTINE_UNVERIFIED (is_active_practice=False).
Key overrides are kept ONLY if confidence >= 0.90; otherwise reverted / flagged for human review.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from tools.wp40_verifier import resolve_gemini_api_key

GROUNDED_SEARCH_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
PASS2_BATCH_SIZE = 2
KEY_OVERRIDE_CONFIDENCE_THRESHOLD = 0.90


class CounterpartAuditItem(BaseModel):
    question_id: str
    disposition: Literal["VERIFIED_PASS", "VERIFIED_FIXED", "QUARANTINE_UNVERIFIED"]
    answer_verified: bool = True
    single_correct_verified: bool = True
    recency_2025_2026_verified: bool = True
    explanation_url_aligned: bool = True
    patched_stem_en: str = ""
    patched_option_a: str = ""
    patched_option_b: str = ""
    patched_option_c: str = ""
    patched_option_d: str = ""
    patched_correct_option: str = ""
    patched_explanation_text: str = ""
    verified_source_url: str = ""
    audit_notes: str = ""


class CounterpartAuditBatch(BaseModel):
    audits: List[CounterpartAuditItem] = Field(default_factory=list)


class KeyOverrideAuditItem(BaseModel):
    question_id: str
    gemini_answer: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    proof_summary: str = ""
    source_url: str = ""


class KeyOverrideAuditBatch(BaseModel):
    audits: List[KeyOverrideAuditItem] = Field(default_factory=list)


def create_genai_client(api_key: str) -> Any:
    """Instantiates an official google.genai.Client."""
    from google import genai

    return genai.Client(api_key=api_key)


def _clean_json_text(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    return s


def _extract_grounding_sources(response: Any) -> List[Dict[str, str]]:
    """Extracts unique web grounding URLs and titles from a Gemini response."""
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


def _usage_counts(response: Any) -> Tuple[int, int, int]:
    um = getattr(response, "usage_metadata", None)
    if um is None:
        return 0, 0, 0
    return (
        int(getattr(um, "prompt_token_count", 0) or 0),
        int(getattr(um, "candidates_token_count", 0) or 0),
        int(getattr(um, "cached_content_token_count", 0) or 0),
    )


def _parse_schema_response(response: Any, schema: type[BaseModel]) -> BaseModel:
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        if isinstance(parsed, schema):
            return parsed
        return schema.model_validate(parsed)
    raw = _clean_json_text(str(getattr(response, "text", "") or ""))
    if not raw:
        raise ValueError("Empty response text when parsing structured output")
    return schema.model_validate_json(raw)


def call_gemini_structured(
    client: Any,
    prompt: str,
    schema: type[BaseModel],
    models: Sequence[str],
    system_instruction: str = "",
    use_search: bool = False,
    max_retries: int = 2,
    sleep_fn=time.sleep,
) -> Tuple[BaseModel, str, int, int, int, List[Dict[str, str]]]:
    """
    Calls Gemini with model fallback chain, optional Google Search grounding,
    and 2-step search -> structured-JSON-parse fallback when single-step search+schema fails.
    """
    from google.genai import types

    last_exc: Optional[Exception] = None
    for model_name in models:
        for attempt in range(max_retries + 1):
            try:
                if use_search:
                    try:
                        cfg = types.GenerateContentConfig(
                            temperature=0.1,
                            system_instruction=system_instruction or None,
                            tools=[types.Tool(google_search=types.GoogleSearch())],
                            response_mime_type="application/json",
                            response_schema=schema,
                        )
                        resp = client.models.generate_content(model=model_name, contents=prompt, config=cfg)
                        parsed = _parse_schema_response(resp, schema)
                        sources = _extract_grounding_sources(resp)
                        pt, ct, cached = _usage_counts(resp)
                        return parsed, model_name, pt, ct, cached, sources
                    except Exception:
                        cfg_search = types.GenerateContentConfig(
                            temperature=0.1,
                            system_instruction=system_instruction or None,
                            tools=[types.Tool(google_search=types.GoogleSearch())],
                        )
                        r_txt = client.models.generate_content(model=model_name, contents=prompt, config=cfg_search)
                        sources = _extract_grounding_sources(r_txt)
                        pt1, ct1, c1 = _usage_counts(r_txt)
                        grounded_text = str(getattr(r_txt, "text", "") or "").strip()
                        if not grounded_text:
                            raise RuntimeError("Empty grounded search text in 2-step fallback")
                        src_lines = "\n".join(f"- {s['title']}: {s['url']}" for s in sources)
                        parse_prompt = (
                            "Convert the following grounded verification findings into the required JSON schema. "
                            "Preserve all question_ids, exact dispositions/verdicts, and verified URLs.\n\n"
                            f"{grounded_text}\n\nGrounding Sources:\n{src_lines}"
                        )
                        cfg_json = types.GenerateContentConfig(
                            temperature=0.0,
                            response_mime_type="application/json",
                            response_schema=schema,
                        )
                        r_json = client.models.generate_content(
                            model=model_name,
                            contents=parse_prompt,
                            config=cfg_json,
                        )
                        parsed = _parse_schema_response(r_json, schema)
                        pt2, ct2, c2 = _usage_counts(r_json)
                        return parsed, model_name, pt1 + pt2, ct1 + ct2, c1 + c2, sources
                else:
                    cfg = types.GenerateContentConfig(
                        temperature=0.1,
                        system_instruction=system_instruction or None,
                        response_mime_type="application/json",
                        response_schema=schema,
                    )
                    resp = client.models.generate_content(model=model_name, contents=prompt, config=cfg)
                    parsed = _parse_schema_response(resp, schema)
                    pt, ct, cached = _usage_counts(resp)
                    return parsed, model_name, pt, ct, cached, []
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    sleep_fn(min(8.0, 2.0 * (attempt + 1)))
                    continue
                break
    raise RuntimeError(f"Gemini call failed across models {list(models)}: {last_exc}")


def _is_valid_http_url(url: str) -> bool:
    s = str(url or "").strip()
    if not s:
        return False
    try:
        parsed = urlparse(s)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def build_ca_fact_check_system_prompt() -> str:
    return (
        "You are a strict BPSC 72nd Prelims Current Affairs fact-checker with Google Search Grounding. "
        "For each question, verify: (1) factual accuracy of the marked answer against 2025-2026 sources, "
        "(2) single unambiguously correct option among A-D, (3) recency (no stale 2018-2024 facts), "
        "and (4) explanation + verified_source_url alignment. "
        "Return disposition='VERIFIED_PASS' if fully accurate, 'VERIFIED_FIXED' if you supply exact "
        "patched fields to fix an error, or 'QUARANTINE_UNVERIFIED' if unconfirmable or ambiguous."
    )


def build_key_override_system_prompt() -> str:
    return (
        "You are a strict BPSC Prelims academic fact-checker with Google Search Grounding. "
        "Independently determine the single correct option (A/B/C/D/E) for each disputed question, "
        "provide confidence in [0.0, 1.0], a concise proof_summary, and a verified source_url."
    )


def adjudicate_key_override(
    row: Dict[str, Any],
    audit: KeyOverrideAuditItem,
    conf_threshold: float = KEY_OVERRIDE_CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Keeps a non-CA KEY_MISMATCH override ONLY if Gemini grounded confidence >= 0.90
    and gemini_answer matches the proposed override; otherwise reverts/flags human review.
    """
    proposed = str(row.get("correct_option", "") or "").strip().upper()
    gem_ans = str(audit.gemini_answer or "").strip().upper()
    conf = float(audit.confidence or 0.0)
    keep_override = bool(gem_ans and gem_ans == proposed and conf >= conf_threshold)

    return {
        "question_id": str(row.get("question_id", "")),
        "proposed_override_answer": proposed,
        "gemini_answer": gem_ans,
        "confidence": conf,
        "keep_override": keep_override,
        "disposition": "VERIFIED_PASS" if keep_override else "REVERT_OR_HUMAN_REVIEW",
        "needs_human_review": not keep_override,
        "proof_summary": str(audit.proof_summary or ""),
        "source_url": str(audit.source_url or "") if _is_valid_http_url(audit.source_url) else "",
    }


def _chunk(items: Sequence[Any], size: int) -> List[List[Any]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def run_pass2_ca_and_key_audit(
    ca_rows: Sequence[Dict[str, Any]],
    key_mismatch_rows: Sequence[Dict[str, Any]],
    client: Optional[Any] = None,
    checkpoint_store: Optional[Any] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Runs Pass 2 Grounded Fact-Check on 100% of is_72nd_ca_counterpart=True rows
    and 100% of non-CA KEY_MISMATCH override rows.
    """
    ca_results: Dict[str, Dict[str, Any]] = {}
    key_results: Dict[str, Dict[str, Any]] = {}
    usage = {"prompt_tokens": 0, "candidate_tokens": 0, "cached_tokens": 0, "batches": 0}

    if dry_run:
        return {
            "ca_audited": 0,
            "ca_pending": len(ca_rows),
            "key_audited": 0,
            "key_pending": len(key_mismatch_rows),
            "ca_results": ca_results,
            "key_results": key_results,
            "usage": usage,
            "dry_run": True,
        }

    if client is None:
        api_key = resolve_gemini_api_key()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not found in os.environ or .streamlit/secrets.toml")
        client = create_genai_client(api_key)

    # 1. CA Counterparts
    pending_ca: List[Dict[str, Any]] = []
    for r in ca_rows:
        qid = str(r.get("question_id", ""))
        if checkpoint_store is not None:
            cached = checkpoint_store.get_pass2_ca(qid)
            if cached is not None:
                ca_results[qid] = cached
                continue
        pending_ca.append(r)

    sys_ca = build_ca_fact_check_system_prompt()
    for batch in _chunk(pending_ca, PASS2_BATCH_SIZE):
        lines = []
        for r in batch:
            lines.append(
                f"question_id: {r.get('question_id')}\n"
                f"stem_en: {r.get('stem_en')}\n"
                f"A: {r.get('option_a')} | B: {r.get('option_b')} | "
                f"C: {r.get('option_c')} | D: {r.get('option_d')}\n"
                f"correct_option: {r.get('correct_option')}\n"
                f"explanation_text: {r.get('explanation_text')}\n"
                f"ca_source_url: {r.get('ca_source_url')}"
            )
        prompt = "Fact-check these 72nd BPSC Current Affairs questions:\n\n" + "\n---\n".join(lines)
        parsed, model_used, pt, ct, cached_t, sources = call_gemini_structured(
            client=client,
            prompt=prompt,
            schema=CounterpartAuditBatch,
            models=GROUNDED_SEARCH_MODELS,
            system_instruction=sys_ca,
            use_search=True,
        )
        usage["prompt_tokens"] += pt
        usage["candidate_tokens"] += ct
        usage["cached_tokens"] += cached_t
        usage["batches"] += 1

        fallback_url = sources[0]["url"] if sources else ""
        for item in parsed.audits:  # type: ignore[attr-defined]
            rec = item.model_dump()
            if not _is_valid_http_url(rec.get("verified_source_url", "")) and fallback_url:
                rec["verified_source_url"] = fallback_url
            rec["model_used"] = model_used
            rec["is_active_practice"] = rec["disposition"] != "QUARANTINE_UNVERIFIED"
            ca_results[item.question_id] = rec
            if checkpoint_store is not None:
                checkpoint_store.save_pass2_ca(item.question_id, rec)

    # 2. Non-CA KEY_MISMATCH overrides
    pending_key: List[Dict[str, Any]] = []
    for r in key_mismatch_rows:
        qid = str(r.get("question_id", ""))
        if checkpoint_store is not None:
            cached = checkpoint_store.get_pass2_key(qid)
            if cached is not None:
                key_results[qid] = cached
                continue
        pending_key.append(r)

    sys_key = build_key_override_system_prompt()
    for batch in _chunk(pending_key, PASS2_BATCH_SIZE):
        lines = []
        for r in batch:
            lines.append(
                f"question_id: {r.get('question_id')}\n"
                f"stem_en: {r.get('stem_en')}\n"
                f"A: {r.get('option_a')} | B: {r.get('option_b')} | "
                f"C: {r.get('option_c')} | D: {r.get('option_d')} | E: {r.get('option_e', '')}\n"
                f"proposed_correct_option: {r.get('correct_option')}\n"
                f"explanation_text: {r.get('explanation_text')}"
            )
        prompt = "Verify the single correct option for these disputed questions:\n\n" + "\n---\n".join(lines)
        parsed, model_used, pt, ct, cached_t, _ = call_gemini_structured(
            client=client,
            prompt=prompt,
            schema=KeyOverrideAuditBatch,
            models=GROUNDED_SEARCH_MODELS,
            system_instruction=sys_key,
            use_search=True,
        )
        usage["prompt_tokens"] += pt
        usage["candidate_tokens"] += ct
        usage["cached_tokens"] += cached_t
        usage["batches"] += 1

        by_qid = {str(r.get("question_id", "")): r for r in batch}
        for item in parsed.audits:  # type: ignore[attr-defined]
            row = by_qid.get(item.question_id, {"question_id": item.question_id})
            adj = adjudicate_key_override(row, item)
            adj["model_used"] = model_used
            key_results[item.question_id] = adj
            if checkpoint_store is not None:
                checkpoint_store.save_pass2_key(item.question_id, adj)

    return {
        "ca_audited": len(ca_results),
        "ca_pending": 0,
        "key_audited": len(key_results),
        "key_pending": 0,
        "ca_results": ca_results,
        "key_results": key_results,
        "usage": usage,
        "dry_run": False,
    }
