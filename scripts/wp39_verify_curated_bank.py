"""
scripts/wp39_verify_curated_bank.py
WP39: Offline, Resumable Gemini (google-genai) Verification Audit of
data/processed/practice_bank_curated.parquet.

Offline CLI only. Never imported by core/ or app.py.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
import math
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.practice.question_bank import load_unified_question_bank

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

BLIND_CLASSIFY_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]
GROUNDED_SEARCH_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

PASS1_BATCH_SIZE = 15
PASS2_BATCH_SIZE = 2
PASS3_CONFIDENCE_THRESHOLD = 0.90

STRATIFIED_SAMPLE_TOTAL = 150
STRATIFIED_SAMPLE_MIN_PER_SUBJECT = 18
STRATIFIED_SAMPLE_SEED = 42

DEFAULT_CURATED_PARQUET = REPO_ROOT / "data" / "processed" / "practice_bank_curated.parquet"
DEFAULT_CHECKPOINT_DB = REPO_ROOT / "data" / "personal" / "wp39_verify_checkpoint.sqlite"
DEFAULT_REPORT_JSON = REPO_ROOT / "outputs" / "wp39_verification_report.json"
DEFAULT_SUMMARY_MD = REPO_ROOT / "outputs" / "wp39_verification_summary.md"
DEFAULT_HUMAN_QUEUE_CSV = REPO_ROOT / "outputs" / "wp39_human_adjudication_queue.csv"

ANSWER_EXPL_CONTRADICTION_RE = re.compile(
    r"(?:"
    r"\b(?:correct\s+(?:answer|option)|ans|answer)\s*(?:\.\s*|[:=\-]\s*|\s+is\s+)\(?([A-E])\)?"
    r"|\b(?:correct\s+(?:answer|option)|ans|answer)\s*\(([A-E])\)"
    r"|\boption\s*\(?([A-E])\)?\s+is\s+(?:the\s+)?(?:correct|right|true)\b"
    r")(?=$|[\s.,;):])",
    re.IGNORECASE,
)

STALE_CA_RE = re.compile(
    r"\b20(?:1[89]|2[0-3])\b"
    r"|\bUnion\s+Budget\s+202[0-4]\b"
    r"|\bEconomic\s+Survey\s+202[0-4]\b"
    r"|\bPadma\s+Awards?\s+202[0-4]\b"
    r"|\bNobel\s+Prize\s+202[0-4]\b",
    re.IGNORECASE,
)

VALID_ANSWERS = {"A", "B", "C", "D", "E"}
VALID_ABCD = {"A", "B", "C", "D"}


# ---------------------------------------------------------------------------
# Pydantic Schemas for Structured Output
# ---------------------------------------------------------------------------

class BlindClassificationItem(BaseModel):
    question_id: str
    subject_id: str
    unit_id: str
    subtopic_id: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    rationale: str = ""


class BlindClassificationBatch(BaseModel):
    classifications: List[BlindClassificationItem] = Field(default_factory=list)


class CounterpartAuditItem(BaseModel):
    question_id: str
    disposition: Literal["VERIFIED_PASS", "FIXED_ANSWER_OR_TEXT", "QUARANTINE_UNVERIFIED"]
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


# ---------------------------------------------------------------------------
# Auth & Google GenAI Client Helpers
# ---------------------------------------------------------------------------

def resolve_gemini_api_key(root_dir: Path = REPO_ROOT) -> str:
    """Reads GEMINI_API_KEY from os.environ or .streamlit/secrets.toml without echoing it."""
    val = os.environ.get("GEMINI_API_KEY", "").strip()
    if val:
        return val
    sec_path = root_dir / ".streamlit" / "secrets.toml"
    if sec_path.exists() and tomllib is not None:
        try:
            data = tomllib.loads(sec_path.read_text(encoding="utf-8"))
            v = str(data.get("GEMINI_API_KEY", "")).strip()
            if v:
                return v
        except Exception:
            pass
    return ""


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
    and 2-step search->structured-parse fallback when single-step search+schema fails.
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
                        # 2-step fallback: grounded research text -> structured JSON parse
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
                            "Preserve all question_ids, exact verdicts, and verified URLs.\n\n"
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


# ---------------------------------------------------------------------------
# SQLite Checkpointing
# ---------------------------------------------------------------------------

class WP39CheckpointStore:
    """SQLite checkpoint store persisting item and batch verification results."""

    def __init__(self, db_path: Path = DEFAULT_CHECKPOINT_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verified_items (
                    stage TEXT NOT NULL,
                    item_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (stage, item_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS batch_usage (
                    stage TEXT NOT NULL,
                    batch_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    cached_tokens INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (stage, batch_key)
                )
                """
            )
            conn.commit()

    def has_item(self, stage: str, item_key: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT 1 FROM verified_items WHERE stage = ? AND item_key = ?",
                (stage, item_key),
            )
            return cur.fetchone() is not None

    def save_item(self, stage: str, item_key: str, model: str, payload: Dict[str, Any]) -> None:
        self.save_items(stage, [(item_key, payload)], model)

    def save_items(self, stage: str, items: Sequence[Tuple[str, Dict[str, Any]]], model: str) -> None:
        if not items:
            return
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO verified_items
                (stage, item_key, model, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (stage, str(k), model, json.dumps(v, ensure_ascii=False), now)
                    for k, v in items
                ],
            )
            conn.commit()

    def load_stage_items(self, stage: str) -> Dict[str, Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT item_key, payload_json FROM verified_items WHERE stage = ? ORDER BY item_key",
                (stage,),
            )
            return {str(k): json.loads(p) for k, p in cur.fetchall()}

    def record_batch_usage(
        self,
        stage: str,
        batch_key: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO batch_usage
                (stage, batch_key, model, prompt_tokens, completion_tokens, cached_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stage,
                    batch_key,
                    model,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(cached_tokens),
                    now,
                ),
            )
            conn.commit()

    def usage_summary(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                SELECT model, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(cached_tokens)
                FROM batch_usage GROUP BY model
                """
            )
            for model, cnt, pt, ct, cached in cur.fetchall():
                out[str(model)] = {
                    "batches": int(cnt or 0),
                    "prompt_tokens": int(pt or 0),
                    "completion_tokens": int(ct or 0),
                    "cached_tokens": int(cached or 0),
                }
        return out


# ---------------------------------------------------------------------------
# Taxonomy & Data Loading
# ---------------------------------------------------------------------------

def load_taxonomy_lookup(root_dir: Path = REPO_ROOT) -> Dict[str, Any]:
    """Loads canonical 8 Subjects -> 43 Units -> 134 Subtopics from data/registry/."""
    reg = root_dir / "data" / "registry"
    subj_df = pd.read_csv(reg / "subject_registry.csv")
    unit_df = pd.read_csv(reg / "unit_registry.csv")
    sub_df = pd.read_csv(reg / "subtopic_registry.csv")

    valid_subjects = set(subj_df["subject_id"].astype(str))
    valid_units = set(unit_df["unit_id"].astype(str))
    valid_subtopics = set(sub_df["subtopic_id"].astype(str))
    unit_to_subject = dict(zip(unit_df["unit_id"].astype(str), unit_df["subject_id"].astype(str)))
    subtopic_to_unit = dict(zip(sub_df["subtopic_id"].astype(str), sub_df["unit_id"].astype(str)))
    subtopic_to_subject = dict(zip(sub_df["subtopic_id"].astype(str), sub_df["subject_id"].astype(str)))

    lines: List[str] = []
    for _, urow in unit_df.sort_values(["subject_id", "unit_id"]).iterrows():
        uid = str(urow["unit_id"])
        sid = str(urow["subject_id"])
        sts = sorted(sub_df[sub_df["unit_id"].astype(str) == uid]["subtopic_id"].astype(str).tolist())
        lines.append(f"{uid}({sid}): {','.join(sts)}")

    return {
        "valid_subjects": valid_subjects,
        "valid_units": valid_units,
        "valid_subtopics": valid_subtopics,
        "unit_to_subject": unit_to_subject,
        "subtopic_to_unit": subtopic_to_unit,
        "subtopic_to_subject": subtopic_to_subject,
        "compact_lookup_text": "\n".join(lines),
    }


def load_baseline_bank(root_dir: Path = REPO_ROOT) -> pd.DataFrame:
    """Loads baseline PYQ bank bypassing practice_bank_curated.parquet overlay."""
    proc = root_dir / "data" / "processed"
    return load_unified_question_bank(
        proc / "bpsc_classified_corpus.csv",
        proc / "eduteria_pyq_reference.parquet",
        proc / "72ND_BPSC_FORECAST_MASTER.json",
        include_pre66=True,
        watchlist_csv_path=root_dir / "outputs" / "72nd_distractor_watchlist.csv",
        curated_parquet_path=proc / "__nonexistent_curated_bypass__.parquet",
    )


# ---------------------------------------------------------------------------
# Pass 0: Zero-Token Deterministic Integrity & Diff Audit
# ---------------------------------------------------------------------------

def is_valid_http_url(url: str) -> bool:
    """Checks that url is a syntactically valid http(s) URL with non-empty host."""
    s = str(url or "").strip()
    if not s or any(ch.isspace() for ch in s):
        return False
    parsed = urlparse(s)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc) and "." in parsed.netloc


def validate_row_taxonomy(
    row: Dict[str, Any],
    taxonomy: Dict[str, Any],
) -> Tuple[List[str], Optional[Dict[str, str]]]:
    """
    Validates (subject_id, unit_id, subtopic_id) existence & parent-child hierarchy.
    Pre-66th rows intentionally have empty unit_id/subtopic_id and allow subject_id in registry or GENERAL.
    """
    is_pre = bool(row.get("is_pre_66th", False))
    sid = str(row.get("subject_id", "") or "").strip()
    uid = str(row.get("unit_id", "") or "").strip()
    stid = str(row.get("subtopic_id", "") or "").strip()

    valid_subjects = taxonomy["valid_subjects"]
    valid_units = taxonomy["valid_units"]
    valid_subtopics = taxonomy["valid_subtopics"]
    unit_to_subject = taxonomy["unit_to_subject"]
    subtopic_to_unit = taxonomy["subtopic_to_unit"]

    violations: List[str] = []
    suggested_fix: Optional[Dict[str, str]] = None

    if is_pre:
        if sid not in valid_subjects and sid != "GENERAL":
            violations.append("INVALID_PRE66_SUBJECT")
        return violations, None

    if sid not in valid_subjects:
        violations.append("INVALID_SUBJECT")
    if uid not in valid_units:
        violations.append("INVALID_UNIT")
    elif unit_to_subject.get(uid) != sid:
        violations.append("UNIT_SUBJECT_MISMATCH")

    if stid not in valid_subtopics:
        violations.append("INVALID_SUBTOPIC")
    elif subtopic_to_unit.get(stid) != uid:
        violations.append("SUBTOPIC_UNIT_MISMATCH")

    if violations:
        if stid in valid_subtopics:
            true_uid = subtopic_to_unit[stid]
            true_sid = unit_to_subject.get(true_uid, sid)
            if true_sid in valid_subjects:
                suggested_fix = {
                    "subject_id": true_sid,
                    "unit_id": true_uid,
                    "subtopic_id": stid,
                }
        elif uid in valid_units:
            true_sid = unit_to_subject[uid]
            if true_sid in valid_subjects and stid in valid_subtopics and subtopic_to_unit.get(stid) == uid:
                suggested_fix = {
                    "subject_id": true_sid,
                    "unit_id": uid,
                    "subtopic_id": stid,
                }
    return violations, suggested_fix


def detect_answer_explanation_contradiction(
    correct_option: str,
    explanation_text: str,
) -> Optional[Dict[str, str]]:
    """Detects explicit answer statements in explanation_text contradicting correct_option."""
    ans = str(correct_option or "").strip().upper()
    expl = str(explanation_text or "").strip()
    if not ans or not expl:
        return None
    m = ANSWER_EXPL_CONTRADICTION_RE.search(expl)
    if not m:
        return None
    stated = next((g for g in m.groups() if g), "").upper()
    if stated and stated != ans:
        return {"stated_option": stated, "matched_phrase": m.group(0).strip()}
    return None


def detect_stale_ca_leak(stem_en: str) -> List[str]:
    """Detects stale temporal markers (2018-2023, old Budgets/Padma) in CA stems."""
    s = str(stem_en or "")
    if not s:
        return []
    return sorted({m.group(0).strip() for m in STALE_CA_RE.finditer(s)})


def detect_duplicate_options(opts: Dict[str, str]) -> List[str]:
    """Detects exact or near-duplicate options among A, B, C, D without false-positive numeric diffs."""
    letters = ["A", "B", "C", "D"]
    norm: Dict[str, str] = {}
    punc_stripped: Dict[str, str] = {}
    num_tokens: Dict[str, List[str]] = {}
    for k in letters:
        raw = str(opts.get(k, "") or "")
        n = re.sub(r"\s+", " ", raw.lower().strip())
        norm[k] = n
        punc_stripped[k] = re.sub(r"[\s.,;:()'\"`]+", "", n)
        num_tokens[k] = re.findall(r"[+-]?\d+(?:\.\d+)?", n)

    dups: List[str] = []
    for i in range(len(letters)):
        for j in range(i + 1, len(letters)):
            a, b = letters[i], letters[j]
            na, nb = norm[a], norm[b]
            if not na or not nb:
                continue
            if na == nb or (punc_stripped[a] and punc_stripped[a] == punc_stripped[b]):
                dups.append(f"{a}~{b}")
            elif (
                num_tokens[a] == num_tokens[b]
                and min(len(na), len(nb)) >= 10
                and SequenceMatcher(None, na, nb).ratio() >= 0.95
            ):
                dups.append(f"{a}~{b}")
    return dups


def run_pass0_audit(
    curated_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    taxonomy: Dict[str, Any],
) -> Dict[str, Any]:
    """Pass 0: Zero-token deterministic integrity, registry hierarchy, and diff audit."""
    cur_ids = set(curated_df["question_id"].astype(str))
    base_ids = set(baseline_df["question_id"].astype(str))

    added_ids = sorted(cur_ids - base_ids)
    removed_ids = sorted(base_ids - cur_ids)

    base_map = baseline_df.set_index(baseline_df["question_id"].astype(str)).to_dict(orient="index")

    ai_reclassified_ids: List[str] = []
    ai_key_override_ids: List[str] = []
    ca_counterpart_ids: List[str] = []
    quarantine_ids: List[str] = []
    ca_eliminated_obsolete_ids: List[str] = []

    hierarchy_mismatches: List[Dict[str, Any]] = []
    answer_contradictions: List[Dict[str, Any]] = []
    stale_ca_leaks: List[Dict[str, Any]] = []
    duplicate_options: List[Dict[str, Any]] = []
    empty_explanations: List[str] = []
    malformed_counterpart_urls: List[Dict[str, Any]] = []

    qa_disp_counts: Dict[str, int] = {}

    for _, srow in curated_df.iterrows():
        row = dict(srow)
        qid = str(row["question_id"])
        disp = str(row.get("qa_disposition", "CLEAN") or "CLEAN")
        qa_disp_counts[disp] = qa_disp_counts.get(disp, 0) + 1

        is_active = bool(row.get("is_active_practice", True))
        is_cp = bool(row.get("is_72nd_ca_counterpart", False))

        if is_cp:
            ca_counterpart_ids.append(qid)
        if disp == "QUARANTINE":
            quarantine_ids.append(qid)
        if disp == "CA_ELIMINATED_OBSOLETE":
            ca_eliminated_obsolete_ids.append(qid)

        if qid in base_map:
            b = base_map[qid]
            cur_tax = (
                str(row.get("subject_id", "") or "").strip(),
                str(row.get("unit_id", "") or "").strip(),
                str(row.get("subtopic_id", "") or "").strip(),
            )
            base_tax = (
                str(b.get("subject_id", "") or "").strip(),
                str(b.get("unit_id", "") or "").strip(),
                str(b.get("subtopic_id", "") or "").strip(),
            )
            if cur_tax != base_tax:
                ai_reclassified_ids.append(qid)

            cur_ans = str(row.get("correct_option", "") or "").strip().upper()
            base_ans = str(b.get("correct_option", "") or "").strip().upper()
            if cur_ans != base_ans:
                ai_key_override_ids.append(qid)

        if is_cp and not is_valid_http_url(str(row.get("ca_source_url", "") or "")):
            malformed_counterpart_urls.append({
                "question_id": qid,
                "ca_source_url": str(row.get("ca_source_url", "") or ""),
            })

        if not is_active:
            continue

        violations, suggested_fix = validate_row_taxonomy(row, taxonomy)
        if violations:
            hierarchy_mismatches.append({
                "question_id": qid,
                "is_pre_66th": bool(row.get("is_pre_66th", False)),
                "violations": violations,
                "current": {
                    "subject_id": str(row.get("subject_id", "") or ""),
                    "unit_id": str(row.get("unit_id", "") or ""),
                    "subtopic_id": str(row.get("subtopic_id", "") or ""),
                },
                "suggested_fix": suggested_fix,
            })

        expl_text = str(row.get("explanation_text", "") or "")
        if not expl_text.strip():
            empty_explanations.append(qid)
        else:
            contra = detect_answer_explanation_contradiction(str(row.get("correct_option", "") or ""), expl_text)
            if contra is not None:
                answer_contradictions.append({
                    "question_id": qid,
                    "exam_cycle": str(row.get("exam_cycle", "")),
                    "correct_option": str(row.get("correct_option", "")).strip().upper(),
                    "stated_option": contra["stated_option"],
                    "matched_phrase": contra["matched_phrase"],
                    "stem_preview": str(row.get("stem_en", "") or "")[:120],
                })

        opts = {k: str(row.get(f"option_{k.lower()}", "") or "") for k in ("A", "B", "C", "D")}
        dups = detect_duplicate_options(opts)
        if dups:
            duplicate_options.append({
                "question_id": qid,
                "pairs": dups,
            })

        sid = str(row.get("subject_id", "") or "").strip()
        if sid == "CURRENT_AFFAIRS" or is_cp:
            tokens = detect_stale_ca_leak(str(row.get("stem_en", "") or ""))
            if tokens:
                stale_ca_leaks.append({
                    "question_id": qid,
                    "exam_cycle": str(row.get("exam_cycle", "")),
                    "is_72nd_ca_counterpart": is_cp,
                    "matched_tokens": tokens,
                    "stem_preview": str(row.get("stem_en", "") or "")[:140],
                })

    active_count = int(curated_df["is_active_practice"].astype(bool).sum())
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "curated_total": int(len(curated_df)),
        "baseline_total": int(len(baseline_df)),
        "active_count": active_count,
        "inactive_count": int(len(curated_df) - active_count),
        "added_ids": added_ids,
        "removed_ids": removed_ids,
        "ai_reclassified_ids": sorted(ai_reclassified_ids),
        "ai_key_override_ids": sorted(ai_key_override_ids),
        "ca_counterpart_ids": sorted(ca_counterpart_ids),
        "quarantine_ids": sorted(quarantine_ids),
        "ca_eliminated_obsolete_ids": sorted(ca_eliminated_obsolete_ids),
        "qa_disposition_counts": qa_disp_counts,
        "hierarchy_mismatches": hierarchy_mismatches,
        "answer_contradictions": answer_contradictions,
        "stale_ca_leaks": stale_ca_leaks,
        "duplicate_options": duplicate_options,
        "empty_explanations": empty_explanations,
        "malformed_counterpart_urls": malformed_counterpart_urls,
    }


# ---------------------------------------------------------------------------
# Pass 1: Blind Cross-Model Classification Audit (15 Qs/batch)
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Exact 95% Wilson score confidence interval (p_hat, lower, upper)."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def classify_three_way_consensus(
    original_label: Tuple[str, str, str],
    wp37_label: Tuple[str, str, str],
    gemini_label: Tuple[str, str, str],
) -> str:
    """
    Routes a reclassified row via blind 3-way consensus:
      - CONFIRMED_WP37: Gemini agrees with WP37
      - REVERT_TO_ORIGINAL: Gemini agrees with Original baseline
      - THREE_WAY_DISPUTE: All three disagree
    """
    if gemini_label == wp37_label:
        return "CONFIRMED_WP37"
    if gemini_label == original_label:
        return "REVERT_TO_ORIGINAL"
    return "THREE_WAY_DISPUTE"


def select_stratified_active_sample(
    curated_df: pd.DataFrame,
    n_total: int = STRATIFIED_SAMPLE_TOTAL,
    min_per_subject: int = STRATIFIED_SAMPLE_MIN_PER_SUBJECT,
    seed: int = STRATIFIED_SAMPLE_SEED,
    exclude_ids: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Selects a deterministic stratified untouched active sample across all subjects
    (preferring post-66th rows so unit_id/subtopic_id are populated).
    """
    excl = set(str(x) for x in (exclude_ids or []))
    active = curated_df[
        curated_df["is_active_practice"].astype(bool)
        & (~curated_df["question_id"].astype(str).isin(excl))
        & (~curated_df["is_72nd_ca_counterpart"].astype(bool))
    ].copy()

    if "is_pre_66th" in active.columns:
        post = active[~active["is_pre_66th"].astype(bool)]
        if not post.empty:
            active = post

    if active.empty:
        return active

    subjects = sorted(active["subject_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)

    selected_indices: List[Any] = []
    remaining_by_subj: Dict[str, List[Any]] = {}

    # Pass A: guarantee >= min_per_subject (capped by availability & total budget)
    budget = min(n_total, len(active))
    for sid in subjects:
        pool = active[active["subject_id"].astype(str) == sid].index.tolist()
        rng.shuffle(pool)
        take = min(len(pool), min_per_subject, max(0, budget - len(selected_indices)))
        selected_indices.extend(pool[:take])
        remaining_by_subj[sid] = pool[take:]

    # Pass B: distribute remaining budget proportionally across subjects
    rem_needed = budget - len(selected_indices)
    if rem_needed > 0:
        avail_pool = [idx for sid in subjects for idx in remaining_by_subj[sid]]
        if avail_pool:
            # Proportional weights by remaining counts per subject
            subj_rem_counts = {sid: len(remaining_by_subj[sid]) for sid in subjects if remaining_by_subj[sid]}
            total_rem = sum(subj_rem_counts.values())
            allocs: Dict[str, int] = {}
            fracs: List[Tuple[float, str]] = []
            for sid, cnt in subj_rem_counts.items():
                exact = rem_needed * (cnt / total_rem)
                flo = min(cnt, int(math.floor(exact)))
                allocs[sid] = flo
                fracs.append((exact - flo, sid))
            still = rem_needed - sum(allocs.values())
            for _, sid in sorted(fracs, reverse=True):
                if still <= 0:
                    break
                if allocs[sid] < subj_rem_counts[sid]:
                    allocs[sid] += 1
                    still -= 1
            for sid in subjects:
                k = allocs.get(sid, 0)
                if k > 0:
                    selected_indices.extend(remaining_by_subj[sid][:k])

    return curated_df.loc[selected_indices].reset_index(drop=True)


def build_pass1_system_prompt(compact_lookup_text: str) -> str:
    return (
        "You are an expert BPSC Prelims Taxonomy Classifier.\n"
        "For each question below, assign the SINGLE best canonical (subject_id, unit_id, subtopic_id) "
        "strictly from the Canonical Taxonomy below. Do NOT invent IDs.\n"
        "CANONICAL TAXONOMY (8 Subjects -> 43 Units -> 134 Subtopics; format UNIT_ID(SUBJECT_ID): subtopics):\n"
        f"{compact_lookup_text}\n"
        "Return structured JSON with one BlindClassificationItem per input question_id."
    )


def format_blind_pass1_batch(rows: Sequence[Dict[str, Any]]) -> str:
    """Formats questions hiding Original & WP37 labels: only question_id, stem, A-D, explanation[:200]."""
    payload = []
    for r in rows:
        payload.append({
            "question_id": str(r["question_id"]),
            "stem_en": str(r.get("stem_en", "") or ""),
            "option_a": str(r.get("option_a", "") or ""),
            "option_b": str(r.get("option_b", "") or ""),
            "option_c": str(r.get("option_c", "") or ""),
            "option_d": str(r.get("option_d", "") or ""),
            "explanation_snippet": str(r.get("explanation_text", "") or "")[:200],
        })
    return json.dumps(payload, ensure_ascii=False)


def _chunk(items: Sequence[Any], size: int) -> List[List[Any]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _normalize_blind_item(item: BlindClassificationItem, taxonomy: Dict[str, Any]) -> Dict[str, Any]:
    sid = item.subject_id.strip()
    uid = item.unit_id.strip()
    stid = item.subtopic_id.strip()
    if stid in taxonomy["valid_subtopics"]:
        uid = taxonomy["subtopic_to_unit"].get(stid, uid)
    if uid in taxonomy["valid_units"]:
        sid = taxonomy["unit_to_subject"].get(uid, sid)
    return {
        "question_id": item.question_id.strip(),
        "subject_id": sid,
        "unit_id": uid,
        "subtopic_id": stid,
        "confidence": float(item.confidence),
        "rationale": str(item.rationale or "").strip(),
    }


def _run_blind_batches(
    stage: str,
    rows: List[Dict[str, Any]],
    taxonomy: Dict[str, Any],
    client: Any,
    ckpt: WP39CheckpointStore,
    resume: bool,
) -> Dict[str, Dict[str, Any]]:
    cached = ckpt.load_stage_items(stage) if resume else {}
    pending = [r for r in rows if str(r["question_id"]) not in cached]
    sys_prompt = build_pass1_system_prompt(taxonomy["compact_lookup_text"])

    for b_idx, batch in enumerate(_chunk(pending, PASS1_BATCH_SIZE)):
        user_prompt = format_blind_pass1_batch(batch)
        parsed, model_used, pt, ct, cached_tok, _ = call_gemini_structured(
            client=client,
            prompt=user_prompt,
            schema=BlindClassificationBatch,
            models=BLIND_CLASSIFY_MODELS,
            system_instruction=sys_prompt,
            use_search=False,
        )
        assert isinstance(parsed, BlindClassificationBatch)
        items_to_save: List[Tuple[str, Dict[str, Any]]] = []
        by_qid = {str(it.question_id).strip(): _normalize_blind_item(it, taxonomy) for it in parsed.classifications}
        for r in batch:
            qid = str(r["question_id"])
            item_dict = by_qid.get(qid, {
                "question_id": qid,
                "subject_id": "",
                "unit_id": "",
                "subtopic_id": "",
                "confidence": 0.0,
                "rationale": "MISSING_IN_MODEL_OUTPUT",
            })
            items_to_save.append((qid, item_dict))
            cached[qid] = item_dict

        ckpt.save_items(stage, items_to_save, model_used)
        ckpt.record_batch_usage(stage, f"b_{b_idx:04d}_{batch[0]['question_id']}", model_used, pt, ct, cached_tok)
        print(f"[{stage}] batch={b_idx + 1} count={len(batch)} model={model_used} pt={pt} ct={ct}", flush=True)

    return cached


def compute_track1b_metrics(
    sample_df: pd.DataFrame,
    blind_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes subject-level and unit-level residual error rates + exact 95% Wilson CI."""
    by_subject: Dict[str, Dict[str, Any]] = {}
    by_unit: Dict[str, Dict[str, Any]] = {}
    discrepancies: List[Dict[str, Any]] = []

    total_n = 0
    total_subj_err = 0
    total_unit_err = 0

    for _, row in sample_df.iterrows():
        qid = str(row["question_id"])
        cur_sid = str(row.get("subject_id", "") or "").strip()
        cur_uid = str(row.get("unit_id", "") or "").strip()
        cur_stid = str(row.get("subtopic_id", "") or "").strip()
        pred = blind_results.get(qid, {})
        pred_sid = str(pred.get("subject_id", "") or "").strip()
        pred_uid = str(pred.get("unit_id", "") or "").strip()
        pred_stid = str(pred.get("subtopic_id", "") or "").strip()

        subj_err = int(pred_sid != cur_sid)
        unit_err = int(pred_sid != cur_sid or pred_uid != cur_uid)

        total_n += 1
        total_subj_err += subj_err
        total_unit_err += unit_err

        s_entry = by_subject.setdefault(cur_sid, {"n": 0, "subject_errors": 0, "unit_errors": 0})
        s_entry["n"] += 1
        s_entry["subject_errors"] += subj_err
        s_entry["unit_errors"] += unit_err

        u_entry = by_unit.setdefault(cur_uid, {"subject_id": cur_sid, "n": 0, "unit_errors": 0})
        u_entry["n"] += 1
        u_entry["unit_errors"] += unit_err

        if subj_err or unit_err:
            discrepancies.append({
                "question_id": qid,
                "current_subject_id": cur_sid,
                "current_unit_id": cur_uid,
                "current_subtopic_id": cur_stid,
                "gemini_subject_id": pred_sid,
                "gemini_unit_id": pred_uid,
                "gemini_subtopic_id": pred_stid,
                "confidence": float(pred.get("confidence", 0.0) or 0.0),
                "rationale": pred.get("rationale", ""),
            })

    subject_table: Dict[str, Dict[str, Any]] = {}
    for sid, d in sorted(by_subject.items()):
        p_s, lo_s, hi_s = wilson_ci(d["subject_errors"], d["n"])
        p_u, lo_u, hi_u = wilson_ci(d["unit_errors"], d["n"])
        subject_table[sid] = {
            "n": d["n"],
            "subject_errors": d["subject_errors"],
            "subject_error_rate": round(p_s, 4),
            "subject_wilson_95_ci": [round(lo_s, 4), round(hi_s, 4)],
            "unit_errors": d["unit_errors"],
            "unit_error_rate": round(p_u, 4),
            "unit_wilson_95_ci": [round(lo_u, 4), round(hi_u, 4)],
        }

    unit_table: Dict[str, Dict[str, Any]] = {}
    for uid, d in sorted(by_unit.items()):
        p_u, lo_u, hi_u = wilson_ci(d["unit_errors"], d["n"])
        unit_table[uid] = {
            "subject_id": d["subject_id"],
            "n": d["n"],
            "unit_errors": d["unit_errors"],
            "unit_error_rate": round(p_u, 4),
            "unit_wilson_95_ci": [round(lo_u, 4), round(hi_u, 4)],
        }

    p_tot_s, lo_tot_s, hi_tot_s = wilson_ci(total_subj_err, total_n)
    p_tot_u, lo_tot_u, hi_tot_u = wilson_ci(total_unit_err, total_n)
    return {
        "sample_size": total_n,
        "overall_subject_errors": total_subj_err,
        "overall_subject_error_rate": round(p_tot_s, 4),
        "overall_subject_wilson_95_ci": [round(lo_tot_s, 4), round(hi_tot_s, 4)],
        "overall_unit_errors": total_unit_err,
        "overall_unit_error_rate": round(p_tot_u, 4),
        "overall_unit_wilson_95_ci": [round(lo_tot_u, 4), round(hi_tot_u, 4)],
        "by_subject": subject_table,
        "by_unit": unit_table,
        "discrepancies": discrepancies,
    }


def run_pass1_blind_classification(
    curated_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    pass0: Dict[str, Any],
    taxonomy: Dict[str, Any],
    client: Any,
    ckpt: WP39CheckpointStore,
    resume: bool = True,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Pass 1: Blind cross-model classification audit.
      - Track 1A: 100% of ai_reclassified_ids -> 3-way consensus routing.
      - Track 1B: Stratified untouched active sample (n=150, seed=42, >=18/subject).
    """
    cur_map = curated_df.set_index(curated_df["question_id"].astype(str)).to_dict(orient="index")
    base_map = baseline_df.set_index(baseline_df["question_id"].astype(str)).to_dict(orient="index")

    # Track 1A
    reclass_ids = list(pass0.get("ai_reclassified_ids", []))
    if limit and limit > 0:
        reclass_ids = reclass_ids[:limit]
    t1a_rows = [{**cur_map[qid], "question_id": qid} for qid in reclass_ids if qid in cur_map]
    t1a_pred = _run_blind_batches("pass1a", t1a_rows, taxonomy, client, ckpt, resume=resume) if t1a_rows else {}

    t1a_results: List[Dict[str, Any]] = []
    t1a_counts = {"CONFIRMED_WP37": 0, "REVERT_TO_ORIGINAL": 0, "THREE_WAY_DISPUTE": 0}
    for qid in reclass_ids:
        if qid not in cur_map or qid not in base_map:
            continue
        c = cur_map[qid]
        b = base_map[qid]
        p = t1a_pred.get(qid, {})
        orig_lbl = (str(b.get("subject_id", "")), str(b.get("unit_id", "")), str(b.get("subtopic_id", "")))
        wp37_lbl = (str(c.get("subject_id", "")), str(c.get("unit_id", "")), str(c.get("subtopic_id", "")))
        gem_lbl = (str(p.get("subject_id", "")), str(p.get("unit_id", "")), str(p.get("subtopic_id", "")))
        verdict = classify_three_way_consensus(orig_lbl, wp37_lbl, gem_lbl)
        t1a_counts[verdict] += 1
        t1a_results.append({
            "question_id": qid,
            "exam_cycle": str(c.get("exam_cycle", "")),
            "original_label": orig_lbl,
            "wp37_label": wp37_lbl,
            "gemini_label": gem_lbl,
            "verdict": verdict,
            "confidence": float(p.get("confidence", 0.0) or 0.0),
            "rationale": p.get("rationale", ""),
            "stem_preview": str(c.get("stem_en", "") or "")[:120],
        })

    # Track 1B
    excl_ids = (
        list(pass0.get("ai_reclassified_ids", []))
        + list(pass0.get("ai_key_override_ids", []))
        + list(pass0.get("ca_counterpart_ids", []))
    )
    sample_df = select_stratified_active_sample(
        curated_df,
        n_total=STRATIFIED_SAMPLE_TOTAL,
        min_per_subject=STRATIFIED_SAMPLE_MIN_PER_SUBJECT,
        seed=STRATIFIED_SAMPLE_SEED,
        exclude_ids=excl_ids,
    )
    if limit and limit > 0:
        sample_df = sample_df.head(limit).copy()

    t1b_rows = [dict(r) for _, r in sample_df.iterrows()]
    t1b_pred = _run_blind_batches("pass1b", t1b_rows, taxonomy, client, ckpt, resume=resume) if t1b_rows else {}
    t1b_metrics = compute_track1b_metrics(sample_df, t1b_pred)

    t1b_clean_ids = [
        str(r["question_id"])
        for _, r in sample_df.iterrows()
        if str(r["question_id"]) not in {str(d["question_id"]) for d in t1b_metrics["discrepancies"]}
    ]

    return {
        "track_1a": {
            "total": len(t1a_results),
            "counts": t1a_counts,
            "items": t1a_results,
        },
        "track_1b": t1b_metrics,
        "track_1b_clean_ids": t1b_clean_ids,
    }


# ---------------------------------------------------------------------------
# Pass 2: 100% Grounded Fact-Check of 72nd CA Counterparts
# ---------------------------------------------------------------------------

def build_pass2_system_prompt() -> str:
    return (
        "You are a strict 72nd BPSC Prelims (Exam Date: January 17, 2027) Current Affairs Fact-Checker.\n"
        "Use Google Search grounding to execute a 4-point audit on every CA counterpart question:\n"
        "1. Answer Verification: Is the stated correct_option factually indisputable as of late 2026?\n"
        "2. Single-Correct Distractor Check: Are the 3 distractors clearly false/distinct (no multi-correct ambiguity)?\n"
        "3. Recency / 72nd Relevance (2025-2026): Is the event/award/summit genuinely 2025-2026 relevant for Jan 2027 Prelims?\n"
        "4. Explanation & Source URL Alignment: Does the cited ca_source_url exist and support the stem, answer, and explanation?\n\n"
        "STRICT DISPOSITIONS:\n"
        "- VERIFIED_PASS: All 4 checks pass cleanly.\n"
        "- FIXED_ANSWER_OR_TEXT: Minor factual/option/answer/URL flaw that you can definitively patch with a verified http(s) URL.\n"
        "- QUARANTINE_UNVERIFIED: Unverifiable, outdated, multi-correct ambiguity, fabricated event, or missing reliable URL.\n"
        "Return structured JSON CounterpartAuditBatch."
    )


def validate_pass2_audit_item(
    item: CounterpartAuditItem,
    orig_row: Dict[str, Any],
    grounding_sources: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Enforces strict 4-point & URL gates on Pass 2 counterpart dispositions."""
    disp = str(item.disposition).upper().strip()
    url = str(item.verified_source_url or "").strip() or str(orig_row.get("ca_source_url", "") or "").strip()
    if not is_valid_http_url(url) and grounding_sources:
        for s in grounding_sources:
            cand = str(s.get("url", "") or "").strip()
            if is_valid_http_url(cand):
                url = cand
                break

    # Enforce strict downgrade if any 4-point check failed under VERIFIED_PASS
    all_4_ok = (
        bool(item.answer_verified)
        and bool(item.single_correct_verified)
        and bool(item.recency_2025_2026_verified)
        and bool(item.explanation_url_aligned)
    )
    if disp == "VERIFIED_PASS" and (not all_4_ok or not is_valid_http_url(url)):
        disp = "QUARANTINE_UNVERIFIED"

    patched_stem = str(item.patched_stem_en or "").strip() or str(orig_row.get("stem_en", "") or "").strip()
    patched_opts = {
        "A": str(item.patched_option_a or "").strip() or str(orig_row.get("option_a", "") or "").strip(),
        "B": str(item.patched_option_b or "").strip() or str(orig_row.get("option_b", "") or "").strip(),
        "C": str(item.patched_option_c or "").strip() or str(orig_row.get("option_c", "") or "").strip(),
        "D": str(item.patched_option_d or "").strip() or str(orig_row.get("option_d", "") or "").strip(),
    }
    patched_ans = str(item.patched_correct_option or "").strip().upper() or str(orig_row.get("correct_option", "") or "").strip().upper()
    patched_expl = str(item.patched_explanation_text or "").strip() or str(orig_row.get("explanation_text", "") or "").strip()

    if disp == "FIXED_ANSWER_OR_TEXT":
        dups = detect_duplicate_options(patched_opts)
        if (
            not is_valid_http_url(url)
            or patched_ans not in VALID_ABCD
            or len(patched_stem) < 15
            or any(not patched_opts[k] for k in ("A", "B", "C", "D"))
            or dups
            or not bool(item.single_correct_verified)
        ):
            disp = "QUARANTINE_UNVERIFIED"

    return {
        "question_id": str(orig_row["question_id"]),
        "disposition": disp,
        "answer_verified": bool(item.answer_verified),
        "single_correct_verified": bool(item.single_correct_verified),
        "recency_2025_2026_verified": bool(item.recency_2025_2026_verified),
        "explanation_url_aligned": bool(item.explanation_url_aligned),
        "original_stem_en": str(orig_row.get("stem_en", "") or ""),
        "original_correct_option": str(orig_row.get("correct_option", "") or ""),
        "original_source_url": str(orig_row.get("ca_source_url", "") or ""),
        "patched_stem_en": patched_stem,
        "patched_option_a": patched_opts["A"],
        "patched_option_b": patched_opts["B"],
        "patched_option_c": patched_opts["C"],
        "patched_option_d": patched_opts["D"],
        "patched_correct_option": patched_ans,
        "patched_explanation_text": patched_expl,
        "verified_source_url": url,
        "audit_notes": str(item.audit_notes or "").strip(),
    }


def run_pass2_ca_fact_check(
    curated_df: pd.DataFrame,
    client: Any,
    ckpt: WP39CheckpointStore,
    resume: bool = True,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Pass 2: 100% Google-Search-grounded fact-check of is_72nd_ca_counterpart==True rows."""
    cp_df = curated_df[curated_df["is_72nd_ca_counterpart"].astype(bool)].copy()
    if limit and limit > 0:
        cp_df = cp_df.head(limit)

    cp_rows = [dict(r) for _, r in cp_df.iterrows()]
    cached = ckpt.load_stage_items("pass2") if resume else {}
    pending = [r for r in cp_rows if str(r["question_id"]) not in cached]
    sys_prompt = build_pass2_system_prompt()

    for b_idx, batch in enumerate(_chunk(pending, PASS2_BATCH_SIZE)):
        batch_payload = [
            {
                "question_id": str(r["question_id"]),
                "replaced_question_id": str(r.get("replaced_question_id", "") or ""),
                "stem_en": str(r.get("stem_en", "") or ""),
                "option_a": str(r.get("option_a", "") or ""),
                "option_b": str(r.get("option_b", "") or ""),
                "option_c": str(r.get("option_c", "") or ""),
                "option_d": str(r.get("option_d", "") or ""),
                "correct_option": str(r.get("correct_option", "") or ""),
                "explanation_text": str(r.get("explanation_text", "") or ""),
                "ca_source_url": str(r.get("ca_source_url", "") or ""),
            }
            for r in batch
        ]
        user_prompt = (
            "Fact-check these 72nd BPSC Prelims CA counterpart questions using Google Search:\n"
            + json.dumps(batch_payload, indent=2, ensure_ascii=False)
        )
        parsed, model_used, pt, ct, cached_tok, sources = call_gemini_structured(
            client=client,
            prompt=user_prompt,
            schema=CounterpartAuditBatch,
            models=GROUNDED_SEARCH_MODELS,
            system_instruction=sys_prompt,
            use_search=True,
        )
        assert isinstance(parsed, CounterpartAuditBatch)
        by_qid = {str(a.question_id).strip(): a for a in parsed.audits}

        to_save: List[Tuple[str, Dict[str, Any]]] = []
        for r in batch:
            qid = str(r["question_id"])
            item = by_qid.get(qid)
            if item is None:
                res = validate_pass2_audit_item(
                    CounterpartAuditItem(
                        question_id=qid,
                        disposition="QUARANTINE_UNVERIFIED",
                        answer_verified=False,
                        audit_notes="MISSING_IN_MODEL_OUTPUT",
                    ),
                    r,
                    sources,
                )
            else:
                res = validate_pass2_audit_item(item, r, sources)
            to_save.append((qid, res))
            cached[qid] = res

        ckpt.save_items("pass2", to_save, model_used)
        ckpt.record_batch_usage("pass2", f"b_{b_idx:04d}_{batch[0]['question_id']}", model_used, pt, ct, cached_tok)
        print(f"[pass2] batch={b_idx + 1} count={len(batch)} model={model_used} pt={pt} ct={ct}", flush=True)

    items = [cached[str(r["question_id"])] for r in cp_rows if str(r["question_id"]) in cached]
    counts = {"VERIFIED_PASS": 0, "FIXED_ANSWER_OR_TEXT": 0, "QUARANTINE_UNVERIFIED": 0}
    for it in items:
        d = it["disposition"]
        counts[d] = counts.get(d, 0) + 1
    return {
        "total": len(items),
        "counts": counts,
        "items": items,
    }


# ---------------------------------------------------------------------------
# Pass 3: 100% Grounded Audit of ai_key_override_ids
# ---------------------------------------------------------------------------

def build_pass3_system_prompt() -> str:
    return (
        "You are a Senior BPSC Prelims Answer-Key Adjudicator.\n"
        "Compare the question stem, options A-E, the EduTeria explanation, original_answer, and wp37_answer.\n"
        "Use Google Search grounding to verify the undisputed factual/mathematical answer.\n"
        "Be strictly conservative: report high confidence (>=0.90) ONLY if the options and stem mathematically/factually "
        "prove that exact answer key beyond doubt. If the question itself has corrupted OCR options or ambiguity, "
        "lower confidence (<0.90) or report UNCLEAR.\n"
        "Return structured JSON KeyOverrideAuditBatch."
    )


def adjudicate_key_override(
    original_answer: str,
    wp37_answer: str,
    gemini_answer: str,
    confidence: float,
    proof_summary: str,
    source_url: str = "",
) -> Dict[str, Any]:
    """
    Conservative Pass 3 routing:
      - Keep wp37_answer (KEPT_WP37) ONLY if gemini_answer == wp37_answer AND confidence >= 0.90 AND proof_summary is non-empty.
      - Else REVERTED to original_answer if gemini_answer == original_answer.
      - Else HUMAN_REVIEW.
    """
    orig_a = str(original_answer or "").strip().upper()
    wp37_a = str(wp37_answer or "").strip().upper()
    gem_a = str(gemini_answer or "").strip().upper()
    conf = float(confidence or 0.0)
    proof = str(proof_summary or "").strip()

    if gem_a == wp37_a and conf >= PASS3_CONFIDENCE_THRESHOLD and bool(proof):
        disposition = "KEPT_WP37"
        final_answer = wp37_a
    elif gem_a == orig_a and orig_a in VALID_ANSWERS:
        disposition = "REVERTED"
        final_answer = orig_a
    else:
        disposition = "HUMAN_REVIEW"
        final_answer = wp37_a

    return {
        "original_answer": orig_a,
        "wp37_answer": wp37_a,
        "gemini_answer": gem_a,
        "confidence": round(conf, 4),
        "disposition": disposition,
        "final_answer": final_answer,
        "proof_summary": proof,
        "source_url": str(source_url or "").strip(),
    }


def run_pass3_key_override_audit(
    curated_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    pass0: Dict[str, Any],
    client: Any,
    ckpt: WP39CheckpointStore,
    resume: bool = True,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Pass 3: 100% Google-Search-grounded audit of ai_key_override_ids."""
    override_ids = list(pass0.get("ai_key_override_ids", []))
    if limit and limit > 0:
        override_ids = override_ids[:limit]

    cur_map = curated_df.set_index(curated_df["question_id"].astype(str)).to_dict(orient="index")
    base_map = baseline_df.set_index(baseline_df["question_id"].astype(str)).to_dict(orient="index")

    cached = ckpt.load_stage_items("pass3") if resume else {}
    pending_ids = [qid for qid in override_ids if qid not in cached and qid in cur_map and qid in base_map]
    sys_prompt = build_pass3_system_prompt()

    for b_idx, qid in enumerate(pending_ids):
        c = cur_map[qid]
        b = base_map[qid]
        orig_ans = str(b.get("correct_option", "") or "").strip().upper()
        wp37_ans = str(c.get("correct_option", "") or "").strip().upper()
        payload = {
            "question_id": qid,
            "exam_cycle": str(c.get("exam_cycle", "")),
            "stem_en": str(c.get("stem_en", "") or ""),
            "option_a": str(c.get("option_a", "") or ""),
            "option_b": str(c.get("option_b", "") or ""),
            "option_c": str(c.get("option_c", "") or ""),
            "option_d": str(c.get("option_d", "") or ""),
            "option_e": str(c.get("option_e", "") or ""),
            "eduteria_explanation": str(c.get("explanation_text", "") or ""),
            "original_answer": orig_ans,
            "wp37_answer": wp37_ans,
        }
        user_prompt = (
            "Verify the true answer key for this BPSC question:\n"
            + json.dumps(payload, indent=2, ensure_ascii=False)
        )
        parsed, model_used, pt, ct, cached_tok, sources = call_gemini_structured(
            client=client,
            prompt=user_prompt,
            schema=KeyOverrideAuditBatch,
            models=GROUNDED_SEARCH_MODELS,
            system_instruction=sys_prompt,
            use_search=True,
        )
        assert isinstance(parsed, KeyOverrideAuditBatch)
        item = next((a for a in parsed.audits if str(a.question_id).strip() == qid), None)
        if item is None and parsed.audits:
            item = parsed.audits[0]

        if item is None:
            routed = adjudicate_key_override(orig_ans, wp37_ans, "UNCLEAR", 0.0, "", "")
        else:
            src = str(item.source_url or "").strip()
            if not is_valid_http_url(src) and sources:
                src = str(sources[0].get("url", "") or "").strip()
            routed = adjudicate_key_override(
                orig_ans,
                wp37_ans,
                item.gemini_answer,
                item.confidence,
                item.proof_summary,
                src,
            )

        res = {
            "question_id": qid,
            "exam_cycle": str(c.get("exam_cycle", "")),
            "stem_preview": str(c.get("stem_en", "") or "")[:140],
            **routed,
        }
        ckpt.save_item("pass3", qid, model_used, res)
        ckpt.record_batch_usage("pass3", f"b_{b_idx:04d}_{qid}", model_used, pt, ct, cached_tok)
        cached[qid] = res
        print(f"[pass3] qid={qid} disp={res['disposition']} conf={res['confidence']} model={model_used}", flush=True)

    items = [cached[qid] for qid in override_ids if qid in cached]
    counts = {"KEPT_WP37": 0, "REVERTED": 0, "HUMAN_REVIEW": 0}
    for it in items:
        d = it["disposition"]
        counts[d] = counts.get(d, 0) + 1
    return {
        "total": len(items),
        "counts": counts,
        "items": items,
    }


# ---------------------------------------------------------------------------
# Pass 4: Reports, Human Queue CSV & --apply-fixes Parquet Update
# ---------------------------------------------------------------------------

def build_human_adjudication_queue(
    curated_df: pd.DataFrame,
    pass0: Dict[str, Any],
    pass1: Dict[str, Any],
    pass3: Dict[str, Any],
) -> pd.DataFrame:
    """Builds the unresolved-disputes DataFrame with blank human_decision column."""
    cols = [
        "question_id",
        "source_pass",
        "dispute_type",
        "exam_cycle",
        "current_subject_id",
        "current_unit_id",
        "current_subtopic_id",
        "current_answer",
        "proposed_value",
        "details",
        "stem_preview",
        "human_decision",
    ]
    cur_map = curated_df.set_index(curated_df["question_id"].astype(str)).to_dict(orient="index")
    rows: List[Dict[str, Any]] = []

    for item in pass1.get("track_1a", {}).get("items", []):
        if item.get("verdict") == "THREE_WAY_DISPUTE":
            qid = item["question_id"]
            c = cur_map.get(qid, {})
            rows.append({
                "question_id": qid,
                "source_pass": "PASS1A",
                "dispute_type": "THREE_WAY_DISPUTE",
                "exam_cycle": str(c.get("exam_cycle", "")),
                "current_subject_id": str(c.get("subject_id", "")),
                "current_unit_id": str(c.get("unit_id", "")),
                "current_subtopic_id": str(c.get("subtopic_id", "")),
                "current_answer": str(c.get("correct_option", "")),
                "proposed_value": f"ORIG={item['original_label']} | GEMINI={item['gemini_label']}",
                "details": item.get("rationale", ""),
                "stem_preview": str(c.get("stem_en", "") or "")[:120],
                "human_decision": "",
            })

    for item in pass3.get("items", []):
        if item.get("disposition") == "HUMAN_REVIEW":
            qid = item["question_id"]
            c = cur_map.get(qid, {})
            rows.append({
                "question_id": qid,
                "source_pass": "PASS3",
                "dispute_type": "KEY_OVERRIDE_HUMAN_REVIEW",
                "exam_cycle": str(c.get("exam_cycle", "")),
                "current_subject_id": str(c.get("subject_id", "")),
                "current_unit_id": str(c.get("unit_id", "")),
                "current_subtopic_id": str(c.get("subtopic_id", "")),
                "current_answer": str(c.get("correct_option", "")),
                "proposed_value": f"ORIG={item['original_answer']} | GEMINI={item['gemini_answer']} (conf={item['confidence']})",
                "details": item.get("proof_summary", ""),
                "stem_preview": str(c.get("stem_en", "") or "")[:120],
                "human_decision": "",
            })

    for item in pass0.get("answer_contradictions", []):
        qid = item["question_id"]
        c = cur_map.get(qid, {})
        rows.append({
            "question_id": qid,
            "source_pass": "PASS0",
            "dispute_type": "ANSWER_EXPLANATION_CONTRADICTION",
            "exam_cycle": str(c.get("exam_cycle", "")),
            "current_subject_id": str(c.get("subject_id", "")),
            "current_unit_id": str(c.get("unit_id", "")),
            "current_subtopic_id": str(c.get("subtopic_id", "")),
            "current_answer": item.get("correct_option", ""),
            "proposed_value": f"EXPLANATION_STATES={item.get('stated_option', '')}",
            "details": item.get("matched_phrase", ""),
            "stem_preview": item.get("stem_preview", ""),
            "human_decision": "",
        })

    return pd.DataFrame(rows, columns=cols)


def apply_wp39_fixes_to_df(
    curated_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    pass0: Dict[str, Any],
    pass1: Dict[str, Any],
    pass2: Dict[str, Any],
    pass3: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Applies deterministic & Gemini-verified fixes to a copy of curated_df and stamps
    wp39_verified_status in {'VERIFIED_PASS', 'VERIFIED_FIXED', 'UNTOUCHED_CLEAN'}.
    """
    df = curated_df.copy()
    base_map = baseline_df.set_index(baseline_df["question_id"].astype(str)).to_dict(orient="index")
    qid_to_idx = {str(qid): idx for idx, qid in enumerate(df["question_id"].astype(str))}

    statuses: Dict[str, str] = {}
    counts = {
        "hierarchy_fixed": 0,
        "reclassified_reverted": 0,
        "key_overrides_reverted": 0,
        "ca_counterparts_fixed": 0,
        "ca_counterparts_quarantined": 0,
    }

    # 1. Pass 0 hierarchy mismatches
    for hm in pass0.get("hierarchy_mismatches", []):
        qid = str(hm["question_id"])
        fix = hm.get("suggested_fix")
        if fix and qid in qid_to_idx:
            idx = qid_to_idx[qid]
            df.at[idx, "subject_id"] = fix["subject_id"]
            df.at[idx, "unit_id"] = fix["unit_id"]
            df.at[idx, "subtopic_id"] = fix["subtopic_id"]
            df.at[idx, "qa_patched"] = True
            statuses[qid] = "VERIFIED_FIXED"
            counts["hierarchy_fixed"] += 1

    # 2. Pass 1A reclassifications
    for item in pass1.get("track_1a", {}).get("items", []):
        qid = str(item["question_id"])
        if qid not in qid_to_idx:
            continue
        idx = qid_to_idx[qid]
        verdict = item.get("verdict")
        if verdict == "CONFIRMED_WP37":
            statuses.setdefault(qid, "VERIFIED_PASS")
        elif verdict == "REVERT_TO_ORIGINAL" and qid in base_map:
            b = base_map[qid]
            df.at[idx, "subject_id"] = str(b.get("subject_id", "") or "")
            df.at[idx, "unit_id"] = str(b.get("unit_id", "") or "")
            df.at[idx, "subtopic_id"] = str(b.get("subtopic_id", "") or "")
            df.at[idx, "qa_patched"] = True
            statuses[qid] = "VERIFIED_FIXED"
            counts["reclassified_reverted"] += 1

    # 3. Pass 1B audited sample
    disc_qids = {str(d["question_id"]) for d in pass1.get("track_1b", {}).get("discrepancies", [])}
    for qid in pass1.get("track_1b_clean_ids", []):
        if str(qid) not in disc_qids:
            statuses.setdefault(str(qid), "VERIFIED_PASS")

    # 4. Pass 2 CA counterparts
    for item in pass2.get("items", []):
        qid = str(item["question_id"])
        if qid not in qid_to_idx:
            continue
        idx = qid_to_idx[qid]
        disp = item["disposition"]
        if disp == "VERIFIED_PASS":
            if item.get("verified_source_url"):
                df.at[idx, "ca_source_url"] = item["verified_source_url"]
            df.at[idx, "verified_as_of"] = "2026-12"
            statuses[qid] = "VERIFIED_PASS"
        elif disp == "FIXED_ANSWER_OR_TEXT":
            df.at[idx, "stem_en"] = item["patched_stem_en"]
            df.at[idx, "option_a"] = item["patched_option_a"]
            df.at[idx, "option_b"] = item["patched_option_b"]
            df.at[idx, "option_c"] = item["patched_option_c"]
            df.at[idx, "option_d"] = item["patched_option_d"]
            df.at[idx, "correct_option"] = item["patched_correct_option"]
            df.at[idx, "explanation_text"] = item["patched_explanation_text"]
            df.at[idx, "ca_source_url"] = item["verified_source_url"]
            df.at[idx, "qa_patched"] = True
            df.at[idx, "verified_as_of"] = "2026-12"
            statuses[qid] = "VERIFIED_FIXED"
            counts["ca_counterparts_fixed"] += 1
        elif disp == "QUARANTINE_UNVERIFIED":
            df.at[idx, "is_active_practice"] = False
            df.at[idx, "qa_disposition"] = "QUARANTINE"
            df.at[idx, "qa_patched"] = True
            statuses[qid] = "VERIFIED_FIXED"
            counts["ca_counterparts_quarantined"] += 1

    # 5. Pass 3 key overrides
    for item in pass3.get("items", []):
        qid = str(item["question_id"])
        if qid not in qid_to_idx:
            continue
        idx = qid_to_idx[qid]
        disp = item["disposition"]
        if disp == "KEPT_WP37":
            statuses.setdefault(qid, "VERIFIED_PASS")
        elif disp == "REVERTED":
            df.at[idx, "correct_option"] = item["original_answer"]
            df.at[idx, "qa_patched"] = True
            statuses[qid] = "VERIFIED_FIXED"
            counts["key_overrides_reverted"] += 1

    df["wp39_verified_status"] = [
        statuses.get(str(qid), "UNTOUCHED_CLEAN")
        for qid in df["question_id"].astype(str)
    ]
    return df, counts


def render_summary_markdown(report: Dict[str, Any]) -> str:
    """Formats Pass 0..4 verification metrics into outputs/wp39_verification_summary.md."""
    p0 = report["pass0"]
    p1a = report["pass1"]["track_1a"]
    p1b = report["pass1"]["track_1b"]
    p2 = report["pass2"]
    p3 = report["pass3"]

    lines: List[str] = [
        "# ExamForge WP39 Curated Bank Verification Report",
        f"- Generated: `{report['generated_at']}`",
        f"- Curated Rows: **{p0['curated_total']}** (Baseline: **{p0['baseline_total']}**, Active: **{p0['active_count']}**, Inactive: **{p0['inactive_count']}**)",
        f"- Applied Fixes to Parquet: `{report['apply_fixes']}`",
        "",
        "## Pass 0: Deterministic Integrity & Diff Audit",
        f"- AI Reclassified IDs: **{len(p0['ai_reclassified_ids'])}** | AI Key Override IDs: **{len(p0['ai_key_override_ids'])}**",
        f"- 72nd CA Counterparts: **{len(p0['ca_counterpart_ids'])}** | Quarantined: **{len(p0['quarantine_ids'])}** | CA Eliminated Obsolete: **{len(p0['ca_eliminated_obsolete_ids'])}**",
        f"- Hierarchy Mismatches: **{len(p0['hierarchy_mismatches'])}** | Answer-Explanation Contradictions: **{len(p0['answer_contradictions'])}**",
        f"- Stale CA Leaks (active): **{len(p0['stale_ca_leaks'])}** | Duplicate Options: **{len(p0['duplicate_options'])}** | Empty Explanations: **{len(p0['empty_explanations'])}** | Malformed Counterpart URLs: **{len(p0['malformed_counterpart_urls'])}**",
        "",
        "## Pass 1A: Reclassified Rows 3-Way Consensus",
        f"- Audited: **{p1a['total']}** | CONFIRMED_WP37: **{p1a['counts']['CONFIRMED_WP37']}** | REVERT_TO_ORIGINAL: **{p1a['counts']['REVERT_TO_ORIGINAL']}** | THREE_WAY_DISPUTE: **{p1a['counts']['THREE_WAY_DISPUTE']}**",
        "",
        "## Pass 1B: Stratified Untouched Active Sample & 95% Wilson CI",
        f"- Sample Size: **{p1b['sample_size']}**",
        f"- Overall Subject Residual Error: **{p1b['overall_subject_error_rate']:.2%}** (95% CI: `[{p1b['overall_subject_wilson_95_ci'][0]:.2%}, {p1b['overall_subject_wilson_95_ci'][1]:.2%}]`)",
        f"- Overall Unit Residual Error: **{p1b['overall_unit_error_rate']:.2%}** (95% CI: `[{p1b['overall_unit_wilson_95_ci'][0]:.2%}, {p1b['overall_unit_wilson_95_ci'][1]:.2%}]`)",
        "",
        "| Subject | n | Subj Err | Subj Rate | Subj 95% Wilson CI | Unit Err | Unit Rate | Unit 95% Wilson CI |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for sid, s in p1b.get("by_subject", {}).items():
        s_ci = f"[{s['subject_wilson_95_ci'][0]:.2%}, {s['subject_wilson_95_ci'][1]:.2%}]"
        u_ci = f"[{s['unit_wilson_95_ci'][0]:.2%}, {s['unit_wilson_95_ci'][1]:.2%}]"
        lines.append(
            f"| {sid} | {s['n']} | {s['subject_errors']} | {s['subject_error_rate']:.2%} | {s_ci} | "
            f"{s['unit_errors']} | {s['unit_error_rate']:.2%} | {u_ci} |"
        )

    lines.extend([
        "",
        "## Pass 2: 72nd BPSC CA Counterpart Fact-Check",
        f"- Audited: **{p2['total']}** | VERIFIED_PASS: **{p2['counts']['VERIFIED_PASS']}** | FIXED_ANSWER_OR_TEXT: **{p2['counts']['FIXED_ANSWER_OR_TEXT']}** | QUARANTINE_UNVERIFIED: **{p2['counts']['QUARANTINE_UNVERIFIED']}**",
        "",
        "| Question ID | Disposition | 4-Pt Checks (Ans/Single/Rec/URL) | Source URL | Notes |",
        "| --- | --- | --- | --- | --- |",
    ])
    for it in p2.get("items", []):
        pts = f"{it['answer_verified']}/{it['single_correct_verified']}/{it['recency_2025_2026_verified']}/{it['explanation_url_aligned']}"
        lines.append(
            f"| `{it['question_id']}` | `{it['disposition']}` | {pts} | {it['verified_source_url']} | {it['audit_notes']} |"
        )

    fixed_cps = [it for it in p2.get("items", []) if it["disposition"] != "VERIFIED_PASS"]
    if fixed_cps:
        lines.extend(["", "### Pass 2 Side-by-Side Diffs"])
        for it in fixed_cps:
            lines.append(
                f"- **`{it['question_id']}`** (`{it['disposition']}`): "
                f"Original (`{it['original_correct_option']}`): {it['original_stem_en'][:100]} -> "
                f"Updated (`{it['patched_correct_option']}`): {it['patched_stem_en'][:100]}"
            )

    lines.extend([
        "",
        "## Pass 3: Key Override Grounded Audit",
        f"- Audited: **{p3['total']}** | KEPT_WP37: **{p3['counts']['KEPT_WP37']}** | REVERTED: **{p3['counts']['REVERTED']}** | HUMAN_REVIEW: **{p3['counts']['HUMAN_REVIEW']}**",
        "",
        "| Question ID | Original | WP37 | Gemini | Confidence | Disposition | Proof Summary |",
        "| --- | :---: | :---: | :---: | ---: | --- | --- |",
    ])
    for it in p3.get("items", []):
        lines.append(
            f"| `{it['question_id']}` | {it['original_answer']} | {it['wp37_answer']} | {it['gemini_answer']} | "
            f"{it['confidence']:.2f} | `{it['disposition']}` | {it['proof_summary'][:120]} |"
        )

    lines.extend([
        "",
        f"## Human Adjudication Queue",
        f"- Unresolved disputes written to CSV: **{report['human_queue_count']}**",
    ])
    return "\n".join(lines) + "\n"


def run_pass4_reports_and_apply(
    curated_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    pass0: Dict[str, Any],
    pass1: Dict[str, Any],
    pass2: Dict[str, Any],
    pass3: Dict[str, Any],
    ckpt: Optional[WP39CheckpointStore] = None,
    apply_fixes: bool = False,
    parquet_path: Path = DEFAULT_CURATED_PARQUET,
    report_json_path: Path = DEFAULT_REPORT_JSON,
    summary_md_path: Path = DEFAULT_SUMMARY_MD,
    human_queue_csv_path: Path = DEFAULT_HUMAN_QUEUE_CSV,
) -> Dict[str, Any]:
    """Pass 4: Writes JSON/MD reports, human adjudication CSV, and optionally updates parquet."""
    queue_df = build_human_adjudication_queue(curated_df, pass0, pass1, pass3)
    human_queue_csv_path.parent.mkdir(parents=True, exist_ok=True)
    queue_df.to_csv(human_queue_csv_path, index=False)

    apply_counts: Dict[str, int] = {}
    wp39_status_counts: Dict[str, int] = {}
    if apply_fixes:
        updated_df, apply_counts = apply_wp39_fixes_to_df(
            curated_df, baseline_df, pass0, pass1, pass2, pass3
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        updated_df.to_parquet(parquet_path, index=False)
        wp39_status_counts = {
            str(k): int(v)
            for k, v in updated_df["wp39_verified_status"].value_counts().to_dict().items()
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "apply_fixes": bool(apply_fixes),
        "apply_counts": apply_counts,
        "wp39_status_counts": wp39_status_counts,
        "human_queue_count": int(len(queue_df)),
        "gemini_usage": ckpt.usage_summary() if ckpt is not None else {},
        "pass0": pass0,
        "pass1": pass1,
        "pass2": pass2,
        "pass3": pass3,
    }

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_md_path.parent.mkdir(parents=True, exist_ok=True)
    summary_md_path.write_text(render_summary_markdown(report), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Dry-Run Estimator & CLI
# ---------------------------------------------------------------------------

def estimate_dry_run_plan(
    curated_df: pd.DataFrame,
    pass0: Dict[str, Any],
    ckpt: Optional[WP39CheckpointStore] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Computes exact item counts, batch counts, and Gemini call estimates without network calls."""
    reclass_ids = list(pass0["ai_reclassified_ids"])
    excl = (
        list(pass0["ai_reclassified_ids"])
        + list(pass0["ai_key_override_ids"])
        + list(pass0["ca_counterpart_ids"])
    )
    sample_df = select_stratified_active_sample(
        curated_df,
        n_total=STRATIFIED_SAMPLE_TOTAL,
        min_per_subject=STRATIFIED_SAMPLE_MIN_PER_SUBJECT,
        seed=STRATIFIED_SAMPLE_SEED,
        exclude_ids=excl,
    )
    cp_ids = list(pass0["ca_counterpart_ids"])
    ov_ids = list(pass0["ai_key_override_ids"])

    if limit and limit > 0:
        reclass_ids = reclass_ids[:limit]
        sample_df = sample_df.head(limit)
        cp_ids = cp_ids[:limit]
        ov_ids = ov_ids[:limit]

    t1b_ids = sample_df["question_id"].astype(str).tolist()
    done_1a = set(ckpt.load_stage_items("pass1a").keys()) if ckpt else set()
    done_1b = set(ckpt.load_stage_items("pass1b").keys()) if ckpt else set()
    done_2 = set(ckpt.load_stage_items("pass2").keys()) if ckpt else set()
    done_3 = set(ckpt.load_stage_items("pass3").keys()) if ckpt else set()

    rem_1a = len([q for q in reclass_ids if q not in done_1a])
    rem_1b = len([q for q in t1b_ids if q not in done_1b])
    rem_2 = len([q for q in cp_ids if q not in done_2])
    rem_3 = len([q for q in ov_ids if q not in done_3])

    calls_1a = math.ceil(rem_1a / PASS1_BATCH_SIZE) if rem_1a else 0
    calls_1b = math.ceil(rem_1b / PASS1_BATCH_SIZE) if rem_1b else 0
    calls_2 = math.ceil(rem_2 / PASS2_BATCH_SIZE) if rem_2 else 0
    calls_3 = rem_3

    return {
        "curated_total": pass0["curated_total"],
        "baseline_total": pass0["baseline_total"],
        "active_count": pass0["active_count"],
        "pass0_hierarchy_mismatches": len(pass0["hierarchy_mismatches"]),
        "pass0_answer_contradictions": len(pass0["answer_contradictions"]),
        "pass0_stale_ca_leaks": len(pass0["stale_ca_leaks"]),
        "pass0_duplicate_options": len(pass0["duplicate_options"]),
        "pass0_empty_explanations": len(pass0["empty_explanations"]),
        "pass0_malformed_counterpart_urls": len(pass0["malformed_counterpart_urls"]),
        "track1a_items": len(reclass_ids),
        "track1a_remaining": rem_1a,
        "track1a_est_calls": calls_1a,
        "track1b_items": len(t1b_ids),
        "track1b_subject_counts": sample_df["subject_id"].value_counts().to_dict() if not sample_df.empty else {},
        "track1b_remaining": rem_1b,
        "track1b_est_calls": calls_1b,
        "pass2_items": len(cp_ids),
        "pass2_remaining": rem_2,
        "pass2_est_calls": calls_2,
        "pass3_items": len(ov_ids),
        "pass3_remaining": rem_3,
        "pass3_est_calls": calls_3,
        "total_estimated_gemini_calls": calls_1a + calls_1b + calls_2 + calls_3,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="WP39: Offline Resumable Gemini Verification Audit of practice_bank_curated.parquet"
    )
    parser.add_argument("--pass", dest="run_pass", choices=["all", "0", "1", "2", "3", "4"], default="all")
    parser.add_argument("--dry-run", action="store_true", help="Estimate item & Gemini call counts without API calls.")
    parser.add_argument("--apply-fixes", action="store_true", help="Update practice_bank_curated.parquet during Pass 4.")
    parser.add_argument("--limit", type=int, default=0, help="Optional per-track item cap for smoke testing.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing SQLite checkpoint items.")
    args = parser.parse_args(argv)

    if not DEFAULT_CURATED_PARQUET.exists():
        print(f"ERROR: Curated parquet not found: {DEFAULT_CURATED_PARQUET}", file=sys.stderr)
        return 1

    curated_df = pd.read_parquet(DEFAULT_CURATED_PARQUET)
    baseline_df = load_baseline_bank(REPO_ROOT)
    taxonomy = load_taxonomy_lookup(REPO_ROOT)
    pass0 = run_pass0_audit(curated_df, baseline_df, taxonomy)

    resume = not args.no_resume
    limit = args.limit if args.limit > 0 else None

    if args.dry_run:
        dry_ckpt = WP39CheckpointStore(DEFAULT_CHECKPOINT_DB) if (resume and DEFAULT_CHECKPOINT_DB.exists()) else None
        plan = estimate_dry_run_plan(curated_df, pass0, ckpt=dry_ckpt, limit=limit)
        print(json.dumps(plan, indent=2))
        return 0

    ckpt = WP39CheckpointStore(DEFAULT_CHECKPOINT_DB)

    if args.run_pass == "0":
        print(json.dumps({k: v for k, v in pass0.items() if k != "stale_ca_leaks"}, indent=2))
        return 0

    need_gemini = args.run_pass in {"all", "1", "2", "3"}
    client = None
    if need_gemini:
        api_key = resolve_gemini_api_key(REPO_ROOT)
        if not api_key:
            print("ERROR: GEMINI_API_KEY not found in environment or .streamlit/secrets.toml.", file=sys.stderr)
            return 1
        client = create_genai_client(api_key)

    pass1_res: Dict[str, Any] = {
        "track_1a": {"total": 0, "counts": {"CONFIRMED_WP37": 0, "REVERT_TO_ORIGINAL": 0, "THREE_WAY_DISPUTE": 0}, "items": []},
        "track_1b": {
            "sample_size": 0,
            "overall_subject_errors": 0,
            "overall_subject_error_rate": 0.0,
            "overall_subject_wilson_95_ci": [0.0, 0.0],
            "overall_unit_errors": 0,
            "overall_unit_error_rate": 0.0,
            "overall_unit_wilson_95_ci": [0.0, 0.0],
            "by_subject": {},
            "by_unit": {},
            "discrepancies": [],
        },
    }
    pass2_res: Dict[str, Any] = {
        "total": 0,
        "counts": {"VERIFIED_PASS": 0, "FIXED_ANSWER_OR_TEXT": 0, "QUARANTINE_UNVERIFIED": 0},
        "items": [],
    }
    pass3_res: Dict[str, Any] = {
        "total": 0,
        "counts": {"KEPT_WP37": 0, "REVERTED": 0, "HUMAN_REVIEW": 0},
        "items": [],
    }

    if args.run_pass in {"all", "1"}:
        pass1_res = run_pass1_blind_classification(
            curated_df, baseline_df, pass0, taxonomy, client, ckpt, resume=resume, limit=limit
        )
    elif args.run_pass == "4":
        # Reconstruct Pass 1 from checkpoint if available
        cur_map = curated_df.set_index(curated_df["question_id"].astype(str)).to_dict(orient="index")
        base_map = baseline_df.set_index(baseline_df["question_id"].astype(str)).to_dict(orient="index")
        t1a_cached = ckpt.load_stage_items("pass1a")
        if t1a_cached:
            t1a_items: List[Dict[str, Any]] = []
            t1a_counts = {"CONFIRMED_WP37": 0, "REVERT_TO_ORIGINAL": 0, "THREE_WAY_DISPUTE": 0}
            for qid in pass0.get("ai_reclassified_ids", []):
                if qid in t1a_cached and qid in cur_map and qid in base_map:
                    c, b, p = cur_map[qid], base_map[qid], t1a_cached[qid]
                    orig_lbl = (str(b.get("subject_id", "")), str(b.get("unit_id", "")), str(b.get("subtopic_id", "")))
                    wp37_lbl = (str(c.get("subject_id", "")), str(c.get("unit_id", "")), str(c.get("subtopic_id", "")))
                    gem_lbl = (str(p.get("subject_id", "")), str(p.get("unit_id", "")), str(p.get("subtopic_id", "")))
                    verdict = classify_three_way_consensus(orig_lbl, wp37_lbl, gem_lbl)
                    t1a_counts[verdict] += 1
                    t1a_items.append({
                        "question_id": qid,
                        "exam_cycle": str(c.get("exam_cycle", "")),
                        "original_label": orig_lbl,
                        "wp37_label": wp37_lbl,
                        "gemini_label": gem_lbl,
                        "verdict": verdict,
                        "confidence": float(p.get("confidence", 0.0) or 0.0),
                        "rationale": p.get("rationale", ""),
                        "stem_preview": str(c.get("stem_en", "") or "")[:120],
                    })
            pass1_res["track_1a"] = {"total": len(t1a_items), "counts": t1a_counts, "items": t1a_items}

        excl_ids = (
            list(pass0.get("ai_reclassified_ids", []))
            + list(pass0.get("ai_key_override_ids", []))
            + list(pass0.get("ca_counterpart_ids", []))
        )
        sample_df = select_stratified_active_sample(
            curated_df,
            n_total=STRATIFIED_SAMPLE_TOTAL,
            min_per_subject=STRATIFIED_SAMPLE_MIN_PER_SUBJECT,
            seed=STRATIFIED_SAMPLE_SEED,
            exclude_ids=excl_ids,
        )
        t1b_cached = ckpt.load_stage_items("pass1b")
        if t1b_cached:
            sampled_present = sample_df[sample_df["question_id"].astype(str).isin(t1b_cached.keys())]
            pass1_res["track_1b"] = compute_track1b_metrics(sampled_present, t1b_cached)
            disc_qids = {str(d["question_id"]) for d in pass1_res["track_1b"].get("discrepancies", [])}
            pass1_res["track_1b_clean_ids"] = [
                str(q) for q in sampled_present["question_id"].astype(str) if str(q) not in disc_qids
            ]

    if args.run_pass in {"all", "2"}:
        pass2_res = run_pass2_ca_fact_check(curated_df, client, ckpt, resume=resume, limit=limit)
    elif args.run_pass == "4":
        p2_cached = ckpt.load_stage_items("pass2")
        if p2_cached:
            items = list(p2_cached.values())
            counts = {"VERIFIED_PASS": 0, "FIXED_ANSWER_OR_TEXT": 0, "QUARANTINE_UNVERIFIED": 0}
            for it in items:
                counts[it["disposition"]] = counts.get(it["disposition"], 0) + 1
            pass2_res = {"total": len(items), "counts": counts, "items": items}

    if args.run_pass in {"all", "3"}:
        pass3_res = run_pass3_key_override_audit(
            curated_df, baseline_df, pass0, client, ckpt, resume=resume, limit=limit
        )
    elif args.run_pass == "4":
        p3_cached = ckpt.load_stage_items("pass3")
        if p3_cached:
            items = list(p3_cached.values())
            counts = {"KEPT_WP37": 0, "REVERTED": 0, "HUMAN_REVIEW": 0}
            for it in items:
                counts[it["disposition"]] = counts.get(it["disposition"], 0) + 1
            pass3_res = {"total": len(items), "counts": counts, "items": items}

    if args.run_pass in {"all", "4"}:
        # Track clean Pass 1B IDs so apply_wp39_fixes_to_df can stamp VERIFIED_PASS on them
        if "track_1b_clean_ids" not in pass1_res:
            t1b_cached = ckpt.load_stage_items("pass1b")
            disc_qids = {str(d["question_id"]) for d in pass1_res["track_1b"].get("discrepancies", [])}
            pass1_res["track_1b_clean_ids"] = [q for q in t1b_cached.keys() if q not in disc_qids]

        rep = run_pass4_reports_and_apply(
            curated_df=curated_df,
            baseline_df=baseline_df,
            pass0=pass0,
            pass1=pass1_res,
            pass2=pass2_res,
            pass3=pass3_res,
            ckpt=ckpt,
            apply_fixes=bool(args.apply_fixes),
            parquet_path=DEFAULT_CURATED_PARQUET,
            report_json_path=DEFAULT_REPORT_JSON,
            summary_md_path=DEFAULT_SUMMARY_MD,
            human_queue_csv_path=DEFAULT_HUMAN_QUEUE_CSV,
        )
        print(
            json.dumps(
                {
                    "apply_fixes": rep["apply_fixes"],
                    "apply_counts": rep["apply_counts"],
                    "wp39_status_counts": rep["wp39_status_counts"],
                    "human_queue_count": rep["human_queue_count"],
                    "track_1a": rep["pass1"]["track_1a"]["counts"],
                    "track_1b_subject_err": rep["pass1"]["track_1b"]["overall_subject_error_rate"],
                    "track_1b_unit_err": rep["pass1"]["track_1b"]["overall_unit_error_rate"],
                    "pass2": rep["pass2"]["counts"],
                    "pass3": rep["pass3"]["counts"],
                },
                indent=2,
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
