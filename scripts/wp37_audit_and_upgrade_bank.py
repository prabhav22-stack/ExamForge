"""
scripts/wp37_audit_and_upgrade_bank.py
WP37: Full PYQ Bank QA Audit, Current Affairs 72nd BPSC Counterpart Upgrade &
Token-Optimal Resumable Groq Pipeline.

Offline CLI only. Never imported by core/ or app.py.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.practice.attempt_store import is_substantive_option_e
from core.practice.question_bank import load_unified_question_bank

# Current free-tier production Groq models (Dec 2026)
PASS1_PRIMARY_MODEL = "openai/gpt-oss-20b"
PASS1_FALLBACK_MODEL = "qwen/qwen3.8-27b"
PASS2_MODEL = "openai/gpt-oss-120b"
GEMINI_STAGE1A_MODEL = "gemini-3.5-flash-lite"
GEMINI_STAGE1B_MODEL = "gemini-3.8-flash"
GEMINI_STAGE2B_MODEL = "gemini-3.8-flash"

TPM_LIMIT = 8000
TPD_LIMIT = 200000
SAFE_TPM_BUFFER = 1600
BATCH_SIZE_SCREEN = 15
BATCH_SIZE_ADJUDICATE = 8
BATCH_SIZE_CA_SYNTH = 2

DEFAULT_CHECKPOINT_DB = REPO_ROOT / "data" / "personal" / "wp37_groq_checkpoint.sqlite"
DEFAULT_PASS0_OUT = REPO_ROOT / "outputs" / "wp37_pass0_deterministic_audit.json"
DEFAULT_CURATED_PARQUET = REPO_ROOT / "data" / "processed" / "practice_bank_curated.parquet"
DEFAULT_REPORT_JSON = REPO_ROOT / "data" / "processed" / "wp37_audit_report.json"
DEFAULT_SUMMARY_MD = REPO_ROOT / "outputs" / "wp37_audit_summary.md"
DEFAULT_SPOTCHECK_MD = REPO_ROOT / "outputs" / "wp37_spotcheck_25.md"

MOJIBAKE_MAP: Dict[str, str] = {
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€”": "—",
    "â€“": "–",
    "â€¦": "...",
    "Â°": "°",
    "Â ": " ",
    "\u00a0": " ",
}

CA_TEMPORAL_RE = re.compile(
    r"\b(?:201[89]|202[0-4])\b|\brecently\b|\bcurrent(?:ly)?\b|\bbudget\s+20\d{2}\b|"
    r"\beconomic\s+survey\b|\bnobel\s+prize\s+20\d{2}\b|\bpadma\b|\bindex\s+20\d{2}\b",
    re.IGNORECASE,
)


def _read_secret(key_name: str, root_dir: Path = REPO_ROOT) -> str:
    val = os.environ.get(key_name, "").strip()
    if val:
        return val
    sec_path = root_dir / ".streamlit" / "secrets.toml"
    if sec_path.exists() and tomllib is not None:
        try:
            data = tomllib.loads(sec_path.read_text(encoding="utf-8"))
            v = str(data.get(key_name, "")).strip()
            if v:
                return v
        except Exception:
            pass
    return ""


def resolve_groq_api_key(root_dir: Path = REPO_ROOT) -> str:
    return _read_secret("GROQ_API_KEY", root_dir)


def resolve_gemini_api_key(root_dir: Path = REPO_ROOT) -> str:
    return _read_secret("GEMINI_API_KEY", root_dir)


def load_taxonomy_lookup(root_dir: Path = REPO_ROOT) -> Dict[str, Any]:
    reg = root_dir / "data" / "registry"
    subj_df = pd.read_csv(reg / "subject_registry.csv")
    unit_df = pd.read_csv(reg / "unit_registry.csv")
    sub_df = pd.read_csv(reg / "subtopic_registry.csv")

    valid_subjects = set(subj_df["subject_id"].astype(str))
    valid_units = set(unit_df["unit_id"].astype(str))
    valid_subtopics = set(sub_df["subtopic_id"].astype(str))
    unit_to_subject = dict(zip(unit_df["unit_id"].astype(str), unit_df["subject_id"].astype(str)))
    subtopic_to_unit = dict(zip(sub_df["subtopic_id"].astype(str), sub_df["unit_id"].astype(str)))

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
        "compact_lookup_text": "\n".join(lines),
    }


def sanitize_text_formatting(text: str) -> Tuple[str, List[str]]:
    """Fixes Mojibake, stray HTML tags, broken newlines, and collapsed whitespace."""
    fixes: List[str] = []
    s = str(text or "")
    orig = s

    for bad, good in MOJIBAKE_MAP.items():
        if bad in s:
            s = s.replace(bad, good)
            if "MOJIBAKE_FIXED" not in fixes:
                fixes.append("MOJIBAKE_FIXED")

    if "<" in s and ">" in s and re.search(r"</?[a-zA-Z][^>]*>", s):
        s = re.sub(r"<br\s*/?>", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"</?(?:p|div|span|b|strong|i|em|u|sup|sub)[^>]*>", " ", s, flags=re.IGNORECASE)
        fixes.append("HTML_TAG_STRIPPED")

    unescaped = html.unescape(s)
    if unescaped != s:
        s = unescaped
        fixes.append("HTML_ENTITY_UNESCAPED")

    if "\r" in s or "\n" in s or "\t" in s:
        s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r" {2,}", " ", s).strip()
    if s != orig and not fixes:
        fixes.append("WHITESPACE_NORMALIZED")
    return s, fixes


def strip_duplicate_option_prefix(opt_text: str, opt_letter: str) -> Tuple[str, bool]:
    """Strips duplicated option label prefixes like 'A. Foo', '(a) Foo', 'A) A. Foo'."""
    s = str(opt_text or "").strip()
    if not s:
        return "", False
    pat = re.compile(rf"^(?:\(?{opt_letter}\)?[.)\]:\-]\s*)+", re.IGNORECASE)
    cleaned = pat.sub("", s).strip()
    return cleaned, (cleaned != s)


def strip_leaked_option_a(stem: str, opt_a: str) -> Tuple[str, bool]:
    s = re.sub(r" {2,}", " ", str(stem or "").strip())
    oa = re.sub(r" {2,}", " ", str(opt_a or "").strip())
    if not s or len(oa) < 4:
        return s, False
    pat = re.compile(r"(?:(?<=[?.:])|\s+)" + re.escape(oa) + r"\s*$")
    cleaned = pat.sub("", s).strip()
    cleaned = re.sub(r" {2,}", " ", cleaned)
    return cleaned, (cleaned != s)


def _cycle_num(cyc: Any) -> int:
    m = re.search(r"(\d+)", str(cyc or ""))
    return int(m.group(1)) if m else 0


def run_pass0_deterministic_audit(
    bank_df: pd.DataFrame,
    taxonomy: Dict[str, Any],
    out_path: Optional[Path] = DEFAULT_PASS0_OUT,
) -> Dict[str, Any]:
    """Pass 0: Zero-token deterministic sanitizer, structural validator, and CA pre-tagger."""
    records: List[Dict[str, Any]] = []
    stem_seen: Dict[str, List[str]] = {}
    auto_fixed_count = 0
    flagged_count = 0
    ca_candidates: List[str] = []

    for _, row in bank_df.iterrows():
        qid = str(row["question_id"])
        cyc = str(row.get("exam_cycle", ""))
        is_pre = bool(row.get("is_pre_66th", False))
        sid = str(row.get("subject_id", "")).strip()
        uid = str(row.get("unit_id", "")).strip()
        stid = str(row.get("subtopic_id", "")).strip()
        ans = str(row.get("correct_option", "")).strip().upper()

        fixes_applied: List[str] = []
        flags: List[str] = []

        stem_clean, stem_fx = sanitize_text_formatting(str(row.get("stem_en", "")))
        fixes_applied.extend(stem_fx)

        clean_opts: Dict[str, str] = {}
        for letter in ("A", "B", "C", "D", "E"):
            raw_o = str(row.get(f"option_{letter.lower()}", "") or "")
            o_s, o_fx = sanitize_text_formatting(raw_o)
            if letter in ("A", "B", "C", "D"):
                o_s, pfx_stripped = strip_duplicate_option_prefix(o_s, letter)
                if pfx_stripped:
                    fixes_applied.append(f"OPT_{letter}_DUP_PREFIX")
            if o_fx:
                fixes_applied.extend(f"OPT_{letter}_{x}" for x in o_fx)
            clean_opts[letter] = o_s

        stem_clean, leaked_a = strip_leaked_option_a(stem_clean, clean_opts["A"])
        if leaked_a:
            fixes_applied.append("STEM_OPTION_A_LEAK_STRIPPED")

        if "\ufffd" in stem_clean or any("\ufffd" in clean_opts[k] for k in ("A", "B", "C", "D")):
            flags.append("BROKEN_UNICODE_REPLACEMENT")

        if len(stem_clean) < 15:
            flags.append("EMPTY_OR_SHORT_STEM")
        if any(not clean_opts[k] for k in ("A", "B", "C", "D")):
            flags.append("MISSING_OPTIONS")
        norm_opts = [re.sub(r"\s+", " ", clean_opts[k].lower()) for k in ("A", "B", "C", "D") if clean_opts[k]]
        if len(norm_opts) >= 2 and len(set(norm_opts)) < len(norm_opts):
            flags.append("DUPLICATE_OPTIONS")
        if ans not in {"A", "B", "C", "D", "E"}:
            flags.append("INVALID_ANSWER")

        sub_e = is_substantive_option_e(clean_opts["E"])
        if ans == "E" and not sub_e and _cycle_num(cyc) >= 68:
            flags.append("POST67_ANSWER_E")

        if sid not in taxonomy["valid_subjects"]:
            flags.append("INVALID_SUBJECT")
        if not is_pre:
            if uid not in taxonomy["valid_units"]:
                flags.append("INVALID_UNIT")
            elif taxonomy["unit_to_subject"].get(uid) != sid:
                flags.append("UNIT_SUBJECT_MISMATCH")
            if stid not in taxonomy["valid_subtopics"]:
                flags.append("INVALID_SUBTOPIC")
            elif taxonomy["subtopic_to_unit"].get(stid) != uid:
                flags.append("SUBTOPIC_UNIT_MISMATCH")

        stem_key = re.sub(r"[^a-z0-9]+", " ", stem_clean.lower()).strip()
        if stem_key:
            stem_seen.setdefault(stem_key, []).append(qid)

        is_ca = (
            sid == "CURRENT_AFFAIRS"
            or uid.startswith("CA_")
            or bool(CA_TEMPORAL_RE.search(stem_clean))
        )
        if is_ca:
            ca_candidates.append(qid)

        if fixes_applied:
            auto_fixed_count += 1
        if flags:
            flagged_count += 1

        records.append({
            "question_id": qid,
            "exam_cycle": cyc,
            "subject_id": sid,
            "unit_id": uid,
            "subtopic_id": stid,
            "correct_option": ans,
            "clean_stem": stem_clean,
            "clean_options": clean_opts,
            "fixes_applied": sorted(set(fixes_applied)),
            "flags": sorted(set(flags)),
            "is_ca_candidate": is_ca,
        })

    dup_groups = {k: v for k, v in stem_seen.items() if len(v) > 1}
    dup_qids = {q for qlist in dup_groups.values() for q in qlist}
    for rec in records:
        if rec["question_id"] in dup_qids:
            if "DUPLICATE_STEM" not in rec["flags"]:
                rec["flags"].append("DUPLICATE_STEM")
                if len(rec["flags"]) == 1:
                    flagged_count += 1

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_audited": len(records),
        "auto_fixed_count": auto_fixed_count,
        "flagged_count": flagged_count,
        "duplicate_stem_groups": len(dup_groups),
        "ca_candidate_count": len(ca_candidates),
        "records": records,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Groq Rate-Limit Pacing, Prompt Caching & SQLite Checkpointing
# ---------------------------------------------------------------------------

def parse_duration_seconds(val: Optional[str]) -> float:
    """Parses Groq header durations like '12.5s', '1m5s', '250ms' into seconds."""
    if not val:
        return 0.0
    s = str(val).strip().lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    total = 0.0
    for num_str, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", s):
        n = float(num_str)
        if unit == "ms":
            total += n / 1000.0
        elif unit == "s":
            total += n
        elif unit == "m":
            total += n * 60.0
        elif unit == "h":
            total += n * 3600.0
    return total


class RateLimitPacer:
    """Header-aware pacer keeping requests safely under 8,000 TPM / 200,000 TPD."""

    def __init__(self, tpm_limit: int = TPM_LIMIT, tpd_limit: int = TPD_LIMIT, sleep_fn=time.sleep):
        self.tpm_limit = tpm_limit
        self.tpd_limit = tpd_limit
        self.sleep_fn = sleep_fn
        self.remaining_tokens: Dict[str, int] = {}
        self.reset_at: Dict[str, float] = {}
        self.tokens_used: Dict[str, int] = {}

    def wait_if_needed(self, model: str, est_tokens: int) -> float:
        rem = self.remaining_tokens.get(model)
        if rem is not None and rem < (est_tokens + 400):
            wait_sec = max(0.5, self.reset_at.get(model, time.time() + 5.0) - time.time() + 0.5)
            self.sleep_fn(wait_sec)
            return wait_sec
        return 0.0

    def update_from_headers(self, model: str, headers: Dict[str, Any], total_tokens: int = 0) -> None:
        h = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        if "x-ratelimit-remaining-tokens" in h:
            try:
                self.remaining_tokens[model] = int(float(h["x-ratelimit-remaining-tokens"]))
            except ValueError:
                pass
        if "x-ratelimit-reset-tokens" in h:
            sec = parse_duration_seconds(h["x-ratelimit-reset-tokens"])
            if sec > 0:
                self.reset_at[model] = time.time() + sec
        if total_tokens > 0:
            self.tokens_used[model] = self.tokens_used.get(model, 0) + int(total_tokens)


class CheckpointStore:
    """SQLite checkpoint for resumable zero-waste Groq micro-batching."""

    def __init__(self, db_path: Path = DEFAULT_CHECKPOINT_DB):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS batches (
                    stage TEXT NOT NULL,
                    batch_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    cached_tokens INTEGER DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (stage, batch_key)
                )
                """
            )
            conn.commit()

    def has_batch(self, stage: str, batch_key: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT 1 FROM batches WHERE stage = ? AND batch_key = ?",
                (stage, batch_key),
            )
            return cur.fetchone() is not None

    def save_batch(
        self,
        stage: str,
        batch_key: str,
        model: str,
        payload: Dict[str, Any],
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO batches
                (stage, batch_key, model, prompt_tokens, completion_tokens, cached_tokens, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stage,
                    batch_key,
                    model,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(cached_tokens),
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()

    def load_stage_payloads(self, stage: str) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT payload_json FROM batches WHERE stage = ? ORDER BY batch_key",
                (stage,),
            )
            return [json.loads(r[0]) for r in cur.fetchall()]

    def usage_summary(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                SELECT model, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(cached_tokens)
                FROM batches GROUP BY model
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
# Compact Micro-Batch Formatting & Byte-Identical System Prompts
# ---------------------------------------------------------------------------

def _pipe_safe(text: str, max_len: int = 0) -> str:
    s = re.sub(r"[\r\n\t|]+", " ", str(text or "")).strip()
    s = re.sub(r" {2,}", " ", s)
    if max_len > 0 and len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    return s


def format_micro_batch_lines(records: Sequence[Dict[str, Any]], include_expl: bool = True) -> str:
    """Formats records as compact QID|CYC|SUBJ|UNIT|SUB|ANS|STEM|A|B|C|D|E[|EXPL]."""
    lines: List[str] = []
    for r in records:
        opts = r["clean_options"]
        parts = [
            _pipe_safe(r["question_id"]),
            _pipe_safe(r["exam_cycle"]),
            _pipe_safe(r["subject_id"]),
            _pipe_safe(r["unit_id"]),
            _pipe_safe(r["subtopic_id"]),
            _pipe_safe(r["correct_option"]),
            _pipe_safe(r["clean_stem"]),
            _pipe_safe(opts.get("A", "")),
            _pipe_safe(opts.get("B", "")),
            _pipe_safe(opts.get("C", "")),
            _pipe_safe(opts.get("D", "")),
            _pipe_safe(opts.get("E", "")),
        ]
        if include_expl:
            parts.append(_pipe_safe(r.get("explanation_text", ""), max_len=220))
        lines.append("|".join(parts))
    return "\n".join(lines)


def build_stage1a_system_prompt(compact_lookup_text: str) -> str:
    return (
        "You are an expert BPSC Prelims PYQ Quality Auditor.\n"
        "Check each pipe-delimited question (QID|CYC|SUBJ|UNIT|SUB|ANS|STEM|A|B|C|D|E|EXPL) for:\n"
        "1. FORMAT_ERROR: garbled/truncated stem or options, missing match-the-following table, leaked answer.\n"
        "2. KEY_MISMATCH: ANS contradicts EXPL or undisputed factual truth.\n"
        "3. CLASSIFICATION_ERROR: wrong subject_id/unit_id/subtopic_id against canonical taxonomy below.\n"
        "   Catch misclassified Current Affairs hiding in Economy/Polity/Science/Bihar Special, or static Qs in CA.\n"
        "CANONICAL TAXONOMY (UNIT_ID(SUBJECT_ID): subtopics):\n"
        f"{compact_lookup_text}\n"
        "DELTA-ONLY JSON RULE: Return ONLY valid JSON {\"issues\": [...]}.\n"
        "Omit clean questions completely. If all are clean, return {\"issues\": []}.\n"
        "Each issue object MUST have: question_id, issue_types (list), proposed_fix (object), confidence (0..1), reason (<=15 words)."
    )


def build_stage1b_system_prompt(compact_lookup_text: str) -> str:
    return (
        "You are the Lead BPSC PYQ Adjudicator. Re-verify ONLY the flagged questions below.\n"
        "CANONICAL TAXONOMY:\n"
        f"{compact_lookup_text}\n"
        "Return valid JSON {\"adjudications\": [...]} with one object per input question_id:\n"
        "{\"question_id\": str, \"action\": \"PATCH\"|\"QUARANTINE\"|\"KEEP_AS_IS\", "
        "\"clean_stem\": str, \"clean_options\": {\"A\":str,\"B\":str,\"C\":str,\"D\":str,\"E\":str}, "
        "\"verified_answer\": \"A\"..\"E\", \"verified_subject_id\": str, \"verified_unit_id\": str, "
        "\"verified_subtopic_id\": str, \"reason\": str}.\n"
        "Use QUARANTINE only if stem/options are irreparably corrupted (e.g. missing match-table/image)."
    )


def build_stage2a_system_prompt() -> str:
    return (
        "You are a 72nd BPSC Prelims (Jan 2027) Current Affairs Triage Editor.\n"
        "Classify every Current Affairs question into one strict disposition:\n"
        "- KEEP_EVERGREEN: Still factually valid or timeless institutional/scheme/static-GK framing.\n"
        "- UPDATE_COUNTERPART: Recurring BPSC archetype (Union/Bihar Budget, Economic Survey, Global Indices, "
        "Padma/Nobel/Booker/Film Awards, Major Summits G20/BRICS/COP/ASEAN, ISRO/Defence, Bihar Schemes/Appointments/Sports, "
        "Key National Appointments) that has a clear 2025-26/2026-27 counterpart.\n"
        "- ELIMINATE_OBSOLETE: One-off stale 2018-2024 event with no meaningful 72nd BPSC counterpart.\n"
        "Return ONLY valid JSON {\"triages\": [...]} with each item: "
        "{\"question_id\": str, \"disposition\": \"KEEP_EVERGREEN\"|\"UPDATE_COUNTERPART\"|\"ELIMINATE_OBSOLETE\", "
        "\"archetype_query\": str (concise 2025-26 search query if UPDATE_COUNTERPART else \"\"), \"reason\": str}."
    )


def build_stage2b_system_prompt() -> str:
    return (
        "You are a 72nd BPSC Prelims (Jan 17, 2027) Current Affairs Question Writer.\n"
        "Use the browser_search tool to verify 2025-2026 / 2026-27 facts for each archetype.\n"
        "STRICT FACTUALITY GATE: If you cannot unambiguously verify the 2026-27 counterpart with a credible source URL, "
        "set status=\"ELIMINATE_OBSOLETE\" instead of guessing.\n"
        "For verified counterparts, return status=\"VERIFIED\" with a crisp 4-option (A-D) BPSC-style question:\n"
        "Return ONLY valid JSON {\"counterparts\": [...]} where each item has:\n"
        "{\"original_question_id\": str, \"status\": \"VERIFIED\"|\"ELIMINATE_OBSOLETE\", "
        "\"counterpart_id\": str, \"stem\": str, \"option_a\": str, \"option_b\": str, "
        "\"option_c\": str, \"option_d\": str, \"official_answer\": \"A\"|\"B\"|\"C\"|\"D\", "
        "\"explanation_text\": str, \"source_url\": str, \"verified_as_of\": \"2026-12\"}."
    )


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    s = (raw_text or "").strip()
    if not s:
        return {}
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {}
    return {}


def _call_groq_chat(
    client: Any,
    pacer: RateLimitPacer,
    model: str,
    system_prompt: str,
    user_prompt: str,
    use_json_mode: bool = True,
    tools: Optional[List[Dict[str, Any]]] = None,
    fallback_model: Optional[str] = None,
    max_retries: int = 3,
    reasoning_effort: Optional[str] = None,
    max_tokens: Optional[int] = None,
    gemini_key: str = "",
    gemini_model: str = GEMINI_STAGE1A_MODEL,
    gemini_use_search: bool = False,
) -> Tuple[Dict[str, Any], str, int, int, int]:
    """Calls Groq chat.completions with header-aware pacing, retries, and Gemini TPD overflow."""
    est_tok = estimate_tokens(system_prompt) + estimate_tokens(user_prompt) + 500
    models_to_try = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])

    last_exc: Optional[Exception] = None
    for cur_model in models_to_try:
        for attempt in range(max_retries + 1):
            pacer.wait_if_needed(cur_model, est_tok)
            kwargs: Dict[str, Any] = {
                "model": cur_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
            }
            eff_max_tok = max_tokens
            if "qwen" in cur_model and (eff_max_tok is None or eff_max_tok > 850):
                eff_max_tok = 850
            if eff_max_tok is not None:
                kwargs["max_tokens"] = eff_max_tok
            if reasoning_effort and "gpt-oss" in cur_model:
                kwargs["reasoning_effort"] = reasoning_effort
            if use_json_mode and not tools:
                kwargs["response_format"] = {"type": "json_object"}
            if tools:
                kwargs["tools"] = tools

            try:
                if hasattr(client.chat.completions, "with_raw_response"):
                    raw_resp = client.chat.completions.with_raw_response.create(**kwargs)
                    headers = dict(getattr(raw_resp, "headers", {}) or {})
                    parsed = raw_resp.parse()
                else:
                    parsed = client.chat.completions.create(**kwargs)
                    headers = {}

                usage = getattr(parsed, "usage", None)
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)
                details = getattr(usage, "prompt_tokens_details", None)
                cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
                pacer.update_from_headers(cur_model, headers, total_tokens=pt + ct)

                content = parsed.choices[0].message.content if parsed.choices else ""
                return _extract_json_payload(content or ""), cur_model, pt, ct, cached

            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_tpd = "tokens per day" in msg or "tpd" in msg
                if is_tpd and fallback_model and cur_model != fallback_model:
                    break
                is_rate = "429" in msg or "rate_limit" in msg or "rate limit" in msg
                if attempt >= max_retries:
                    break
                resp_hdrs = dict(getattr(getattr(exc, "response", None), "headers", {}) or {})
                retry_hdr = resp_hdrs.get("retry-after") or resp_hdrs.get("Retry-After")
                hdr_wait = parse_duration_seconds(retry_hdr) if retry_hdr else 0.0
                if hdr_wait > 0:
                    wait_s = min(90.0, hdr_wait + 1.0)
                else:
                    wait_s = min(65.0, 15.0 * (attempt + 1)) if is_rate else 2.0
                pacer.sleep_fn(wait_s)

    if gemini_key:
        return _call_gemini_overflow(
            gemini_key=gemini_key,
            model=gemini_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            use_search=gemini_use_search,
        )
    if last_exc is not None:
        raise last_exc
    return {}, model, 0, 0, 0


def _call_gemini_overflow(
    gemini_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    use_search: bool = False,
) -> Tuple[Dict[str, Any], str, int, int, int]:
    """Overflow caller using google-genai when Groq 200K TPD is exhausted."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=gemini_key)
    cfg_kw: Dict[str, Any] = {"temperature": 0.1, "system_instruction": system_prompt}
    if use_search:
        cfg_kw["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    else:
        cfg_kw["response_mime_type"] = "application/json"

    models_to_try = [model] + (["gemini-3.8-flash"] if model != "gemini-3.8-flash" else [])
    last_exc: Optional[Exception] = None
    for m in models_to_try:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(**cfg_kw),
                )
                um = getattr(resp, "usage_metadata", None)
                pt = int(getattr(um, "prompt_token_count", 0) or 0)
                ct = int(getattr(um, "candidates_token_count", 0) or 0)
                cached = int(getattr(um, "cached_content_token_count", 0) or 0)
                return _extract_json_payload(getattr(resp, "text", "") or ""), m, pt, ct, cached
            except Exception as exc:
                last_exc = exc
                time.sleep(min(15.0, 3.0 * (attempt + 1)))
    if last_exc is not None:
        raise last_exc
    return {}, model, 0, 0, 0


def _gemini_search_fallback(
    gemini_key: str,
    system_prompt: str,
    user_prompt: str,
) -> Dict[str, Any]:
    """Optional Gemini google_search fallback if Groq browser_search hits 429."""
    payload, _, _, _, _ = _call_gemini_overflow(
        gemini_key=gemini_key,
        model=GEMINI_STAGE2B_MODEL,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        use_search=True,
    )
    return payload


def _chunk(items: Sequence[Any], size: int) -> List[List[Any]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def validate_counterpart_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Strict Factuality Gate: unverified or missing source_url downgrades to ELIMINATE_OBSOLETE."""
    status = str(item.get("status", "")).upper().strip()
    src = str(item.get("source_url", "")).strip()
    ans = str(item.get("official_answer", "")).strip().upper()
    opts = [
        str(item.get("option_a", "")).strip(),
        str(item.get("option_b", "")).strip(),
        str(item.get("option_c", "")).strip(),
        str(item.get("option_d", "")).strip(),
    ]
    stem = str(item.get("stem", "")).strip()
    valid_url = src.startswith("http://") or src.startswith("https://")
    valid_opts = all(opts) and len({o.lower() for o in opts}) == 4
    if status != "VERIFIED" or not valid_url or ans not in {"A", "B", "C", "D"} or len(stem) < 15 or not valid_opts:
        return {**item, "status": "ELIMINATE_OBSOLETE"}
    return item


# ---------------------------------------------------------------------------
# Pass Execution Orchestrators
# ---------------------------------------------------------------------------

def is_high_impact_stage1a_issue(iss: Dict[str, Any], rec: Dict[str, Any]) -> bool:
    """Keeps ALL KEY_MISMATCH/FORMAT_ERROR flags and high-impact CLASSIFICATION_ERROR flags."""
    itypes = {str(t).upper().strip() for t in (iss.get("issue_types") or [])}
    if "KEY_MISMATCH" in itypes or "FORMAT_ERROR" in itypes:
        return True
    if "CLASSIFICATION_ERROR" in itypes:
        try:
            conf = float(iss.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        if conf >= 0.80:
            return True
        pf = iss.get("proposed_fix") if isinstance(iss.get("proposed_fix"), dict) else {}
        new_subj = str(pf.get("verified_subject_id") or pf.get("subject_id") or "").strip()
        new_unit = str(pf.get("verified_unit_id") or pf.get("unit_id") or "").strip()
        if new_subj and new_subj != str(rec.get("subject_id", "")).strip():
            return True
        if new_unit and new_unit != str(rec.get("unit_id", "")).strip():
            return True
        return False
    return False


def run_pass1(
    pass0: Dict[str, Any],
    bank_df: pd.DataFrame,
    taxonomy: Dict[str, Any],
    client: Any,
    ckpt: CheckpointStore,
    pacer: RateLimitPacer,
    gemini_key: str = "",
    resume: bool = True,
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    expl_map = dict(zip(bank_df["question_id"].astype(str), bank_df["explanation_text"].fillna("").astype(str)))
    recs = list(pass0["records"])
    if limit:
        recs = recs[:limit]
    for r in recs:
        r["explanation_text"] = expl_map.get(r["question_id"], "")

    sys_1a = build_stage1a_system_prompt(taxonomy["compact_lookup_text"])
    batches_1a = _chunk(recs, BATCH_SIZE_SCREEN)
    for b_idx, batch in enumerate(batches_1a):
        bkey = f"b_{b_idx:04d}"
        if resume and ckpt.has_batch("stage1a", bkey):
            continue
        user_msg = format_micro_batch_lines(batch, include_expl=True)
        payload, used_m, pt, ct, cached = _call_groq_chat(
            client,
            pacer,
            PASS1_PRIMARY_MODEL,
            sys_1a,
            user_msg,
            fallback_model=PASS1_FALLBACK_MODEL,
            reasoning_effort="low",
            gemini_key=gemini_key,
            gemini_model=GEMINI_STAGE1A_MODEL,
        )
        ckpt.save_batch("stage1a", bkey, used_m, payload, pt, ct, cached)
        print(f"[stage1a] {bkey}/{len(batches_1a)} model={used_m} pt={pt} ct={ct} cached={cached}", flush=True)

    stage1a_issues: List[Dict[str, Any]] = []
    for pl in ckpt.load_stage_payloads("stage1a"):
        for iss in pl.get("issues", []) or []:
            if isinstance(iss, dict) and iss.get("question_id"):
                stage1a_issues.append(iss)

    rec_by_qid = {r["question_id"]: r for r in recs}
    hi_impact_qids = {
        str(iss["question_id"])
        for iss in stage1a_issues
        if str(iss["question_id"]) in rec_by_qid and is_high_impact_stage1a_issue(iss, rec_by_qid[str(iss["question_id"])])
    }
    flagged_qids = {r["question_id"] for r in recs if r.get("flags")} | hi_impact_qids

    adj_recs = [r for r in recs if r["question_id"] in flagged_qids]
    sys_1b = build_stage1b_system_prompt(taxonomy["compact_lookup_text"])
    for b_idx, batch in enumerate(_chunk(adj_recs, BATCH_SIZE_ADJUDICATE)):
        bkey = f"b_{b_idx:04d}"
        if resume and ckpt.has_batch("stage1b", bkey):
            continue
        user_msg = format_micro_batch_lines(batch, include_expl=True)
        payload, used_m, pt, ct, cached = _call_groq_chat(
            client,
            pacer,
            PASS2_MODEL,
            sys_1b,
            user_msg,
            reasoning_effort="low",
            gemini_key=gemini_key,
            gemini_model=GEMINI_STAGE1B_MODEL,
        )
        ckpt.save_batch("stage1b", bkey, used_m, payload, pt, ct, cached)
        print(f"[stage1b] {bkey} model={used_m} pt={pt} ct={ct} cached={cached}", flush=True)

    adjudications: List[Dict[str, Any]] = []
    for pl in ckpt.load_stage_payloads("stage1b"):
        for adj in pl.get("adjudications", []) or []:
            if isinstance(adj, dict) and adj.get("question_id"):
                adjudications.append(adj)
    return stage1a_issues, adjudications


def run_pass2(
    pass0: Dict[str, Any],
    adjudications: List[Dict[str, Any]],
    client: Any,
    ckpt: CheckpointStore,
    pacer: RateLimitPacer,
    gemini_key: str = "",
    resume: bool = True,
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    adj_map = {str(a["question_id"]): a for a in adjudications}
    ca_recs: List[Dict[str, Any]] = []
    for r in pass0["records"]:
        adj = adj_map.get(r["question_id"], {})
        eff_subj = adj.get("verified_subject_id") or r["subject_id"]
        if r.get("is_ca_candidate") or eff_subj == "CURRENT_AFFAIRS":
            ca_recs.append(r)
    if limit:
        ca_recs = ca_recs[:limit]

    sys_2a = build_stage2a_system_prompt()
    for b_idx, batch in enumerate(_chunk(ca_recs, BATCH_SIZE_SCREEN)):
        bkey = f"b_{b_idx:04d}"
        if resume and ckpt.has_batch("stage2a", bkey):
            continue
        user_msg = format_micro_batch_lines(batch, include_expl=False)
        payload, used_m, pt, ct, cached = _call_groq_chat(
            client,
            pacer,
            PASS1_PRIMARY_MODEL,
            sys_2a,
            user_msg,
            fallback_model=PASS1_FALLBACK_MODEL,
            reasoning_effort="low",
            gemini_key=gemini_key,
            gemini_model=GEMINI_STAGE1A_MODEL,
        )
        ckpt.save_batch("stage2a", bkey, used_m, payload, pt, ct, cached)
        print(f"[stage2a] {bkey} model={used_m} pt={pt} ct={ct} cached={cached}", flush=True)

    triages: List[Dict[str, Any]] = []
    for pl in ckpt.load_stage_payloads("stage2a"):
        for tr in pl.get("triages", []) or []:
            if isinstance(tr, dict) and tr.get("question_id"):
                triages.append(tr)

    to_update = [tr for tr in triages if str(tr.get("disposition", "")).upper() == "UPDATE_COUNTERPART"]
    rec_map = {r["question_id"]: r for r in pass0["records"]}
    sys_2b = build_stage2b_system_prompt()

    for b_idx, batch in enumerate(_chunk(to_update, BATCH_SIZE_CA_SYNTH)):
        bkey = f"b_{b_idx:04d}"
        if resume and ckpt.has_batch("stage2b", bkey):
            continue
        lines = []
        for tr in batch:
            qid = str(tr["question_id"])
            rec = rec_map.get(qid, {})
            lines.append(
                f"{qid}|{rec.get('unit_id','')}|{tr.get('archetype_query','')}|{ _pipe_safe(rec.get('clean_stem',''), 240)}"
            )
        user_msg = "\n".join(lines)
        try:
            payload, used_m, pt, ct, cached = _call_groq_chat(
                client,
                pacer,
                PASS2_MODEL,
                sys_2b,
                user_msg,
                use_json_mode=False,
                tools=[{"type": "browser_search"}],
            )
        except Exception:
            if gemini_key:
                payload = _gemini_search_fallback(gemini_key, sys_2b, user_msg)
                used_m, pt, ct, cached = "gemini-search-fallback", 0, 0, 0
            else:
                payload = {"counterparts": [{"original_question_id": str(tr["question_id"]), "status": "ELIMINATE_OBSOLETE"} for tr in batch]}
                used_m, pt, ct, cached = PASS2_MODEL, 0, 0, 0

        gated = [validate_counterpart_item(c) for c in (payload.get("counterparts", []) or []) if isinstance(c, dict)]
        ckpt.save_batch("stage2b", bkey, used_m, {"counterparts": gated}, pt, ct, cached)

    counterparts: List[Dict[str, Any]] = []
    for pl in ckpt.load_stage_payloads("stage2b"):
        for cp in pl.get("counterparts", []) or []:
            if isinstance(cp, dict) and cp.get("original_question_id"):
                counterparts.append(validate_counterpart_item(cp))
    return triages, counterparts


def export_spotcheck_25(
    out_df: pd.DataFrame,
    raw_bank_df: pd.DataFrame,
    spotcheck_path: Path = DEFAULT_SPOTCHECK_MD,
) -> Path:
    """Exports a 25-row human review sheet (10 key fixes, 10 72nd CA counterparts, 5 quarantined)."""
    raw_ans = dict(zip(raw_bank_df["question_id"].astype(str), raw_bank_df["correct_option"].astype(str)))
    lines: List[str] = ["# ExamForge WP37 25-Row Quality Spot-Check", ""]

    key_fixes = []
    for _, r in out_df.iterrows():
        qid = str(r["question_id"])
        if qid in raw_ans and str(r["correct_option"]) != raw_ans[qid]:
            key_fixes.append((qid, raw_ans[qid], str(r["correct_option"]), str(r["stem_en"])[:120]))
        if len(key_fixes) >= 10:
            break

    lines.append(f"## 1. Answer-Key Fixes ({len(key_fixes)} sampled)")
    for qid, old_a, new_a, stem in key_fixes:
        lines.append(f"- `{qid}`: `{old_a}` -> `{new_a}` | {stem}")
    if not key_fixes:
        lines.append("- _(none)_")
    lines.append("")

    ca_new = out_df[out_df["is_72nd_ca_counterpart"].astype(bool)].head(10)
    lines.append(f"## 2. 72nd BPSC CA Counterparts ({len(ca_new)} sampled)")
    for _, r in ca_new.iterrows():
        lines.append(
            f"- `{r['question_id']}` (replaces `{r['replaced_question_id']}`, ans `{r['correct_option']}`): "
            f"{str(r['stem_en'])[:120]} — [Source]({r['ca_source_url']})"
        )
    if ca_new.empty:
        lines.append("- _(none)_")
    lines.append("")

    quar = out_df[out_df["qa_disposition"].astype(str) == "QUARANTINE"].head(5)
    lines.append(f"## 3. Quarantined Corrupt Rows ({len(quar)} sampled)")
    for _, r in quar.iterrows():
        lines.append(f"- `{r['question_id']}` ({r['exam_cycle']}): {str(r['stem_en'])[:120]}")
    if quar.empty:
        lines.append("- _(none)_")
    lines.append("")

    spotcheck_path.parent.mkdir(parents=True, exist_ok=True)
    spotcheck_path.write_text("\n".join(lines), encoding="utf-8")
    return spotcheck_path


def run_pass3_materialize(
    bank_df: pd.DataFrame,
    pass0: Dict[str, Any],
    adjudications: List[Dict[str, Any]],
    triages: List[Dict[str, Any]],
    counterparts: List[Dict[str, Any]],
    taxonomy: Dict[str, Any],
    ckpt: Optional[CheckpointStore] = None,
    parquet_path: Path = DEFAULT_CURATED_PARQUET,
    report_json_path: Path = DEFAULT_REPORT_JSON,
    summary_md_path: Path = DEFAULT_SUMMARY_MD,
    spotcheck_md_path: Path = DEFAULT_SPOTCHECK_MD,
) -> Dict[str, Any]:
    """Pass 3: Materializes practice_bank_curated.parquet and audit summaries."""
    p0_map = {r["question_id"]: r for r in pass0["records"]}
    adj_map = {str(a["question_id"]): a for a in adjudications}
    tr_map = {str(t["question_id"]): t for t in triages}
    cp_map = {str(c["original_question_id"]): c for c in counterparts}

    stats = {
        "total_audited": len(bank_df),
        "formatting_fixes": 0,
        "answer_key_fixes": 0,
        "reclassifications": 0,
        "quarantined_rows": 0,
        "ca_kept_evergreen": 0,
        "ca_updated_counterparts": 0,
        "ca_eliminated_obsolete": 0,
    }

    curated_rows: List[Dict[str, Any]] = []
    new_counterpart_rows: List[Dict[str, Any]] = []

    for _, row in bank_df.iterrows():
        rec_out = dict(row)
        qid = str(rec_out["question_id"])
        p0 = p0_map.get(qid, {})
        adj = adj_map.get(qid, {})
        tr = tr_map.get(qid, {})
        cp = cp_map.get(qid)

        is_active = True
        qa_disp = "CLEAN"
        qa_patched = False

        if p0.get("fixes_applied"):
            rec_out["stem_en"] = p0["clean_stem"]
            for k in ("A", "B", "C", "D", "E"):
                rec_out[f"option_{k.lower()}"] = p0["clean_options"][k]
            stats["formatting_fixes"] += 1
            qa_disp = "AUTO_FIXED"
            qa_patched = True

        action = str(adj.get("action", "")).upper()
        if action == "QUARANTINE":
            is_active = False
            qa_disp = "QUARANTINE"
            stats["quarantined_rows"] += 1
        elif action == "PATCH":
            qa_patched = True
            qa_disp = "PATCHED"
            if adj.get("clean_stem"):
                rec_out["stem_en"] = str(adj["clean_stem"]).strip()
            if isinstance(adj.get("clean_options"), dict):
                for k in ("A", "B", "C", "D", "E"):
                    if adj["clean_options"].get(k):
                        rec_out[f"option_{k.lower()}"] = str(adj["clean_options"][k]).strip()
            v_ans = str(adj.get("verified_answer", "")).strip().upper()
            if v_ans in {"A", "B", "C", "D", "E"} and v_ans != rec_out["correct_option"]:
                rec_out["correct_option"] = v_ans
                stats["answer_key_fixes"] += 1
            v_sid = str(adj.get("verified_subject_id", "")).strip()
            v_uid = str(adj.get("verified_unit_id", "")).strip()
            v_stid = str(adj.get("verified_subtopic_id", "")).strip()
            if (
                v_sid in taxonomy["valid_subjects"]
                and v_uid in taxonomy["valid_units"]
                and v_stid in taxonomy["valid_subtopics"]
                and (v_sid != rec_out["subject_id"] or v_uid != rec_out["unit_id"] or v_stid != rec_out["subtopic_id"])
            ):
                rec_out["subject_id"] = v_sid
                rec_out["unit_id"] = v_uid
                rec_out["subtopic_id"] = v_stid
                stats["reclassifications"] += 1

        disp = str(tr.get("disposition", "")).upper()
        if disp == "KEEP_EVERGREEN":
            stats["ca_kept_evergreen"] += 1
            qa_disp = "CA_KEEP_EVERGREEN"
        elif disp == "ELIMINATE_OBSOLETE":
            is_active = False
            qa_disp = "CA_ELIMINATED_OBSOLETE"
            stats["ca_eliminated_obsolete"] += 1
        elif disp == "UPDATE_COUNTERPART":
            if cp and cp.get("status") == "VERIFIED":
                is_active = False
                qa_disp = "CA_REPLACED_ORIGINAL"
                stats["ca_updated_counterparts"] += 1
                new_counterpart_rows.append({
                    "question_id": f"CA72_{qid}",
                    "exam_cycle": "72nd_CA_2027",
                    "q_num": int(rec_out.get("q_num", 0) or 0),
                    "is_pre_66th": False,
                    "subject_id": "CURRENT_AFFAIRS",
                    "unit_id": rec_out.get("unit_id") or "CA_NATIONAL_SCHEMES",
                    "subtopic_id": rec_out.get("subtopic_id") or "",
                    "eduteria_section": rec_out.get("eduteria_section", ""),
                    "is_bihar_context": bool(rec_out.get("is_bihar_context", False)),
                    "stem_en": str(cp["stem"]).strip(),
                    "stem_hi": "",
                    "option_a": str(cp["option_a"]).strip(),
                    "option_b": str(cp["option_b"]).strip(),
                    "option_c": str(cp["option_c"]).strip(),
                    "option_d": str(cp["option_d"]).strip(),
                    "option_e": "Skip / Unattempted (0 marks)",
                    "correct_option": str(cp["official_answer"]).strip().upper(),
                    "explanation_text": str(cp.get("explanation_text", "")).strip(),
                    "booklet_refs": rec_out.get("booklet_refs", "EXTERNAL_PREP"),
                    "is_distractor_watchlist": False,
                    "is_active_practice": True,
                    "qa_disposition": "CA_72ND_COUNTERPART",
                    "qa_patched": True,
                    "is_72nd_ca_counterpart": True,
                    "replaced_question_id": qid,
                    "ca_source_url": str(cp["source_url"]).strip(),
                    "verified_as_of": str(cp.get("verified_as_of", "2026-12")),
                })
            else:
                is_active = False
                qa_disp = "CA_ELIMINATED_OBSOLETE"
                stats["ca_eliminated_obsolete"] += 1

        rec_out["is_active_practice"] = is_active
        rec_out["qa_disposition"] = qa_disp
        rec_out["qa_patched"] = qa_patched
        rec_out["is_72nd_ca_counterpart"] = False
        rec_out["replaced_question_id"] = ""
        rec_out["ca_source_url"] = ""
        rec_out["verified_as_of"] = ""
        curated_rows.append(rec_out)

    out_df = pd.DataFrame(curated_rows + new_counterpart_rows).drop_duplicates(subset=["question_id"]).reset_index(drop=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(parquet_path, index=False)

    usage = ckpt.usage_summary() if ckpt is not None else {}
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metrics": stats,
        "active_practice_count": int(out_df["is_active_practice"].astype(bool).sum()),
        "total_overlay_rows": len(out_df),
        "groq_token_usage": usage,
    }
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# ExamForge WP37 PYQ Bank QA & 72nd CA Upgrade Report",
        f"- Generated: `{report['generated_at']}`",
        f"- Total Audited: **{stats['total_audited']}** | Active Practice Bank: **{report['active_practice_count']}**",
        f"- Formatting Fixes: **{stats['formatting_fixes']}** | Answer-Key Fixes: **{stats['answer_key_fixes']}**",
        f"- Reclassifications: **{stats['reclassifications']}** | Quarantined: **{stats['quarantined_rows']}**",
        f"- CA Kept Evergreen: **{stats['ca_kept_evergreen']}** | CA 72nd Counterparts: **{stats['ca_updated_counterparts']}** | CA Eliminated: **{stats['ca_eliminated_obsolete']}**",
    ]
    summary_md_path.parent.mkdir(parents=True, exist_ok=True)
    summary_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    export_spotcheck_25(out_df, bank_df, spotcheck_md_path)
    return report


def estimate_dry_run_budget(
    bank_df: pd.DataFrame,
    pass0: Dict[str, Any],
    taxonomy: Dict[str, Any],
) -> Dict[str, Any]:
    sys_1a = build_stage1a_system_prompt(taxonomy["compact_lookup_text"])
    recs = pass0["records"]
    batches_1a = _chunk(recs, BATCH_SIZE_SCREEN)
    est_1a_prompt = sum(estimate_tokens(sys_1a) + estimate_tokens(format_micro_batch_lines(b)) for b in batches_1a)
    est_1a_cached = max(0, (len(batches_1a) - 1) * estimate_tokens(sys_1a))

    ca_recs = [r for r in recs if r.get("is_ca_candidate")]
    batches_2a = _chunk(ca_recs, BATCH_SIZE_SCREEN)
    sys_2a = build_stage2a_system_prompt()
    est_2a_prompt = sum(estimate_tokens(sys_2a) + estimate_tokens(format_micro_batch_lines(b, include_expl=False)) for b in batches_2a)

    return {
        "total_questions": len(bank_df),
        "pass0_auto_fixed": pass0["auto_fixed_count"],
        "pass0_flagged": pass0["flagged_count"],
        "ca_candidates": len(ca_recs),
        "stage1a_batches": len(batches_1a),
        "stage1a_est_prompt_tokens": est_1a_prompt,
        "stage1a_est_cached_tokens": est_1a_cached,
        "stage1a_est_uncached_tokens": est_1a_prompt - est_1a_cached,
        "stage2a_batches": len(batches_2a),
        "stage2a_est_prompt_tokens": est_2a_prompt,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WP37 Groq PYQ Bank QA Audit & 72nd CA Upgrade")
    parser.add_argument("--pass", dest="run_pass", choices=["all", "0", "1", "2", "3"], default="all")
    parser.add_argument("--dry-run", action="store_true", help="Estimate exact batch & token budget without calling Groq.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on questions for smoke testing.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing SQLite checkpoint batches.")
    args = parser.parse_args(argv)

    proc = REPO_ROOT / "data" / "processed"
    bank_df = load_unified_question_bank(
        proc / "bpsc_classified_corpus.csv",
        proc / "eduteria_pyq_reference.parquet",
        proc / "72ND_BPSC_FORECAST_MASTER.json",
        include_pre66=True,
        watchlist_csv_path=REPO_ROOT / "outputs" / "72nd_distractor_watchlist.csv",
        curated_parquet_path=proc / "__raw_only_bypass_overlay__",
    )
    taxonomy = load_taxonomy_lookup(REPO_ROOT)
    pass0 = run_pass0_deterministic_audit(bank_df, taxonomy, DEFAULT_PASS0_OUT)

    if args.dry_run:
        budget = estimate_dry_run_budget(bank_df, pass0, taxonomy)
        print(json.dumps(budget, indent=2))
        return 0

    if args.run_pass == "0":
        print(f"Pass 0 complete: audited={pass0['total_audited']}, fixed={pass0['auto_fixed_count']}, flagged={pass0['flagged_count']}")
        return 0

    resume = not args.no_resume
    ckpt = CheckpointStore(DEFAULT_CHECKPOINT_DB)
    pacer = RateLimitPacer()
    limit = args.limit if args.limit > 0 else None

    adjudications: List[Dict[str, Any]] = []
    triages: List[Dict[str, Any]] = []
    counterparts: List[Dict[str, Any]] = []

    if args.run_pass in {"all", "1", "2"}:
        api_key = resolve_groq_api_key(REPO_ROOT)
        if not api_key:
            print("ERROR: GROQ_API_KEY not found in environment or .streamlit/secrets.toml.", file=sys.stderr)
            return 1
        from groq import Groq

        client = Groq(api_key=api_key)
        gemini_key = resolve_gemini_api_key(REPO_ROOT)

        if args.run_pass in {"all", "1"}:
            _, adjudications = run_pass1(
                pass0, bank_df, taxonomy, client, ckpt, pacer, gemini_key=gemini_key, resume=resume, limit=limit
            )
        if args.run_pass in {"all", "2"}:
            if not adjudications:
                for pl in ckpt.load_stage_payloads("stage1b"):
                    adjudications.extend(pl.get("adjudications", []) or [])
            triages, counterparts = run_pass2(
                pass0, adjudications, client, ckpt, pacer, gemini_key=gemini_key, resume=resume, limit=limit
            )

    if args.run_pass in {"all", "3"}:
        if not adjudications:
            for pl in ckpt.load_stage_payloads("stage1b"):
                adjudications.extend(pl.get("adjudications", []) or [])
        if not triages:
            for pl in ckpt.load_stage_payloads("stage2a"):
                triages.extend(pl.get("triages", []) or [])
        if not counterparts:
            for pl in ckpt.load_stage_payloads("stage2b"):
                counterparts.extend(pl.get("counterparts", []) or [])
        rep = run_pass3_materialize(bank_df, pass0, adjudications, triages, counterparts, taxonomy, ckpt=ckpt)
        print(json.dumps(rep, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
