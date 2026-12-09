"""
tools/groq_garble_repair.py
WP42 Garble Repair via Groq API (strictly offline tooling — never imported
by core/, scripts/, backend/ (except the allowlisted AI coach), or app.py).

Takes the rows the deterministic garble pass could NOT fully repair
(quarantined after repair, or carrying unresolved garbled tokens) and asks
Groq (temperature 0, strict JSON schema) to fix ONLY OCR/extraction garble:
broken spellings, lost letters, mangled punctuation/digit separators.
Meaning, numbers, option order and the answer key must not change.

Workflow mirrors tools/groq_label_auditor.py:
  1. default run  -> writes proposals to outputs/wp42_groq_garble_proposals.csv
     (nothing is mutated)
  2. --promote    -> applies VALIDATED proposals into
     data/processed/practice_bank_curated.parquet (backup .bak written first)

Validation (deterministic, zero-LLM): garble score must not increase, the
digit sequence of every option must be preserved, stem length ratio must be
sane, and no new garble artifacts may appear. Failing rows keep their
deterministic-repair text.

Reads GROQ_API_KEY strictly from the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.practice.question_bank import (  # noqa: E402
    _repair_percent_options,
    _sanitize_bank_text,
    compute_garble_scores,
    garble_score_text,
)

PARQUET = REPO_ROOT / "data" / "processed" / "practice_bank_curated.parquet"
PROPOSALS = REPO_ROOT / "outputs" / "wp42_groq_garble_proposals.csv"

PRIMARY_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = (
    "You repair OCR/PDF-extraction garble in BPSC MCQ text. Rules:\n"
    "1. Fix ONLY extraction damage: misspelled/broken words, lost letters, "
    "mangled punctuation or digit separators, stray symbols replacing letters.\n"
    "2. NEVER change meaning, facts, numbers, names, option order, or which option is correct. "
    "Digits inside options must stay the same digits (only separators like - / • between them may become . or be cleaned).\n"
    "3. If a field cannot be confidently repaired (e.g. glyphs truly lost), return it UNCHANGED and set irreparable=true with a short note.\n"
    "4. Explanation: if it is a long multi-question chunk, return only the segment relevant to this question; "
    "if it is about a different topic entirely, return empty string and expl_action='blank'; otherwise keep it (cleaned).\n"
    "5. Output ONLY compact JSON: {\"r\":[{\"id\":str,\"stem\":str,\"a\":str,\"b\":str,\"c\":str,\"d\":str,\"e\":str,"
    "\"expl\":str,\"expl_action\":\"keep|trim|blank\",\"conf\":float,\"irreparable\":bool,\"notes\":str}] }"
)

RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "garble_repair_batch",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "r": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "stem": {"type": "string"},
                            "a": {"type": "string"},
                            "b": {"type": "string"},
                            "c": {"type": "string"},
                            "d": {"type": "string"},
                            "e": {"type": "string"},
                            "expl": {"type": "string"},
                            "expl_action": {"type": "string", "enum": ["keep", "trim", "blank"]},
                            "conf": {"type": "number"},
                            "irreparable": {"type": "boolean"},
                            "notes": {"type": "string"},
                        },
                        "required": ["id", "stem", "a", "b", "c", "d", "e", "expl", "expl_action", "conf", "irreparable", "notes"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["r"],
            "additionalProperties": False,
        },
    },
}


def _digits_only(s: Any) -> str:
    return re.sub(r"\D", "", str(s or ""))


def _validate(repaired: Dict[str, Any], original: Dict[str, Any]) -> tuple[bool, str]:
    """Deterministic acceptance gate for an LLM repair proposal."""
    if bool(repaired.get("irreparable")):
        return False, "llm_flagged_irreparable"
    if float(repaired.get("conf", 0) or 0) < 0.6:
        return False, "low_confidence"
    # Garble must not increase (stem + options)
    before = sum(garble_score_text(original.get(k, "")) for k in ("stem", "a", "b", "c", "d", "e"))
    after = sum(garble_score_text(repaired.get(k, "")) for k in ("stem", "a", "b", "c", "d", "e"))
    if after > before:
        return False, f"garble_increased_{before}->{after}"
    # Digit sequences per option must be preserved (separators may change)
    for k in ("a", "b", "c", "d", "e"):
        if _digits_only(original.get(k, "")) != _digits_only(repaired.get(k, "")):
            return False, f"digits_changed_option_{k}"
    # Stem sanity: length ratio and preserved year/number tokens
    ob, oa = str(original.get("stem", "")), str(repaired.get("stem", ""))
    if ob and oa:
        ratio = len(oa) / max(1, len(ob))
        if ratio < 0.4 or ratio > 2.5:
            return False, "stem_length_ratio"
        if _digits_only(ob) != _digits_only(oa):
            return False, "stem_digits_changed"
    return True, "ok"


def _select_candidates(raw: pd.DataFrame) -> pd.DataFrame:
    """Rows still garbled after deterministic repair, plus word-garble rows."""
    before = compute_garble_scores(raw)
    repaired = _sanitize_bank_text(raw)
    after = compute_garble_scores(repaired)

    keep_idx = []
    for idx in raw.index:
        if float(after.get(idx, 0.0)) >= 3.0:
            keep_idx.append(idx)
        elif float(before.get(idx, 0.0)) >= 5.0:
            # Severely garbled before deterministic repair (e.g. 71st_Q12) —
            # word-level garble may remain even when the artifact score is 0.
            keep_idx.append(idx)
    out = repaired.loc[keep_idx].copy()
    out.attrs["before_scores"] = before
    out.attrs["after_scores"] = after
    return out


def _call_groq(client: Any, model: str, payload: List[Dict[str, Any]]) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_completion_tokens=4000,
                response_format=RESPONSE_SCHEMA,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            )
            return json.loads(resp.choices[0].message.content)
        except Exception as exc:  # noqa: BLE001 - retry/fallback handled by caller
            last_exc = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Groq call failed after retries: {last_exc}")


def build_proposals(client: Any, candidates: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for _, r in candidates.iterrows():
        by_id[str(r["question_id"])] = {
            "stem": str(r.get("stem_en") or ""),
            "a": str(r.get("option_a") or ""), "b": str(r.get("option_b") or ""),
            "c": str(r.get("option_c") or ""), "d": str(r.get("option_d") or ""),
            "e": str(r.get("option_e") or ""),
            "expl": str(r.get("explanation_text") or ""),
        }

    ids = list(by_id.keys())
    chunk = 10
    for start in range(0, len(ids), chunk):
        batch_ids = ids[start:start + chunk]
        payload = []
        for qid in batch_ids:
            rec = by_id[qid]
            payload.append({
                "id": qid, "stem": rec["stem"], "a": rec["a"], "b": rec["b"],
                "c": rec["c"], "d": rec["d"], "e": rec["e"], "expl": rec["expl"][:1200],
            })
        try:
            parsed = _call_groq(client, PRIMARY_MODEL, payload)
        except Exception:
            parsed = _call_groq(client, FALLBACK_MODEL, payload)
        for item in parsed.get("r", []):
            qid = str(item.get("id"))
            if qid not in by_id:
                continue
            ok, why = _validate(item, by_id[qid])
            rows.append({
                "question_id": qid,
                "accepted": ok,
                "reason": why,
                "conf": item.get("conf"),
                "irreparable": bool(item.get("irreparable")),
                "notes": item.get("notes", ""),
                "stem_before": by_id[qid]["stem"],
                "stem_after": item.get("stem", ""),
                "a_before": by_id[qid]["a"], "a_after": item.get("a", ""),
                "b_before": by_id[qid]["b"], "b_after": item.get("b", ""),
                "c_before": by_id[qid]["c"], "c_after": item.get("c", ""),
                "d_before": by_id[qid]["d"], "d_after": item.get("d", ""),
                "e_before": by_id[qid]["e"], "e_after": item.get("e", ""),
                "expl_action": item.get("expl_action", "keep"),
                "expl_after": item.get("expl", "") if item.get("expl_action") != "blank" else "",
            })
        time.sleep(1.0)
    return pd.DataFrame(rows)


def promote(proposals_path: Path) -> int:
    if not proposals_path.exists():
        print(f"No proposals at {proposals_path}")
        return 1
    props = pd.read_csv(proposals_path, dtype=str).fillna("")
    accepted = props[props["accepted"].astype(str).str.lower() == "true"]
    if accepted.empty:
        print("No accepted proposals to promote.")
        return 0
    raw = pd.read_parquet(PARQUET)
    backup = PARQUET.with_suffix(".parquet.bak")
    raw.to_parquet(backup, index=False)
    print(f"Backup written: {backup}")

    colmap = {"stem_after": "stem_en", "a_after": "option_a", "b_after": "option_b",
              "c_after": "option_c", "d_after": "option_d", "e_after": "option_e"}
    raw["question_id"] = raw["question_id"].astype(str)
    accepted_ids = set(accepted["question_id"].astype(str))
    n_changed = 0
    for idx in raw.index:
        qid = str(raw.at[idx, "question_id"])
        if qid not in accepted_ids:
            continue
        prop = accepted[accepted["question_id"] == qid].iloc[0]
        changed = False
        for pcol, bcol in colmap.items():
            if bcol in raw.columns and str(prop.get(pcol, "")) != str(raw.at[idx, bcol] or ""):
                raw.at[idx, bcol] = str(prop.get(pcol, ""))
                changed = True
        if "explanation_text" in raw.columns:
            new_expl = str(prop.get("expl_after") or "")
            if new_expl != str(raw.at[idx, "explanation_text"] or ""):
                raw.at[idx, "explanation_text"] = new_expl
                changed = True
        if changed:
            if "qa_patched" in raw.columns:
                raw.at[idx, "qa_patched"] = True
            n_changed += 1
    raw.to_parquet(PARQUET, index=False)
    print(f"Promoted {n_changed} repaired question(s) into {PARQUET}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Groq garble repair (proposals -> validated promotion)")
    parser.add_argument("--promote", action="store_true", help="Apply accepted proposals to the curated parquet")
    parser.add_argument("--dry-run", action="store_true", help="List candidates only; do not call Groq")
    args = parser.parse_args()

    if not PARQUET.exists():
        print(f"ERROR: curated bank not found at {PARQUET}")
        return 1
    raw = pd.read_parquet(PARQUET)
    candidates = _select_candidates(raw)
    print(f"Candidate rows for Groq repair: {len(candidates)}")
    for qid in candidates["question_id"].astype(str):
        print(f"  - {qid}")

    if args.dry_run:
        return 0
    if args.promote:
        return promote(PROPOSALS)

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GROQ_API_KEY environment variable is not set.")
        return 1
    from groq import Groq

    client = Groq(api_key=api_key)
    proposals = build_proposals(client, candidates)
    PROPOSALS.parent.mkdir(parents=True, exist_ok=True)
    proposals.to_csv(PROPOSALS, index=False)
    n_acc = int((proposals["accepted"].astype(str).str.lower() == "true").sum()) if not proposals.empty else 0
    print(f"Proposals: {PROPOSALS} ({len(proposals)} rows, {n_acc} accepted)")
    if not proposals.empty:
        for _, r in proposals.iterrows():
            print(f"  {r['question_id']}: accepted={r['accepted']} reason={r['reason']} conf={r['conf']}")
            print(f"    stem_after: {str(r['stem_after'])[:130]}")
    print("Re-run with --promote to apply accepted repairs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
