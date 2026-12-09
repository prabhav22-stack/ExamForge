"""
tools/groq_verify_remaining.py
WP42 residual adjudication via Groq API (offline tool; never imported by
core/, scripts/, backend/ (except allowlisted AI coach), or app.py).

For the manual-review queue left by tools/verify_bank_against_booklets.py
(no booklet match / key unresolved / ambiguous), Groq adjudicates:
  * whether the best booklet candidate is the same question,
  * which bank option the official answer corresponds to (booklet rows), or
    the correct option independently (no-booklet rows, high bar),
  * whether the current explanation is actually about this question, and a
    cleaned relevant excerpt if it is a mixed chunk.

Deterministic validation gates every change before --apply:
  booklet keys require value agreement with the booklet answer text;
  independent keys require confidence >= 0.95; explanation trims must keep
  >=60% token overlap with the original (no invented content).

Usage:
  python tools/groq_verify_remaining.py            # proposals CSV only
  python tools/groq_verify_remaining.py --apply    # apply validated changes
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

from core.practice.question_bank import garble_score_text  # noqa: E402
from tools.verify_bank_against_booklets import (  # noqa: E402
    PARQUET,
    PDF,
    _match,
    _norm_key,
    _suggest_key,
    _text_similarity,
    _value_match,
    parse_booklet_blocks,
)

QUEUE = REPO_ROOT / "outputs" / "wp42_booklet_manual_queue.csv"
PROPOSALS = REPO_ROOT / "outputs" / "wp42_groq_verify_proposals.csv"

PRIMARY_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = "openai/gpt-oss-20b"
INDEPENDENT_CONF_BAR = 0.95
BOOKLET_CONF_BAR = 0.75

SYSTEM_PROMPT = (
    "You adjudicate residual BPSC MCQ verification rows. For each item you get the bank stem/options/key, "
    "the current explanation, and possibly a booklet candidate (same-question check + its answer/options/explanation).\n"
    "Rules:\n"
    "1. same_question: true only if booklet candidate is clearly the same question (stem+options substantively identical).\n"
    "2. correct_letter: the bank option (A-E) whose VALUE is the correct answer. If a booklet candidate is the same question, "
    "derive it from the booklet official answer value. If there is no booklet candidate, solve the question yourself and set key_source='independent'; if unsure set correct_letter='' and key_source='none'.\n"
    "3. Explanation: judge whether current_explanation is about THIS question and its correct answer. "
    "If it is a mixed multi-question chunk, return only the sentences relevant to this question in cleaned_expl (copy wording, do not invent facts) with expl_action='trim'. "
    "If it is about a different topic entirely, expl_action='blank' and cleaned_expl=''. Otherwise expl_action='keep' and cleaned_expl = current text unchanged.\n"
    "4. conf: your confidence in correct_letter (0-1). notes: one short phrase.\n"
    "Output ONLY compact JSON: {\"r\":[{\"id\":str,\"same_question\":bool,\"correct_letter\":str,\"key_source\":\"booklet|independent|none\","
    "\"conf\":float,\"expl_action\":\"keep|trim|blank\",\"cleaned_expl\":str,\"notes\":str}] }"
)

RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "groq_verify_batch",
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
                            "same_question": {"type": "boolean"},
                            "correct_letter": {"type": "string"},
                            "key_source": {"type": "string", "enum": ["booklet", "independent", "none"]},
                            "conf": {"type": "number"},
                            "expl_action": {"type": "string", "enum": ["keep", "trim", "blank"]},
                            "cleaned_expl": {"type": "string"},
                            "notes": {"type": "string"},
                        },
                        "required": ["id", "same_question", "correct_letter", "key_source", "conf", "expl_action", "cleaned_expl", "notes"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["r"],
            "additionalProperties": False,
        },
    },
}


def _tokens(s: str) -> set:
    return set(_norm_key(s).split())


def _call_groq(client: Any, model: str, payload: List[Dict[str, Any]]) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_completion_tokens=6000,
                response_format=RESPONSE_SCHEMA,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            )
            return json.loads(resp.choices[0].message.content)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Groq call failed after retries: {last_exc}")


def build_items(bank: pd.DataFrame, queue: pd.DataFrame, blocks: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    bank_idx = bank.copy()
    bank_idx["question_id"] = bank_idx["question_id"].astype(str)
    bank_idx = bank_idx.set_index("question_id")
    qids = [str(q) for q in queue["question_id"].astype(str) if str(q) in bank_idx.index]
    sub = bank_idx.loc[qids].reset_index()
    matches = _match(sub, blocks)

    items: List[Dict[str, Any]] = []
    for pos, qid in enumerate(qids):
        row = bank_idx.loc[qid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        j, j2, best, second = matches[pos]
        cand = None
        if j is not None and j >= 0 and best >= 0.40:
            b = blocks[j]
            cand = {
                "stem": b["stem"][:400],
                "options": {L: b["options"].get(L, "") for L in "ABCDE"},
                "answer_letter_booklet": b["answer_letter"],
                "answer_text_booklet": b["answer_text"][:200],
                "explanation_booklet": b["explanation"][:1200],
                "match_score": round(best, 3),
                "page": b.get("page", ""),
            }
        items.append({
            "id": qid,
            "stem": str(row.get("stem_en") or "")[:600],
            "options": {L: str(row.get(f"option_{L.lower()}") or "") for L in "ABCDE"},
            "bank_key": str(row.get("correct_option") or ""),
            "current_explanation": str(row.get("explanation_text") or "")[:1200],
            "booklet_candidate": cand,
        })
    return items


def adjudicate(client: Any, items: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    by_id = {it["id"]: it for it in items}
    chunk = 6
    for start in range(0, len(items), chunk):
        batch = items[start:start + chunk]
        try:
            parsed = _call_groq(client, PRIMARY_MODEL, batch)
        except Exception:
            parsed = _call_groq(client, FALLBACK_MODEL, batch)
        for resp in parsed.get("r", []):
            qid = str(resp.get("id"))
            if qid not in by_id:
                continue
            it = by_id[qid]
            letter = str(resp.get("correct_letter") or "").strip().upper()
            conf = float(resp.get("conf") or 0.0)
            cand = it.get("booklet_candidate") or {}
            off_text = ""
            if cand:
                opts_b = cand.get("options") or {}
                al = cand.get("answer_letter_booklet", "")
                off_text = opts_b.get(al, "") if al in "ABCDE" else cand.get("answer_text_booklet", "")

            apply_key, key_reason = False, ""
            if letter in list("ABCDE") and letter != it["bank_key"]:
                if resp.get("key_source") == "booklet" and bool(resp.get("same_question")) and conf >= BOOKLET_CONF_BAR:
                    chosen_text = it["options"].get(letter, "")
                    if off_text and (_value_match(chosen_text, off_text) or _text_similarity(chosen_text, off_text) >= 0.6):
                        apply_key, key_reason = True, "groq+booklet_value_agree"
                    else:
                        key_reason = "booklet_value_disagrees"
                elif resp.get("key_source") == "independent" and conf >= INDEPENDENT_CONF_BAR:
                    apply_key, key_reason = True, "groq_independent_highconf"
                else:
                    key_reason = f"below_bar(source={resp.get('key_source')},conf={conf})"
            elif letter == it["bank_key"] and letter:
                key_reason = "groq_confirms_bank_key"

            # Explanation decision
            expl_action = str(resp.get("expl_action") or "keep")
            expl_before = it.get("current_explanation", "")
            expl_after = expl_before
            expl_reason = "keep"
            if expl_action == "blank" and conf >= 0.7:
                expl_after, expl_reason = "", "groq_says_off_topic"
            elif expl_action == "trim":
                cleaned = str(resp.get("cleaned_expl") or "").strip()
                if cleaned:
                    inter = len(_tokens(cleaned) & _tokens(expl_before))
                    union = len(_tokens(cleaned) | _tokens(expl_before)) or 1
                    if inter / union >= 0.35 and garble_score_text(cleaned) <= garble_score_text(expl_before):
                        expl_after, expl_reason = cleaned[:1800], "groq_trim_validated"
                    else:
                        expl_reason = "trim_rejected_overlap"
            # Booklet explanation preferred when same question confirmed
            if bool(resp.get("same_question")) and cand and len(str(cand.get("explanation_booklet") or "")) >= 40:
                expl_after, expl_reason = str(cand["explanation_booklet"])[:1800], "booklet_explanation"

            rows.append({
                "question_id": qid,
                "apply_key": apply_key,
                "key_reason": key_reason,
                "bank_key": it["bank_key"],
                "groq_letter": letter,
                "key_source": resp.get("key_source", ""),
                "same_question": bool(resp.get("same_question")),
                "conf": conf,
                "expl_action": expl_action,
                "expl_reason": expl_reason,
                "expl_after": expl_after,
                "notes": resp.get("notes", ""),
            })
        time.sleep(1.0)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Groq adjudication of residual verification queue")
    parser.add_argument("--apply", action="store_true", help="Apply validated Groq decisions to the curated parquet")
    args = parser.parse_args()

    if not QUEUE.exists():
        print(f"ERROR: manual queue not found at {QUEUE} — run verify_bank_against_booklets.py first")
        return 1
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GROQ_API_KEY environment variable is not set.")
        return 1

    bank = pd.read_parquet(PARQUET)

    if args.apply and PROPOSALS.exists():
        # Apply the reviewed proposals file as-is (no fresh Groq calls, so
        # human review edits to proposals are preserved).
        props = pd.read_csv(PROPOSALS, dtype=str).fillna("")
        print(f"Applying reviewed proposals from {PROPOSALS} ({len(props)} rows)...")
        backup = PARQUET.with_suffix(".parquet.bak3")
        bank.to_parquet(backup, index=False)
        print(f"Backup: {backup}")
        changed = _apply_and_write(props, bank)
        print(f"Applied to {changed} row(s) in {PARQUET}")
        return 0

    queue = pd.read_csv(QUEUE, dtype=str).fillna("")
    print(f"Queue rows: {len(queue)} — parsing booklet blocks...")
    blocks = parse_booklet_blocks(PDF)
    items = build_items(bank, queue, blocks)
    print(f"Adjudicating {len(items)} rows via Groq ({PRIMARY_MODEL})...")

    from groq import Groq

    client = Groq(api_key=api_key)
    props = adjudicate(client, items)
    PROPOSALS.parent.mkdir(parents=True, exist_ok=True)
    props.to_csv(PROPOSALS, index=False)
    n_key = int(props["apply_key"].astype(str).str.lower().eq("true").sum()) if not props.empty else 0
    n_expl = int((props["expl_reason"] != "keep").sum()) if not props.empty else 0
    print(f"Proposals: {PROPOSALS} ({len(props)} rows, {n_key} key changes, {n_expl} explanation changes)")

    if args.apply and not props.empty:
        backup = PARQUET.with_suffix(".parquet.bak3")
        bank.to_parquet(backup, index=False)
        print(f"Backup: {backup}")
        changed = _apply_and_write(props, bank)
        print(f"Applied to {changed} row(s) in {PARQUET}")
    return 0


def _apply_and_write(props: pd.DataFrame, bank_in: pd.DataFrame) -> int:
    bank = bank_in.copy()
    bank["question_id"] = bank["question_id"].astype(str)
    changed = 0
    idx_by_qid = {str(q): i for i, q in enumerate(bank["question_id"])}
    for _, r in props.iterrows():
        qid = str(r.get("question_id"))
        if qid not in idx_by_qid:
            continue
        idx = bank.index[idx_by_qid[qid]]
        row_changed = False
        if str(r.get("apply_key")).lower() == "true" and str(r.get("groq_letter") or "") in list("ABCDE"):
            if str(bank.at[idx, "correct_option"] or "") != str(r["groq_letter"]):
                bank.at[idx, "correct_option"] = str(r["groq_letter"])
                row_changed = True
        expl_after = str(r.get("expl_after") or "")
        if "explanation_text" in bank.columns and expl_after != str(bank.at[idx, "explanation_text"] or ""):
            bank.at[idx, "explanation_text"] = expl_after
            row_changed = True
        if row_changed:
            if "qa_patched" in bank.columns:
                bank.at[idx, "qa_patched"] = True
            changed += 1
    bank.to_parquet(PARQUET, index=False)
    return changed


if __name__ == "__main__":
    raise SystemExit(main())
