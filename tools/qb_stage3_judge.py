"""Stage 3: Checkpointed stateless batch judge for triaged QB questions.

Reads pre-packed items from outputs/qb-master/workbench/triage/bucket_<A|B|C>.jsonl
(each already carrying exact cached excerpt(s), url, page, hash from Stage 2), calls
Gemini API directly in large stateless batches (default 25 Qs/call), validates every
citation strictly against reviews.sqlite FTS5 passages, and checkpoints every batch
immediately to JSONL.

Does NOT touch reviews.sqlite, the ledger, or any bank file unless --submit is passed.
Never runs apply --commit. All Revised items remain awaiting independent approval.

Usage:
  python -m tools.qb_stage3_judge --bucket A --dry-run
  $env:GEMINI_API_KEY="..."; python -m tools.qb_stage3_judge --bucket A --batch-size 25
  python -m tools.qb_stage3_judge --bucket A --submit --reviewer stage3-flash-lite
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from tools import qb_review

TRIAGE_DIR = qb_review.ROOT / "triage"
DEFAULT_MODEL = "gemini-2.5-flash-lite"

SYSTEM_PROMPT = """You are a strict BPSC Prelims question verifier for ExamForge.
You are given a batch of MCQs. Each MCQ includes `original` (question, A, B, C, D, key, explanation)
and `candidates` (pre-fetched verbatim excerpts from cached authoritative HTTPS sources).

Rules (ZERO guessing, ZERO hallucinated citations):
1. Judge EACH question strictly against its provided `candidates` excerpt(s) and factual accuracy.
2. Allowed `decision` values:
   - "Supported": The provided candidate excerpt directly proves the keyed answer is factually right, options A-D are unambiguous, explanation matches the key, and topic_fit is reasonable.
   - "Revised": There is a clear, fixable defect (typo, stray OCR text, inverted stem, wrong explanation, or wrong key) supported by the candidate excerpt. Put ONLY changed fields in `changes` (keys from question, A, B, C, D, key, explanation).
   - "Ambiguous": Multiple options could be correct, no option is correct, or wording is too defective/circular to answer safely.
   - "Outdated": Fact was true historically but is superseded by current data/law.
   - "Unverifiable": The provided candidate excerpt does NOT directly prove the keyed answer (e.g., off-topic or partial match only). Leave `changes` as {}.
3. For "Supported" or "Revised":
   - Set `citation_index` to the 0-based index of the candidate excerpt that proves your judgment.
   - Set `excerpt` to an EXACT verbatim substring (>=20 characters) copied character-for-character from that candidate's `excerpt` field.
   - Fill EVERY key in `checks` (question, A, B, C, D, key, explanation, unique_answer, topic_fit) with a concise, specific assessment.
4. For "Ambiguous", "Outdated", or "Unverifiable": set `citation_index` to -1, `excerpt` to "", `changes` to {}.
5. Return ONLY valid JSON: an object {"results": [ ... ]} with one object per input question ID in the exact format:
{
  "id": "QB_ET-XXXX",
  "decision": "Supported|Revised|Ambiguous|Outdated|Unverifiable",
  "evidence": "concise factual reasoning",
  "citation_index": 0,
  "excerpt": "exact verbatim >=20-char substring from candidate",
  "changes": {},
  "checks": {
    "question": "...", "A": "...", "B": "...", "C": "...", "D": "...",
    "key": "...", "explanation": "...", "unique_answer": "...", "topic_fit": "..."
  }
}"""


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def resolve_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    # Optional fallback to project helper if present, without printing secrets.
    try:
        from backend.workspace_service import resolve_gemini_api_key  # type: ignore

        key = (resolve_gemini_api_key() or "").strip()
    except Exception:
        key = ""
    return key


def payload(batch):
    payload_items = []
    for rec in batch:
        cands = [
            {"index": i, "url": c["url"], "page": c["page"], "excerpt": c["excerpt"]}
            for i, c in enumerate(rec.get("candidates") or [])
        ]
        payload_items.append(
            {
                "id": rec["id"],
                "subject": rec["subject"],
                "original": rec["original"],
                "flags": rec.get("flags", []),
                "candidates": cands,
            }
        )

    return json.dumps(payload_items, ensure_ascii=False, separators=(",", ":"))


def call_gemini(api_key: str, model: str, batch: list[dict]) -> list[dict]:
    """One request per batch. A failed batch stays pending for a later run."""
    import requests

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": "Verify the following batch of BPSC questions:\n"
                        + payload(batch)
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    resp = requests.post(url, headers={"x-goog-api-key": api_key}, allow_redirects=False,
                         json=body, timeout=120)
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini HTTP {resp.status_code}. Stopping without paid retries.")
    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(text)
    results = parsed.get("results") if isinstance(parsed, dict) else parsed
    if not isinstance(results, list):
        raise ValueError("Model JSON missing results list")
    return results


def verify_excerpt_in_db(db, url: str, page: int, h: str, excerpt: str) -> bool:
    quote = " ".join((excerpt or "").split())
    if len(quote) < 20:
        return False
    return bool(
        db.execute(
            """SELECT 1 FROM passages JOIN sources ON passages.url=sources.url
               WHERE passages.url=? AND page=? AND hash=? AND instr(body,?)>0""",
            (url, page, h, quote),
        ).fetchone()
    )


def normalize_result(db, rec: dict, raw: dict, reviewer: str) -> dict:
    qid = rec["id"]
    verdict = str(raw.get("decision") or "Unverifiable").strip()
    if verdict not in ("Supported", "Revised", "Ambiguous", "Outdated", "Unverifiable"):
        verdict = "Unverifiable"
    evidence = str(raw.get("evidence") or "").strip() or f"Stage-3 {verdict}."
    changes = raw.get("changes") if isinstance(raw.get("changes"), dict) else {}
    changes = {k: str(v) for k, v in changes.items() if k in qb_review.FIELDS}
    if verdict != "Revised":
        changes = {}

    raw_checks = raw.get("checks") if isinstance(raw.get("checks"), dict) else {}
    checks = {
        k: str(raw_checks.get(k) or "").strip()
        for k in [*qb_review.FIELDS, "unique_answer", "topic_fit"]
    }

    citations = []
    if verdict in ("Supported", "Revised"):
        cands = rec.get("candidates") or []
        cidx = raw.get("citation_index", -1)
        if isinstance(cidx, int) and 0 <= cidx < len(cands):
            cand = cands[cidx]
            quote = str(raw.get("excerpt") or "").strip()
            if quote not in cand["excerpt"] or not verify_excerpt_in_db(db, cand["url"], cand["page"], cand["hash"], quote):
                quote = ""
            if quote:
                citations.append(
                    {
                        "url": cand["url"],
                        "page": cand["page"],
                        "hash": cand["hash"],
                        "excerpt": quote,
                    }
                )
        if not citations:
            # Never submit Supported/Revised without a verified cached passage.
            verdict = "Unverifiable"
            changes = {}
            evidence = f"[auto-demoted: citation failed DB check] {evidence}"

    return {
        "id": qid,
        "subject": rec["subject"],
        "reviewer": reviewer,
        "original": rec["original"],
        "decision": verdict,
        "evidence": evidence,
        "citations": citations,
        "changes": changes,
        "checks": checks,
    }


def submit_results(db, results_path: Path, reviewer: str) -> None:
    rows = load_jsonl(results_path)
    if not rows:
        print("No checkpointed results to submit.")
        return

    submitted = 0
    already = 0
    skipped_invalid = 0
    counts = Counter()

    for form in rows:
        qid = form["id"]
        row = db.execute("SELECT item, owner, decision FROM jobs WHERE id=?", (qid,)).fetchone()
        if not row:
            skipped_invalid += 1
            continue
        item_raw, owner, existing_dec = row
        if existing_dec:
            already += 1
            continue
        if owner and owner != reviewer:
            print(f"  [skip-owned] {qid} owned by {owner}")
            skipped_invalid += 1
            continue
        item = json.loads(item_raw)
        if item["original"] != form["original"]:
            print(f"  [skip-stale] {qid}")
            skipped_invalid += 1
            continue

        try:
            qb_review.validate(db, item, form)
        except Exception as exc:
            print(f"  [invalid] {qid} ({form['decision']}): {exc}")
            skipped_invalid += 1
            continue

        if form.get("reviewer") != reviewer or not reviewer.strip():
            skipped_invalid += 1
            continue
        with db:
            db.execute("BEGIN IMMEDIATE")
            claimed = db.execute("""UPDATE jobs SET owner=? WHERE id=? AND decision IS NULL
                                    AND (owner IS NULL OR owner=?)""", (reviewer, qid, reviewer))
            if not claimed.rowcount:
                skipped_invalid += 1
                continue
            qb_review.submit_locked(db, [form])
        submitted += 1
        counts[form["decision"]] += 1

    print(
        f"\nSubmit complete: submitted={submitted} {dict(counts)}, "
        f"already_submitted={already}, skipped_invalid={skipped_invalid}"
    )
    if counts.get("Revised"):
        print(f"NOTE: {counts['Revised']} Revised item(s) await independent approval (cannot self-approve).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3: Checkpointed Gemini batch judge for QB triage buckets.")
    parser.add_argument("--bucket", choices=["A", "B", "C"], default="A", help="Triage bucket to judge.")
    parser.add_argument("--subject", action="append", help="Filter to specific subject(s).")
    parser.add_argument("--batch-size", type=int, default=25, help="Questions per stateless API call.")
    parser.add_argument("--max-calls", type=int, default=1, help="Hard request cap per run (default 1, no retries).")
    parser.add_argument("--limit", type=int, help="Max questions to judge in this run.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini API model name.")
    parser.add_argument("--reviewer", default="stage3-flash-lite", help="Reviewer label for packets/submissions.")
    parser.add_argument("--out", type=Path, help="Checkpoint JSONL output path.")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds to pause between API calls.")
    parser.add_argument("--dry-run", action="store_true", help="Plan batches without calling Gemini API.")
    parser.add_argument("--submit", action="store_true", help="Validate and submit checkpointed results into reviews.sqlite.")
    args = parser.parse_args()
    if args.max_calls < 0 or args.batch_size < 1 or (args.limit is not None and args.limit < 0):
        parser.error("Use a positive batch size and nonnegative limits.")
    if args.dry_run and args.submit:
        parser.error("Dry run cannot submit decisions.")

    in_path = TRIAGE_DIR / f"bucket_{args.bucket}.jsonl"
    if not in_path.exists():
        print(f"Missing triage file: {in_path}. Run `python -m tools.qb_triage` first.", file=sys.stderr)
        return 1

    out_path = args.out or (TRIAGE_DIR / f"stage3_bucket_{args.bucket}_results.jsonl")
    db = qb_review.connect()
    try:
        if args.submit:
            submit_results(db, out_path, args.reviewer)
            return 0

        all_items = load_jsonl(in_path)
        if args.subject:
            allowed = {s.upper() for s in args.subject}
            all_items = [r for r in all_items if r["subject"] in allowed]

        done_ids = {r["id"] for r in load_jsonl(out_path)}
        available = dict(db.execute(
            "SELECT id,item FROM jobs WHERE decision IS NULL AND owner IS NULL"))
        hashes = dict(db.execute("SELECT url,hash FROM sources"))
        pending = []
        for r in all_items:
            i = r["id"]
            if i in done_ids or i not in available:
                continue
            if json.loads(available.pop(i))["original"] != r["original"]:
                continue
            r["candidates"] = [c for c in r["candidates"] if hashes.get(c["url"]) == c["hash"]
                               and c["stem_cov"] > 0 and c["hits"] >= 2]
            if r["candidates"]:
                pending.append(r)
        cap = args.max_calls * args.batch_size
        if args.limit is not None:
            cap = min(cap, args.limit)
        print(f"Eligible with current evidence: {len(pending)}. Request cap: {args.max_calls}.")
        pending = pending[:cap]

        n_batches = (len(pending) + args.batch_size - 1) // args.batch_size if pending else 0
        print(
            f"Bucket {args.bucket}: total={len(all_items)}, already_checkpointed={len(done_ids)}, "
            f"to_judge={len(pending)}, batches={n_batches} (size={args.batch_size}, model={args.model})"
        )
        print(f"Checkpoint file: {out_path}")

        if args.dry_run or not pending:
            if pending:
                size = sum(len(payload(pending[j:j+args.batch_size]).encode())
                           for j in range(0, len(pending), args.batch_size))
                print(f"Question payloads: {size / 1024:.1f} KiB excluding instructions and responses.")
            return 0

        api_key = resolve_api_key()
        if not api_key:
            print("GEMINI_API_KEY not set in environment. Export it and re-run.", file=sys.stderr)
            return 2

        total_counts = Counter()
        for b_idx in range(n_batches):
            batch = pending[b_idx * args.batch_size : (b_idx + 1) * args.batch_size]
            print(f"[batch {b_idx + 1}/{n_batches}] judging {len(batch)} items...", flush=True)
            raw_results = call_gemini(api_key, args.model, batch)
            raw_by_id = {str(r.get("id")): r for r in raw_results if isinstance(r, dict)}

            normalized = []
            batch_counts = Counter()
            for rec in batch:
                raw = raw_by_id.get(rec["id"])
                if not raw:
                    continue
                norm = normalize_result(db, rec, raw, args.reviewer)
                normalized.append(norm)
                batch_counts[norm["decision"]] += 1
                total_counts[norm["decision"]] += 1

            append_jsonl(out_path, normalized)
            print(
                f"  saved {len(normalized)}/{len(batch)} -> {dict(batch_counts)}",
                flush=True,
            )
            if args.sleep > 0 and b_idx + 1 < n_batches:
                time.sleep(args.sleep)

        print(f"\nDone: checkpointed {sum(total_counts.values())} items -> {dict(total_counts)}")
        print(f"Next: python -m tools.qb_stage3_judge --bucket {args.bucket} --submit")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
