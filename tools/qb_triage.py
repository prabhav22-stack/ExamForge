"""Stage 2: Zero-quota local retrieval and triage of pending QB questions.

Reads unsubmitted rows from outputs/qb-master/workbench/reviews.sqlite, searches the
FTS5 `passages` index already cached in SQLite, extracts verbatim >=20-char candidate
excerpts, and classifies every question into:
  - Bucket C: Structural / flagged defects (needs careful review / revision)
  - Bucket A: Strong local cached match (ready for fast stateless judging, 0 web search)
  - Bucket B: Weak or no local match (needs targeted source caching or web research)

Does NOT modify reviews.sqlite, the ledger, or any question bank file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import time
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from tools import qb_review, qb_local_index as local

OUT_DIR = qb_review.ROOT / "triage"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "between", "both",
    "but", "by", "can", "consider", "correct", "could", "did", "do", "does", "during",
    "each", "either", "following", "for", "from", "given", "has", "have", "he", "her",
    "here", "him", "his", "how", "in", "incorrect", "india", "indian", "into", "is",
    "it", "its", "many", "may", "more", "most", "much", "name", "neither", "no", "not",
    "of", "on", "one", "only", "or", "other", "our", "out", "over", "same", "shall",
    "she", "should", "so", "some", "statement", "statements", "such", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "those", "through",
    "to", "true", "two", "under", "up", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "whose", "why", "will", "with", "within", "without",
    "would", "year", "years",
}

SHUFFLE_HAZARD_RE = re.compile(
    r"\b(all of (?:these|the above)|none of (?:these|the above)|both\s*\(?[a-d]\)?\s*and\s*\(?[a-d]\)?|above mentioned)\b",
    re.IGNORECASE,
)


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    seen = set()
    out = []
    for t in tokens:
        if len(t) < 3 and not t.isdigit():
            continue
        if t in STOPWORDS or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def extract_excerpt(body: str, anchor_terms: list[str], window: int = 260) -> str:
    """Return a clean >=20-char verbatim substring centered around the best term hit."""
    clean = body
    if len(clean) <= window:
        return clean
    lower = clean.lower()
    best_pos = 0
    for term in anchor_terms:
        pos = lower.find(term.lower())
        if (pos != -1 and (not pos or not lower[pos-1].isalnum())
                and (pos+len(term) == len(lower) or not lower[pos+len(term)].isalnum())):
            best_pos = pos
            break
    start = max(0, best_pos - window // 3)
    end = min(len(clean), start + window)
    if start > 0:
        sp = clean.find(" ", start)
        if sp != -1 and sp < start + 25:
            start = sp + 1
    if end < len(clean):
        sp = clean.rfind(" ", start, end)
        if sp != -1 and sp > end - 25:
            end = sp
    excerpt = clean[start:end].strip()
    return excerpt if len(excerpt) >= 20 else clean[:window].strip()


def fts_query(terms: list[str]) -> str:
    safe = []
    for t in terms:
        t = t.replace('"', "").strip()
        if not t:
            continue
        safe.append(f'"{t}"')
    return " OR ".join(safe)


def retrieve_candidates(
    db: sqlite3.Connection,
    stem_tokens: list[str],
    ans_tokens: list[str],
    ans_raw: str,
    limit: int = 8,
    matches=None,
) -> list[dict]:
    query_terms = (ans_tokens[:5] + stem_tokens[:10])[:12]
    q = fts_query(query_terms)
    if not q:
        return []
    try:
        rows = matches if matches is not None else db.execute(
            """SELECT passages.url, passages.page, passages.body, sources.hash
               FROM passages
               JOIN sources ON sources.url = passages.url
               WHERE passages MATCH ?
               ORDER BY bm25(passages)
               LIMIT ?""",
            (q, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return []

    ans_norm = " ".join(re.findall(r"[a-z0-9]+", ans_raw.lower()))
    stem_set = set(stem_tokens)
    ans_set = set(ans_tokens)
    candidates = []
    for url, page, body, h in rows:
        if len(body) < 20:
            continue
        excerpt = extract_excerpt(body, ans_tokens[:4] + stem_tokens[:4], window=340)
        body_lower = excerpt.lower()
        tokens = local.WORDS.findall(body_lower)
        body_words = set(tokens)
        stem_hits = stem_set & body_words
        ans_hits = ans_set & body_words
        stem_cov = len(stem_hits) / max(1, len(stem_set))
        ans_cov = len(ans_hits) / max(1, len(ans_set))
        exact_ans = bool(len(ans_norm) >= 4 and f" {ans_norm} " in
                         " " + " ".join(tokens) + " ")
        score = (3.0 if exact_ans else 0.0) + 2.0 * ans_cov + 1.5 * stem_cov + 0.1 * len(stem_hits | ans_hits)
        candidates.append(
            {
                "url": url,
                "page": page,
                "hash": h,
                "excerpt": excerpt,
                "stem_cov": round(stem_cov, 3),
                "ans_cov": round(ans_cov, 3),
                "exact_ans": exact_ans,
                "hits": len(stem_hits | ans_hits),
                "score": round(score, 3),
            }
        )
    candidates.sort(key=lambda c: (-c["score"], -c["hits"]))
    # Keep alternative sources visible when the top two windows overlap.
    if candidates:
        first = candidates[0]
        for j, c in enumerate(candidates[1:], 1):
            if (c["url"], c["page"]) != (first["url"], first["page"]):
                candidates[1], candidates[j] = c, candidates[1]
                break
    return candidates


def has_structural_issue(item: dict) -> list[str]:
    reasons = list(item.get("flags") or [])
    orig = item["original"]
    options = [orig.get(k, "") for k in ("A", "B", "C", "D")]
    for opt in options:
        if SHUFFLE_HAZARD_RE.search(opt or ""):
            reasons.append("shuffle_hazard_option")
            break
    if SHUFFLE_HAZARD_RE.search(orig.get("question", "")):
        reasons.append("shuffle_hazard_stem")
    if item.get("similar"):
        reasons.append(f"similar:{len(item['similar'])}")
    return list(dict.fromkeys(reasons))


def classify(cands: list[dict], struct_reasons: list[str], ans_tokens: list[str]) -> str:
    if struct_reasons:
        return "C"
    if not cands:
        return "B"
    top = cands[0]
    if top["exact_ans"] and top["stem_cov"] >= 0.40 and top["hits"] >= 3:
        return "A"
    if ans_tokens and top["ans_cov"] >= 0.75 and top["stem_cov"] >= 0.50 and top["hits"] >= 4:
        return "A"
    return "B"


def classify_item(db, item, index):
    o = item["original"]
    stem = tokenize(o["question"])
    options = {k: o[k] for k in "ABCD"}
    answer = options.get(o["key"], "")
    terms = tokenize(answer)
    matches = None
    if index is not None:
        # The explanation supplies search terms only. Support is scored against
        # the actual question and cached source, never against its explanation.
        topics = list(dict.fromkeys(stem + tokenize(o["explanation"])))
        matches = index.search(topics, tokenize(" ".join(options.values())), limit=4)
    cands = retrieve_candidates(db, stem, terms, answer, matches=matches)
    flags = has_structural_issue(item)
    bucket = classify(cands, flags, terms)
    extra = local.safety_flags(o["question"], options, o["key"], cands[0] if bucket == "A" else None)
    flags.extend(extra)
    if flags:
        bucket = "C"
    # Preserve the second local lead even for research items. The paid worker
    # separately filters weak evidence before building its request.
    return dict(bucket=bucket, flags=flags, candidates=cands[:2], alternates=cands[2:4])


def search_cache(db, rows, args, docs, fingerprint):
    """Reuse individual rankings only when source text, code and job all match."""
    if args.fts:
        for row in rows:
            yield classify_item(db, json.loads(row[-1]), None), False
        return
    path = args.out_dir / "matches.jsonl"
    previous = {}
    if path.exists() and not args.rebuild:
        with path.open(encoding="utf8") as stream:
            if stream.readline().strip() == fingerprint:
                for line in stream:
                    i, key, result = json.loads(line)
                    previous[i] = (key, result)
    index = None
    changed = False
    for i, _, _, _, raw in rows:
        key = qb_review.digest(raw.encode())
        old = previous.get(i)
        if old and old[0] == key:
            yield old[1], True
            continue
        if index is None:
            index = local.PassageIndex(docs)
        result = classify_item(db, json.loads(raw), index)
        previous[i] = (key, result)
        changed = True
        yield result, False
    if changed:
        body = "".join(json.dumps([i, *entry], ensure_ascii=False) + "\n" for i, entry in previous.items())
        qb_review.atomic(path, (fingerprint + "\n" + body).encode())


def input_hashes(db, docs, rows):
    signature = hashlib.sha256(Path(__file__).read_bytes() + Path(local.__file__).read_bytes()
                               + Path(qb_review.__file__).read_bytes())
    for url, page, body, h in docs:
        signature.update(f"{url}\0{page}\0{h}\0{body}\0".encode())
    corpus = signature.hexdigest()
    for row in rows:
        signature.update(str(row[:4]).encode())
        signature.update(row[-1].encode())
    for row in db.execute("SELECT id,owner,decision FROM jobs WHERE owner IS NOT NULL OR decision IS NOT NULL ORDER BY id"):
        signature.update(str(row).encode())
    for path in (qb_review.BASE / "full-audit.csv", qb_review.LEDGER):
        if path.exists():
            signature.update(path.read_bytes())
    return corpus, signature.hexdigest()


def output_hashes(folder):
    names = ["bucket_A.jsonl", "bucket_B.jsonl", "bucket_C.jsonl", "summary.json", "research.csv", "bank.csv", "local-leads.csv"]
    return {name: qb_review.digest((folder / name).read_bytes())
            for name in names if (folder / name).exists()}


def csv_report(path, header, rows):
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow(header)
    writer.writerows(rows)
    qb_review.atomic(path, data.getvalue().encode("utf-8-sig"))


def reports(db, folder, buckets, full):
    research = list(local.research_groups(buckets["B"], tokenize))
    csv_report(folder / "research.csv", ["subject", "search_terms", "questions", "ids", "suggested_domains"],
               ((s, label, len(ids), " ".join(ids), qb_review.DOMAINS.get(s, "gov.in"))
                for s, label, ids in research))
    stats = {"research_queries": len(research), "shared_queries": sum(len(ids) > 1 for _, _, ids in research)}
    audit = qb_review.BASE / "full-audit.csv"
    if not full or not audit.exists() or not qb_review.LEDGER.exists():
        return stats
    bank = qb_review.read_csv(audit)
    ledger = qb_review.read_csv(qb_review.LEDGER)
    queued = {r["id"]: r for items in buckets.values() for r in items}
    jobs = {i: (owner, decision) for i, owner, decision in db.execute("SELECT id,owner,decision FROM jobs")}
    counts = Counter()
    rows = []
    for i, row in bank.items():
        rec = queued.get(i)
        owner, decision = jobs.get(i, (None, None))
        prior = ledger.get(i, {})
        action = prior.get("decision", "Source linked" if row.get("source") else "Needs intake")
        reason = row.get("flags", "")
        if action == "Pending":
            if rec:
                action = {"A": "Check excerpt", "B": "Research", "C": "Inspect"}[rec["bucket"]]
                reason = " | ".join(rec["flags"]) or reason
            elif decision:
                action = "Submitted"
            elif owner:
                action = "Assigned"
            else:
                action = "Needs intake"
        elif action == "Unresolved":
            action = "Revisit"
        counts[action] += 1
        rows.append([i, row["subject"], row["status"], action, reason, row["question"],
                     prior.get("review_url") or row.get("source", "")])
    csv_report(folder / "bank.csv", ["id", "subject", "availability", "action", "flags", "question", "source"], rows)
    return dict(stats, bank_total=len(bank), bank_actions=counts)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    qb_review.atomic(path, data.encode("utf-8"))



def main() -> int:
    parser = argparse.ArgumentParser(description="Triage pending QB questions against cached FTS5 sources.")
    parser.add_argument("--subject", action="append", help="Limit triage to specific subject(s).")
    parser.add_argument("--limit", type=int, help="Optional cap on processed questions (for testing).")
    parser.add_argument("--fts", action="store_true", help="Use per-question FTS for small runs.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for triage JSONL/summary.")
    parser.add_argument("--rebuild", action="store_true", help="Ignore previously cached rankings.")
    parser.add_argument("--local-ranker", choices=["flashrank", "fastembed"],
                        help="Add a third local review lead without changing the paid prompt.")
    args = parser.parse_args()
    if args.fts and args.local_ranker:
        parser.error("Local reranking requires the vector shortlist")
    full = not args.subject and args.limit is None
    if not full and args.out_dir == OUT_DIR:
        args.out_dir = OUT_DIR / "subset"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    db = qb_review.connect()
    try:
        db.execute("BEGIN")
        src_count = db.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        psg_count = db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]

        sql = "SELECT id, subject, priority, cluster, item FROM jobs WHERE decision IS NULL AND owner IS NULL"
        params: list = []
        if args.subject:
            marks = ",".join("?" for _ in args.subject)
            sql += f" AND subject IN ({marks})"
            params.extend(s.upper() for s in args.subject)
        sql += " ORDER BY subject, priority DESC, id"
        if args.limit:
            sql += " LIMIT ?"
            params.append(args.limit)

        rows = db.execute(sql, params).fetchall()
        print(f"Cached sources={src_count}, passages={psg_count}, pending_unassigned={len(rows)}", flush=True)
        manifest = args.out_dir / "complete.json"
        docs, corpus, state = [], "", ""
        if not args.fts:
            docs = db.execute("""SELECT passages.url,page,body,hash FROM passages
                                JOIN sources ON passages.url=sources.url ORDER BY passages.rowid""").fetchall()
            corpus, state = input_hashes(db, docs, rows)
            if args.local_ranker:
                from tools import qb_local_models
                state = qb_review.digest(state.encode() + args.local_ranker.encode()
                                         + Path(qb_local_models.__file__).read_bytes())
            if full and not args.rebuild and manifest.exists():
                prior = json.loads(manifest.read_text(encoding="utf8"))
                if prior["state"] == state and prior["files"] == output_hashes(args.out_dir):
                    print(f"Unchanged. Reused {len(rows)} rankings in {time.perf_counter()-started:.3f}s.")
                    return 0

        buckets: dict[str, list[dict]] = {"A": [], "B": [], "C": []}
        by_subject: dict[str, Counter] = defaultdict(Counter)
        unmatched_terms: dict[str, Counter] = defaultdict(Counter)

        reused = 0
        for idx, (result, hit) in enumerate(search_cache(db, rows, args, docs, corpus), 1):
            qid, subject, _, cluster, raw_item = rows[idx-1]
            reused += hit
            orig = json.loads(raw_item)["original"]
            bucket = result["bucket"]
            rec = dict(result, id=qid, subject=subject, cluster=cluster, original=orig)
            buckets[bucket].append(rec)
            by_subject[subject][bucket] += 1
            if bucket == "B":
                for t in tokenize(orig["question"])[:6]:
                    unmatched_terms[subject][t] += 1

            if idx % 1000 == 0:
                print(f"  processed {idx}/{len(rows)}...", flush=True)

        entries = [rec for bucket in buckets.values() for rec in bucket]
        if args.local_ranker:
            qb_local_models.enrich_cached(args.local_ranker, entries, args.out_dir)
        csv_report(args.out_dir / "local-leads.csv",
                   ["id", "subject", "question", "url", "page", "hash", "excerpt"],
                   ((r["id"], r["subject"], r["original"]["question"], lead["url"], lead["page"],
                     lead["hash"], lead["excerpt"]) for r in entries if (lead := r.get("local_lead"))))
        for rec in entries:
            rec.pop("alternates", None)
        for b in ("A", "B", "C"):
            buckets[b].sort(key=lambda r: (r["subject"], r["cluster"], r["id"]))
            write_jsonl(args.out_dir / f"bucket_{b}.jsonl", buckets[b])

        details = reports(db, args.out_dir, buckets, full)
        seconds = round(time.perf_counter() - started, 3)
        print(f"Reused {reused}/{len(rows)} rankings. Local processing {seconds}s.")
        summary = {
            **details,
            "reused": reused,
            "local_ranker": args.local_ranker,
            "extra_leads": sum("local_lead" in r for r in entries),
            "seconds": seconds,
            "sources": src_count,
            "passages": psg_count,
            "total_triaged": len(rows),
            "buckets": {b: len(buckets[b]) for b in ("A", "B", "C")},
            "by_subject": {
                subj: {b: by_subject[subj][b] for b in ("A", "B", "C")}
                for subj in sorted(by_subject)
            },
            "top_unmatched_terms": {
                subj: unmatched_terms[subj].most_common(12)
                for subj in sorted(unmatched_terms)
            },
        }
        qb_review.atomic(args.out_dir / "summary.json", qb_review.encode(summary).encode())
        if full and not args.fts:
            qb_review.atomic(manifest, qb_review.encode(dict(state=state, files=output_hashes(args.out_dir))).encode())

        print("\nTriage summary:")
        print(f"{'SUBJECT':<12} {'A (local)':>10} {'B (search)':>11} {'C (flag)':>9} {'TOTAL':>7}")
        for subj in sorted(by_subject):
            c = by_subject[subj]
            tot = c["A"] + c["B"] + c["C"]
            print(f"{subj:<12} {c['A']:>10} {c['B']:>11} {c['C']:>9} {tot:>7}")
        tot_a, tot_b, tot_c = len(buckets["A"]), len(buckets["B"]), len(buckets["C"])
        tot = tot_a + tot_b + tot_c
        pct_a = (100.0 * tot_a / tot) if tot else 0.0
        print(f"{'TOTAL':<12} {tot_a:>10} {tot_b:>11} {tot_c:>9} {tot:>7}  (Bucket A: {pct_a:.1f}%)")
        print(f"Saved: {args.out_dir}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
