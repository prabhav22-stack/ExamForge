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
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from tools import qb_review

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
    clean = " ".join(body.split())
    if len(clean) <= window:
        return clean
    lower = clean.lower()
    best_pos = 0
    for term in anchor_terms:
        pos = lower.find(term.lower())
        if pos != -1:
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


def vector_matches(db, rows):
    """Rank cached passages in bounded batches, without using the answer key."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = db.execute("""SELECT passages.url,page,body,hash FROM passages
                       JOIN sources ON passages.url=sources.url ORDER BY passages.rowid""").fetchall()
    if not docs:
        for _ in rows:
            yield []
        return
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32)
    index = vec.fit_transform(d[2] for d in docs).T.tocsr()
    for start in range(0, len(rows), 128):
        items = [json.loads(row[-1])["original"] for row in rows[start:start+128]]
        queries = [o["question"] + " " + o["question"] + " " +
                   " ".join(o[k] for k in "ABCD") for o in items]
        for scores in vec.transform(queries) @ index:
            top = scores.data.argsort()[::-1][:8]
            yield [docs[scores.indices[k]] for k in top if scores.data[k] > 0]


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
        excerpt = extract_excerpt(body, ans_tokens[:4] + stem_tokens[:4])
        body_lower = excerpt.lower()
        body_words = set(re.findall(r"[a-z0-9]+", body_lower))
        stem_hits = stem_set & body_words
        ans_hits = ans_set & body_words
        stem_cov = len(stem_hits) / max(1, len(stem_set))
        ans_cov = len(ans_hits) / max(1, len(ans_set))
        exact_ans = bool(len(ans_norm) >= 4 and f" {ans_norm} " in
                         " " + " ".join(re.findall(r"[a-z0-9]+", body_lower)) + " ")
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


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Triage pending QB questions against cached FTS5 sources.")
    parser.add_argument("--subject", action="append", help="Limit triage to specific subject(s).")
    parser.add_argument("--limit", type=int, help="Optional cap on processed questions (for testing).")
    parser.add_argument("--fts", action="store_true", help="Use per-question FTS for small runs.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for triage JSONL/summary.")
    args = parser.parse_args()

    db = qb_review.connect()
    try:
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

        buckets: dict[str, list[dict]] = {"A": [], "B": [], "C": []}
        by_subject: dict[str, Counter] = defaultdict(Counter)
        unmatched_terms: dict[str, Counter] = defaultdict(Counter)

        matches = None if args.fts else vector_matches(db, rows)
        for idx, (qid, subject, priority, cluster, raw_item) in enumerate(rows, 1):
            item = json.loads(raw_item)
            orig = item["original"]
            stem = orig["question"]
            ans_raw = orig.get(orig.get("key", ""), "")
            stem_tokens = tokenize(stem)
            ans_tokens = tokenize(ans_raw)

            struct_reasons = has_structural_issue(item)
            cands = retrieve_candidates(db, stem_tokens, ans_tokens, ans_raw,
                                        matches=next(matches) if matches is not None else None)
            bucket = classify(cands, struct_reasons, ans_tokens)
            if bucket == "A" and re.search(r"\b(not|except|incorrect|false|least)\b", stem, re.I):
                bucket = "C"
                struct_reasons.append("negative_stem")

            rec = {
                "id": qid,
                "subject": subject,
                "cluster": cluster,
                "bucket": bucket,
                "original": orig,
                "candidates": cands[:2] if bucket != "B" else cands[:1],
            }
            if struct_reasons:
                rec["flags"] = struct_reasons
            buckets[bucket].append(rec)
            by_subject[subject][bucket] += 1
            if bucket == "B":
                for t in stem_tokens[:6]:
                    unmatched_terms[subject][t] += 1

            if idx % 1000 == 0:
                print(f"  processed {idx}/{len(rows)}...", flush=True)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        for b in ("A", "B", "C"):
            buckets[b].sort(key=lambda r: (r["subject"], r["cluster"], r["id"]))
            write_jsonl(args.out_dir / f"bucket_{b}.jsonl", buckets[b])

        summary = {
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
        (args.out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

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
