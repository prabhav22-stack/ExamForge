"""Stage 1: Bulk pre-cache authoritative HTTPS sources into the QB review workbench.

Zero LLM quota. Reuses tools.qb_review's allowlist, PDF/HTML extractor, SHA-256 hash,
and FTS5 passage indexer, while tolerating individual download failures.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from tools import qb_review

# Hosts verified to block/fail TLS in this environment; skipped unless --include-blocked.
KNOWN_BLOCKED_HOSTS = {
    "ncert.nic.in",
    "un.org",
    "whc.unesco.org",
    "eci.gov.in",
    "ddnews.gov.in",
    "newsonair.gov.in",
    "ahmedabadcity.gov.in",
}

# High-yield allowlisted starter URLs for topics commonly missing from early waves.
CURATED_URLS: dict[str, list[str]] = {
    "ECONOMY": [
        "https://www.imf.org/en/Publications/fandd/issues/Series/Back-to-Basics/Inflation",
        "https://www.imf.org/en/Publications/fandd/issues/Series/Back-to-Basics/Monetary-Policy",
        "https://www.imf.org/en/Publications/fandd/issues/Series/Back-to-Basics/Exchange-Rates",
        "https://www.imf.org/en/Publications/fandd/issues/Series/Back-to-Basics/Trade",
        "https://www.imf.org/en/Publications/fandd/issues/Series/Back-to-Basics/Balance-of-Payments",
        "https://www.imf.org/en/Publications/fandd/issues/Series/Back-to-Basics/Gross-Domestic-Product-GDP",
        "https://www.imf.org/en/Publications/fandd/issues/Series/Back-to-Basics/Fiscal-Policy",
        "https://www.imf.org/en/Publications/fandd/issues/Series/Back-to-Basics/Banks",
    ],
    "SCIENCE": [
        "https://openstax.org/books/biology-2e/pages/1-1-the-science-of-biology",
        "https://openstax.org/books/biology-2e/pages/4-3-eukaryotic-cells",
        "https://openstax.org/books/biology-2e/pages/8-1-overview-of-photosynthesis",
        "https://openstax.org/books/biology-2e/pages/9-1-signaling-molecules-and-cellular-receptors",
        "https://openstax.org/books/biology-2e/pages/14-2-dna-structure-and-sequencing",
        "https://openstax.org/books/biology-2e/pages/33-1-animal-form-and-function",
        "https://openstax.org/books/biology-2e/pages/34-1-digestive-systems",
        "https://openstax.org/books/biology-2e/pages/40-1-overview-of-the-circulatory-system",
        "https://openstax.org/books/biology-2e/pages/42-1-the-immune-response",
        "https://openstax.org/books/chemistry-2e/pages/2-3-atomic-structure-and-symbolism",
        "https://openstax.org/books/chemistry-2e/pages/2-5-the-periodic-table",
        "https://openstax.org/books/chemistry-2e/pages/14-1-bronsted-lowry-acids-and-bases",
        "https://openstax.org/books/chemistry-2e/pages/17-1-review-of-redox-chemistry",
        "https://openstax.org/books/college-physics-2e/pages/4-3-newtons-second-law-of-motion-concept-of-a-system",
        "https://openstax.org/books/college-physics-2e/pages/7-1-work-the-scientific-definition",
        "https://openstax.org/books/college-physics-2e/pages/16-9-waves",
        "https://openstax.org/books/college-physics-2e/pages/20-1-current",
        "https://openstax.org/books/college-physics-2e/pages/25-1-the-ray-aspect-of-light",
    ],
    "HISTORY": [
        "https://openstax.org/books/world-history-volume-1/pages/3-3-ancient-india",
        "https://openstax.org/books/world-history-volume-1/pages/5-2-early-india",
        "https://openstax.org/books/world-history-volume-1/pages/5-3-indian-empires",
        "https://openstax.org/books/world-history-volume-1/pages/11-2-the-delhi-sultanate",
        "https://openstax.org/books/world-history-volume-2/pages/4-1-the-mughal-empire",
        "https://openstax.org/books/world-history-volume-2/pages/9-2-british-india",
        "https://openstax.org/books/world-history-volume-2/pages/14-2-decolonization-in-south-asia",
    ],
    "GEOGRAPHY": [
        "https://science.nasa.gov/earth/facts/",
        "https://science.nasa.gov/climate-change/causes/",
        "https://openstax.org/books/astronomy-2e/pages/7-1-overview-of-our-planetary-system",
        "https://openstax.org/books/astronomy-2e/pages/8-1-the-global-perspective",
        "https://openstax.org/books/astronomy-2e/pages/8-2-earths-crust",
        "https://openstax.org/books/astronomy-2e/pages/8-3-earths-atmosphere",
    ],
    "POLITY": [
        "https://www.sci.gov.in/jurisdiction/",
    ],
    "STATIC_GK": [
        "https://www.who.int/about",
    ],
}


def is_blocked_host(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return any(host == b or host.endswith("." + b) for b in KNOWN_BLOCKED_HOSTS)


def load_urls(subjects: list[str] | None, urls_file: Path | None, include_blocked: bool) -> list[str]:
    urls: list[str] = []
    if urls_file:
        for line in urls_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    else:
        selected = subjects or list(CURATED_URLS.keys())
        for subj in selected:
            urls.extend(CURATED_URLS.get(subj.upper(), []))

    seen = set()
    filtered = []
    skipped_blocked = 0
    for u in urls:
        if u in seen:
            continue
        seen.add(u)
        if not include_blocked and is_blocked_host(u):
            skipped_blocked += 1
            continue
        filtered.append(u)
    if skipped_blocked:
        print(f"Skipped {skipped_blocked} known-blocked host URL(s).")
    return filtered


def main() -> int:
    parser = argparse.ArgumentParser(description="Bulk pre-cache authoritative HTTPS sources.")
    parser.add_argument("--subject", action="append", help="Limit curated URLs to subject(s).")
    parser.add_argument("--urls-file", type=Path, help="Plaintext file with one HTTPS URL per line.")
    parser.add_argument("--workers", type=int, default=6, help="Parallel download workers.")
    parser.add_argument("--refresh", action="store_true", help="Re-download already cached URLs.")
    parser.add_argument("--include-blocked", action="store_true", help="Attempt known-blocked hosts.")
    parser.add_argument("--dry-run", action="store_true", help="List URLs to fetch without downloading.")
    args = parser.parse_args()

    urls = load_urls(args.subject, args.urls_file, args.include_blocked)
    db = qb_review.connect()
    try:
        before_sources = db.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        before_passages = db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]

        todo = []
        skipped_invalid = []
        already_cached = 0
        for u in urls:
            try:
                clean = qb_review.trusted(u)
            except ValueError as exc:
                skipped_invalid.append(f"{u}: {exc}")
                continue
            if not args.refresh and db.execute("SELECT 1 FROM sources WHERE url=?", (clean,)).fetchone():
                already_cached += 1
                continue
            todo.append(clean)

        print(f"Workbench before: sources={before_sources}, passages={before_passages}")
        print(f"URLs: total={len(urls)}, already_cached={already_cached}, to_fetch={len(todo)}, invalid={len(skipped_invalid)}")
        for msg in skipped_invalid:
            print(f"  [invalid] {msg}")

        if args.dry_run or not todo:
            for u in todo:
                print(f"  [would-fetch] {u}")
            return 0

        fetched = 0
        failed = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            tasks = {pool.submit(qb_review.download, u): u for u in todo}
            for future in as_completed(tasks):
                u = tasks[future]
                try:
                    fingerprint, pages = future.result()
                except Exception as exc:
                    failed.append((u, str(exc)))
                    print(f"  [fail] {u}: {exc}", flush=True)
                    continue
                with db:
                    db.execute("DELETE FROM passages WHERE url=?", (u,))
                    db.execute(
                        "INSERT OR REPLACE INTO sources VALUES(?,?,?)",
                        (u, datetime.now(timezone.utc).isoformat(), fingerprint),
                    )
                    for page, body in enumerate(pages, 1):
                        body = " ".join(body.split())
                        db.executemany(
                            "INSERT INTO passages VALUES(?,?,?)",
                            [(u, page, body[i : i + 1500]) for i in range(0, len(body), 1200)],
                        )
                fetched += 1
                print(f"  [ok] {u} ({len(pages)} page(s))", flush=True)

        after_sources = db.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        after_passages = db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        print(f"\nDone: fetched={fetched}, failed={len(failed)}")
        print(f"Workbench after: sources={after_sources} (+{after_sources - before_sources}), passages={after_passages} (+{after_passages - before_passages})")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
