"""Local evidence workbench. See docs/qb-review.md."""
import argparse
import csv
import hashlib
import io
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path
from urllib.parse import urlsplit, urldefrag, urljoin

BASE = Path("outputs/qb-master")
ROOT = BASE / "workbench"
LEDGER = BASE / "individual-verification.csv"
BANK = Path("core/practice/qb_audited.json")
FIELDS = dict(question="stem_en", A="option_a", B="option_b", C="option_c",
              D="option_d", key="correct_option", explanation="explanation_text")
DOMAINS = {
    "POLITY": "legislative.gov.in indiacode.nic.in sci.gov.in eci.gov.in sansad.in",
    "HISTORY": "asi.nic.in ncert.nic.in indianhistorycongress.com culture.gov.in",
    "SCIENCE": "ncert.nic.in isro.gov.in nasa.gov who.int openstax.org",
    "GEOGRAPHY": "ncert.nic.in censusindia.gov.in imd.gov.in isro.gov.in",
    "ECONOMY": "rbi.org.in mospi.gov.in imf.org worldbank.org indiabudget.gov.in",
    "BIHAR_SPECIAL": "state.bihar.gov.in bihar.gov.in censusindia.gov.in",
    "STATIC_GK": "india.gov.in pib.gov.in unesco.org",
}
HOSTS = set(" ".join(DOMAINS.values()).split()) | {"gov.in", "nic.in", "un.org", "undp.org", "unep.org", "iucn.org"}


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return index


def bootstrap():
    """Reuse recorded dispositions only for unchanged questions."""
    if LEDGER.exists() or (ROOT / "reviews.sqlite").exists():
        raise ValueError("Existing review state found. Use prepare to resume.")
    subprocess.run([sys.executable, "-m", "tools.audit_remaining_qb"], check=True)
    rows = read_csv(BASE / "full-audit.csv")
    path = Path(__file__).with_name("qb_review_index.json")
    prior = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    with LEDGER.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*next(iter(rows.values())), "decision",
                                                "evidence", "review_url", "revised_answer"])
        writer.writeheader()
        for row in rows.values():
            if not row["source"]:
                previous = prior.get(row["id"])
                if previous and previous["fingerprint"] == digest(encode(content(row)).encode()):
                    writer.writerow(dict(row, decision=previous["decision"],
                                         review_url=previous["review_url"],
                                         evidence="Imported from the review index"))
                else:
                    writer.writerow(dict(row, decision="Pending"))


def connect():
    ROOT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(ROOT / "reviews.sqlite", timeout=60)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, subject TEXT, priority INTEGER,
        cluster TEXT, item TEXT, owner TEXT, decision TEXT);
    CREATE TABLE IF NOT EXISTS sources(url TEXT PRIMARY KEY, fetched TEXT, hash TEXT);
    CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(url UNINDEXED, page UNINDEXED, body);
    """)
    return db


def content(row):
    return {k: row[k] for k in FIELDS}


def check(item):
    from content_engine.audit import audit_question_row
    from core.practice.random_sampler import apply_option_order
    if any(not isinstance(item[k], str) or not item[k].strip() for k in FIELDS):
        return ["missing field"]
    record = {field: item[k] for k, field in FIELDS.items()}
    issues = audit_question_row(record)
    if item["key"] not in list("ABCD"):
        return issues + ["bad key"]
    for perm in permutations("ABCD"):
        shown = apply_option_order(record, "".join(perm))
        if shown["option_" + shown["correct_option"].lower()] != item[item["key"]]:
            issues.append("shuffle mismatch")
            break
    return issues


def prepare(db, size):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel
    if size < 1:
        raise ValueError("Batch size must be positive")
    ledger = read_csv(LEDGER)
    rows = read_csv(BASE / "full-audit.csv")
    if not ledger.keys() <= rows.keys():
        raise ValueError("Audit is missing ledger IDs")
    pending = {i for i, r in ledger.items() if r["decision"] == "Pending"}
    existing = dict(db.execute("SELECT id,item FROM jobs"))
    for i in pending & existing.keys():
        if json.loads(existing[i])["original"] != content(rows[i]):
            raise ValueError(f"Stale job {i}")
    pending -= existing.keys()
    for subject in sorted({rows[i]["subject"] for i in pending}):
        ids = sorted(i for i in pending if rows[i]["subject"] == subject)
        group = [rows[i] for i in ids]
        # Keep option labels out of the search. The keyed answer is only a clue.
        docs = [r["question"] + " " + r["explanation"] for r in group]
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
        matrix = vec.fit_transform(docs)
        stems = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4)).fit_transform(
            [r["question"] for r in group])
        features = vec.get_feature_names_out()
        remaining = set(range(len(ids)))
        issues = [check(r) + list(filter(None, r["flags"].split(" | "))) for r in group]
        for seed in sorted(remaining, key=lambda j: (not issues[j], ids[j])):
            if seed not in remaining:
                continue
            scores = linear_kernel(matrix[seed], matrix)[0]
            batch = [seed] + sorted(remaining - {seed}, key=lambda j: (-scores[j], j))[:size-1]
            remaining.difference_update(batch)
            similarity = linear_kernel(stems[batch], stems)
            for n, j in enumerate(batch):
                r = group[j]
                terms = matrix[j]
                keywords = [features[terms.indices[t]] for t in terms.data.argsort()[::-1][:10]]
                near = [ids[k] for k in (similarity[n] >= .80).nonzero()[0] if k != j]
                item = dict(id=ids[j], subject=subject, status=r["status"], original=content(r),
                            flags=issues[j], similar=near, keywords=keywords,
                            domains=DOMAINS.get(subject, "gov.in").split(),
                            statements=[s.strip() for s in re.split(
                                r"\n|(?<=\.)\s+(?=[A-Z])|(?=\b\d+[.)]\s+)",
                                r["question"] + "\n" + r["explanation"]) if s.strip()])
                db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,NULL,NULL)",
                           (ids[j], subject, int(bool(issues[j] or near)), ids[seed], encode(item)))
        print(subject, len(ids), flush=True)


def trusted(url):
    u = urlsplit(url)
    host = u.hostname or ""
    if u.scheme != "https" or u.username is not None or u.port not in (None, 443) or not any(
            host == h or host.endswith("." + h) for h in HOSTS):
        raise ValueError(f"Source outside allowlist: {url}")
    return urldefrag(url).url


def html_text(data):
    """Use local article extraction when available. Keep tables and short reference pages intact."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(data, "html.parser")
    for tag in soup.select("nav,footer,script,style"):
        tag.decompose()
    plain = soup.get_text(" ", strip=True)
    try:
        from trafilatura import extract
    except ImportError:
        return plain
    try:
        article = extract(data, include_comments=False, include_tables=True,
                          favor_recall=True, output_format="txt") or ""
    except (ValueError, TypeError, UnicodeError):
        return plain
    if len(article.strip()) < 100 or soup.find("table") is not None:
        return plain
    return article


def download(url, hops=0):
    import requests
    with requests.get(trusted(url), stream=True, timeout=(8, 30), allow_redirects=False) as resp:
        if resp.is_redirect and hops < 4:
            target = trusted(urljoin(url, resp.headers["Location"]))
            return download(target, hops + 1)
        if resp.status_code != 200:
            raise ValueError(f"HTTP {resp.status_code} for {url}")
        data = bytearray()
        for chunk in resp.iter_content(65536):
            data.extend(chunk)
            if len(data) > 32_000_000:
                raise ValueError("Source exceeds 32 MB")
    if data.startswith(b"%PDF"):
        import pymupdf
        with pymupdf.open(stream=bytes(data), filetype="pdf") as pdf:
            pages = [page.get_text() for page in pdf]
    else:
        pages = [html_text(bytes(data))]
    if sum(len(s.strip()) for s in pages) < 100:
        raise ValueError("No usable text")
    return digest(data), pages


def cache(db, urls, refresh=False):
    todo = sorted({trusted(u) for u in urls})
    if not refresh:
        todo = [u for u in todo if not db.execute("SELECT 1 FROM sources WHERE url=?", (u,)).fetchone()]
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {u: pool.submit(download, u) for u in todo}
        for u, task in tasks.items():
            try:
                fingerprint, pages = task.result()
            except Exception as exc:
                errors.append(f"{u}: {exc}")
                continue
            with db:
                db.execute("DELETE FROM passages WHERE url=?", (u,))
                db.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?)",
                           (u, datetime.now(timezone.utc).isoformat(), fingerprint))
                for page, body in enumerate(pages, 1):
                    body = " ".join(body.split())
                    db.executemany("INSERT INTO passages VALUES(?,?,?)",
                                   [(u, page, body[i:i+1500]) for i in range(0, len(body), 1200)])
    if errors:
        raise ValueError(errors)


def evidence(db, terms):
    query = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
    if not query:
        return []
    matches = db.execute("""SELECT passages.url,page,body,fetched,hash FROM passages
        JOIN sources ON sources.url=passages.url WHERE passages MATCH ?
        ORDER BY bm25(passages) LIMIT 25""", (query,))
    first, extra = {}, []
    for url, page, text, date, h in matches:
        entry = dict(url=url, page=page, text=text, fetched=date, hash=h)
        if url in first:
            extra.append(entry)
        else:
            first[url] = entry
    return [*first.values(), *extra][:4]


def claim(db, owner, subject=None):
    if not owner.strip():
        raise ValueError("Missing reviewer")
    db.execute("BEGIN IMMEDIATE")
    args = (owner,)
    where = "owner=? AND decision IS NULL"
    if not db.execute("SELECT 1 FROM jobs WHERE " + where, args).fetchone():
        cluster = db.execute("""SELECT cluster FROM jobs WHERE owner IS NULL AND decision IS NULL
            AND (? IS NULL OR subject=?) GROUP BY cluster
            ORDER BY max(priority) DESC,cluster LIMIT 1""", (subject, subject)).fetchone()
        if not cluster:
            return []
        db.execute("UPDATE jobs SET owner=? WHERE cluster=? AND owner IS NULL AND decision IS NULL",
                   (owner, cluster[0]))
    result = []
    for (raw,) in db.execute("SELECT item FROM jobs WHERE " + where + " ORDER BY id", args):
        item = json.loads(raw)
        item.update(candidates=evidence(db, item["keywords"]), reviewer=owner,
                    decision="", evidence="", citations=[], changes={},
                    checks={k: "" for k in [*FIELDS, "unique_answer", "topic_fit"]})
        result.append(item)
    return result


def validate(db, item, form):
    verdict = form["decision"]
    if verdict not in ("Supported", "Revised", "Ambiguous", "Outdated", "Unverifiable"):
        raise ValueError("Unknown verdict")
    if not form["evidence"].strip():
        raise ValueError("Record the reasoning")
    if verdict != "Revised" and form["changes"]:
        raise ValueError("Only Revised can change content")
    if verdict not in ("Supported", "Revised"):
        return
    if not form["citations"]:
        raise ValueError("Missing citation")
    for ref in form["citations"]:
        url = trusted(ref["url"])
        quote = " ".join(ref["excerpt"].split())
        if len(quote) < 20 or not db.execute("""SELECT 1 FROM passages JOIN sources
            ON passages.url=sources.url WHERE passages.url=? AND page=? AND hash=?
            AND instr(body,?)>0""", (url, ref["page"], ref["hash"], quote)).fetchone():
            raise ValueError("Missing, stale or mismatched passage")
    for k in [*FIELDS, "unique_answer", "topic_fit"]:
        if not form["checks"].get(k, "").strip():
            raise ValueError(f"Missing assessment of {k}")
    original = item["original"]
    if form["changes"].keys() - FIELDS.keys():
        raise ValueError("Unexpected fields")
    updated = original | form["changes"]
    if verdict == "Revised" and updated == original:
        raise ValueError("No correction supplied")
    issues = check(updated)
    if issues:
        raise ValueError(issues)


def submit(db, forms):
    db.execute("BEGIN IMMEDIATE")
    submit_locked(db, forms)


def submit_locked(db, forms):
    """Submit under the caller's write transaction, including any claim."""
    if not db.in_transaction:
        raise RuntimeError("Missing review transaction")
    for form in forms:
        if not form["decision"]:
            continue
        row = db.execute("SELECT item,owner,decision FROM jobs WHERE id=?", (form["id"],)).fetchone()
        if not row or not row[1] or row[1] != form["reviewer"]:
            raise ValueError("Wrong assignment")
        item = json.loads(row[0])
        if item["original"] != form["original"]:
            raise ValueError("Original was edited")
        decision = {k: form[k] for k in ("reviewer", "decision", "changes", "evidence", "citations", "checks")}
        if row[2]:
            if all(json.loads(row[2])[k] == v for k, v in decision.items()):
                continue
            raise ValueError("Already submitted")
        validate(db, item, decision)
        decision["submitted"] = datetime.now(timezone.utc).isoformat()
        db.execute("UPDATE jobs SET decision=? WHERE id=?", (encode(decision), form["id"]))


def signoff(db, qid, reviewer, note):
    db.execute("BEGIN IMMEDIATE")
    raw, owner, submitted = db.execute("SELECT item,owner,decision FROM jobs WHERE id=?", (qid,)).fetchone()
    d = json.loads(submitted)
    if not note.strip() or not reviewer.strip() or reviewer.strip().casefold() == owner.strip().casefold():
        raise ValueError("Independent assessment required")
    if "approval" in d or d["decision"] != "Revised":
        raise ValueError("No open correction")
    validate(db, json.loads(raw), d)
    d["approval"] = dict(reviewer=reviewer, note=note, date=datetime.now(timezone.utc).isoformat())
    db.execute("UPDATE jobs SET decision=? WHERE id=?", (encode(d), qid))


def plan(db, ledger, bank):
    rows = read_csv(BASE / "full-audit.csv")
    report = {}
    for qid, raw, submitted in db.execute("SELECT id,item,decision FROM jobs WHERE decision IS NOT NULL"):
        item, d = json.loads(raw), json.loads(submitted)
        r = ledger[qid]
        if r["decision"] != "Pending" or (d["decision"] == "Revised" and "approval" not in d):
            continue
        if qid in bank or content(rows[qid]) != item["original"] or r["status"] != item["status"]:
            raise ValueError(f"Stale review {qid}")
        validate(db, item, d)
        url = d["citations"][0]["url"] if d["citations"] else ""
        verdict = d["decision"] if d["decision"] in ("Supported", "Revised") else "Unresolved"
        r.update(decision=verdict, evidence=d["decision"] + " — " + d["evidence"], review_url=url)
        if verdict == "Revised":
            updated = item["original"] | d["changes"]
            bank[qid] = {field: updated[k] for k, field in FIELDS.items()} | {"source": url}
            r["revised_answer"] = updated[updated["key"]]
        report[qid] = dict(before=item["original"], review=d)
    return report


def apply(db, commit):
    db.execute("BEGIN IMMEDIATE")
    previous = {p: p.read_bytes() for p in (LEDGER, BANK)}
    ledger = read_csv(LEDGER)
    bank = json.loads(previous[BANK])
    report = plan(db, ledger, bank)
    print("Ready", len(report))
    if not report:
        return
    atomic(ROOT / "preview.json", encode(report).encode())
    if not commit:
        return
    tmp = io.StringIO(newline="")
    writer = csv.DictWriter(tmp, fieldnames=list(next(iter(ledger.values()))))
    writer.writeheader()
    writer.writerows(ledger.values())
    new = {BANK: encode(bank).encode() if bank != json.loads(previous[BANK]) else previous[BANK],
           LEDGER: tmp.getvalue().encode("utf-8-sig")}
    backup = ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    backup.mkdir()
    for p, data in previous.items():
        (backup / p.name).write_bytes(data)
    (backup / "reviews.json").write_text(encode(report), encoding="utf8")
    print("Snapshot", backup)
    if any(p.read_bytes() != data for p, data in previous.items()):
        raise ValueError("Concurrent edits")
    try:
        for p, data in new.items():
            if data != previous[p]:
                atomic(p, data)
        subprocess.run([sys.executable, "-m", "tools.audit_remaining_qb"], check=True)
        current = read_csv(BASE / "full-audit.csv")
        for i, change in report.items():
            if (content(current[i]) != change["before"] | change["review"]["changes"]
                    or current[i]["status"] != ledger[i]["status"] or "shuffle" in current[i]["flags"]):
                raise ValueError(f"Live audit mismatch {i}")
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_qb_master.py",
                        "tests/test_wp43_repair_and_sampler.py", "tests/test_revision_plan.py",
                        "tests/test_saved_tests.py"], check=True)
    except BaseException:
        for p, data in previous.items():
            if p.read_bytes() == new[p]:
                atomic(p, data)
        subprocess.run([sys.executable, "-m", "tools.audit_remaining_qb"], check=True)
        raise


def export_queue(db):
    path = ROOT / "queue.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "subject", "batch", "priority", "flags", "similar", "question",
                         "keywords", "suggested_domains", "owner", "decision"])
        for i, subject, priority, cluster, raw, owner, decision in db.execute(
                "SELECT * FROM jobs ORDER BY subject,cluster,priority DESC,id"):
            item = json.loads(raw)
            writer.writerow([i, subject, cluster, priority, "; ".join(item["flags"]),
                             " ".join(item["similar"]), item["original"]["question"],
                             ", ".join(item["keywords"]), " ".join(item["domains"]), owner,
                             json.loads(decision)["decision"] if decision else "Pending"])
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    sub.add_parser("prepare").add_argument("--size", type=int, default=25)
    sub.add_parser("status")
    sub.add_parser("export")
    fetch = sub.add_parser("cache")
    fetch.add_argument("urls", nargs="+")
    fetch.add_argument("--refresh", action="store_true")
    sub.add_parser("search").add_argument("terms", nargs="+")
    assign = sub.add_parser("claim")
    assign.add_argument("owner")
    assign.add_argument("file", type=Path)
    assign.add_argument("--subject")
    sub.add_parser("release").add_argument("owner")
    sub.add_parser("submit").add_argument("file", type=Path)
    sub.add_parser("show").add_argument("id")
    sub.add_parser("reopen").add_argument("id")
    approve = sub.add_parser("approve")
    approve.add_argument("id")
    approve.add_argument("reviewer")
    approve.add_argument("note")
    sub.add_parser("apply").add_argument("--commit", action="store_true")
    a = parser.parse_args()
    if a.command == "init":
        bootstrap()
        return
    with connect() as db:
        if a.command == "prepare":
            prepare(db, a.size)
        elif a.command == "export":
            export_queue(db)
        elif a.command == "cache":
            cache(db, a.urls, a.refresh)
        elif a.command == "search":
            print(encode(evidence(db, a.terms)))
        elif a.command == "claim":
            items = claim(db, a.owner, a.subject)
            if items:
                with a.file.open("x", encoding="utf8") as out:
                    out.write(encode(items))
            print(len(items), "assigned")
        elif a.command == "release":
            db.execute("UPDATE jobs SET owner=NULL WHERE owner=? AND decision IS NULL", (a.owner,))
        elif a.command == "submit":
            submit(db, json.loads(a.file.read_text(encoding="utf-8-sig")))
        elif a.command == "approve":
            signoff(db, a.id, a.reviewer, a.note)
        elif a.command in ("show", "reopen"):
            db.execute("BEGIN IMMEDIATE")
            raw, decision = db.execute("SELECT item,decision FROM jobs WHERE id=?", (a.id,)).fetchone()
            print(raw, decision)
            if a.command == "reopen" and decision:
                if read_csv(LEDGER)[a.id]["decision"] != "Pending":
                    raise ValueError("Already integrated")
                db.execute("CREATE TABLE IF NOT EXISTS history(id TEXT, decision TEXT)")
                db.execute("INSERT INTO history VALUES(?,?)", (a.id, decision))
                db.execute("UPDATE jobs SET decision=NULL,owner=NULL WHERE id=?", (a.id,))
        elif a.command == "apply":
            apply(db, a.commit)
        elif a.command == "status":
            print("Ledger", Counter(r["decision"] for r in read_csv(LEDGER).values()))
            print("Sources", db.execute("SELECT count(*) FROM sources").fetchone()[0])
            for row in db.execute("""SELECT subject, count(*),count(distinct cluster),
                sum(priority),count(owner)-count(decision),count(decision) FROM jobs GROUP BY subject"""):
                print("subject, total, batches, flagged, assigned, submitted", *row)
            print("Awaiting approval", [i for i, d in db.execute(
                "SELECT id,decision FROM jobs WHERE decision IS NOT NULL")
                if json.loads(d)["decision"] == "Revised" and "approval" not in json.loads(d)])


if __name__ == "__main__":
    main()
