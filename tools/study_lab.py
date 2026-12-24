"""Offline analysis and review queues. Never writes the live question bank or ledger."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

PIB = "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=1"


def write(path, rows):
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")


def feed(out):
    from reader import make_reader, ParseError

    with make_reader(str(out / "feeds.sqlite")) as db:
        entries = []
        for url in (PIB, "https://rbi.org.in/pressreleases_rss.xml"):
            db.add_feed(url, exist_ok=True)
            try:
                db.update_feed(url)
            except ParseError as exc:
                print(f"Feed unavailable: {exc}", file=sys.stderr)
                continue
            entries.extend({"headline": item.title, "url": item.link,
                            "published": str(item.published or item.updated),
                            "status": "needs_review", "source": url}
                           for item in db.get_entries(feed=url, limit=150)
                           if item.title and item.link and item.link.startswith("https://"))
    if not entries:
        raise ValueError("No entries returned. Previous review queue retained.")
    path = out / "current_affairs_candidates.json"
    previous = json.loads(path.read_text(encoding="utf8")) if path.exists() else []
    # Preserve prior editorial decisions and entries from temporarily offline sources.
    queue = {record["url"]: record for record in previous}
    for record in entries:
        queue.setdefault(record["url"], record)
    write(path, list(queue.values()))


def memory(path, out, optimize=False):
    from fsrs import Card, Rating, Scheduler

    logs = sorted(json.loads(path.read_text(encoding="utf8")), key=lambda r: r["time"])
    if not logs:
        raise ValueError("Export completed reviews first")
    cards = {}
    scheduler = Scheduler(enable_fuzzing=False)
    dest = out / "revlog.csv"
    with dest.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["card_id", "review_time", "review_rating"])
        for r in logs:
            key = r["id"]
            dt = datetime.fromtimestamp(r["time"]/1000, tz=timezone.utc)
            if key not in cards:
                cards[key] = Card(card_id=len(cards)+1, due=dt)
            cards[key], _ = scheduler.review_card(cards[key], Rating(r["rating"]), review_datetime=dt)
            writer.writerow([cards[key].card_id, r["time"], r["rating"]])
    write(out / "memory.json", {key: {"due": card.due.isoformat(), "stability": card.stability,
                                     "difficulty": card.difficulty} for key, card in cards.items()})
    if optimize:
        subprocess.run([sys.executable, "-m", "fsrs_optimizer", str(dest.resolve())], cwd=out, check=True)


def calibrate(path, out):
    """Offline Rasch estimates for cohort data only. Each CSV row is an item."""
    from girth import rasch_mml
    import numpy as np

    with path.open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        ids, values = [], []
        for item, *answers in reader:
            if item in ids or len(answers) != len(header)-1 or set(answers) != {"0", "1"}:
                raise ValueError("Need distinct item IDs and both success and failure for each item")
            ids.append(item)
            values.append([int(x) for x in answers])
    if len(ids)<2 or len(header)<3:
        raise ValueError("Provide multiple items and independent respondents")
    estimates = rasch_mml(np.asarray(values))["Difficulty"]
    if not np.isfinite(estimates).all():
        raise ValueError("Model failed to converge to finite difficulties")
    write(out / "difficulty.json", dict(zip(ids, map(float, estimates))))


def template(count):
    if not 1 <= count <= 150:
        raise ValueError("Answer sheet supports 1 to 150 questions")
    blocks = {}
    for col, start in enumerate(range(1, count+1, 50)):
        end = min(count, start+49)
        blocks[f"block{col}"] = {"fieldType":"QTYPE_MCQ5", "origin":[57+181*col,110],
                                  "fieldLabels":[f"q{start}..{end}" if start!=end else f"q{start}"],
                                  "labelsGap":14, "bubblesGap":25}
    return {"pageDimensions":[595,842], "bubbleDimensions":[10,10], "fieldBlocks":blocks,
            "preProcessors":[]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["feed","memory","optimize","calibrate","omr","pdf"])
    p.add_argument("file", nargs="?", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/study-lab"))
    p.add_argument("--count", type=int)
    p.add_argument("--checker", type=Path)
    p.add_argument("--engine", choices=["docling","paddle","native"], default="native")
    p.add_argument("--lang", choices=["en","hi"], default="en")
    a = p.parse_args()
    if a.action != "feed" and not a.file:
        p.error("Supply an input file")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.action == "feed":
        feed(out)
    elif a.action in ("memory","optimize"):
        memory(a.file, out, a.action=="optimize")
    elif a.action == "calibrate":
        calibrate(a.file, out)
    elif a.action == "pdf":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from content_engine.ingestion.extract_pdf import extract_pdf_pages
        pages = extract_pdf_pages(a.file, {"engine":a.engine,"lang":a.lang})
        write(out / (a.file.stem+"-"+a.engine+".json"), pages)
    else:
        if not a.count or not a.checker or not (a.checker/"main.py").is_file():
            p.error("Provide --count and --checker pointing to the local OMRChecker checkout")
        import tempfile
        root = a.checker.resolve()
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            inputs = Path(tmp)
            write(inputs/"template.json", template(a.count))
            shutil.copyfile(a.file, inputs/("sheet"+a.file.suffix))
            subprocess.run([sys.executable,str(root/"main.py"),"--inputDir",str(inputs),
                            "--outputDir",str(out/"omr")],cwd=root,check=True)


if __name__ == "__main__":
    main()
