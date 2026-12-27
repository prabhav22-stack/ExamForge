"""Optional CPU-only evidence ranking. Only setup downloads public model assets."""
import argparse
import json
import os
import time
from pathlib import Path

from tools import qb_review

ROOT = Path("scratch/qb-models").resolve()
FLASH = "ms-marco-TinyBERT-L-2-v2"
FAST = "sentence-transformers/all-MiniLM-L6-v2"


def open_model(engine, setup=False):
    os.environ["HF_HOME"] = str(ROOT / "hf")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if not setup:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if engine == "flashrank":
        if not setup and not (ROOT / FLASH / "flashrank-TinyBERT-L-2-v2.onnx").is_file():
            raise FileNotFoundError("Run qb_local_models setup --engine flashrank first")
        from flashrank import Ranker
        return Ranker(cache_dir=str(ROOT), model_name=FLASH, max_length=192)
    if engine != "fastembed":
        raise ValueError("Unknown local engine")
    if not setup and not any((ROOT / "fast").glob("models--Qdrant--all-MiniLM-L6-v2-onnx/snapshots/*/model.onnx")):
        raise FileNotFoundError("Run qb_local_models setup --engine fastembed first")
    from fastembed import TextEmbedding
    return TextEmbedding(FAST, cache_dir=str(ROOT / "fast"), threads=3, local_files_only=not setup)


def rank(engine, model, pairs):
    """Yield a third candidate. Neither keys nor prior verdicts enter model prompts."""
    if engine == "flashrank":
        from flashrank import RerankRequest
        for question, choices in pairs:
            passages = [dict(id=i, text=c["excerpt"]) for i, c in enumerate(choices)]
            results = model.rerank(RerankRequest(query=question, passages=passages))
            yield choices[results[0]["id"]]
    else:
        texts = [text for question, choices in pairs for text in [question] + [c["excerpt"] for c in choices]]
        vectors = iter(model.embed(texts, batch_size=16))
        for _, choices in pairs:
            query = next(vectors)
            scores = [float(query @ next(vectors)) for _ in choices]
            yield choices[max(range(len(scores)), key=scores.__getitem__)]


def enrich(engine, entries):
    work = []
    for item, result in entries:
        choices = result.get("alternates", [])
        if len(choices) == 1:
            result["local_lead"] = choices[0]
        elif choices:
            work.append((item["original"]["question"], choices, result))
    if work:
        model = open_model(engine)
        for offset in range(0, len(work), 64):
            batch = work[offset:offset+64]
            ranked = rank(engine, model, [(q, cs) for q, cs, _ in batch])
            for (_, _, result), lead in zip(batch, ranked, strict=True):
                result["local_lead"] = lead


def enrich_cached(engine, entries, folder):
    path = folder / f"{engine}-choices.json"
    saved = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    version = qb_review.digest(Path(__file__).read_bytes())
    todo, keys = [], {}
    for r in entries:
        options = r["alternates"]
        if not options:
            continue
        key = qb_review.digest(json.dumps([version, r["original"]["question"], options]).encode())
        keys[r["id"]] = key
        if key in saved:
            r["local_lead"] = options[saved[key]]
        else:
            todo.append(r)
    enrich(engine, ((r, r) for r in todo))
    if todo:
        for r in todo:
            saved[keys[r["id"]]] = r["alternates"].index(r["local_lead"])
        qb_review.atomic(path, json.dumps(saved).encode())


def benchmark(engine):
    from tools import qb_triage as t
    db = qb_review.connect()
    try:
        docs = db.execute("""SELECT passages.url,page,body,hash FROM passages
                             JOIN sources ON passages.url=sources.url ORDER BY passages.rowid""").fetchall()
        index = t.local.PassageIndex(docs)
        entries, targets = [], []
        for raw, decision in db.execute("SELECT item,decision FROM jobs WHERE decision IS NOT NULL ORDER BY id"):
            d = json.loads(decision)
            if d["decision"] == "Supported":
                item = json.loads(raw)
                entries.append((item, t.classify_item(db, item, index)))
                targets.append({(c["url"], str(c["page"])) for c in d["citations"]})
    finally:
        db.close()
    if not entries:
        raise ValueError("Local supported reviews with citations are required")
    start = time.perf_counter()
    enrich(engine, entries)
    elapsed = time.perf_counter() - start
    counts = dict(top_two=0, lexical_three=0, assisted_three=0)
    for (_, r), refs in zip(entries, targets):
        first = r["candidates"]
        extra = [r["local_lead"]] if "local_lead" in r else []
        for label, choices in zip(counts, [first, first + r["alternates"][:1], first + extra]):
            counts[label] += any((c["url"], str(c["page"])) in refs for c in choices)
    print(dict(engine=engine, reviews=len(entries), seconds=round(elapsed, 2), **counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["setup", "benchmark"])
    parser.add_argument("--engine", choices=["flashrank", "fastembed"], default="flashrank")
    args = parser.parse_args()
    if args.action == "setup":
        ROOT.mkdir(parents=True, exist_ok=True)
        open_model(args.engine, setup=True)
    else:
        benchmark(args.engine)
