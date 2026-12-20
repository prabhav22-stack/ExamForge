"""Inspect reference coverage, test reviewed earlier papers, or score a frozen forecast."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import yaml

from core.paper_validation import evaluate, ranking
from core.priorities import build_priorities, history, read_csv

ROOT = Path(__file__).resolve().parents[1]


def audit_reference(root):
    bank = pd.read_parquet(root/"data/processed/eduteria_pyq_reference.parquet")
    audit = {}
    slots = set(range(1, 151))
    for cycle, g in bank[bank.is_pre_66th & ~bank.cycle_label.str.startswith("CDPO")].groupby("cycle_label"):
        seen = Counter(map(int, g.q_num))
        audit[cycle] = dict(rows=len(g), distinct_slots=len(seen.keys() & slots),
                            missing_slots=len(slots - seen.keys()), outside=sum(seen[i] for i in seen.keys()-slots),
                            duplicates=sum(n-1 for n in seen.values()), training=False)
    return audit


def reviewed_paper(folder, master, rules):
    meta = json.loads((folder/"manifest.json").read_text("utf8"))
    paper = meta["paper"]
    if paper not in rules or rules[paper]["total_slots"] != 150:
        raise ValueError("Unknown exam or changed paper size")
    if not meta["reviewer"].strip() or not meta["series"].strip():
        raise ValueError("Missing reviewer or paper series")
    for name in ("paper.pdf", "final_key.pdf", "labels.csv"):
        if sha256((folder/name).read_bytes()).hexdigest() != meta["sha256"][name]:
            raise ValueError(f"Source changed: {name}")
    for field in ("paper_url", "key_url"):
        url = urlsplit(meta[field])
        if url.scheme != "https" or url.hostname not in {"bpsc.bihar.gov.in","www.bpsc.bih.nic.in"}:
            raise ValueError("Unrecognised source")
    units = {r["unit_id"]: r["subject_id"] for r in master["unit"]}
    topics = {r["subtopic_id"]: r["unit_id"] for r in master["subtopic"]}
    seen, records = set(), []
    for row in read_csv(folder/"labels.csv"):
        slot = int(row["q_num"])
        if slot in seen or slot not in range(1,151) or row["series"] != meta["series"]:
            raise ValueError(f"Duplicate or mismatched slot {slot}")
        seen.add(slot)
        sid, uid, tid = (row[f + "_id"] for f in ("subject","unit","subtopic"))
        if row["status"] in ("deleted", "outside_taxonomy", "unusable", "held"):
            if sid or uid or tid or not row["evidence"].strip():
                raise ValueError("Excluded rows need evidence and blank labels")
            continue
        if (row["status"] != "reviewed" or not row["evidence"].strip() or
                units.get(uid) != sid or (tid and topics.get(tid) != uid)):
            raise ValueError(f"Invalid label at {slot}")
        records.append((paper, False, sid, uid, tid))
    if len(seen) != 150 or not records:
        raise ValueError("Incomplete or empty paper")
    return paper, records


def score_frozen(report, paper, records):
    if report["target"] != paper:
        raise ValueError("Target mismatch")
    results = {}
    for level, col in (("unit", 3), ("subtopic", 4)):
        observed = Counter(r[col] for r in records if r[col])
        rows = report["forecast"][level]
        if observed.keys() - rows.keys():
            raise ValueError("Taxonomy differs from snapshot")
        y = np.array([observed[k] for k in rows])
        def field(k):
            return np.array([row[k] for row in rows.values()])
        stats = {key: ranking(field(key).round(9), [y]) for key in ("expected","historical","appearance")}
        stats.update(mae=float(abs(field("expected") - y).mean()),
                     appearance_brier=float(((field("appearance") - (y>0))**2).mean()),
                     joint_brier=float(((1-field("zero") - (y>0))**2).mean()))
        if level == "subtopic" and "static_choice" in report:
            choice = {"trend_only":"trend", "mean":"historical", "reconciled":"pooled",
                      "log":"robust", "blend":"expected"}[report["static_choice"]]
            keys = set(report["static_ids"])
            mask = np.array([key in keys for key in rows])
            stats["static_plan"] = ranking(field(choice)[mask].round(9), [y[mask]])
        results[level] = stats
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    parser.add_argument("--score", type=Path, help="Frozen forecast to score against one reviewed target paper")
    args = parser.parse_args()
    if args.score and len(args.folders) != 1:
        parser.error("Scoring requires one paper")
    if not args.folders:
        print(json.dumps(audit_reference(ROOT), indent=2))
        return
    rules = yaml.safe_load((ROOT/"config/bpsc_cycle_rules.yaml").read_text("utf8"))["cycles"]
    master = build_priorities(ROOT)
    records = history(ROOT)[0]
    first = min(rules[p]["exam_date"] for p in master["papers"])
    for folder in args.folders:
        paper, extra = reviewed_paper(folder, master, rules)
        if args.score:
            frozen = json.loads(args.score.read_bytes())
            print(json.dumps(score_frozen(frozen, paper, extra), indent=2))
            return
        rule = rules[paper]
        if rule["official_status"] != "completed" or rule["exam_date"] >= first or paper in master["papers"]:
            raise ValueError("Expected a distinct completed earlier paper")
        master["papers"][paper] = rule["cycle_group"]
        records.extend(extra)
    ordered = sorted(master["papers"], key=lambda p: rules[p]["exam_date"])
    master["cycles"] = list(dict.fromkeys(master["papers"][p] for p in ordered))
    result = evaluate(master, records, rules)
    print(json.dumps(dict(cycles=master["cycles"], folds=result["folds"], metrics=result["metrics"]), indent=2))


if __name__ == "__main__":
    main()
