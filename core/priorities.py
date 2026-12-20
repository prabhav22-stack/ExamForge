"""Audited historical priorities and next-paper appearance estimates."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import csv
import json
import re

import pandas as pd
import yaml

from core.appearance import forecast
from core.pyq_labels import check_source, read_decisions
from core.branches import branch

SERIES = {"66th": "A", "67th_reexam": "B", "68th": "A", "69th": "A",
          "70th": "E", "70th_reexam": "I", "71st": "E"}
LEVELS = ("subject", "branch", "unit", "subtopic")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def history(root):
    reg, data = root / "data/registry", root / "data/processed"
    rules = yaml.safe_load((root / "config/bpsc_cycle_rules.yaml").read_text("utf8"))["cycles"]
    keys = {}
    for item in read_csv(reg / "final_keys.csv"):
        paper = item["cycle"]
        if SERIES.get(paper) == item["series"]:
            if paper in keys or not re.fullmatch("[A-E-]{150}", item["keys"]):
                raise ValueError(f"Invalid key for {paper}")
            keys[paper] = item["keys"]
    if keys.keys() != SERIES.keys():
        raise ValueError("Incomplete exam key coverage")
    held = {r["question_id"] for r in read_csv(reg / "release_holds.csv")}
    fields = ["subject_id", "unit_id", "subtopic_id"]
    bank = pd.read_parquet(data / "practice_bank_curated.parquet",
                           columns=["exam_cycle", "q_num", "question_id", "wp43_quarantined", "stem_en",
                                    "option_a", "option_b", "option_c", "option_d", "option_e", *fields])
    curated = bank[bank.exam_cycle.isin(keys)].fillna("").set_index(
        ["exam_cycle", "q_num"])
    if not curated.index.is_unique:
        raise ValueError("Duplicate curated PYQ slots")
    curated = curated.to_dict("index")
    decisions = read_decisions(root)
    concepts = {}
    for concept in read_csv(reg / "study_concepts.csv"):
        qid = concept["question_id"]
        if qid in concepts or not concept["concept"].strip():
            raise ValueError(f"Invalid study concept {qid}")
        concepts[qid] = concept
    audit = Counter()
    seen, records, trace = set(), [], {}
    for raw in read_csv(data / "bpsc_classified_corpus.csv"):
        paper, number = raw["exam_cycle"], int(raw["q_num"])
        slot = paper, number
        if slot in seen or not 1 <= number <= rules[paper]["total_slots"]:
            raise ValueError(f"Invalid paper slot {slot}")
        seen.add(slot)
        qid = f"{paper}_Q{number}"
        info = trace[qid] = {"question_id": qid, "series": SERIES.get(paper, ""), "original_unit": raw["unit_id"]}
        if rules[paper]["official_status"].startswith("cancelled"):
            info["status"] = "cancelled"
            audit["cancelled"] += 1
            continue
        if keys[paper][number-1] == "-":
            info["status"] = "deleted"
            audit["deleted"] += 1
            continue
        if raw["parse_status"] != "OK" or raw["is_deleted"].lower() == "true" or not raw["question_text"].strip():
            info["status"] = "unusable"
            audit["unusable"] += 1
            continue
        label = curated.get(slot, raw)
        if label.get("question_id", qid) != qid:
            raise ValueError(f"Question identity mismatch {qid}")
        decision = decisions.get(qid)
        detail = concepts.pop(qid, None)
        if detail:
            check_source(label if slot in curated else dict(raw, question_id=qid, stem_en=raw["question_text"]), detail)
        if decision:
            source = "curated" if slot in curated else "corpus"
            if decision["source"] != source:
                raise ValueError(f"Changed source for {qid}")
            check_source(label if slot in curated else dict(raw, question_id=qid, stem_en=raw["question_text"]), decision)
            info.update(previous_unit=label["unit_id"], previous_subject=label["subject_id"],
                        correction=decision["evidence"])
            info["changed"] = any(label[k] != decision[k] for k in fields)
            label = {**label, **{k: decision[k] for k in fields}}
        info.update({f: label[f] for f in fields})
        if detail:
            if detail["unit_id"] != label["unit_id"] or label["subtopic_id"]:
                raise ValueError(f"Review stale study concept {qid}")
            info["study_concept"] = detail["concept"]
        reason = {"STATIC_GK": "outside_taxonomy", "REVIEW": "review"}.get(label["subject_id"])
        if qid in held:
            reason = "held"
        elif label.get("wp43_quarantined"):
            reason = "quarantined"
        if reason:
            info["status"] = reason
            audit[reason] += 1
            continue
        info["status"] = "curated" if slot in curated else "corpus_only"
        audit[info["status"]] += 1
        if info.get("changed"):
            audit["corrections"] += 1
            if info["previous_subject"] != "CURRENT_AFFAIRS" and label["subject_id"] == "CURRENT_AFFAIRS":
                audit["to_ca"] += 1
            if info["previous_subject"] == "CURRENT_AFFAIRS" and label["subject_id"] != "CURRENT_AFFAIRS":
                audit["from_ca"] += 1
        audit["unit_changes"] += int(label["unit_id"] != raw["unit_id"])
        audit["missing_topic"] += int(not label["subtopic_id"])
        audit["study_concepts"] += int(bool(detail))
        records.append((paper, slot in curated, *(label[f] for f in fields)))
    if concepts:
        raise ValueError(f"Orphan study concepts {sorted(concepts)}")
    unknown = {k for k, v in decisions.items() if v["source"] == "corpus"} - trace.keys()
    if unknown:
        raise ValueError(f"Missing archived questions: {sorted(unknown)}")
    for paper in keys:
        if sum(p == paper for p, _ in seen) != len(keys[paper]):
            raise ValueError(f"Incomplete paper {paper}")
    papers = sorted(keys, key=lambda p: rules[p]["exam_date"])
    groups = {p: rules[p]["cycle_group"] for p in papers}
    return records, groups, dict(audit), rules["72nd"], list(trace.values())


def cycle_counts(papers, groups):
    """One observation per cycle, averaging raw usable counts across its papers."""
    grouped = defaultdict(list)
    for p, group in groups.items():
        grouped[group].append(papers[p])
    return {g: {k: Fraction(sum(row.get(k, 0) for row in rows), len(rows))
                for k in set().union(*rows)} for g, rows in grouped.items()}


def average(rows, ids):
    return {k: sum((r.get(k, 0) for r in rows), Fraction()) / len(rows) for k in ids}


def ranks(scores):
    counts = Counter(scores.values())
    positions, rank = {}, 1
    for value in sorted(counts, reverse=True):
        positions[value] = rank
        rank += counts[value]
    return {k: positions[v] for k, v in scores.items()}


def coverage(pred, actual, budget):
    """Fractional credit for a tie spanning the study budget."""
    cut = sorted(pred.values(), reverse=True)[budget-1]
    above = [k for k in pred if pred[k] > cut]
    tied = [k for k in pred if pred[k] == cut]
    return float(sum(actual.get(k, 0) for k in above)
                 + Fraction(budget-len(above), len(tied)) * sum(actual.get(k, 0) for k in tied))


def walk_forward(cycles, ids):
    folds = []
    history_rows = []
    for group, y in cycles.items():
        if history_rows:
            for name, scores in (("Historical mean", average(history_rows, ids)),
                                 ("Previous cycle", {k: history_rows[-1].get(k, 0) for k in ids}),
                                 ("Equal priority", dict.fromkeys(ids, 0))):
                budget = (len(ids)+2)//3
                folds.append(dict(cycle=group, method=name, budget=budget,
                                  covered=coverage(scores, y, budget),
                                  total=float(sum(y.get(k, 0) for k in ids)),
                                  mae=None if name == "Equal priority" else
                                  float(sum(abs(scores[k]-y.get(k, 0)) for k in ids)/len(ids))))
        history_rows.append(y)
    return folds


def build_priorities(root: Path):
    reg = root / "data/registry"
    records, groups, audit, target, trace = history(root)
    catalog = {}
    for level in ("subject", "unit", "subtopic"):
        rows = read_csv(reg / f"{level}_registry.csv")
        catalog[level] = {r[level+"_id"]: r for r in rows}
        if len(catalog[level]) != len(rows):
            raise ValueError(f"Duplicate {level}")
    catalog["branch"] = {}
    for uid, unit in catalog["unit"].items():
        sid = unit["subject_id"]
        name = branch(sid, uid)
        unit["branch"] = name
        catalog["branch"][name] = dict(branch_id=name, branch_name=name, subject_id=sid)
    counts = {paper: Counter() for paper in groups}
    clean = {paper: Counter() for paper in groups}
    for paper, matched, sid, uid, tid in records:
        unit = catalog["unit"][uid]
        if unit["subject_id"] != sid or sid not in catalog["subject"]:
            raise ValueError(f"Invalid unit {sid}/{uid}")
        if tid and (catalog["subtopic"][tid]["unit_id"] != uid or catalog["subtopic"][tid]["subject_id"] != sid):
            raise ValueError(f"Invalid subtopic {uid}/{tid}")
        keys = [("subject", sid), ("branch", unit["branch"]), ("unit", uid)]
        if tid:
            keys.append(("subtopic", tid))
        counts[paper].update(keys)
        if matched:
            clean[paper].update(keys)
    cycles = cycle_counts(counts, groups)
    matched_only = list(cycle_counts(clean, groups).values())
    values = list(cycles.values())
    result = dict(target_exam=target, audit=audit, cycles=list(cycles), papers=groups,
                  trace=trace, backtests=[], usable=len(records), series=SERIES)
    for level in LEVELS:
        partitions = defaultdict(list)
        for key, row in catalog[level].items():
            partitions["ALL" if level == "subject" else row["subject_id"]].append((level, key))
        result[level] = []
        for sid, ids in partitions.items():
            means = average(values, ids)
            rank = ranks(means)
            clean_rank = ranks(average(matched_only, ids))
            deleted = [ranks(average(values[:i]+values[i+1:], ids))
                       for i in range(len(values))] if len(values)>1 else [rank]
            if level in ("unit", "subtopic"):
                result["backtests"].extend(dict(level=level, subject_id=sid, **fold)
                                           for fold in walk_forward(cycles, ids))
            for k in sorted(ids, key=lambda k: (rank[k], k)):
                row = catalog[level][k[1]]
                series = [float(r.get(k, 0)) for r in values]
                result[level].append(dict(
                    **{field: v for field, v in row.items() if field.endswith(("_id", "_name")) or field=="branch"},
                    rank=rank[k], mean=float(means[k]), counts=series, appearances=sum(v>0 for v in series),
                    raw=sum(r[k] for r in counts.values()), curated_rank=clean_rank[k],
                    best=min(d[k] for d in deleted), worst=max(d[k] for d in deleted)))
    details = defaultdict(list)
    for record in trace:
        if record["status"] in {"curated","corpus_only"} and record.get("study_concept"):
            details[record["unit_id"]].append(dict(question_id=record["question_id"],
                                                    concept=record["study_concept"]))
    for row in result["unit"]:
        row["study_concepts"] = details[row["unit_id"]]
    result["appearance_validation"] = forecast(result, counts)
    # Only the citations are carried over from the archived report.
    old = root / "data/processed/72ND_BPSC_FORECAST_MASTER.json"
    refs = {}
    if old.exists():
        refs = {r["unit_id"]: r.get("booklet_refs", []) for r in
                json.loads(old.read_bytes()).get("unit_intelligence_briefs", [])}
    result["unit_intelligence_briefs"] = [dict(unit_id=u["unit_id"], unit_name=u["unit_name"],
                                               booklet_refs=refs.get(u["unit_id"], [])) for u in result["unit"]]
    result["subject_forecast"] = {"subjects": result["subject"]}
    return result
