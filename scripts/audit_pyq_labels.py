"""Audit effective PYQ labels and export the question-level decision trail."""
from pathlib import Path

import pandas as pd

from core.priorities import history
from core.pyq_labels import check_source, read_decisions
from core.practice.precompiled_bank import read_precompiled_bank

ROOT = Path(__file__).resolve().parents[1]
CA = "CURRENT_AFFAIRS"
FIELDS = ("subject_id", "unit_id", "subtopic_id")


def audit(root=ROOT):
    proc = root / "data/processed"
    decisions = read_decisions(root)
    trace = {r["question_id"]: r for r in history(root)[-1]}
    bank = pd.read_parquet(proc / "practice_bank_curated.parquet").fillna("")
    corpus = pd.read_csv(proc / "bpsc_classified_corpus.csv", keep_default_na=False)
    corpus["question_id"] = corpus.exam_cycle + "_Q" + corpus.q_num.astype(str)
    corpus["stem_en"] = corpus.question_text
    runtime = read_precompiled_bank(root)
    if runtime is None:
        raise ValueError("Rebuild the runtime PYQs first")
    live = runtime.fillna("").set_index("question_id").to_dict("index")
    rows = []
    for source, frame in (("curated", bank), ("corpus", corpus[~corpus.question_id.isin(bank.question_id)])):
        for r in frame.to_dict("records"):
            qid = r["question_id"]
            record = trace.get(qid, {})
            decision = decisions.get(qid)
            if decision:
                check_source(r, decision)
                if decision["source"] != source:
                    raise ValueError(f"Unexpected source for {qid}")
            before = tuple(r[k] for k in FIELDS)
            after = tuple((decision or r)[k] for k in FIELDS)
            if qid in live:
                if after != tuple(live[qid][k] for k in FIELDS):
                    raise ValueError(f"Practice label mismatch: {qid}")
                if after[0] == CA and not r["is_72nd_ca_counterpart"]:
                    raise ValueError(f"Historical CA in active practice: {qid}")
            if record.get("status") in ("curated", "corpus_only"):
                if after != tuple(record[k] for k in FIELDS):
                    raise ValueError(f"Forecast label mismatch: {qid}")
            rows.append(dict(
                question_id=qid, source=source, exam_cycle=r["exam_cycle"],
                forecast=record.get("status", "outside_cycles"), runtime=qid in live,
                old_subject=before[0], old_unit=before[1], old_topic=before[2],
                subject_id=after[0], unit_id=after[1], subtopic_id=after[2],
                changed=before != after, is_current_affairs=after[0] == CA,
                practice_hold=(decision or {}).get("practice_hold", ""),
                evidence=(decision or {}).get("evidence", ""), study_concept=record.get("study_concept",""),
                stem_en=r["stem_en"]))
    report = pd.DataFrame(rows).set_index("question_id")
    if not report.index.is_unique:
        raise ValueError("Duplicate PYQ IDs")
    if not (set(live) | set(decisions) | set(trace)) <= set(report.index):
        raise ValueError("Unmatched question IDs")
    return report


if __name__ == "__main__":
    result = audit()
    output = ROOT / "outputs/pyq_label_audit.csv"
    output.parent.mkdir(exist_ok=True)
    result.to_csv(output, encoding="utf-8-sig")
    print(output)
    for name, part in [("All records", result),
                       ("Forecast", result[result.forecast.isin(["curated", "corpus_only"])])]:
        print(name, len(part), "changed", part.changed.sum(),
              "to CA", (part.is_current_affairs & part.old_subject.ne(CA)).sum(),
              "from CA", (~part.is_current_affairs & part.old_subject.eq(CA)).sum())
    print("Forecast exclusions and practice-only rows", result.forecast.value_counts().to_dict())
