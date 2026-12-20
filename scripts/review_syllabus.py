"""Measure classification on future papers or propose labels for a new CSV."""
import argparse
import json
from pathlib import Path

import pandas as pd

from core.classification.syllabus_review import FIELDS, suggest
from core.priorities import history

ROOT = Path(__file__).resolve().parents[1]


def rows(root):
    _, groups, _, _, trace = history(root)
    proc = root/"data/processed"
    curated = pd.read_parquet(proc/"practice_bank_curated.parquet").fillna("").set_index("question_id").to_dict("index")
    raw = pd.read_csv(proc/"bpsc_classified_corpus.csv", keep_default_na=False)
    raw["stem_en"] = raw.question_text
    corpus = {r["exam_cycle"]+"_Q"+str(r["q_num"]):r for r in raw.to_dict("records")}
    result = []
    for label in trace:
        if label["status"] not in ("curated","corpus_only"):
            continue
        qid = label["question_id"]
        r = curated.get(qid,corpus[qid])
        result.append(dict(question_id=qid,cycle=groups[corpus[qid]["exam_cycle"]],
                           **{k:label[k] for k in FIELDS},
                           **{k:r[k] for k in ("stem_en","option_a","option_b","option_c","option_d")}))
    return result, list(dict.fromkeys(groups.values()))


def metrics(frame):
    report = {}
    for field in FIELDS:
        labelled = frame[frame[field].ne("")]
        accepted = labelled[labelled["suggested_"+field].ne("")]
        report[field] = dict(scored=len(labelled), accepted=len(accepted),
                             profile_hits=int(labelled["registry_"+field].eq(labelled[field]).sum()),
                             model_hits=int(labelled["best_"+field].eq(labelled[field]).sum()),
                             accepted_hits=int(accepted["suggested_"+field].eq(accepted[field]).sum()))
    return report


def evaluate(root):
    data, cycles = rows(root)
    results = []
    for i,cycle in enumerate(cycles[1:],1):
        train = [r for r in data if r["cycle"] in cycles[:i]]
        query = [r for r in data if r["cycle"] == cycle]
        for r,pred in zip(query,suggest(root,train,query)):
            conflict = next((k for k in FIELDS if pred["suggested_"+k] and pred["suggested_"+k]!=r[k]), "")
            results.append({**r,**pred,"review":conflict})
    frame = pd.DataFrame(results)
    return frame, {"all":metrics(frame),"folds":{k:metrics(v) for k,v in frame.groupby("cycle")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new",type=Path,help="CSV with question_id, stem_en and optional option_a through option_d")
    args = parser.parse_args()
    out = ROOT/"outputs"
    out.mkdir(exist_ok=True)
    if args.new:
        query = pd.read_csv(args.new,keep_default_na=False)
        if (not {"question_id","stem_en"} <= set(query) or query.empty or not query.question_id.is_unique
                or query.question_id.astype(str).str.strip().eq("").any()
                or query.stem_en.astype(str).str.strip().eq("").any()):
            parser.error("Use unique nonempty IDs and nonempty stems")
        result = suggest(ROOT, rows(ROOT)[0],query.to_dict("records"))
        pd.DataFrame(result).to_csv(out/"proposed_labels.csv",index=False)
    else:
        frame, report = evaluate(ROOT)
        frame.to_csv(out/"syllabus_review.csv",index=False,encoding="utf-8-sig")
        (out/"classification_scores.json").write_text(json.dumps(report,indent=2))
        print(report["all"])
        print(frame.review.value_counts().to_dict())
