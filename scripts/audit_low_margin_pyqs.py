"""Export uncertain questions or import reviewed IDs from the same CSV."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import entr
from core.classification.syllabus_review import taxonomy
from core.forecasting.quantification import GOLD, ingest
from scripts.review_syllabus import rows


def merge_reviews(overrides, reviews, eligible, ids):
    updated = dict(overrides)
    for row in reviews.itertuples():
        label = row.reviewed_id.strip()
        if not label:
            continue
        key = row.question_id
        if key not in eligible or label not in ids:
            raise ValueError(f"Invalid review for {key}")
        if key in updated and updated[key] != label:
            raise ValueError(f"Conflicting review for {key}")
        updated[key] = label
    return updated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top",type=int,choices=range(80,121),default=100)
    parser.add_argument("--reviewed",type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    ids = [r["subtopic_id"] for r in taxonomy(root)[2]]
    records, _ = rows(root)
    decided = pd.read_csv(root/"data/registry/pyq_labels.csv",keep_default_na=False)
    reviewed = set(decided.loc[decided.subtopic_id.ne(""),"question_id"])
    eligible = {r["question_id"]:r for r in records
                if r["cycle"] in ("69th","70th","71st") and r["question_id"] not in reviewed}
    path = root/GOLD
    if args.reviewed:
        overrides = json.loads(path.read_text()) if path.exists() else {}
        updates = merge_reviews(overrides, pd.read_csv(args.reviewed,keep_default_na=False), eligible, ids)
        if updates == overrides:
            return
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(updates,sort_keys=True,indent=2))
        tmp.replace(path)
        return
    queue = []
    for p in ingest(root):
        if p["cycle"] <= 68:
            continue
        for key, g, lock in zip(p["keys"],p["g"],p["locked"]):
            if lock<0 and key in eligible:
                choices = {ids[i]:float(g[i]) for i in np.argsort(-g)[:5]}
                row = eligible[key]
                queue.append(dict(question_id=key,stem=row["stem_en"],current_id=row["subtopic_id"],
                                  unit=row["unit_id"],entropy=entr(g).sum(),
                                  candidates=json.dumps(choices),reviewed_id=""))
    out = root/"outputs/v4_review.csv"
    out.parent.mkdir(exist_ok=True)
    if out.exists() and pd.read_csv(out,keep_default_na=False).reviewed_id.ne("").any():
        raise ValueError(f"Save the completed review file before regenerating {out}")
    columns = ["question_id","stem","current_id","unit","entropy","candidates","reviewed_id"]
    frame = pd.DataFrame(queue,columns=columns).sort_values("entropy",ascending=False,kind="stable")
    frame.head(args.top).to_csv(out,index=False)


if __name__=="__main__":
    main()

