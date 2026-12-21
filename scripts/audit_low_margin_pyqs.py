"""Export uncertain questions or import reviewed IDs from the same CSV."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import entr
from core.classification.syllabus_review import taxonomy
from core.forecasting.quantification import GOLD, ingest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top",type=int,choices=range(80,121),default=100)
    parser.add_argument("--reviewed",type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    ids = [r["subtopic_id"] for r in taxonomy(root)[2]]
    raw = pd.read_csv(root/"data/processed/bpsc_classified_corpus.csv")
    stems = dict(zip(raw.exam_cycle+"_Q"+raw.q_num.astype(str),raw.question_text))
    path = root/GOLD
    if args.reviewed:
        overrides = json.loads(path.read_text()) if path.exists() else {}
        for row in pd.read_csv(args.reviewed,keep_default_na=False).itertuples():
            if not row.reviewed_id:
                continue
            if row.question_id not in stems or row.reviewed_id not in ids:
                raise ValueError(row.question_id)
            overrides[row.question_id] = row.reviewed_id
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(overrides,sort_keys=True,indent=2))
        tmp.replace(path)
        return
    queue = []
    for p in ingest(root):
        if p["cycle"] <= 68:
            continue
        for key, g, lock in zip(p["keys"],p["g"],p["locked"]):
            if lock<0:
                choices = {ids[i]:float(g[i]) for i in np.argsort(-g)[:5]}
                queue.append(dict(question_id=key,stem=stems[key],entropy=entr(g).sum(),
                                  candidates=json.dumps(choices),reviewed_id=""))
    out = root/"outputs/v4_review.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(queue).nlargest(args.top,"entropy").to_csv(out,index=False)


if __name__=="__main__":
    main()

