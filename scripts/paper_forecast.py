"""Generate the forecast dashboard and an optional immutable evaluation record."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml

from core.event_registry import events
from core.forecast_snapshot import fingerprint, SNAPSHOT, VERSION
from core.forecasting.concept_miner import mine_unit_repeat_clusters
from core.paper_validation import evaluate
from core.priorities import build_priorities, history

ROOT = Path(__file__).resolve().parents[1]


def evidence(root, master):
    # This retrospective display never supplies covariates to validation.
    labels = {r["question_id"]: r for r in master["trace"]
              if r["status"] in ("curated", "corpus_only")}
    df = pd.read_csv(root/"data/processed/bpsc_classified_corpus.csv", keep_default_na=False)
    df["qid"] = df.exam_cycle + "_Q" + df.q_num.astype(str)
    df = df[df.qid.isin(labels)].copy()
    for col in ("subject_id", "unit_id", "subtopic_id"):
        df[col] = df.qid.map(lambda key: labels[key][col])
    df["is_deleted"] = False
    df = df[df.subject_id != "CURRENT_AFFAIRS"]
    clusters = mine_unit_repeat_clusters(df, sorted(df.unit_id.unique()),
                                        cycle_groups_by_cycle=master["papers"])
    return {u: [dict(theme=c["theme_label"], cycles=c["cycle_groups_list"],
                     questions=[f"{q['exam_cycle']}_Q{q['q_num']}" for q in c["member_pyqs"]])
                for c in group] for u, group in clusters.items() if group}


def event_audit(root, master, rules, as_of):
    counts = {}
    for cycle in master["cycles"] + [master["target_exam"]["cycle_group"]]:
        dates = [rules[p]["exam_date"] for p, c in master["papers"].items() if c == cycle]
        cutoff = min(as_of, date.fromisoformat(min(dates or [master["target_exam"]["exam_date"]])) - timedelta(days=1))
        # events() also returns full-series labels and means. Retain only source metadata.
        recent = [e for e in events(root, master, cutoff) if e["age_days"] < 365]
        counts[cycle] = dict(cutoff=cutoff.isoformat(), sources=len(recent),
                             topics=len({r["subtopic_id"] for r in recent}))
    return counts


def build(root, as_of):
    master = build_priorities(root)
    records, groups, _, target, _ = history(root)
    rules = yaml.safe_load((root/"config/bpsc_cycle_rules.yaml").read_text("utf8"))["cycles"]
    if not max(rules[p]["exam_date"] for p in groups) <= as_of.isoformat() < target["exam_date"]:
        raise ValueError("Cutoff must follow training papers and precede the target")
    report = evaluate(master, records, rules)
    from scripts.review_syllabus import evaluate as evaluate_labels
    _, report["classification"] = evaluate_labels(root)
    report.update(version=VERSION, inputs=fingerprint(root, master), as_of=as_of.isoformat(),
                  numpy=np.__version__, scipy=scipy.__version__, target=target["cycle_group"],
                  cycles=master["cycles"], usable=master["usable"], penalty=target["wrong_answer_penalty"],
                  evidence=evidence(root, master), events=event_audit(root, master, rules, as_of),
                  baseline=master["appearance_validation"])
    for level in ("unit", "subtopic"):
        for row in master[level]:
            item = report["forecast"][level][row[level+"_id"]]
            item.update(historical=row["mean"], appearance=row["probability"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    parser.add_argument("--freeze", action="store_true", help="Also write a create-only dated file")
    args = parser.parse_args()
    report = build(ROOT, args.as_of)
    output = ROOT/SNAPSHOT
    payload = json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    if args.freeze:
        frozen = ROOT / "data/registry" / f"forecast_{report['target']}_{args.as_of}_v{VERSION}.json"
        with frozen.open("x", encoding="utf8", newline="\n") as f:
            # Keep what is needed for a prospective score independent of the mutable dashboard.
            json.dump({k:report[k] for k in ("as_of","target","inputs","version","weights","cycles","model","classification",
                                             "seed","draws_per_variant","forecast","metrics","static_choice","static_ids")},
                      f, sort_keys=True, allow_nan=False, indent=1)
            f.write("\n")
    tmp = output.with_suffix(".tmp")
    tmp.write_text(payload, encoding="utf8", newline="\n")
    tmp.replace(output)
    for name, scores in report["metrics"]["subtopic"].items():
        print(name, *(f"{k}={scores[k]:.4f}" for k in ("top5","top10","top20","top30","top50","crps") if k in scores))
    print("Repeat clusters:", sum(map(len, report["evidence"].values())))


if __name__ == "__main__":
    main()
