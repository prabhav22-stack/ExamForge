"""Read-only bridge between offline validation and the syllabus API."""
import json
from hashlib import sha256

SNAPSHOT = "data/processed/paper_forecast.json"
VERSION = 4


def fingerprint(root, master):
    files = ["config/bpsc_cycle_rules.yaml", "data/registry/primary_events.csv",
             "data/registry/study_concepts.csv",
             "core/bpsc_pooling.py", "core/bpsc_occurrence.py", "core/bpsc_distribution.py",
             "data/processed/bpsc_classified_corpus.csv", "core/paper_model.py",
             "core/paper_validation.py", "core/appearance.py", "core/forecasting/concept_miner.py",
             "core/event_registry.py", "core/priorities.py", "core/pyq_labels.py",
             "data/registry/final_keys.csv", "data/registry/pyq_labels.csv"]
    digest = sha256()
    for name in files:
        digest.update((root / name).read_bytes().replace(b"\r\n", b"\n"))
    # Avoid platform-dependent last-bit changes in derived probabilities.
    fields = ("cycles", "papers", "trace", "target_exam")
    for level in ("subject", "unit", "subtopic"):
        rows = [{k: v for k, v in r.items() if k.endswith("_id") or k == "counts"}
                for r in master[level]]
        digest.update(json.dumps(rows, sort_keys=True, allow_nan=False).encode())
    digest.update(json.dumps([master[k] for k in fields], sort_keys=True, allow_nan=False).encode())
    return digest.hexdigest()


def v4_fingerprint(root, master):
    digest = sha256(fingerprint(root, master).encode())
    for name in ("data/syllabus_effort_config.json", "data/registry/official_cutoffs.csv",
                 "data/registry/subtopic_registry.csv", "data/registry/unit_registry.csv",
                 "data/registry/subject_registry.csv", "data/registry/v4_gold.json",
                 "core/forecasting/bp_pp_dtm.py", "core/forecasting/quantification.py",
                 "core/portfolio_optimisation/cvar_optimizer.py", "core/calibration/stats_gates.py",
                 "core/classification/syllabus_review.py", "scripts/run_v4_validation.py",
                 "core/calibration/evaluator.py", "core/portfolio_optimisation/exam_day_simulator.py"):
        path = root/name
        if path.is_file():
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def load_snapshot(root, master):
    path = root / SNAPSHOT
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_bytes())
        if report["version"] not in (3, VERSION) or report["inputs"] != fingerprint(root, master):
            return None
        if report["version"] == VERSION and report["v4"]["inputs"] != v4_fingerprint(root,master):
            return None
        for level in ("unit", "subtopic", "subject"):
            if set(report["forecast"][level]) != {r[level+"_id"] for r in master[level]}:
                return None
        return report
    except (ValueError, KeyError, TypeError, OSError):
        return None
