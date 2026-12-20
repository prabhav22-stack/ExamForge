"""Read-only bridge between offline validation and the syllabus API."""
import json
from hashlib import sha256

SNAPSHOT = "data/processed/paper_forecast.json"
VERSION = 3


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


def load_snapshot(root, master):
    path = root / SNAPSHOT
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_bytes())
        if report["version"] != VERSION or report["inputs"] != fingerprint(root, master):
            return None
        for level in ("unit", "subtopic", "subject"):
            if set(report["forecast"][level]) != {r[level+"_id"] for r in master[level]}:
                return None
        return report
    except (ValueError, KeyError, TypeError, OSError):
        return None
