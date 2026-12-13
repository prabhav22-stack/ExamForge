"""Question IDs whose current revisions are awaiting independent review."""
import csv
from functools import lru_cache
from pathlib import Path


HOLD_REGISTRY = "data/registry/release_holds.csv"


def parse_holds(lines):
    rows = list(csv.DictReader(lines))
    ids = {row["question_id"].strip() for row in rows}
    if len(ids) != len(rows) or "" in ids or any(not row["reason"].strip() for row in rows):
        raise ValueError("Release holds require distinct question IDs and a reason.")
    return frozenset(ids)


@lru_cache(maxsize=1)
def held_question_ids():
    path = Path(__file__).resolve().parents[2] / HOLD_REGISTRY
    with path.open(encoding="utf-8", newline="") as records:
        return parse_holds(records)
