"""Ingest EduTeria question-bank CSVs into the QB Practice datasets.

Sources (default: the eduteria_qbank_pipeline export):
  - question_bank.csv          -> data/processed/qb_practice_bank.parquet
  - facts_to_remember.csv      -> data/processed/qb_facts.parquet

Filters: answer conflicts and outdated-CA rows dropped, exact duplicate
stems deduped, WP43 garble-gate hard fails excluded. Subjects map onto the
existing ExamForge subject taxonomy where possible (unknown subjects keep
their own id). The forecasting corpus/master are never touched.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.practice.garble_gate import evaluate_question  # noqa: E402
from core.practice.question_bank import _clean_display_text  # noqa: E402

DEFAULT_SOURCE = Path(r"C:\Users\prabh\OneDrive\Documents\Default Project\eduteria_qbank_pipeline\05_question_bank")

SUBJECT_MAP = {
    "indian polity": "POLITY",
    "modern history": "HISTORY",
    "medieval history": "HISTORY",
    "ancient history": "HISTORY",
    "art & culture": "HISTORY",
    "biology": "SCIENCE",
    "physics": "SCIENCE",
    "chemistry": "SCIENCE",
    "science & tech": "SCIENCE",
    "environment & ecology": "SCIENCE",
    "indian geography": "GEOGRAPHY",
    "world & physical geography": "GEOGRAPHY",
    "indian economy": "ECONOMY",
    "bihar special": "BIHAR_SPECIAL",
    "current affairs (2023-24)": "CURRENT_AFFAIRS",
    "current affairs": "CURRENT_AFFAIRS",
    "static gk & misc": "STATIC_GK",
    "mental ability": "MENTAL_ABILITY",
}


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    return s[:60] or "general"


def _clean_options(row) -> dict:
    raw = row.get("clean_options")
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and all(str(parsed.get(k) or "").strip() for k in "ABCD"):
                return {k: str(parsed[k]) for k in "ABCD"}
        except Exception:
            pass
    return {k: str(row.get(f"option_{k.lower()}") or "") for k in "ABCD"}


def build_qb_bank(source_dir: Path) -> pd.DataFrame:
    src = pd.read_csv(source_dir / "question_bank.csv", dtype=str).fillna("")
    corrections = json.loads(Path(__file__).with_name("qb_corrections.json").read_text(encoding="utf-8"))
    out_rows = []
    seen_stems: set = set()
    stats = {"source_rows": len(src), "conflict_dropped": 0, "outdated_dropped": 0,
             "incomplete_dropped": 0, "duplicate_dropped": 0, "gate_dropped": 0}
    for _, r in src.iterrows():
        if str(r.get("answer_conflict") or "") == "1":
            stats["conflict_dropped"] += 1
            continue
        if str(r.get("is_outdated_ca") or "") == "1":
            stats["outdated_dropped"] += 1
            continue
        correct = str(r.get("correct_option") or "").strip().upper()
        stem = _clean_display_text(str(r.get("clean_stem") or "") or str(r.get("question_stem") or ""))
        opts = {k: _clean_display_text(v) for k, v in _clean_options(r).items()}
        if correct not in {"A", "B", "C", "D"} or not stem or any(not v.strip() for v in opts.values()):
            stats["incomplete_dropped"] += 1
            continue
        dedupe_key = re.sub(r"\s+", " ", stem.lower()).strip()
        if dedupe_key in seen_stems:
            stats["duplicate_dropped"] += 1
            continue
        seen_stems.add(dedupe_key)
        subject_raw = str(r.get("subject") or "").strip()
        subject_id = SUBJECT_MAP.get(subject_raw.lower(), slugify(subject_raw).upper() or "GENERAL")
        unit_id = slugify(str(r.get("subtopic") or "general"))
        row = {
            "question_id": f"QB_{r.get('qid')}",
            "exam_cycle": "QB_PRACTICE",
            "is_active_practice": True,
            "q_num": 0,
            "is_pre_66th": False,
            "subject_id": subject_id,
            "unit_id": unit_id,
            "subtopic_id": unit_id,
            "stem_en": stem,
            "stem_hi": "",
            "option_a": opts["A"], "option_b": opts["B"], "option_c": opts["C"], "option_d": opts["D"],
            "option_e": "Skip / Unattempted (0 marks)",
            "correct_option": correct,
            "explanation_text": "",
            "booklet_refs": str(r.get("evidence_qrb_ref") or ""),
            "source_subject": subject_raw,
            "difficulty": str(r.get("difficulty") or "").lower(),
            "is_bihar_relevant": str(r.get("is_bihar_relevant") or "") == "1",
        }
        patch = corrections.get(row["question_id"])
        if patch:
            if stem != patch["original_stem"] or list(opts.values()) != patch["original_choices"]:
                raise ValueError(f"Source changed for {row['question_id']}. Review the saved correction.")
            row.update(patch["changes"])
        if evaluate_question(row).hard_errors:
            stats["gate_dropped"] += 1
            continue
        out_rows.append(row)
    # Preserve existing display numbers when a gate repair restores older rows.
    existing = ROOT / "data" / "processed" / "qb_practice_bank.parquet"
    if existing.exists():
        prior = pd.read_parquet(existing, columns=["question_id", "q_num"])
        numbers = dict(zip(prior.question_id, prior.q_num))
        out_rows.sort(key=lambda row: numbers.get(row["question_id"], float("inf")))
    df = pd.DataFrame(out_rows)
    df["q_num"] = range(1, len(df) + 1)
    print(f"QB bank: {stats} -> kept {len(df)}")
    return df


def build_facts(source_dir: Path) -> pd.DataFrame:
    src_path = source_dir / "facts_to_remember.csv"
    if not src_path.exists():
        return pd.DataFrame()
    src = pd.read_csv(src_path, dtype=str).fillna("")
    out = pd.DataFrame({
        "fact_id": src.get("fact_id", ""),
        "heading": [_clean_display_text(h) for h in src.get("heading", [])],
        "fact": [_clean_display_text(f) for f in src.get("fact", [])],
        "subject": src.get("subject", ""),
        "subtopic": src.get("subtopic", ""),
        "set_number": src.get("set_number", ""),
        "page_number": src.get("page_number", ""),
    })
    out = out[out["fact"].astype(str).str.strip() != ""].reset_index(drop=True)
    print(f"Facts: kept {len(out)}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", default=str(DEFAULT_SOURCE))
    args = ap.parse_args()
    source_dir = Path(args.source_dir)
    qb = build_qb_bank(source_dir)
    qb_path = ROOT / "data" / "processed" / "qb_practice_bank.parquet"
    qb.to_parquet(qb_path, index=False)
    print(f"Wrote {qb_path} ({len(qb)} rows)")
    facts = build_facts(source_dir)
    if not facts.empty:
        facts_path = ROOT / "data" / "processed" / "qb_facts.parquet"
        facts.to_parquet(facts_path, index=False)
        print(f"Wrote {facts_path} ({len(facts)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
