"""
scripts/run_garble_repair.py
WP42 Garble-Score Quarantine Pass: score every bank row for PDF-extraction
garble, repair what can be repaired safely (artifact cleanup, percent-option
fixes, vocabulary fuzzy-fixes, explanation segmentation), re-score, and write
a before/after report for manual review. NOTHING is deleted: rows that remain
garbled after repair are flagged `garble_quarantined` in the report (and via
the loader's columns) for a human pass over the booklet pages.

Usage:  python scripts/run_garble_repair.py
Output: outputs/wp42_garble_report.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.practice.question_bank import _sanitize_bank_text, compute_garble_scores
PARQUET = ROOT / "data" / "processed" / "practice_bank_curated.parquet"
REPORT = ROOT / "outputs" / "wp42_garble_report.csv"


def main() -> int:
    if PARQUET.exists():
        raw = pd.read_parquet(PARQUET)
        source = str(PARQUET)
    else:
        from core.practice.question_bank import load_question_bank

        raw = load_question_bank(ROOT)
        source = "loader fallback (already sanitized at load)"

    before_scores = compute_garble_scores(raw)
    repaired = _sanitize_bank_text(raw)
    after_scores = compute_garble_scores(repaired)

    rows = []
    for idx in raw.index:
        b = float(before_scores.get(idx, 0.0))
        a = float(after_scores.get(idx, 0.0))
        if b < 2.0 and a < 3.0:
            continue
        qid = str(raw.at[idx, "question_id"]) if "question_id" in raw.columns else str(idx)
        rows.append(
            {
                "question_id": qid,
                "garble_before": b,
                "garble_after": a,
                "quarantined_after_repair": bool(a >= 6.0),
                "stem_before": str(raw.at[idx, "stem_en"])[:160] if "stem_en" in raw.columns else "",
                "stem_after": str(repaired.at[idx, "stem_en"])[:160] if "stem_en" in repaired.columns else "",
                "options_before": " | ".join(str(raw.at[idx, c]) for c in ("option_a", "option_b", "option_c", "option_d") if c in raw.columns),
                "options_after": " | ".join(str(repaired.at[idx, c]) for c in ("option_a", "option_b", "option_c", "option_d") if c in repaired.columns),
                "explanation_len_before": len(str(raw.at[idx, "explanation_text"])) if "explanation_text" in raw.columns else 0,
                "explanation_len_after": len(str(repaired.at[idx, "explanation_text"])) if "explanation_text" in repaired.columns else 0,
            }
        )

    report = pd.DataFrame(rows).sort_values("garble_before", ascending=False) if rows else pd.DataFrame()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT, index=False)

    n_repaired = int(((before_scores >= 2.0) & (after_scores < before_scores)).sum())
    n_quarantined = int((after_scores >= 6.0).sum())
    print(f"Source: {source}")
    print(f"Bank rows: {len(raw)}")
    print(f"Rows flagged before repair (score>=2): {int((before_scores >= 2.0).sum())}")
    print(f"Rows improved by repair: {n_repaired}")
    print(f"Rows still quarantined after repair (score>=6, kept in bank): {n_quarantined}")
    print(f"Report: {REPORT} ({len(report)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
