"""
scripts/build_syllabus_hierarchy_pdf.py
Generates outputs/72ND_BPSC_SUBJECT_UNIT_SUBTOPIC_RANKING.pdf strictly from
data/processed/72ND_BPSC_FORECAST_MASTER.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.reporting.hierarchy_pdf_builder import generate_hierarchy_ranking_pdf


def main() -> int:
    master_path = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    out_pdf = REPO_ROOT / "outputs" / "72ND_BPSC_SUBJECT_UNIT_SUBTOPIC_RANKING.pdf"
    generate_hierarchy_ranking_pdf(master_path, out_pdf)
    print(f"Generated {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
