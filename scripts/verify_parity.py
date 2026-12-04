"""
scripts/verify_parity.py
Verifies Cleanroom Invariants & Exact Numerical JSON-to-PDF Parity.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.syllabus.registry import CanonicalBPSCRegistry


def main() -> int:
    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    master_path = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    pdf_path = REPO_ROOT / "outputs" / "72ND_BPSC_PRELIMS_INTELLIGENCE_REPORT.pdf"

    assert master_path.exists(), f"Missing {master_path}"
    assert pdf_path.exists(), f"Missing {pdf_path}"

    with open(master_path, "r", encoding="utf-8") as f:
        master = json.load(f)

    assert abs(master["subject_forecast"]["expected_sum"] - 150.0) < 1e-6
    assert master["registry_dimensions"]["dynamic_subject_count"] == len(reg.get_subjects())
    assert master["registry_dimensions"]["dynamic_unit_count"] == len(reg.get_units())

    doc = pymupdf.open(pdf_path)
    pdf_text = "\n".join(doc[i].get_text("text") for i in range(len(doc)))

    for s in master["subject_forecast"]["subjects"]:
        val_str = f"{s['expected_count']:.2f}"
        assert val_str in pdf_text, f"Missing subject expected count {val_str} for {s['subject_id']} in PDF"

    for row in master["full_score_maximization_curve"]["all_units"]["expected_yield_curve"][:5]:
        sc_str = f"{row['expected_score']:.2f}"
        assert sc_str in pdf_text, f"Missing cumulative frontier score {sc_str} for k={row['k']} in PDF"

    repo_root = Path(__file__).resolve().parent.parent
    dossier_path = repo_root / "outputs" / "72ND_BPSC_STUDY_DOSSIER.md"
    sp_csv_path = repo_root / "outputs" / "72nd_subtopic_priority_matrix.csv"
    rq_csv_path = repo_root / "outputs" / "recent_papers_review_queue.csv"
    dw_csv_path = repo_root / "outputs" / "72nd_distractor_watchlist.csv"
    surg_csv_path = repo_root / "outputs" / "72nd_surgical_subtopic_plan.csv"
    sched_csv_path = repo_root / "outputs" / "30day_study_schedule.csv"
    assert dossier_path.exists(), f"Missing {dossier_path}"
    assert sp_csv_path.exists(), f"Missing {sp_csv_path}"
    assert rq_csv_path.exists(), f"Missing {rq_csv_path}"
    assert dw_csv_path.exists(), f"Missing {dw_csv_path}"
    assert surg_csv_path.exists(), f"Missing {surg_csv_path}"
    assert sched_csv_path.exists(), f"Missing {sched_csv_path}"

    dossier_text = dossier_path.read_text(encoding="utf-8")
    ref_net = master.get("realistic_effort_frontier", {})
    if ref_net.get("target_net_marks") is not None:
        t_str = f"{ref_net['target_net_marks']:.1f}"
        assert t_str in pdf_text, f"Missing target_net_marks {t_str} in PDF"
        assert t_str in dossier_text, f"Missing target_net_marks {t_str} in Dossier"

    print("PARITY & CLEANROOM VERIFICATION: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
