"""
tests/test_pdf_json_parity.py
Extracts text from outputs/72ND_BPSC_PRELIMS_INTELLIGENCE_REPORT.pdf via PyMuPDF and
asserts exact numerical parity with 72ND_BPSC_FORECAST_MASTER.json.
"""

import json
from pathlib import Path

import pymupdf


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pdf_json_exact_numerical_parity():
    master_p = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    pdf_p = REPO_ROOT / "outputs" / "72ND_BPSC_PRELIMS_INTELLIGENCE_REPORT.pdf"

    assert master_p.exists()
    assert pdf_p.exists()

    with open(master_p, "r", encoding="utf-8") as f:
        master = json.load(f)

    doc = pymupdf.open(pdf_p)
    assert len(doc) >= 2
    pdf_text = "\n".join(doc[i].get_text("text") for i in range(len(doc)))

    # Verify target date and winner ID
    assert master["target_exam"]["exam_date"] in pdf_text
    assert master["walk_forward_ablation"]["winner_id"] in pdf_text

    # Verify all subject expected counts appear verbatim
    for s in master["subject_forecast"]["subjects"]:
        assert f"{s['expected_count']:.2f}" in pdf_text

    # Verify headline expected-yield frontier scores appear verbatim
    for row in master["full_score_maximization_curve"]["all_units"]["expected_yield_curve"][:10]:
        assert f"{row['expected_score']:.2f}" in pdf_text

    # Verify orthogonal Bihar footprint total appears verbatim
    bihar_val = f"{master['orthogonal_bihar_footprint']['expected_total_bihar_questions']:.2f}"
    assert bihar_val in pdf_text
