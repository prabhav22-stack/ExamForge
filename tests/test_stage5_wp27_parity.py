"""
tests/test_stage5_wp27_parity.py
WP27 Stage 5 Airtight Hardening Tests:
  1. Multi-cutoff pass probabilities monotonicity (0 <= P(95.0) <= P(91.67) <= P(88.0) <= 1)
  2. PDF & Dossier zero-NaN + exact JSON-value parity
  3. Headless 6-tab Streamlit app.py data-loader smoke test
  4. Byte-identical determinism (seed=42) on generated Study Dossier
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp27_multi_cutoff_monotonicity_and_metadata():
    master = json.loads((REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    mckp = master["wp18_mckp_30day_plan"]
    assert mckp.get("proficiency_source") in {"COLD_START_PRIORS", "MOCK_CALIBRATED"}
    for key in ["expected_net_mckp", "cvar10_mckp"]:
        pc = mckp[key]["prob_clear_cutoffs"]
        p88 = float(pc["ur_71st"])
        p91 = float(pc["ur_post68_peak"])
        p95 = float(pc["safe_buffer"])
        assert 0.0 <= p95 <= p91 <= p88 <= 1.0

    smeta = master["wp18_30day_schedule"]["schedule_metadata"]
    assert smeta["inclusive_days"] > 0
    assert smeta["total_hours"] <= 240.0 + 1e-6


def test_wp27_pdf_and_dossier_zero_nan_and_parity():
    master = json.loads((REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    pdf_path = REPO_ROOT / "outputs" / "72ND_BPSC_PRELIMS_INTELLIGENCE_REPORT.pdf"
    dossier_path = REPO_ROOT / "outputs" / "72ND_BPSC_STUDY_DOSSIER.md"

    doc = pymupdf.open(pdf_path)
    assert len(doc) > 0
    pdf_text = "\n".join(doc[i].get_text("text") for i in range(len(doc)))
    dossier_text = dossier_path.read_text(encoding="utf-8")

    for txt in [pdf_text, dossier_text]:
        assert "NaN" not in txt
        assert not re.search(r"(?:=|\||:)\s*None\b", txt)

    em_score = f"{master['wp18_mckp_30day_plan']['expected_net_mckp']['expected_net_score']:.2f}"
    assert em_score in pdf_text
    assert em_score in dossier_text


def test_wp27_headless_streamlit_6tab_smoke():
    app = pytest.importorskip("app", reason="Legacy Streamlit app archived to archive/streamlit/")
    bundle = app.load_portal_bundle(REPO_ROOT)
    assert bundle["ready"] is True
    payloads = app.build_tab_payloads(bundle)
    assert set(payloads.keys()) == {
        "tab1_frontiers",
        "tab2_forecaster",
        "tab3_ca_themes",
        "tab4_walk_forward",
        "tab5_execution_stress",
        "tab6_booklets_eduteria",
    }
    assert payloads["tab2_forecaster"]["nn_mint_total"] == 150.0
    assert not payloads["tab4_walk_forward"]["ablation_df"].empty
    assert not payloads["tab5_execution_stress"]["schedule_df"].empty
    assert not payloads["tab6_booklets_eduteria"]["roi_df"].empty


def test_wp27_dossier_byte_identical_determinism(tmp_path):
    from core.preparation.dossier_builder import generate_study_dossier

    master_path = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    p1 = tmp_path / "dossier1.md"
    p2 = tmp_path / "dossier2.md"
    generate_study_dossier(master_path, p1)
    generate_study_dossier(master_path, p2)
    assert p1.read_bytes() == p2.read_bytes()
