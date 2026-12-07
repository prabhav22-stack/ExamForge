"""
tests/test_wp22_booklet_invariants.py
WP22 Cleanroom Verification Suite:
  1. Determinism & Caching
  2. Zero Watermark / Zero Leakage Invariant
  3. Header & Offset Correctness (Bihar Special running header & Polity +1 offset)
  4. Coverage-Asymmetry Safety (Maths & National/Intl CA never penalized/misrouted)
  5. Forecast Non-Contamination (historical counts & 150-Q conservation invariant)
  6. JSON-to-PDF/CSV/Dossier Parity
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
import yaml

from core.booklets.booklet_indexer import BookletScorer
from core.booklets.booklet_parser import (
    INLINE_PYQ_TAG_RE,
    WATERMARK_INLINE_RE,
    parse_all_booklets,
)
from core.booklets.pyq_reconciler import reconcile_pyq_anchors
from core.classification.taxonomy_classifier import ZeroLLMTaxonomyClassifier
from core.syllabus.registry import CanonicalBPSCRegistry


REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "outputs"


def test_wp22_zero_watermark_zero_leakage():
    idx_path = PROC_DIR / "booklet_index.parquet"
    assert idx_path.exists(), "booklet_index.parquet must exist"
    df = pd.read_parquet(idx_path)
    assert len(df) > 200

    wm_hits = int(df["clean_text"].str.contains(WATERMARK_INLINE_RE.pattern, regex=True, na=False).sum())
    assert wm_hits == 0, f"Found {wm_hits} residual watermarks in Stream A clean_text"

    pyq_hits = int(df["clean_text"].str.contains(INLINE_PYQ_TAG_RE.pattern, regex=True, na=False).sum())
    assert pyq_hits == 0, f"Found {pyq_hits} residual inline PYQ tags in Stream A clean_text"

    bhr_ch10 = df[(df["booklet_id"] == "BIHAR_SPECIAL_QRB") & (df["chapter_num"] == 10)]
    assert len(bhr_ch10) == 0, "Bihar Special Ch. 10 (PYQs at a Glance) must be excluded from Stream A"


def test_wp22_header_and_offset_correctness():
    df = pd.read_parquet(PROC_DIR / "booklet_index.parquet")

    # Bihar Special Ch. 5-7 (Geo/Polity/Economy) must NOT be labeled "Ancient India"
    bhr_geo_pol_eco = df[(df["booklet_id"] == "BIHAR_SPECIAL_QRB") & (df["chapter_num"].isin([5, 6, 7]))]
    assert len(bhr_geo_pol_eco) > 0
    assert not bhr_geo_pol_eco["chapter_title"].str.contains("Ancient India", case=False, na=False).any()

    # Polity Ch. 10+ must map to true TOC titles regardless of body +1 offset
    pol_ch10 = df[(df["booklet_id"] == "POLITY_UDAAN") & (df["chapter_num"] == 10)]
    assert len(pol_ch10) > 0
    assert "FEDERAL DYNAMICS" in pol_ch10["chapter_title"].iloc[0].upper()

    pol_ch11 = df[(df["booklet_id"] == "POLITY_UDAAN") & (df["chapter_num"] == 11)]
    assert len(pol_ch11) > 0
    assert "EMERGENCY PROVISIONS" in pol_ch11["chapter_title"].iloc[0].upper()


def test_wp22_coverage_asymmetry_safety():
    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    scorer = BookletScorer(PROC_DIR / "booklet_index.parquet", reg)
    assert scorer.ready

    uncovered_expected = [
        "MA_ARITHMETIC_WORD_PROBLEMS",
        "MA_REASONING_ALGEBRA_GEOM",
        "CA_NATIONAL_SCHEMES",
        "CA_SUMMITS_INTL",
        "CA_AWARDS_SPORTS",
    ]
    sc = scorer.score_units("profit and loss simple interest train speed ratio")
    for uid in uncovered_expected:
        if uid in scorer.unit_to_idx:
            assert sc[scorer.unit_to_idx[uid]] == 0.0, f"Uncovered unit {uid} received non-zero booklet score"

    # When masked solely to MENTAL_ABILITY, all scores must be 0.0
    ma_mask = np.array([u.startswith("MA_") for u in scorer.unit_ids], dtype=bool)
    sc_ma = scorer.score_units("find the missing number in the series", allowed_unit_mask=ma_mask)
    assert np.all(sc_ma == 0.0)


def test_wp22_determinism_parser_and_reconciler(tmp_path):
    p1_idx = tmp_path / "idx1.parquet"
    p1_anc = tmp_path / "anc1.parquet"
    p1_man = tmp_path / "man1.json"
    p2_idx = tmp_path / "idx2.parquet"
    p2_anc = tmp_path / "anc2.parquet"
    p2_man = tmp_path / "man2.json"

    bk_dir = REPO_ROOT / "Prelims revision booklets"
    parse_all_booklets(bk_dir, p1_idx, p1_anc, p1_man)
    parse_all_booklets(bk_dir, p2_idx, p2_anc, p2_man)

    df1 = pd.read_parquet(p1_idx)
    df2 = pd.read_parquet(p2_idx)
    pd.testing.assert_frame_equal(df1, df2)
    assert p1_man.read_bytes() == p2_man.read_bytes()

    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    cls_df = pd.read_csv(PROC_DIR / "bpsc_classified_corpus.csv")
    a1 = tmp_path / "rec1.csv"
    a2 = tmp_path / "rec2.csv"
    r1 = reconcile_pyq_anchors(pd.read_parquet(p1_anc), cls_df, reg, a1)
    r2 = reconcile_pyq_anchors(pd.read_parquet(p2_anc), cls_df, reg, a2)
    assert r1["agreement_breakdown"] == r2["agreement_breakdown"]
    assert a1.read_bytes() == a2.read_bytes()


def test_wp22_forecast_non_contamination_and_parity():
    master_path = PROC_DIR / "72ND_BPSC_FORECAST_MASTER.json"
    assert master_path.exists()
    master = json.loads(master_path.read_text(encoding="utf-8"))

    # 150-question conservation & WP22 payload presence
    assert abs(master["subject_forecast"]["expected_sum"] - 150.0) < 1e-4
    wp22 = master.get("wp22_booklet_intelligence", {})
    assert wp22.get("manifest_summary", {}).get("total_booklets") == 8
    assert wp22.get("reconciliation_summary", {}).get("total_matched_pyqs", 0) > 100

    # Check CSV & Dossier & PDF parity
    surg_csv = pd.read_csv(OUT_DIR / "72nd_surgical_subtopic_plan.csv")
    assert "booklet_citations" in surg_csv.columns

    sched_csv = pd.read_csv(OUT_DIR / "30day_study_schedule.csv")
    assert "booklet_citations" in sched_csv.columns

    dossier_txt = (OUT_DIR / "72ND_BPSC_STUDY_DOSSIER.md").read_text(encoding="utf-8")
    assert "WP22: Revision Booklet Reconciliation" in dossier_txt

    pdf_doc = pymupdf.open(OUT_DIR / "72ND_BPSC_PRELIMS_INTELLIGENCE_REPORT.pdf")
    pdf_txt = "\n".join(p.get_text("text") for p in pdf_doc)
    assert "WP22 Booklet Reconciliation" in pdf_txt
    rec_n = str(wp22["reconciliation_summary"]["total_matched_pyqs"])
    assert rec_n in pdf_txt
