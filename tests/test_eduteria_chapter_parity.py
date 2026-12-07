"""
tests/test_eduteria_chapter_parity.py
WP24.8 Verification & Cleanroom Test Suite:
  1. eduteria_chapter_analysis.yaml & eduteria_tag_map.yaml SHA-256 integrity + zero invalid IDs
  2. Stream-A exclusion of BOTH EduTeria PDFs
  3. Cutoff parity (official_cutoffs.csv vs EduTeria analysis pp. I-II across 66th-71st)
  4. 100% active question eduteria_chapter_tag assignment + byte-identical determinism
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from core.classification.eduteria_tagger import EduTeriaChapterTagger
from core.pyq_reference.eduteria_analysis_parser import parse_eduteria_analysis_pdf
from core.syllabus.registry import CanonicalBPSCRegistry


REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"
REG_DIR = REPO_ROOT / "data" / "registry"


def test_wp24_8_registry_integrity_and_crosswalk():
    reg = CanonicalBPSCRegistry(registry_dir=str(REG_DIR), verify_manifest=True)
    assert reg.eduteria_chapter_analysis.get("total_chapter_tags") == 120
    assert len((reg.eduteria_tag_map or {}).get("chapters", {})) == 120


def test_wp24_8_both_eduteria_pdfs_excluded_from_stream_a():
    df_idx = pd.read_parquet(PROC_DIR / "booklet_index.parquet")
    assert not df_idx["pdf_name"].str.contains("EduTeria", case=False, na=False).any()
    assert not df_idx["booklet_id"].str.contains("EDUTERIA", case=False, na=False).any()


def test_wp24_8_cutoff_parity_66th_to_71st(tmp_path):
    res = parse_eduteria_analysis_pdf(
        REPO_ROOT / "Prelims revision booklets" / "EduTeria BPSC PYQ analysis.pdf",
        REG_DIR / "official_cutoffs.csv",
        tmp_path / "tmp_analysis.yaml",
    )
    assert res["cutoff_parity_all_exact"] is True
    by_cyc = {c["cycle"]: c for c in res["cutoff_parity"]}
    for cyc in ["66th", "67th_reexam", "68th", "69th", "70th", "71st"]:
        assert by_cyc[cyc]["exact_match"] is True


def test_wp24_8_100pct_chapter_tag_coverage_and_determinism():
    reg = CanonicalBPSCRegistry(registry_dir=str(REG_DIR), verify_manifest=True)
    cls_df = pd.read_csv(PROC_DIR / "bpsc_classified_corpus.csv")
    active = cls_df[~cls_df["is_deleted"].astype(bool)]
    assert "eduteria_chapter_tag" in active.columns
    assert active["eduteria_chapter_tag"].fillna("").str.strip().ne("").all()

    tagger = EduTeriaChapterTagger(reg)
    t1 = tagger.tag_dataframe(cls_df)
    t2 = tagger.tag_dataframe(cls_df)
    pd.testing.assert_series_equal(t1["eduteria_chapter_tag"], t2["eduteria_chapter_tag"])
    pd.testing.assert_series_equal(t1["eduteria_bihar_tag"], t2["eduteria_bihar_tag"])
