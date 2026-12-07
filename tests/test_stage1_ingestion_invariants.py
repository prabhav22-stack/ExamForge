"""
tests/test_stage1_ingestion_invariants.py
WP23 Stage 1 Cleanroom Hardening Test Suite:
  1. 150-Slot Completeness & Cycle-Compliant Option Counts
  2. Zero Option Bleed & Clean Stems
  3. Devanagari Font & Script Integrity + Hindi Validity Gate
  4. Booklet 100%-Page Accounting & Zero Leakage
  5. Determinism & Registry SHA-256 Integrity
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from core.booklets.booklet_parser import INLINE_PYQ_TAG_RE, WATERMARK_INLINE_RE, parse_all_booklets
from core.historical_data.corpus import BPSCCorpus, OPTION_BLEED_RE
from core.ingestion.schemas import (
    BOOKLET_INDEX_CONTRACT,
    BOOKLET_PYQ_ANCHORS_CONTRACT,
    RAW_CORPUS_CONTRACT,
)
from core.ingestion.stage1_audit import build_stage1_ingestion_audit
from core.ingestion.text_hygiene import evaluate_hindi_sanity
from core.syllabus.registry import CanonicalBPSCRegistry


REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"


def test_stage1_150_slot_completeness_and_option_counts():
    raw_path = PROC_DIR / "bpsc_raw_corpus.parquet"
    assert raw_path.exists()
    df = pd.read_parquet(raw_path)
    RAW_CORPUS_CONTRACT.validate(df, lazy=True)

    rules = yaml.safe_load((REPO_ROOT / "config" / "bpsc_cycle_rules.yaml").read_text(encoding="utf-8"))
    audit = BPSCCorpus.validate_raw_dataframe(df, cycle_rules=rules)
    assert audit["status"] == "PASS"
    assert audit["total_papers"] >= 8

    for cyc, rep in audit["papers"].items():
        assert rep["total_slots"] == 150, f"{cyc} total_slots != 150"
        assert rep["sequential_1_to_150"] is True, f"{cyc} missing/duplicate q_num"
        assert rep["slot_sum_eq_150"] is True, f"{cyc} active+official_deleted+quarantined != 150"
        assert rep["active_slots"] + rep["official_deleted_slots"] + rep["quarantined_slots"] == 150
        assert rep["passed_gate"] is True


def test_stage1_zero_option_bleed_and_clean_stems():
    df = pd.read_parquet(PROC_DIR / "bpsc_raw_corpus.parquet")
    active = df[~df["is_deleted"].astype(bool)]
    assert (active["question_text"].str.strip().str.len() >= 8).all(), "Empty active stem detected"

    for oc in ("option_a", "option_b", "option_c", "option_d", "option_e"):
        vals = active[oc].dropna().astype(str)
        bleed = vals[vals.str.contains(OPTION_BLEED_RE, regex=True)]
        assert len(bleed) == 0, f"Option bleed detected in {oc}: {bleed.head(3).tolist()}"


def test_stage1_devanagari_font_and_script_integrity():
    df = pd.read_parquet(PROC_DIR / "bpsc_raw_corpus.parquet")
    assert "hindi_text_valid" in df.columns
    assert "hindi_quality_score" in df.columns
    assert df["hindi_text_valid"].notna().all()
    assert df["hindi_quality_score"].notna().all()

    audit_path = PROC_DIR / "stage1_ingestion_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    font_pdfs = {f["pdf_name"]: f for f in audit.get("pyq_font_audits", [])}
    assert "69th.pdf" in font_pdfs
    assert font_pdfs["69th.pdf"]["has_corrupted_hindi_fonts"] is True

    # Unit check on evaluate_hindi_sanity
    assert evaluate_hindi_sanity("भारत का संविधान कब लागू हुआ?")["hindi_text_valid"] is True
    assert evaluate_hindi_sanity("‡Òß› H$m° Ho$ go H") ["hindi_text_valid"] is False


def test_stage1_booklet_100pct_page_accounting_and_zero_leakage():
    df_idx = pd.read_parquet(PROC_DIR / "booklet_index.parquet")
    BOOKLET_INDEX_CONTRACT.validate(df_idx, lazy=True)

    df_anc = pd.read_parquet(PROC_DIR / "booklet_pyq_anchors.parquet")
    BOOKLET_PYQ_ANCHORS_CONTRACT.validate(df_anc, lazy=True)

    wm_hits = int(df_idx["clean_text"].str.contains(WATERMARK_INLINE_RE.pattern, regex=True, na=False).sum())
    pyq_hits = int(df_idx["clean_text"].str.contains(INLINE_PYQ_TAG_RE.pattern, regex=True, na=False).sum())
    assert wm_hits == 0 and pyq_hits == 0

    audit = json.loads((PROC_DIR / "stage1_ingestion_audit.json").read_text(encoding="utf-8"))
    assert audit["zero_leakage_gate"]["status"] == "PASS"
    for b in audit["booklet_page_accounting"]:
        assert b["exact_100pct"] is True, f"Page accounting mismatch in {b['booklet_id']}"
        assert b["accounted_pages"] == b["total_pdf_pages"]


def test_stage1_determinism_and_registry_integrity(tmp_path):
    # Registry SHA-256 integrity
    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"), verify_manifest=True)
    assert len(reg.ocr_repair_rules) > 0
    assert "71st" in reg.official_deleted_questions

    # Booklet parser determinism
    bk_dir = REPO_ROOT / "Prelims revision booklets"
    p1_idx, p1_anc, p1_man = tmp_path / "idx1.parquet", tmp_path / "anc1.parquet", tmp_path / "man1.json"
    p2_idx, p2_anc, p2_man = tmp_path / "idx2.parquet", tmp_path / "anc2.parquet", tmp_path / "man2.json"
    parse_all_booklets(bk_dir, p1_idx, p1_anc, p1_man)
    parse_all_booklets(bk_dir, p2_idx, p2_anc, p2_man)
    pd.testing.assert_frame_equal(pd.read_parquet(p1_idx), pd.read_parquet(p2_idx))
    assert p1_man.read_bytes() == p2_man.read_bytes()

    # Stage 1 audit determinism
    a1 = tmp_path / "s1_a.json"
    a2 = tmp_path / "s1_b.json"
    build_stage1_ingestion_audit(REPO_ROOT, out_audit_path=a1)
    build_stage1_ingestion_audit(REPO_ROOT, out_audit_path=a2)
    assert a1.read_bytes() == a2.read_bytes()
