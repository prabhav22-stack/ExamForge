"""
tests/test_stage2_wp24_invariants.py
WP24 Stage 2 Airtight Hardening Test Suite:
  1. EduTeria Stream-A Exclusion & Pre-66th Zero-Leakage LinearSVC
  2. Stage 2 Router Precision Regression Tests (Quant, CA, Mission, Science guards)
  3. Determinism & 150-Q Non-Contamination
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from core.classification.taxonomy_classifier import ZeroLLMTaxonomyClassifier
from core.ingestion.schemas import EDUTERIA_PYQ_CONTRACT
from core.syllabus.registry import CanonicalBPSCRegistry


REPO_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "outputs"


def test_wp24_eduteria_stream_a_exclusion_and_zero_leakage():
    df_idx = pd.read_parquet(PROC_DIR / "booklet_index.parquet")
    assert not df_idx["booklet_id"].str.contains("EDUTERIA", case=False, na=False).any()
    assert not df_idx["pdf_name"].str.contains("EduTeria", case=False, na=False).any()

    edu_pq = PROC_DIR / "eduteria_pyq_reference.parquet"
    assert edu_pq.exists()
    df_edu = pd.read_parquet(edu_pq)
    EDUTERIA_PYQ_CONTRACT.validate(df_edu, lazy=True)

    cfg = yaml.safe_load((REPO_ROOT / "config" / "engine_config.yaml").read_text(encoding="utf-8"))
    cfg_svc = dict(cfg)
    cfg_svc["classification"] = dict(cfg.get("classification", {}), svc_weight=0.10)
    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    clf = ZeroLLMTaxonomyClassifier(reg, cfg_svc)
    held_out_cycles = {"66th", "67th_cancelled", "67th_reexam", "68th", "69th", "70th", "70th_reexam", "71st"}
    assert len(clf.pre66_svc_train_cycles) > 0
    assert set(clf.pre66_svc_train_cycles).isdisjoint(held_out_cycles), (
        f"Leakage detected in pre66_svc_train_cycles: {clf.pre66_svc_train_cycles}"
    )


def test_wp24_router_precision_regressions():
    cls_df = pd.read_csv(PROC_DIR / "bpsc_classified_corpus.csv")

    def _get(cyc: str, qn: int) -> pd.Series:
        sub = cls_df[(cls_df["exam_cycle"] == cyc) & (cls_df["q_num"] == qn)]
        assert not sub.empty, f"Missing {cyc}_Q{qn:03d}"
        return sub.iloc[0]

    # Quant router false positives must NOT be MENTAL_ABILITY
    for cyc, qn in [("69th", 96), ("69th", 97), ("70th_reexam", 58), ("70th_reexam", 90), ("68th", 23)]:
        r = _get(cyc, qn)
        assert r["subject_id"] != "MENTAL_ABILITY", f"{cyc}_Q{qn:03d} false-routed to MENTAL_ABILITY"

    # Timeless definition veto: 66th_Q112 (Revenue deficit) -> ECONOMY
    assert _get("66th", 112)["subject_id"] == "ECONOMY"

    # Historical "Mission" exemption: 70th_Q014 (Ramkrishna Mission) not in SUSPECTED_DATELESS_CA_LEAKAGE
    rec_q = pd.read_csv(OUT_DIR / "recent_papers_review_queue.csv")
    q14 = rec_q[(rec_q["exam_cycle"] == "70th") & (rec_q["q_num"] == 14)]
    if not q14.empty:
        assert "SUSPECTED_DATELESS_CA_LEAKAGE" not in str(q14.iloc[0]["leakage_bucket"])

    # Science fallback collision guards
    for cyc, qn in [("66th", 89), ("67th_cancelled", 109), ("68th", 96), ("67th_reexam", 141)]:
        r = _get(cyc, qn)
        assert r["subject_id"] != "SCIENCE", f"{cyc}_Q{qn:03d} fell back into SCIENCE ({r['unit_id']})"


def test_wp24_determinism_and_forecast_non_contamination(tmp_path):
    cfg = yaml.safe_load((REPO_ROOT / "config" / "engine_config.yaml").read_text(encoding="utf-8"))
    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    raw_df = pd.read_parquet(PROC_DIR / "bpsc_raw_corpus.parquet")

    clf1 = ZeroLLMTaxonomyClassifier(reg, cfg)
    df1, _ = clf1.classify_dataframe(raw_df)
    clf2 = ZeroLLMTaxonomyClassifier(reg, cfg)
    df2, _ = clf2.classify_dataframe(raw_df)
    pd.testing.assert_frame_equal(df1[["exam_cycle", "q_num", "subject_id", "unit_id", "subtopic_id"]], df2[["exam_cycle", "q_num", "subject_id", "unit_id", "subtopic_id"]])

    master = json.loads((PROC_DIR / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    assert abs(master["subject_forecast"]["expected_sum"] - 150.0) < 1e-4
    assert len(master["historical_papers"]) == 8
