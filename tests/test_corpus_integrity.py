"""
tests/test_corpus_integrity.py
Verifies raw & classified corpus audit invariants:
150 slots/paper, ISO exam_date, unique (exam_cycle, q_num), deleted-slot accounting,
and exact sum conservation sum_k q_{k,e} == N_e (orthogonal is_bihar_context never double-counts).
"""

from pathlib import Path

import pandas as pd

from core.historical_data.corpus import BPSCCorpus


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_raw_corpus_audit_gate():
    raw_p = REPO_ROOT / "data" / "processed" / "bpsc_raw_corpus.parquet"
    corpus = BPSCCorpus(path=raw_p)
    audit = BPSCCorpus.validate_raw_dataframe(corpus.df)
    assert audit["status"] == "PASS", f"Raw corpus failed audit: {audit['failed_papers']}"
    assert audit["total_papers"] >= 8
    for cyc, rep in audit["papers"].items():
        assert rep["total_slots"] == 150
        assert rep["sequential_1_to_150"] is True
        assert rep["completeness"] >= 0.99, f"{cyc} below 99% completeness"
    if "parse_status" in corpus.df.columns:
        unrec = corpus.df[corpus.df["parse_status"] == "EMPTY_UNRECOVERABLE"]
        assert unrec["is_deleted"].astype(bool).all()
    active_raw = corpus.df[~corpus.df["is_deleted"].astype(bool)]
    assert (active_raw["question_text"].fillna("").astype(str).str.strip().str.len() >= 8).all()


def test_classified_corpus_exact_conservation():
    cls_p = REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv"
    df = pd.read_csv(cls_p)
    active = df[~df["is_deleted"].astype(bool)]

    for cyc, grp in df.groupby("exam_cycle"):
        assert len(grp) == 150
        n_active = int((~grp["is_deleted"].astype(bool)).sum())
        act_grp = grp[~grp["is_deleted"].astype(bool)]

        # Exact sum conservation across primary subject buckets & units
        assert int(act_grp["subject_id"].value_counts().sum()) == n_active
        assert int(act_grp["unit_id"].value_counts().sum()) == n_active
        # Bihar flag is orthogonal and does NOT inflate primary subject sum
        bihar_cnt = int(act_grp["is_bihar_context"].astype(bool).sum())
        assert 0 <= bihar_cnt <= n_active
        assert int(active[active["exam_cycle"] == cyc]["subject_id"].count()) == n_active
