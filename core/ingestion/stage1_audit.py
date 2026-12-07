"""
core/ingestion/stage1_audit.py
WP23: Comprehensive Stage 1 Ingestion Audit & Data Contract Gate.
Exports data/processed/stage1_ingestion_audit.json and provides a concise
health summary for 72ND_BPSC_FORECAST_MASTER.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from core.booklets.booklet_parser import INLINE_PYQ_TAG_RE, WATERMARK_INLINE_RE
from core.historical_data.corpus import BPSCCorpus
from core.ingestion.schemas import (
    BOOKLET_INDEX_CONTRACT,
    BOOKLET_PYQ_ANCHORS_CONTRACT,
    RAW_CORPUS_CONTRACT,
)
from core.ingestion.text_hygiene import audit_pdf_fonts


def build_stage1_ingestion_audit(
    repo_root: Path,
    out_audit_path: Optional[Path] = None,
    ocr_repairs_log: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    proc_dir = repo_root / "data" / "processed"
    raw_parquet = proc_dir / "bpsc_raw_corpus.parquet"
    bk_idx_path = proc_dir / "booklet_index.parquet"
    bk_anc_path = proc_dir / "booklet_pyq_anchors.parquet"
    bk_man_path = proc_dir / "booklet_manifest.json"
    rules_path = repo_root / "config" / "bpsc_cycle_rules.yaml"
    del_path = repo_root / "data" / "registry" / "official_deleted_questions.yaml"

    cycle_rules: Dict[str, Any] = {}
    if rules_path.exists():
        cycle_rules = yaml.safe_load(rules_path.read_text(encoding="utf-8")) or {}
    official_deleted: Dict[str, Any] = {}
    if del_path.exists():
        official_deleted = (yaml.safe_load(del_path.read_text(encoding="utf-8")) or {}).get("cycles", {})

    schema_contracts: Dict[str, Any] = {}
    pyq_audit: Dict[str, Any] = {}
    hindi_summary: Dict[str, Any] = {}

    if raw_parquet.exists():
        raw_df = pd.read_parquet(raw_parquet)
        schema_contracts["bpsc_raw_corpus"] = RAW_CORPUS_CONTRACT.validate(raw_df, lazy=True)
        pyq_audit = BPSCCorpus.validate_raw_dataframe(raw_df, cycle_rules=cycle_rules)
        hindi_summary = {
            "total_rows": int(len(raw_df)),
            "hindi_text_valid_count": int(raw_df["hindi_text_valid"].astype(bool).sum()),
            "hindi_text_suppressed_count": int((~raw_df["hindi_text_valid"].astype(bool)).sum()),
        }
        # Cross-check official deleted ledger
        ledger_mismatches: List[Dict[str, Any]] = []
        for cyc, cinfo in official_deleted.items():
            exp_del = sorted(int(q) for q in (cinfo.get("deleted_questions", []) or []))
            sub = raw_df[(raw_df["exam_cycle"] == cyc) & (raw_df["parse_status"] == "OFFICIAL_DELETED")]
            obs_del = sorted(int(q) for q in sub["q_num"].tolist())
            if exp_del and not set(exp_del).issubset(set(obs_del)):
                ledger_mismatches.append({"cycle": cyc, "expected": exp_del, "observed": obs_del})
        pyq_audit["official_deleted_ledger_mismatches"] = ledger_mismatches

    pyq_font_audits: List[Dict[str, Any]] = []
    pyq_dir = repo_root / "data" / "raw" / "pyqs"
    if pyq_dir.exists():
        for pdf_p in sorted(pyq_dir.glob("*.pdf")):
            if "key" in pdf_p.name.lower():
                continue
            pyq_font_audits.append(audit_pdf_fonts(pdf_p))

    booklet_page_accounting: List[Dict[str, Any]] = []
    zero_leakage_gate: Dict[str, Any] = {"status": "SKIPPED"}
    if bk_idx_path.exists():
        df_idx = pd.read_parquet(bk_idx_path)
        schema_contracts["booklet_index"] = BOOKLET_INDEX_CONTRACT.validate(df_idx, lazy=True)
        wm_hits = int(df_idx["clean_text"].str.contains(WATERMARK_INLINE_RE.pattern, regex=True, na=False).sum())
        pyq_hits = int(df_idx["clean_text"].str.contains(INLINE_PYQ_TAG_RE.pattern, regex=True, na=False).sum())
        ch10_hits = int(((df_idx["booklet_id"] == "BIHAR_SPECIAL_QRB") & (df_idx["chapter_num"] == 10)).sum())
        zero_leakage_gate = {
            "status": "PASS" if (wm_hits == 0 and pyq_hits == 0 and ch10_hits == 0) else "FAIL",
            "residual_watermark_hits": wm_hits,
            "residual_inline_pyq_hits": pyq_hits,
            "bihar_ch10_stream_a_rows": ch10_hits,
        }

    if bk_anc_path.exists():
        df_anc = pd.read_parquet(bk_anc_path)
        if not df_anc.empty:
            schema_contracts["booklet_pyq_anchors"] = BOOKLET_PYQ_ANCHORS_CONTRACT.validate(df_anc, lazy=True)

    if bk_man_path.exists():
        man = json.loads(bk_man_path.read_text(encoding="utf-8"))
        for b in man.get("booklets", []):
            pa = b.get("page_accounting", {})
            tot = int(b.get("total_pdf_pages", 0))
            booklet_page_accounting.append({
                "booklet_id": b.get("booklet_id"),
                "total_pdf_pages": tot,
                "accounted_pages": int(sum(pa.values())) if pa else 0,
                "exact_100pct": (sum(pa.values()) == tot) if pa else False,
                "breakdown": pa,
                "has_corrupted_hindi_fonts": bool((b.get("font_audit") or {}).get("has_corrupted_hindi_fonts", False)),
            })

    repairs = list(ocr_repairs_log or [])
    audit_payload: Dict[str, Any] = {
        "schema_contracts": schema_contracts,
        "pyq_corpus_audit": pyq_audit,
        "hindi_sanity_summary": hindi_summary,
        "pyq_font_audits": pyq_font_audits,
        "ocr_repairs_applied_count": len(repairs),
        "ocr_repairs_applied": repairs,
        "booklet_page_accounting": booklet_page_accounting,
        "zero_leakage_gate": zero_leakage_gate,
    }

    if out_audit_path is not None:
        out_audit_path.parent.mkdir(parents=True, exist_ok=True)
        out_audit_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    return audit_payload
