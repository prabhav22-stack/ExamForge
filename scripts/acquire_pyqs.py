"""
scripts/acquire_pyqs.py
Phase 1 CLI: Acquire official/local BPSC Prelims papers, parse bilingual booklets,
enforce the Fail-Loud Raw Audit Gate, write data/processed/bpsc_raw_corpus.parquet,
and print the Phase 1 Checkpoint Audit Summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.historical_data.acquire import BPSCPYQAcquirer, TARGET_CYCLES_ORDER
from core.historical_data.pdf_parser import BilingualBPSCParser
from core.historical_data.corpus import BPSCCorpus
from core.ingestion.schemas import RAW_CORPUS_CONTRACT
from core.ingestion.stage1_audit import build_stage1_ingestion_audit


def _load_cycle_rules() -> dict:
    p = REPO_ROOT / "config" / "bpsc_cycle_rules.yaml"
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f).get("cycles", {})


def main() -> int:
    ap = argparse.ArgumentParser(description="Acquire and audit BPSC Prelims PYQ corpus.")
    ap.add_argument("--audit-only", action="store_true", help="Audit existing bpsc_raw_corpus.parquet without re-acquiring PDFs.")
    args = ap.parse_args()

    out_parquet = REPO_ROOT / "data" / "processed" / "bpsc_raw_corpus.parquet"
    cycle_rules = _load_cycle_rules()

    if args.audit_only:
        if not out_parquet.exists():
            print(f"AUDIT-ONLY FAILED: {out_parquet} does not exist.")
            return 1
        df = pd.read_parquet(out_parquet)
        audit = BPSCCorpus.validate_raw_dataframe(df)
        print("=" * 72)
        print("PHASE 1 AUDIT-ONLY REPORT (EXISTING RAW CORPUS)")
        print("=" * 72)
        for cycle, rep in audit["papers"].items():
            gate = "PASS" if rep["passed_gate"] else "FAIL_GATE"
            print(
                f"  [{gate:9s}] {cycle:15s} | active={rep['active_slots']}/150 | del={rep['deleted_slots']} "
                f"(unrec={rep.get('empty_unrecoverable_slots', 0)}) | non_empty={rep['non_empty_active']} "
                f"({rep['completeness']*100:.1f}%)"
            )
        print("-" * 72)
        print(f"Audit status: {audit['status']} | total_papers={audit['total_papers']} | total_active={sum(r['active_slots'] for r in audit['papers'].values())}")
        return 0 if audit["status"] == "PASS" and audit["total_papers"] >= 8 else 1

    acquirer = BPSCPYQAcquirer(repo_root=REPO_ROOT)
    manifest = acquirer.acquire_all()

    parser = BilingualBPSCParser(cache_dir=REPO_ROOT / "data" / "raw" / "pyqs" / ".ocr_cache", enable_ocr=True)

    all_rows = []
    parse_reports = {}
    for cycle in TARGET_CYCLES_ORDER:
        info = manifest["cycles"].get(cycle, {})
        if not info.get("status", "").startswith("ACQUIRED"):
            parse_reports[cycle] = {"status": "MISSING", "passed_99pct_gate": False}
            continue

        src_path = Path(info["local_path"])
        key_path = Path(info["key_path"]) if info.get("key_path") else None
        if key_path is None:
            cand_key = REPO_ROOT / "data" / "raw" / "pyqs" / f"{cycle}_key.pdf"
            if cand_key.exists():
                key_path = cand_key
        c_rule = cycle_rules.get(cycle, {})
        rows, stats = parser.parse_source(
            cycle=cycle,
            exam_date=str(info["exam_date"]),
            source_path=src_path,
            key_path=key_path,
            booklet_series=c_rule.get("booklet_series"),
            deleted_questions=c_rule.get("deleted_questions"),
        )
        all_rows.extend(rows)
        parse_reports[cycle] = {
            "status": info["status"],
            "source_mode": stats["source_mode"],
            "active_slots": stats["active_slots"],
            "deleted_slots": stats["deleted_slots"],
            "official_deleted_slots": stats.get("official_deleted_slots", 0),
            "empty_unrecoverable_slots": stats.get("empty_unrecoverable_slots", 0),
            "non_empty_active_slots": stats["non_empty_active_slots"],
            "active_completeness": stats["active_completeness"],
            "passed_99pct_gate": stats["passed_99pct_gate"],
            "sha256": info.get("sha256"),
        }

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        df = pd.DataFrame(all_rows)
        RAW_CORPUS_CONTRACT.validate(df, lazy=True)
        df.to_parquet(out_parquet, index=False)
        audit = BPSCCorpus.validate_raw_dataframe(df, cycle_rules=cycle_rules)
        build_stage1_ingestion_audit(
            REPO_ROOT,
            out_audit_path=REPO_ROOT / "data" / "processed" / "stage1_ingestion_audit.json",
            ocr_repairs_log=parser.ocr_repairs_log,
        )
    else:
        audit = {"status": "FAIL", "total_papers": 0, "failed_papers": TARGET_CYCLES_ORDER, "papers": {}}

    print("=" * 72)
    print("PHASE 1 CHECKPOINT AUDIT SUMMARY (BPSC PRELIMS ACQUISITION & PARSING)")
    print("=" * 72)
    print(f"Manifest saved : {acquirer.manifest_path}")
    print(f"Raw parquet    : {out_parquet}")
    print(f"Papers acquired: {manifest['summary']['acquired_count']} / {manifest['summary']['total_target']}")
    print("-" * 72)
    for cycle in TARGET_CYCLES_ORDER:
        rep = parse_reports.get(cycle, {})
        if rep.get("status") == "MISSING":
            print(f"  [MISSING] {cycle:15s} -> Drop in data/raw/pyqs/{cycle}.pdf or {cycle}.json")
        else:
            gate = "PASS" if rep.get("passed_99pct_gate") else "FAIL_GATE"
            print(
                f"  [{gate:9s}] {cycle:15s} | mode={rep.get('source_mode'):20s} | "
                f"active={rep.get('active_slots')}/150 | del={rep.get('deleted_slots')} "
                f"(unrec={rep.get('empty_unrecoverable_slots', 0)}) | "
                f"non_empty={rep.get('non_empty_active_slots')} ({rep.get('active_completeness', 0)*100:.1f}%) | "
                f"sha256={str(rep.get('sha256'))[:12]}..."
            )
    print("-" * 72)

    passed_papers = [
        c for c in TARGET_CYCLES_ORDER
        if parse_reports.get(c, {}).get("passed_99pct_gate", False)
    ]
    failed_acquired = [
        c for c in TARGET_CYCLES_ORDER
        if parse_reports.get(c, {}).get("status", "").startswith("ACQUIRED")
        and not parse_reports.get(c, {}).get("passed_99pct_gate", False)
    ]
    missing_cycles = [
        c for c in TARGET_CYCLES_ORDER
        if parse_reports.get(c, {}).get("status") == "MISSING"
    ]

    if failed_acquired or len(passed_papers) < 8:
        print("FAIL-LOUD RAW AUDIT GATE: HALTING BEFORE FORECASTING")
        print(f"Passed >=99% gate: {len(passed_papers)} papers (minimum required: 8)")
        if failed_acquired:
            print("Acquired papers failing 99% completeness gate:")
            for c in failed_acquired:
                print(f"  - {c}: provide cleaner data/raw/pyqs/{c}.json (or .csv / text-selectable {c}.pdf)")
        if missing_cycles:
            print("Missing target papers (drop into data/raw/pyqs/{cycle}.pdf or .json if available):")
            for c in missing_cycles:
                print(f"  - {c}")
        return 1

    if missing_cycles:
        print(f"NOTE: Optional older cycles not hosted on official portal ({missing_cycles}) remain excluded without fabrication.")
    print(f"FAIL-LOUD RAW AUDIT GATE: PASSED ({len(passed_papers)} verified full-length papers >= 8 minimum)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
