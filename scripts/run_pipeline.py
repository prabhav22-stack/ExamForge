"""
scripts/run_pipeline.py
Full End-to-End Deterministic Run for 72nd BPSC Prelims CCE:
  1. Verify/Run Phase 1 Raw Corpus Gate (never fabricates missing records)
  2. Run Phase 3 Zero-LLM Classifier -> bpsc_classified_corpus.csv + audits + review queue
  3. Run Phase 4+5+6 Forecasting, Ablation, Frontiers & Briefs -> 72ND_BPSC_FORECAST_MASTER.json
  4. Render Publication PDF & Markdown Summary strictly from MASTER JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.classification.audit_queue import (
    export_gold_label_template_250,
    export_manual_review_queue,
    export_recent_papers_review_queue,
)
from core.classification.taxonomy_classifier import ZeroLLMTaxonomyClassifier
from core.forecasting.master_forecaster import run_master_forecast
from core.historical_data.corpus import BPSCCorpus
from core.preparation.dossier_builder import generate_study_dossier
from core.reporting.pdf_builder import PDFReportGenerator
from core.syllabus.registry import CanonicalBPSCRegistry


def write_markdown_summary(master: dict, out_md: Path) -> None:
    lines = [
        f"# ExamForge — {master['target_exam']['name']} Forecast Summary",
        "",
        f"- **Target Exam Date:** `{master['target_exam']['exam_date']}`",
        f"- **Scoring Objective:** `{master['target_exam']['scoring_objective']}`",
        f"- **Walk-Forward Winner:** `{master['walk_forward_ablation']['winner_id']}` — {master['walk_forward_ablation']['winner_name']}",
        f"- **Orthogonal Total Bihar Footprint Forecast:** {master['orthogonal_bihar_footprint']['expected_total_bihar_questions']:.2f} Qs",
        "",
        "## Subject Allocation (Sum = 150.0)",
        "| Subject | Expected Qs | 10-90% Range | SVI | Trend |",
        "|---|---:|---:|---:|---|",
    ]
    for s in sorted(master["subject_forecast"]["subjects"], key=lambda x: -x["expected_count"]):
        lines.append(
            f"| {s['subject_name']} | {s['expected_count']:.2f} | {s['q10']:.0f}-{s['q90']:.0f} | {s['svi']:.3f} | {s['trend_label']} |"
        )
    lines.extend(["", "## Top Expected-Yield Units", "| Rank | Unit ID | Unit Name | Exp Yield | P(>=1) | Cum E[M(S_k)] |", "|---:|---|---|---:|---:|---:|"])
    for row in master["full_score_maximization_curve"]["all_units"]["expected_yield_curve"][:20]:
        lines.append(
            f"| {row['k']} | `{row['added_unit_id']}` | {row['added_unit_name']} | {row['unit_expected_yield']:.2f} | - | {row['expected_score']:.2f} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def _compute_pipeline_fingerprint(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        if p.exists():
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full 72nd BPSC Prelims deterministic forecasting pipeline.")
    ap.add_argument("--no-cache", action="store_true", help="Force full recomputation bypassing deterministic fingerprint cache.")
    args = ap.parse_args()

    with open(REPO_ROOT / "config" / "engine_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    with open(REPO_ROOT / "config" / "bpsc_cycle_rules.yaml", "r", encoding="utf-8") as f:
        cycle_rules = yaml.safe_load(f) or {}

    raw_parquet = REPO_ROOT / "data" / "processed" / "bpsc_raw_corpus.parquet"
    if not raw_parquet.exists():
        print(f"ERROR: Raw corpus not found at {raw_parquet}. Run `python scripts/acquire_pyqs.py` first.")
        return 1

    corpus = BPSCCorpus(path=raw_parquet)
    audit = BPSCCorpus.validate_raw_dataframe(corpus.df)
    passed_papers = [k for k, v in audit["papers"].items() if v["passed_gate"]]
    if len(passed_papers) < 8:
        print(f"ERROR: Raw audit gate failed: only {len(passed_papers)} papers pass (>=8 required). Failed: {audit['failed_papers']}")
        return 1

    # Filter strictly to verified passing papers if any partial paper failed gate
    clean_raw_df = corpus.df[corpus.df["exam_cycle"].isin(passed_papers)].copy()

    registry = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    outputs_dir = REPO_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    classifier = ZeroLLMTaxonomyClassifier(registry=registry, config=cfg)
    classified_df, cls_meta = classifier.classify_dataframe(clean_raw_df, outputs_dir=outputs_dir)

    out_cls_csv = REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv"
    classified_df.to_csv(out_cls_csv, index=False)

    margin_thresh = float(cfg.get("classification", {}).get("abstention_margin_threshold", 0.08))
    q_info = export_manual_review_queue(classified_df, outputs_dir / "manual_review_queue.csv", margin_threshold=margin_thresh)
    rec_q_info = export_recent_papers_review_queue(classified_df, outputs_dir / "recent_papers_review_queue.csv", margin_threshold=margin_thresh)
    export_gold_label_template_250(classified_df, outputs_dir / "gold_label_template_250.csv", margin_threshold=margin_thresh)

    master_json_path = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    fp = _compute_pipeline_fingerprint([
        REPO_ROOT / "data" / "registry" / "registry_manifest.json",
        out_cls_csv,
        REPO_ROOT / "config" / "engine_config.yaml",
        REPO_ROOT / "config" / "bpsc_cycle_rules.yaml",
    ])
    cache_file = REPO_ROOT / "data" / "processed" / ".cache" / f"{fp}.json"
    if (not args.no_cache) and cache_file.exists():
        master = json.loads(cache_file.read_text(encoding="utf-8"))
        master_json_path.write_text(json.dumps(master, indent=2, sort_keys=False), encoding="utf-8")
        print(f"Loaded deterministic cached master forecast ({fp[:12]}...)")
    else:
        master = run_master_forecast(
            classified_df=classified_df,
            registry=registry,
            config=cfg,
            cycle_rules=cycle_rules,
            out_json_path=master_json_path,
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(master_json_path.read_text(encoding="utf-8"), encoding="utf-8")

    print("[STEP 8/8] Generating ReportLab PDF, Markdown Summary, Study Dossier & CSVs ...", flush=True)
    out_pdf = outputs_dir / "72ND_BPSC_PRELIMS_INTELLIGENCE_REPORT.pdf"
    PDFReportGenerator.generate_from_master(master_json_path, out_pdf)

    out_md = outputs_dir / "72ND_BPSC_FORECAST_SUMMARY.md"
    write_markdown_summary(master, out_md)

    out_dossier = outputs_dir / "72ND_BPSC_STUDY_DOSSIER.md"
    generate_study_dossier(master_json_path, out_dossier)

    st_matrix = master.get("subtopic_priority_matrix", [])
    if st_matrix:
        import pandas as _pd
        _pd.DataFrame(st_matrix).to_csv(outputs_dir / "72nd_subtopic_priority_matrix.csv", index=False)

    dw_list = master.get("wp17_distractor_watchlist", {}).get("watchlist", [])
    import pandas as _pd2
    _pd2.DataFrame(dw_list).to_csv(outputs_dir / "72nd_distractor_watchlist.csv", index=False)

    surg_st = master.get("wp18_surgical_subtopic_plan", {}).get("selected_subtopics", [])
    _pd2.DataFrame(surg_st).to_csv(outputs_dir / "72nd_surgical_subtopic_plan.csv", index=False)

    sched_rows = master.get("wp18_30day_schedule", {}).get("schedule", [])
    _pd2.DataFrame(sched_rows).to_csv(outputs_dir / "30day_study_schedule.csv", index=False)

    print("=" * 72)
    print("EXAMFORGE 72ND BPSC PRELIMS PIPELINE COMPLETE")
    print("=" * 72)
    print(f"Papers modeled : {len(passed_papers)} ({', '.join(passed_papers)})")
    print(f"Master JSON    : {master_json_path}")
    print(f"ReportLab PDF  : {out_pdf}")
    print(f"Markdown       : {out_md}")
    print(f"Study Dossier  : {out_dossier}")
    print(f"Review Queue   : {q_info['queued_count']} / {q_info['total_active']} ({q_info['queued_pct']*100:.1f}%)")
    print(f"Subject Sum    : {master['subject_forecast']['expected_sum']:.6f}")
    print(f"Ablation Winner: {master['walk_forward_ablation']['winner_id']} ({master['walk_forward_ablation']['winner_name']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
