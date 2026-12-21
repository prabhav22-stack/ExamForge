"""
scripts/run_pipeline.py
Generate the experimental v4 study plan. The --legacy-v3 option runs the earlier pipeline.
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

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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
    ap.add_argument("--legacy-v3",action="store_true",help="Build the older master report and PDFs")
    ap.add_argument("--mock-logs",type=Path)
    ap.add_argument("--budget",type=float,default=250)
    ap.add_argument("--cutoff",type=float,default=91.)
    ap.add_argument("--config",type=Path,help="Study effort JSON with optional hour_bounds")
    ap.add_argument("--beta",type=float,default=.75)
    ap.add_argument("--ca-effect",type=float,default=.15)
    ap.add_argument("--shock-effect",type=float,default=1.5)
    ap.add_argument("--sigma",type=float,default=1.5)
    ap.add_argument("--concept-costs",action="store_true",
                    help="Adjust effort using distinct syllabus terms found in past questions")
    ap.add_argument("--seed",type=int,default=7291)
    args = ap.parse_args()
    if not args.legacy_v3:
        from core.forecasting.master_forecaster import forecast_v4
        mocks = pd.read_csv(args.mock_logs) if args.mock_logs else None
        report = forecast_v4(REPO_ROOT,args.seed,mocks,args.budget,args.cutoff,
                             config_path=args.config,beta=args.beta,ca_effect=args.ca_effect,
                             shock_effect=args.shock_effect,sigma=args.sigma,
                             use_concept_costs=args.concept_costs)
        dest = REPO_ROOT/"outputs/v4_plan.json"
        dest.parent.mkdir(exist_ok=True)
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(report,allow_nan=False,indent=2))
        temp.replace(dest)
        print(dest)
        return 0

    from core.booklets.booklet_parser import BOOKLET_ID_MAP, compute_file_sha256, parse_all_booklets
    from core.booklets.pyq_reconciler import reconcile_pyq_anchors
    from core.classification.audit_queue import (
        export_gold_label_template_250,
        export_manual_review_queue,
        export_recent_papers_review_queue,
    )
    from core.classification.label_denoiser import run_multisource_denoiser
    from core.classification.eduteria_verifier import verify_eduteria_chapter_parity
    from core.classification.taxonomy_classifier import ZeroLLMTaxonomyClassifier
    from core.pyq_reference.eduteria_parser import EDUTERIA_PDF_NAME, cross_check_eduteria_ocr, parse_eduteria_pdf
    from core.forecasting.master_forecaster import run_master_forecast
    from core.historical_data.corpus import BPSCCorpus
    from core.ingestion.stage1_audit import build_stage1_ingestion_audit
    from core.preparation.dossier_builder import generate_study_dossier
    from core.reporting.pdf_builder import PDFReportGenerator
    from core.syllabus.registry import CanonicalBPSCRegistry

    with open(REPO_ROOT / "config" / "engine_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    with open(REPO_ROOT / "config" / "bpsc_cycle_rules.yaml", "r", encoding="utf-8") as f:
        cycle_rules = yaml.safe_load(f) or {}

    # WP28.4 (F10): Build/verify secondary SHA-256 inputs manifest (overrides, configs, PDFs)
    inputs_manifest_path = REPO_ROOT / "data" / "processed" / "inputs_manifest.json"
    input_files_to_hash = [
        REPO_ROOT / "data" / "overrides" / "verified_labels.csv",
        REPO_ROOT / "config" / "engine_config.yaml",
        REPO_ROOT / "config" / "bpsc_cycle_rules.yaml",
    ]
    for folder in [REPO_ROOT / "data" / "raw", REPO_ROOT / "Prelims revision booklets"]:
        if folder.exists():
            input_files_to_hash.extend(sorted(folder.rglob("*.pdf")))
    inputs_manifest_data = {
        str(p.relative_to(REPO_ROOT)).replace("\\", "/"): compute_file_sha256(p)
        for p in input_files_to_hash
        if p.exists()
    }
    inputs_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    inputs_manifest_path.write_text(json.dumps({"files": inputs_manifest_data}, indent=2, sort_keys=True), encoding="utf-8")

    raw_parquet = REPO_ROOT / "data" / "processed" / "bpsc_raw_corpus.parquet"
    if not raw_parquet.exists():
        print(f"ERROR: Raw corpus not found at {raw_parquet}. Run `python scripts/acquire_pyqs.py` first.")
        return 1

    corpus = BPSCCorpus(path=raw_parquet)
    audit = BPSCCorpus.validate_raw_dataframe(corpus.df, cycle_rules=cycle_rules)
    passed_papers = [k for k, v in audit["papers"].items() if v["passed_gate"]]
    if len(passed_papers) < 8:
        print(f"ERROR: Raw audit gate failed: only {len(passed_papers)} papers pass (>=8 required). Failed: {audit['failed_papers']}")
        return 1

    # Filter strictly to verified passing papers if any partial paper failed gate
    clean_raw_df = corpus.df[corpus.df["exam_cycle"].isin(passed_papers)].copy()

    registry = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    outputs_dir = REPO_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = REPO_ROOT / "data" / "processed"

    # WP22.1: Deterministic Booklet Ingestion with SHA-256 manifest cache
    bk_cfg = cfg.get("booklets", {})
    bk_dir = REPO_ROOT / str(bk_cfg.get("directory", "Prelims revision booklets"))
    bk_idx_path = proc_dir / "booklet_index.parquet"
    bk_anc_path = proc_dir / "booklet_pyq_anchors.parquet"
    bk_man_path = proc_dir / "booklet_manifest.json"
    from core.booklets.booklet_parser import BOOKLET_ID_MAP
    if bk_dir.exists():
        need_parse = args.no_cache or (not bk_idx_path.exists()) or (not bk_anc_path.exists()) or (not bk_man_path.exists())
        if not need_parse:
            old_man = json.loads(bk_man_path.read_text(encoding="utf-8"))
            old_hashes = {b["pdf_name"]: b["sha256"] for b in old_man.get("booklets", [])}
            has_accounting = all("page_accounting" in b for b in old_man.get("booklets", []))
            cur_pdfs = sorted([p for p in bk_dir.glob("*.pdf") if p.name in BOOKLET_ID_MAP], key=lambda p: p.name)
            cur_hashes = {p.name: compute_file_sha256(p) for p in cur_pdfs}
            if cur_hashes != old_hashes or not has_accounting:
                need_parse = True
        if need_parse:
            print("[WP22.1] Parsing revision booklets into Stream A (clean) & Stream B (PYQ anchors) ...", flush=True)
            parse_all_booklets(bk_dir, bk_idx_path, bk_anc_path, bk_man_path)

    # WP23: Stage 1 Ingestion Audit & Strict Schema Contracts
    s1_audit_path = proc_dir / "stage1_ingestion_audit.json"
    existing_ocr_repairs = []
    if s1_audit_path.exists():
        try:
            existing_ocr_repairs = json.loads(s1_audit_path.read_text(encoding="utf-8")).get("ocr_repairs_applied", [])
        except Exception:
            existing_ocr_repairs = []
    build_stage1_ingestion_audit(REPO_ROOT, out_audit_path=s1_audit_path, ocr_repairs_log=existing_ocr_repairs)

    # WP24.1: Parse EduTeria Stream-C Reference PDF (strictly isolated from Stream A)
    edu_pdf_path = bk_dir / EDUTERIA_PDF_NAME
    edu_pq_path = proc_dir / "eduteria_pyq_reference.parquet"
    if edu_pdf_path.exists() and (args.no_cache or not edu_pq_path.exists()):
        print("[WP24.1] Parsing EduTeria Stream-C reference PYQs ...", flush=True)
        parse_eduteria_pdf(edu_pdf_path, edu_pq_path)
    if edu_pq_path.exists():
        cross_check_eduteria_ocr(clean_raw_df, pd.read_parquet(edu_pq_path), proc_dir / "ocr_repair_candidates.yaml")

    classifier = ZeroLLMTaxonomyClassifier(registry=registry, config=cfg)
    classified_df, cls_meta = classifier.classify_dataframe(clean_raw_df, outputs_dir=outputs_dir)

    out_cls_csv = proc_dir / "bpsc_classified_corpus.csv"
    classified_df.to_csv(out_cls_csv, index=False)

    rec_audit_csv = proc_dir / "booklet_reconciliation_audit.csv"
    if bk_anc_path.exists():
        anc_df = pd.read_parquet(bk_anc_path)
        reconcile_pyq_anchors(
            anc_df,
            classified_df,
            registry,
            rec_audit_csv,
            min_sim=float(bk_cfg.get("reconcile_min_sim", 0.28)),
            min_margin=float(bk_cfg.get("reconcile_min_margin", 0.04)),
        )

    ms_audit_csv = proc_dir / "multisource_reconciliation_audit.csv"
    run_multisource_denoiser(
        classified_df=classified_df,
        pw_audit_csv=rec_audit_csv,
        eduteria_parquet=edu_pq_path,
        subject_ids=[s["subject_id"] for s in registry.get_subjects(include_ca=True)],
        out_audit_csv=ms_audit_csv,
        seed=int(cfg.get("reproducibility", {}).get("rng_seed", 42)),
    )

    ch_parity_csv = proc_dir / "eduteria_chapter_parity_audit.csv"
    verify_eduteria_chapter_parity(classified_df, registry, ch_parity_csv)

    margin_thresh = float(cfg.get("classification", {}).get("abstention_margin_threshold", 0.08))
    q_info = export_manual_review_queue(
        classified_df,
        outputs_dir / "manual_review_queue.csv",
        margin_threshold=margin_thresh,
        reconciliation_audit_path=rec_audit_csv if rec_audit_csv.exists() else None,
        multisource_audit_path=ms_audit_csv if ms_audit_csv.exists() else None,
        chapter_parity_path=ch_parity_csv if ch_parity_csv.exists() else None,
    )
    rec_q_info = export_recent_papers_review_queue(classified_df, outputs_dir / "recent_papers_review_queue.csv", margin_threshold=margin_thresh)
    export_gold_label_template_250(classified_df, outputs_dir / "gold_label_template_250.csv", margin_threshold=margin_thresh)

    master_json_path = proc_dir / "72ND_BPSC_FORECAST_MASTER.json"
    fp = _compute_pipeline_fingerprint([
        REPO_ROOT / "data" / "registry" / "registry_manifest.json",
        out_cls_csv,
        bk_man_path,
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
