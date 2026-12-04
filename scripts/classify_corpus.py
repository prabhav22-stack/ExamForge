"""
scripts/classify_corpus.py
Phase 3 CLI: Run the 100% Zero-LLM deterministic classifier over bpsc_raw_corpus.parquet,
export data/processed/bpsc_classified_corpus.csv and outputs/manual_review_queue.csv,
and print the Phase 3 Checkpoint Audit Summary.
"""

from __future__ import annotations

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
from core.historical_data.corpus import BPSCCorpus
from core.syllabus.registry import CanonicalBPSCRegistry


def main() -> int:
    with open(REPO_ROOT / "config" / "engine_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    registry = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"), verify_manifest=False)
    registry.write_manifest()
    registry = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"), verify_manifest=True)
    corpus = BPSCCorpus(path=REPO_ROOT / "data" / "processed" / "bpsc_raw_corpus.parquet")

    classifier = ZeroLLMTaxonomyClassifier(registry=registry, config=cfg)
    outputs_dir = REPO_ROOT / "outputs"
    classified_df, meta = classifier.classify_dataframe(corpus.df, outputs_dir=outputs_dir)

    out_csv = REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv"
    classified_df.to_csv(out_csv, index=False)

    margin_thresh = float(cfg.get("classification", {}).get("abstention_margin_threshold", 0.08))
    q_info = export_manual_review_queue(classified_df, outputs_dir / "manual_review_queue.csv", margin_threshold=margin_thresh)
    rec_q_info = export_recent_papers_review_queue(classified_df, outputs_dir / "recent_papers_review_queue.csv", margin_threshold=margin_thresh)
    tmpl_path = export_gold_label_template_250(classified_df, outputs_dir / "gold_label_template_250.csv", margin_threshold=margin_thresh)

    active = classified_df[~classified_df["is_deleted"].astype(bool)]
    print("=" * 72)
    print("PHASE 3 CHECKPOINT AUDIT SUMMARY (100% ZERO-LLM CLASSIFICATION)")
    print("=" * 72)
    print(f"Classified CSV : {out_csv} ({len(classified_df)} rows, {len(active)} active)")
    print(f"Residual rate  : {meta['taxonomy_gap_summary']['overall_residual_rate']*100:.2f}%")
    print(f"Review queue   : {q_info['queued_count']} / {q_info['total_active']} ({q_info['queued_pct']*100:.1f}%) -> {q_info['path']}")
    print(f"Recent queue   : {rec_q_info['queued_count']} (suspected dateless CA leaks={rec_q_info['suspected_dateless_ca_leakage_count']}) -> {rec_q_info['path']}")
    print(f"Stage4 template: {tmpl_path}")
    print("\nPer-Paper Lexical Drift & Queue Telemetry:")
    for pt in q_info["per_paper_telemetry"]:
        print(
            f"  - {pt['exam_cycle']:14s} | active={pt['active_questions']:3d} | "
            f"queued={pt['queued_pct']:5.1f}% | low_conf={pt['low_confidence_pct']:5.1f}% | "
            f"tie={pt['tie_pct']:5.1f}% | ca_unmatched={pt['ca_beat_unmatched_pct']:5.1f}%"
        )
    print("\nTemporality Class Breakdown:")
    for k, v in active["temporality_class"].value_counts().to_dict().items():
        print(f"  - {k:28s}: {v}")

    print("\nSubject Distribution Per Paper (Conservation Sum = N_e):")
    ct = __import__("pandas").crosstab(active["exam_cycle"], active["subject_id"], margins=True)
    print(ct.to_string())

    # Fix 1.3 Diagnostic Audit: Mental Ability counts per paper
    ma_counts = {
        cyc: int((grp["subject_id"] == "MENTAL_ABILITY").sum())
        for cyc, grp in active.groupby("exam_cycle", sort=False)
    }
    flagged_ma = {cyc: cnt for cyc, cnt in ma_counts.items() if cnt < 8 or cnt > 12}
    print("\nMental Ability Per Paper:", ma_counts)
    if flagged_ma:
        from core.classification.taxonomy_classifier import QUANT_ROUTER_RE
        q_lines = [
            "# ExamForge Mental Ability Diagnostic Audit Report",
            "",
            f"- **Flagged Papers (`< 8` or `> 12` Mental Ability Qs):** {flagged_ma}",
            "",
            "## Per-Paper Mental Ability Counts",
            "| Exam Cycle | Mental Ability Count | Status |",
            "|---|---:|---|",
        ]
        for cyc, cnt in ma_counts.items():
            q_lines.append(f"| `{cyc}` | {cnt} | {'FLAGGED' if cyc in flagged_ma else 'OK'} |")
        q_lines.extend([
            "",
            "## Candidate Borderline Questions in Flagged Papers",
            "| Exam Cycle | Q# | Assigned Subject | Score/Margin | Question Stem |",
            "|---|---:|---|---:|---|",
        ])
        for cyc in flagged_ma:
            sub = active[active["exam_cycle"] == cyc]
            cands = sub[
                (sub["subject_id"] == "MENTAL_ABILITY")
                | (sub["question_text"].astype(str).str.contains(r"\d+%|\d+:\d+|ratio|series|average|age|train|interest|area|triangle", case=False, regex=True))
            ].head(20)
            for _, r in cands.iterrows():
                stem_s = str(r.get("question_text", "")).replace("|", " ").replace("\n", " ")[:95]
                q_lines.append(f"| `{cyc}` | {int(r['q_num'])} | `{r['subject_id']}` | {r['confidence_margin']:.3f} | {stem_s} |")
        (outputs_dir / "quant_audit_report.md").write_text("\n".join(q_lines), encoding="utf-8")
        print(f"Wrote quant diagnostic report -> {outputs_dir / 'quant_audit_report.md'}")

    # Part A 1.1: BHR_CENSUS_DISTRICTS_ADMIN & Orthogonal Bihar Gate Audit
    bhr_units = active[active["subject_id"] == "BIHAR_SPECIAL"]
    non_bihar_in_bhr = bhr_units[~bhr_units["is_bihar_context"].astype(bool)]
    bhr_census = active[active["unit_id"] == "BHR_CENSUS_DISTRICTS_ADMIN"]
    bhr_lines = [
        "# ExamForge Bihar Census & Orthogonal Context Gate Audit",
        "",
        f"- **Non-Bihar Questions in `BIHAR_SPECIAL` / `BHR_*` Units:** {len(non_bihar_in_bhr)} (Hard Gate Enforced: 0 expected)",
        f"- **`BHR_CENSUS_DISTRICTS_ADMIN` Active Rows:** {len(bhr_census)} ({len(bhr_census)/max(1, active['exam_cycle'].nunique()):.2f} Qs/paper)",
        "",
        "## `BHR_CENSUS_DISTRICTS_ADMIN` Retained Questions",
        "| Exam Cycle | Q# | Subtopic | Margin | Question Stem |",
        "|---|---:|---|---:|---|",
    ]
    for _, r in bhr_census.iterrows():
        st_clip = str(r.get("question_text", "")).replace("|", " ").replace("\n", " ")[:95]
        bhr_lines.append(f"| `{r['exam_cycle']}` | {int(r['q_num'])} | `{r['subtopic_id']}` | {r['confidence_margin']:.3f} | {st_clip} |")
    (outputs_dir / "bhr_census_audit.md").write_text("\n".join(bhr_lines), encoding="utf-8")

    # Part A 1.3: Subtopic Distribution & Herfindahl Concentration Audit
    st_reg = registry.df_subtopics
    st_hits = active["subtopic_id"].value_counts().to_dict()
    zero_sts = [r["subtopic_id"] for _, r in st_reg.iterrows() if st_hits.get(r["subtopic_id"], 0) == 0]
    overloaded_rows = []
    unit_conc_rows = []
    for uid, grp in active.groupby("unit_id"):
        vc = grp["subtopic_id"].value_counts()
        shares = (vc / len(grp)).values
        hhi = float((shares ** 2).sum())
        top2_share = float(shares[:2].sum())
        top1_share = float(shares[0])
        n_defined = int((st_reg["unit_id"] == uid).sum())
        unit_conc_rows.append((uid, len(grp), n_defined, vc.index[0], top1_share, top2_share, hhi))
        if top1_share > 0.65 and n_defined > 1:
            overloaded_rows.append((uid, len(grp), vc.index[0], top1_share))
    st_lines = [
        "# ExamForge Subtopic Distribution & Concentration Audit",
        "",
        f"- **Total Defined Subtopics:** {len(st_reg)}",
        f"- **Zero-Hit Subtopics (`0` occurrences across 8 papers):** {len(zero_sts)}",
        f"- **Overloaded Subtopics (`>65%` of multi-subtopic parent unit):** {len(overloaded_rows)}",
        f"- **Average Unit Top-2 Subtopic Share:** {sum(x[5] for x in unit_conc_rows)/max(1,len(unit_conc_rows))*100:.1f}%",
        "",
    ]
    if zero_sts:
        st_lines.append("## Zero-Hit Subtopics (`zero_historical_hits = True`)")
        st_lines.extend([f"- `{s}`" for s in zero_sts] + [""])
    if overloaded_rows:
        st_lines.append("## Overloaded Subtopics (>65% Parent Unit Share)")
        st_lines.extend([f"- `{u}` (n={n}): `{top_s}` = {sh*100:.1f}%" for u, n, top_s, sh in overloaded_rows] + [""])
    st_lines.extend([
        "## Per-Unit Subtopic Concentration (HHI & Top-2 Share)",
        "| Unit ID | Active Qs | Subtopics | Top Subtopic | Top-1 Share | Top-2 Share | HHI |",
        "|---|---:|---:|---|---:|---:|---:|",
    ])
    for uid, n, nd, t1, s1, s2, hhi in sorted(unit_conc_rows, key=lambda x: -x[1]):
        st_lines.append(f"| `{uid}` | {n} | {nd} | `{t1}` | {s1*100:.1f}% | {s2*100:.1f}% | {hhi:.3f} |")
    (outputs_dir / "subtopic_audit_report.md").write_text("\n".join(st_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
