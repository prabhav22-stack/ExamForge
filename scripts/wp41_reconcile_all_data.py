"""
scripts/wp41_reconcile_all_data.py
WP41.4: End-to-End Zero-LLM Data Reconciliation Pipeline
(4-View Non-LLM Classifier OOF -> Confident Learning -> Dawid-Skene EM -> Policy Reconciliation).

Usage:
  python scripts/wp41_reconcile_all_data.py --dry-run
  python scripts/wp41_reconcile_all_data.py --apply
  python scripts/wp41_reconcile_all_data.py --reconcile-only [--apply]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.practice.confident_learning import run_confident_learning
from core.practice.dawid_skene_reconciler import (
    SOURCE_NAMES,
    DawidSkeneReconciler,
    assemble_label_matrix,
    reconcile_records,
)
from core.practice.non_llm_classifier import (
    DEFAULT_MODEL_PATH,
    RANDOM_STATE,
    GlobalHierarchicalClassifier,
    fit_oof_predictions,
)
from core.practice.taxonomy_ontology import get_ontology, validate_triple

PARQUET_PATH = REPO_ROOT / "data" / "processed" / "practice_bank_curated.parquet"
OUTPUTS_DIR = REPO_ROOT / "outputs"
REPORT_JSON_PATH = OUTPUTS_DIR / "wp41_reconciliation_report.json"
SUMMARY_MD_PATH = OUTPUTS_DIR / "wp41_reconciliation_summary.md"
ADJ_QUEUE_CSV_PATH = OUTPUTS_DIR / "wp41_final_adjudication_queue.csv"


def _count_invalid_triples(df: pd.DataFrame) -> int:
    return int(
        sum(
            not validate_triple(
                str(r["subject_id"]).strip(),
                str(r["unit_id"]).strip(),
                str(r["subtopic_id"]).strip(),
            )
            for r in df[["subject_id", "unit_id", "subtopic_id"]].to_dict(orient="records")
        )
    )


def _render_summary_md(report: Dict[str, Any]) -> str:
    oof = report["oof_metrics"]
    cl = report["confident_learning"]
    ds = report["dawid_skene"]
    pol = report["policy_counts"]

    lines = [
        "# WP41 Zero-LLM Reconciliation Summary",
        "",
        f"- **Mode**: `{report['mode']}`",
        f"- **Total Questions**: {report['total_questions']}",
        f"- **Invalid Triples (Before -> After)**: {report['invalid_triples_before']} -> {report['invalid_triples_after']}",
        f"- **Labels Changed**: {report['labels_changed_total']} (pre-66th filled: {report['pre66th_filled']}, post-66th updated: {report['post66th_updated']})",
        "",
        "## 1. Non-LLM Global Classifier (5-Fold Stratified OOF)",
        f"- **Evaluated Rows**: {oof.get('n_evaluated', 'N/A (reconcile-only)')}",
        f"- **Hierarchical P / R / F1**: {oof.get('hierarchical_precision', 'N/A')} / {oof.get('hierarchical_recall', 'N/A')} / {oof.get('hierarchical_f1', 'N/A')}",
        f"- **Path Accuracy (Exact S+U+ST)**: {oof.get('path_accuracy', 'N/A')}",
        f"- **Subject Macro-F1**: {oof.get('subject_macro_f1', 'N/A')}",
        f"- **Unit Macro-F1**: {oof.get('unit_macro_f1', 'N/A')}",
        f"- **Unit Accuracy / Top-2 Unit Accuracy**: {oof.get('unit_accuracy', 'N/A')} / {oof.get('top2_unit_accuracy', 'N/A')}",
        "",
        "## 2. Confident Learning Diagnostics",
        f"- **Labeled Rows Analyzed**: {cl['n_labeled']}",
        f"- **Label Issues Flagged**: {cl['n_label_issues']} ({cl['issue_rate_on_labeled']:.2%})",
        f"- **Confident Joint Total / Off-Diagonal**: {cl['confident_joint_total']} / {cl['confident_joint_off_diagonal']}",
        "",
        "### Top-15 Confusion Pairs",
        "| Observed Unit | Suggested Unit | Count |",
        "| --- | --- | ---: |",
    ]
    for p in report["top_confusion_pairs"]:
        lines.append(f"| `{p['observed_unit_id']}` | `{p['suggested_unit_id']}` | {p['count']} |")

    lines.extend(
        [
            "",
            "## 3. Dawid-Skene EM Reconciler",
            f"- **EM Iterations**: {ds['n_iters']} (converged={ds['converged']})",
            f"- **Gold Anchors Pinned**: {ds['n_gold_anchors']}",
            "",
            "| Source | Coverage | Agreement w/ Reconciled | EM Expected Acc |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for sname, sdiag in ds["source_diagnostics"].items():
        emp = sdiag["empirical_agreement_with_reconciled"]
        emp_str = f"{emp:.4f}" if emp is not None else "N/A"
        lines.append(
            f"| `{sname}` | {sdiag['coverage']} | {emp_str} | {sdiag['em_expected_accuracy']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Reconciliation Policy Breakdown",
            f"- `GOLD_LOCKED`: {pol['GOLD_LOCKED']}",
            f"- `RECONCILED_AUTO`: {pol['RECONCILED_AUTO']}",
            f"- `ADJUDICATE_HUMAN`: {pol['ADJUDICATE_HUMAN']}",
            f"- `CA_COUNTERPART_PRESERVED`: {pol['CA_COUNTERPART_PRESERVED']}",
            "",
        ]
    )
    return "\n".join(lines)


def run_pipeline(
    dry_run: bool = True,
    apply_changes: bool = False,
    reconcile_only: bool = False,
) -> Dict[str, Any]:
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Missing curated parquet at {PARQUET_PATH}")

    ont = get_ontology()
    df = pd.read_parquet(PARQUET_PATH)
    invalid_before = _count_invalid_triples(df)

    if reconcile_only and DEFAULT_MODEL_PATH.exists():
        full_model = GlobalHierarchicalClassifier.load(DEFAULT_MODEL_PATH)
        oof_df = full_model.predict_df(df)
        p_oof = np.vstack(oof_df["unit_prob_vector"].to_list())
        unit_ids = full_model.unit_ids
        oof_metrics: Dict[str, Any] = {"mode": "reconcile_only_loaded_model", "n_evaluated": 0}
    else:
        oof_res = fit_oof_predictions(df, n_splits=5, seed=RANDOM_STATE)
        oof_df = oof_res.oof_df
        p_oof = oof_res.p_oof
        unit_ids = oof_res.unit_ids
        oof_metrics = oof_res.metrics
        full_model = oof_res.full_model

    # Confident Learning
    cl_res = run_confident_learning(
        p_oof=p_oof,
        observed_unit_ids=df["unit_id"].tolist(),
        unit_ids=unit_ids,
        question_ids=df["question_id"].astype(str).tolist(),
        top_k_pairs=15,
    )

    # Assemble multi-source label matrix + Gold anchors
    label_matrix, unit_ids_ds, gold_units_by_qid, gold_sources_by_qid = assemble_label_matrix(
        df=df,
        oof_preds_df=oof_df,
        ont=ont,
    )
    uid_to_idx = {u: i for i, u in enumerate(unit_ids_ds)}
    qid_to_row = {str(q): i for i, q in enumerate(df["question_id"].astype(str))}
    gold_indices = {
        qid_to_row[qid]: uid_to_idx[uid]
        for qid, uid in gold_units_by_qid.items()
        if qid in qid_to_row and uid in uid_to_idx
    }

    # Dawid-Skene EM
    ds_reconciler = DawidSkeneReconciler(
        max_iter=50,
        tol=1e-6,
        alpha_diag=2.0,
        alpha_off=0.05,
    )
    ds_res = ds_reconciler.fit_predict(
        label_matrix=label_matrix,
        unit_ids=unit_ids_ds,
        gold_indices=gold_indices,
        source_names=SOURCE_NAMES,
    )

    # Policy-gated reconciliation
    reconciled_df, adj_df = reconcile_records(
        df=df,
        oof_preds_df=oof_df,
        cl_df=cl_res.per_question_df,
        ds_result=ds_res,
        unit_ids=unit_ids_ds,
        gold_units_by_qid=gold_units_by_qid,
        gold_sources_by_qid=gold_sources_by_qid,
        ont=ont,
        proto_scorer=full_model.proto_scorer,
        auto_threshold=0.85,
    )

    invalid_after = _count_invalid_triples(reconciled_df)

    # Compute change & policy counts
    orig_u = df["unit_id"].astype(str).str.strip()
    new_u = reconciled_df["unit_id"].astype(str).str.strip()
    is_pre = df["is_pre_66th"].astype(bool)
    is_ca = df["is_72nd_ca_counterpart"].astype(bool)

    changed_mask = orig_u != new_u
    n_ca_preserved = int(is_ca.sum())
    n_gold = len(gold_indices)
    n_adj = len(adj_df)
    n_auto = int(len(df) - n_ca_preserved - n_gold - n_adj)

    mode_str = "apply" if apply_changes else ("reconcile-only" if reconcile_only else "dry-run")
    report: Dict[str, Any] = {
        "mode": mode_str,
        "random_state": RANDOM_STATE,
        "total_questions": int(len(df)),
        "invalid_triples_before": invalid_before,
        "invalid_triples_after": invalid_after,
        "labels_changed_total": int(changed_mask.sum()),
        "pre66th_filled": int((changed_mask & is_pre).sum()),
        "post66th_updated": int((changed_mask & (~is_pre)).sum()),
        "oof_metrics": oof_metrics,
        "confident_learning": cl_res.summary,
        "top_confusion_pairs": cl_res.top_confusion_pairs,
        "dawid_skene": {
            "n_iters": ds_res.n_iters,
            "converged": ds_res.converged,
            "n_gold_anchors": n_gold,
            "source_diagnostics": ds_res.source_diagnostics,
        },
        "policy_counts": {
            "GOLD_LOCKED": n_gold,
            "RECONCILED_AUTO": n_auto,
            "ADJUDICATE_HUMAN": n_adj,
            "CA_COUNTERPART_PRESERVED": n_ca_preserved,
        },
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    SUMMARY_MD_PATH.write_text(_render_summary_md(report), encoding="utf-8")
    adj_df.to_csv(ADJ_QUEUE_CSV_PATH, index=False, encoding="utf-8")

    if apply_changes and not dry_run:
        full_model.save(DEFAULT_MODEL_PATH)
        reconciled_df.to_parquet(PARQUET_PATH, index=False)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="WP41 Zero-LLM Reconciliation Pipeline")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full pipeline and write outputs/ without overwriting parquet or joblib.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write reconciled practice_bank_curated.parquet and non_llm_global_classifier.joblib.",
    )
    parser.add_argument(
        "--reconcile-only",
        action="store_true",
        help="Reuse saved non_llm_global_classifier.joblib if present and run CL + EM.",
    )
    args = parser.parse_args()

    # Default to dry-run if neither --apply nor --dry-run is explicitly given
    is_dry_run = args.dry_run or (not args.apply)
    report = run_pipeline(
        dry_run=is_dry_run,
        apply_changes=args.apply and not args.dry_run,
        reconcile_only=args.reconcile_only,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
