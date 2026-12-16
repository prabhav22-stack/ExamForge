"""
tools/wp40_verifier/run_wp40_pipeline.py
WP40 Hybrid Verification Pipeline CLI & Resumable SQLite Orchestrator.

Usage:
  ./.venv/Scripts/python.exe -m tools.wp40_verifier.run_wp40_pipeline --pass 0
  ./.venv/Scripts/python.exe -m tools.wp40_verifier.run_wp40_pipeline --pass all --dry-run
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.wp40_verifier import (
    VerificationRecord,
    load_taxonomy_lookup,
)
from tools.wp40_verifier.blind_judge import run_pass1_blind_judge
from tools.wp40_verifier.ca_fact_checker import run_pass2_ca_and_key_audit
from tools.wp40_verifier.structural_checks import run_pass0_structural_checks

DEFAULT_CURATED_PARQUET = REPO_ROOT / "data" / "processed" / "practice_bank_curated.parquet"
DEFAULT_CHECKPOINT_DB = REPO_ROOT / "data" / "personal" / "wp40_swarm_checkpoint.sqlite"
DEFAULT_REPORT_JSON = REPO_ROOT / "outputs" / "wp40_verification_report.json"
DEFAULT_SUMMARY_MD = REPO_ROOT / "outputs" / "wp40_verification_summary.md"
DEFAULT_HUMAN_QUEUE_CSV = REPO_ROOT / "outputs" / "wp40_human_review_queue.csv"
DEFAULT_MODEL_JOBLIB = REPO_ROOT / "data" / "processed" / "direct_classifier_v2.joblib"


class WP40CheckpointStore:
    """Resumable SQLite checkpoint store for WP40 passes."""

    def __init__(self, db_path: Path = DEFAULT_CHECKPOINT_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pass_artifacts (
                    pass_name TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pass1_blind (
                    question_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pass2_ca (
                    question_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pass2_key (
                    question_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def save_pass_artifact(self, pass_name: str, payload: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pass_artifacts (pass_name, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(pass_name) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at
                """,
                (pass_name, json.dumps(payload, default=str), self._now()),
            )

    def get_pass_artifact(self, pass_name: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM pass_artifacts WHERE pass_name = ?", (pass_name,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_pass1_blind(self, question_id: str, payload: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pass1_blind (question_id, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(question_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at
                """,
                (question_id, json.dumps(payload, default=str), self._now()),
            )

    def get_pass1_blind(self, question_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM pass1_blind WHERE question_id = ?", (question_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_pass2_ca(self, question_id: str, payload: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pass2_ca (question_id, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(question_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at
                """,
                (question_id, json.dumps(payload, default=str), self._now()),
            )

    def get_pass2_ca(self, question_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM pass2_ca WHERE question_id = ?", (question_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_pass2_key(self, question_id: str, payload: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pass2_key (question_id, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(question_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at
                """,
                (question_id, json.dumps(payload, default=str), self._now()),
            )

    def get_pass2_key(self, question_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM pass2_key WHERE question_id = ?", (question_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None


def _run_ml_and_enrichment(
    df: pd.DataFrame,
    model_path: Path = DEFAULT_MODEL_JOBLIB,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Runs zero-LLM Direct ML Classifier and Question Enricher if available."""
    ml_predictions: Dict[str, Any] = {}
    ml_metrics: Dict[str, Any] = {"available": False}
    enriched_df = df.copy()

    try:
        from core.practice.direct_classifier import HierarchicalDirectClassifier  # type: ignore

        if model_path.exists():
            clf = HierarchicalDirectClassifier.load(model_path)
        else:
            clf = HierarchicalDirectClassifier()
            clf.fit(df)
            if not dry_run:
                clf.save(model_path)
        preds = clf.predict_batch_with_routing(df)
        for p in preds:
            ml_predictions[str(p.question_id)] = p
        ml_metrics["available"] = True
        ml_metrics["predicted_count"] = len(ml_predictions)
    except Exception as exc:
        ml_metrics["error"] = str(exc)

    try:
        from core.practice.question_enricher import enrich_questions  # type: ignore

        enriched_df = enrich_questions(enriched_df)
    except Exception as exc:
        ml_metrics["enricher_error"] = str(exc)

    return {
        "ml_predictions": ml_predictions,
        "ml_metrics": ml_metrics,
        "enriched_df": enriched_df,
    }


def build_verification_records(
    df: pd.DataFrame,
    pass0_res: Dict[str, Any],
    ml_predictions: Dict[str, Any],
    pass1_res: Dict[str, Any],
    pass2_res: Dict[str, Any],
) -> List[VerificationRecord]:
    """Combines Pass 0, ML, Pass 1, and Pass 2 outputs into VerificationRecord objects."""
    per_q_p0 = pass0_res.get("per_question", {})
    blind_res = pass1_res.get("blind_results", {})
    cons_res = pass1_res.get("consensus_results", {})
    ca_res = pass2_res.get("ca_results", {})
    key_res = pass2_res.get("key_results", {})

    records: List[VerificationRecord] = []
    for row in df.to_dict(orient="records"):
        qid = str(row.get("question_id", "") or "")
        orig_s = str(row.get("subject_id", "") or "")
        orig_u = str(row.get("unit_id", "") or "")
        orig_st = str(row.get("subtopic_id", "") or "")

        p0 = per_q_p0.get(qid, {})
        flags = list(p0.get("flags", []))

        pred = ml_predictions.get(qid)
        ml_s = str(getattr(pred, "subject_id", "") or "") if pred else ""
        ml_u = str(getattr(pred, "unit_id", "") or "") if pred else ""
        ml_st = str(getattr(pred, "subtopic_id", "") or "") if pred else ""
        ml_prob = float(getattr(pred, "unit_prob", 0.0) or 0.0) if pred else 0.0
        ml_margin = float(getattr(pred, "unit_margin", 0.0) or 0.0) if pred else 0.0
        bucket = (
            str(getattr(pred, "route_bucket", None) or getattr(pred, "routing_bucket", "") or "")
            if pred
            else ""
        )

        b = blind_res.get(qid, {})
        c = cons_res.get(qid, {})
        ca = ca_res.get(qid, {})
        kr = key_res.get(qid, {})

        cons_status = str(c.get("consensus_status", "") or "")
        if not cons_status and bucket == "HIGH_CONF_DIRECT":
            cons_status = "DIRECT_TRUSTED"

        final_triple = c.get("final_triple") or (orig_s, orig_u, orig_st)
        ca_disp = str(ca.get("disposition", "") or kr.get("disposition", "") or "")
        is_active = bool(row.get("is_active_practice", True))
        if ca.get("disposition") == "QUARANTINE_UNVERIFIED":
            is_active = False

        needs_hr = bool(c.get("needs_human_review", False)) or bool(kr.get("needs_human_review", False))
        if p0.get("has_hard_violation"):
            wp40_status = "STRUCTURAL_FLAGGED"
        elif ca_disp == "QUARANTINE_UNVERIFIED":
            wp40_status = "QUARANTINED"
        elif needs_hr:
            wp40_status = "HUMAN_REVIEW"
        elif cons_status in {"VERIFIED_UNANIMOUS", "VERIFIED_CONSENSUS", "DIRECT_TRUSTED"}:
            wp40_status = cons_status
        else:
            wp40_status = "PASS0_CLEAN"

        records.append(
            VerificationRecord(
                question_id=qid,
                original_subject_id=orig_s,
                original_unit_id=orig_u,
                original_subtopic_id=orig_st,
                ml_subject_id=ml_s,
                ml_unit_id=ml_u,
                ml_subtopic_id=ml_st,
                ml_unit_prob=ml_prob,
                ml_unit_margin=ml_margin,
                routing_bucket=bucket,
                blind_subject_id=str(b.get("subject_id", "") or ""),
                blind_unit_id=str(b.get("unit_id", "") or ""),
                blind_subtopic_id=str(b.get("subtopic_id", "") or ""),
                blind_confidence=float(b.get("confidence", 0.0) or 0.0),
                blind_model=str(b.get("model_used", "") or ""),
                consensus_status=cons_status,
                final_subject_id=str(final_triple[0]),
                final_unit_id=str(final_triple[1]),
                final_subtopic_id=str(final_triple[2]),
                structural_flags=flags,
                ca_fact_check_status=ca_disp,
                wp40_verified_status=wp40_status,
                is_active_practice=is_active,
                needs_human_review=needs_hr,
            )
        )
    return records


def write_outputs(
    enriched_df: pd.DataFrame,
    records: List[VerificationRecord],
    report: Dict[str, Any],
    report_json_path: Path = DEFAULT_REPORT_JSON,
    summary_md_path: Path = DEFAULT_SUMMARY_MD,
    human_queue_csv_path: Path = DEFAULT_HUMAN_QUEUE_CSV,
    parquet_path: Path = DEFAULT_CURATED_PARQUET,
    apply_fixes: bool = False,
) -> None:
    """Writes WP40 JSON report, Markdown summary, Human Review Queue CSV, and optional parquet."""
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    p0 = report.get("pass0", {})
    p1 = report.get("pass1", {})
    p2 = report.get("pass2", {})
    lines = [
        "# WP40 Hybrid Verification Summary",
        "",
        f"- Generated UTC: `{report.get('generated_at_utc', '')}`",
        f"- Total rows: `{p0.get('total_rows', 0)}` | Clean: `{p0.get('clean_rows', 0)}` | Flagged: `{p0.get('flagged_rows', 0)}`",
        f"- Pass 0 Flag Counts: `{json.dumps(p0.get('flag_counts', {}))}`",
        f"- Pass 1 Targets: `{p1.get('target_count', 0)}` | Dry-Run: `{p1.get('dry_run', False)}`",
        f"- Pass 2 CA Audited: `{p2.get('ca_audited', 0)}` (Pending: `{p2.get('ca_pending', 0)}`) | Key Audited: `{p2.get('key_audited', 0)}` (Pending: `{p2.get('key_pending', 0)}`)",
        f"- Human Review Queue: `{report.get('human_review_count', 0)}` rows",
        "",
    ]
    summary_md_path.write_text("\n".join(lines), encoding="utf-8")

    hr_rows = [
        {
            "question_id": r.question_id,
            "original_subject_id": r.original_subject_id,
            "original_unit_id": r.original_unit_id,
            "original_subtopic_id": r.original_subtopic_id,
            "ml_subject_id": r.ml_subject_id,
            "ml_unit_id": r.ml_unit_id,
            "ml_unit_prob": r.ml_unit_prob,
            "blind_subject_id": r.blind_subject_id,
            "blind_unit_id": r.blind_unit_id,
            "blind_confidence": r.blind_confidence,
            "consensus_status": r.consensus_status,
            "structural_flags": "|".join(r.structural_flags),
            "ca_fact_check_status": r.ca_fact_check_status,
        }
        for r in records
        if r.needs_human_review
    ]
    pd.DataFrame(hr_rows).to_csv(human_queue_csv_path, index=False)

    if apply_fixes:
        rec_by_qid = {r.question_id: r for r in records}
        out_df = enriched_df.copy()
        for col, default_val in [
            ("question_format", "SINGLE_FACT"),
            ("repeat_cluster_id", ""),
            ("repeat_cycle_count", 1),
            ("repeat_cycles", ""),
            ("booklet_refs", ""),
            ("ml_unit_prob", 0.0),
            ("wp40_verified_status", "PASS0_CLEAN"),
        ]:
            if col not in out_df.columns:
                out_df[col] = default_val

        out_df["ml_unit_prob"] = out_df["question_id"].astype(str).map(
            lambda q: rec_by_qid[q].ml_unit_prob if q in rec_by_qid else 0.0
        )
        out_df["wp40_verified_status"] = out_df["question_id"].astype(str).map(
            lambda q: rec_by_qid[q].wp40_verified_status if q in rec_by_qid else "PASS0_CLEAN"
        )
        out_df["is_active_practice"] = out_df["question_id"].astype(str).map(
            lambda q: rec_by_qid[q].is_active_practice if q in rec_by_qid else True
        )
        out_df.to_parquet(parquet_path, index=False)


def run_pipeline(
    pass_name: str = "all",
    parquet_path: Path = DEFAULT_CURATED_PARQUET,
    checkpoint_db: Path = DEFAULT_CHECKPOINT_DB,
    dry_run: bool = False,
    apply_fixes: bool = False,
    limit: Optional[int] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Executes selected WP40 pipeline passes and writes verification artifacts."""
    df = pd.read_parquet(parquet_path)
    if limit is not None and limit > 0:
        df = df.head(limit).copy()

    taxonomy = load_taxonomy_lookup()
    store = WP40CheckpointStore(checkpoint_db)

    pass0_res: Dict[str, Any] = {"total_rows": len(df), "flagged_rows": 0, "clean_rows": len(df), "flag_counts": {}, "per_question": {}}
    if pass_name in {"all", "0"}:
        cached_p0 = store.get_pass_artifact("pass0") if resume else None
        pass0_res = cached_p0 or run_pass0_structural_checks(df, taxonomy)
        store.save_pass_artifact("pass0", {k: v for k, v in pass0_res.items() if k != "per_question"})

    ml_out: Dict[str, Any] = {"ml_predictions": {}, "ml_metrics": {"available": False}, "enriched_df": df}
    if pass_name in {"all", "ml", "1", "3"}:
        ml_out = _run_ml_and_enrichment(df, dry_run=dry_run)

    pass1_res: Dict[str, Any] = {"target_count": 0, "blind_results": {}, "consensus_results": {}, "dry_run": dry_run}
    if pass_name in {"all", "1"}:
        pass1_res = run_pass1_blind_judge(
            df=ml_out["enriched_df"],
            ml_predictions=ml_out["ml_predictions"],
            taxonomy=taxonomy,
            checkpoint_store=store,
            dry_run=dry_run,
            limit=limit,
        )

    pass2_res: Dict[str, Any] = {"ca_audited": 0, "ca_pending": 0, "key_audited": 0, "key_pending": 0, "ca_results": {}, "key_results": {}, "dry_run": dry_run}
    if pass_name in {"all", "2"}:
        ca_rows = [r for r in df.to_dict(orient="records") if bool(r.get("is_72nd_ca_counterpart", False))]
        key_rows = [
            r
            for r in df.to_dict(orient="records")
            if str(r.get("subject_id", "")) != "CURRENT_AFFAIRS"
            and "KEY_MISMATCH" in str(r.get("qa_disposition", "") or "").upper()
        ]
        pass2_res = run_pass2_ca_and_key_audit(
            ca_rows=ca_rows,
            key_mismatch_rows=key_rows,
            checkpoint_store=store,
            dry_run=dry_run,
        )

    records = build_verification_records(
        df=ml_out["enriched_df"],
        pass0_res=pass0_res,
        ml_predictions=ml_out["ml_predictions"],
        pass1_res=pass1_res,
        pass2_res=pass2_res,
    )

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pass": pass_name,
        "dry_run": dry_run,
        "apply_fixes": bool(apply_fixes and not dry_run),
        "pass0": {k: v for k, v in pass0_res.items() if k != "per_question"},
        "ml_metrics": ml_out["ml_metrics"],
        "pass1": {
            "target_count": pass1_res.get("target_count", 0),
            "high_conf_wilson_ci": pass1_res.get("high_conf_wilson_ci"),
            "usage": pass1_res.get("usage", {}),
            "dry_run": pass1_res.get("dry_run", dry_run),
        },
        "pass2": {
            "ca_audited": pass2_res.get("ca_audited", 0),
            "ca_pending": pass2_res.get("ca_pending", 0),
            "key_audited": pass2_res.get("key_audited", 0),
            "key_pending": pass2_res.get("key_pending", 0),
            "usage": pass2_res.get("usage", {}),
            "dry_run": pass2_res.get("dry_run", dry_run),
        },
        "human_review_count": sum(1 for r in records if r.needs_human_review),
    }

    if pass_name in {"all", "0", "3"}:
        write_outputs(
            enriched_df=ml_out["enriched_df"],
            records=records,
            report=report,
            parquet_path=parquet_path,
            apply_fixes=bool(apply_fixes and not dry_run),
        )

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WP40 Hybrid Verification Pipeline")
    parser.add_argument("--pass", dest="pass_name", choices=["all", "0", "ml", "1", "2", "3"], default="all")
    parser.add_argument("--dry-run", action="store_true", help="Plan and estimate without calling paid LLM APIs or modifying parquet.")
    parser.add_argument("--apply-fixes", action="store_true", help="Write enriched and verified columns to practice_bank_curated.parquet.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of rows processed.")
    parser.add_argument("--resume", action="store_true", help="Resume from SQLite checkpoint.")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_CURATED_PARQUET, help="Input curated parquet path.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_DB, help="SQLite checkpoint path.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_pipeline(
        pass_name=args.pass_name,
        parquet_path=args.parquet,
        checkpoint_db=args.checkpoint,
        dry_run=args.dry_run,
        apply_fixes=args.apply_fixes,
        limit=args.limit,
        resume=args.resume,
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
