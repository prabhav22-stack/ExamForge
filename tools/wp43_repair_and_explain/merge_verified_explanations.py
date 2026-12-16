"""Safe, dry-runnable merger for verified staged explanations into curated/QB banks.

Validates every staged explanation against:
  1. Target question_id presence in the destination parquet
  2. Non-empty core_answer (or explanation_text) and valid JSON structure
  3. Verification status (when present: must not be rejected/quarantined)
  4. Zero answer-key contradiction against the bank's `correct_option`

Examples:
    python tools/wp43_repair_and_explain/merge_verified_explanations.py --dry-run
    python tools/wp43_repair_and_explain/merge_verified_explanations.py --apply --rebuild-runtime
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.wp43_repair_and_explain.schemas import StructuredExplanation  # noqa: E402
from tools.wp43_repair_and_explain.upgrade_explanations import (  # noqa: E402
    _has_answer_contradiction,
    render_markdown,
)

DEFAULT_STAGING = ROOT / "data" / "processed" / "question_explanations_staging.parquet"
DEFAULT_CURATED = ROOT / "data" / "processed" / "practice_bank_curated.parquet"


def rebuild_runtime_bank(root: Path = ROOT) -> Path:
    """Rebuild data/processed/practice_bank_runtime.parquet with matching fingerprint."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from core.practice.precompiled_bank import ARTIFACT, FINGERPRINT, source_fingerprint
    from core.practice.question_bank import load_unified_question_bank

    processed = root / "data" / "processed"
    fingerprint = source_fingerprint(root)
    bank = load_unified_question_bank(
        processed / "bpsc_classified_corpus.csv",
        processed / "eduteria_pyq_reference.parquet",
        master_json_path=processed / "72ND_BPSC_FORECAST_MASTER.json",
        curated_parquet_path=processed / "practice_bank_curated.parquet",
    )
    if fingerprint != source_fingerprint(root):
        raise RuntimeError("PYQ sources changed during runtime rebuild.")
    table = pa.Table.from_pandas(bank, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), FINGERPRINT: fingerprint})
    target = root / ARTIFACT
    tmp = target.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)
    return target


def _parse_structured(raw: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw, dict):
        return raw if str(raw.get("core_answer") or "").strip() else None
    text = str(raw or "").strip()
    if not text or text.lower() in {"nan", "none", "{}"}:
        return None
    try:
        parsed = json.loads(text)
    except Exception:
        return None
    if not isinstance(parsed, dict) or not str(parsed.get("core_answer") or "").strip():
        return None
    return parsed


def _is_verified_row(row: Dict[str, Any]) -> bool:
    for col in ("verified", "is_verified"):
        if col in row and row[col] is not None and str(row[col]).strip() != "":
            val = row[col]
            if isinstance(val, bool) and not val:
                return False
            if str(val).strip().lower() in {"false", "0", "no"}:
                return False
    for col in ("verification_status", "status", "qa_disposition"):
        if col in row:
            st = str(row.get(col) or "").strip().upper()
            if st and any(bad in st for bad in ("REJECT", "FAIL", "QUARANTINE", "UNVERIFIED")):
                return False
    return True


def merge_verified_explanations(
    staging_path: Path = DEFAULT_STAGING,
    curated_path: Path = DEFAULT_CURATED,
    *,
    dry_run: bool = True,
    rebuild_runtime: bool = False,
    overwrite_existing: bool = False,
) -> Dict[str, Any]:
    """Validate and merge verified staged explanations into a target parquet bank."""
    staging_path = Path(staging_path)
    curated_path = Path(curated_path)

    if not staging_path.exists():
        raise FileNotFoundError(f"Staging parquet not found: {staging_path}")
    if not curated_path.exists():
        raise FileNotFoundError(f"Target bank parquet not found: {curated_path}")

    st_df = pd.read_parquet(staging_path)
    cur_df = pd.read_parquet(curated_path)

    if "question_id" not in st_df.columns:
        raise ValueError("Staging parquet must include 'question_id'")
    if "question_id" not in cur_df.columns:
        raise ValueError("Target parquet must include 'question_id'")

    for col, default in (("explanation_structured_json", ""), ("explanation_text", "")):
        if col not in cur_df.columns:
            cur_df[col] = default

    idx_by_qid = {str(q): i for i, q in enumerate(cur_df["question_id"].astype(str))}

    stats: Dict[str, Any] = {
        "staging_rows": int(len(st_df)),
        "target_rows": int(len(cur_df)),
        "matched": 0,
        "updated": 0,
        "skipped_existing": 0,
        "skipped_unverified": 0,
        "skipped_invalid": 0,
        "skipped_contradiction": 0,
        "unmatched_ids": [],
        "contradiction_ids": [],
        "dry_run": bool(dry_run),
        "runtime_rebuilt": False,
    }

    for _, srow in st_df.iterrows():
        row = srow.to_dict()
        qid = str(row.get("question_id") or "").strip()
        if not qid or qid not in idx_by_qid:
            if qid:
                stats["unmatched_ids"].append(qid)
            continue

        stats["matched"] += 1
        i = idx_by_qid[qid]

        if not _is_verified_row(row):
            stats["skipped_unverified"] += 1
            continue

        existing_json = str(cur_df.at[i, "explanation_structured_json"] or "").strip()
        if existing_json and existing_json not in {"{}", "nan", "None"} and not overwrite_existing:
            stats["skipped_existing"] += 1
            continue

        structured = _parse_structured(row.get("explanation_structured_json"))
        expl_text = str(row.get("explanation_text") or "").strip()
        if structured is None and not expl_text:
            stats["skipped_invalid"] += 1
            continue

        if structured is not None:
            try:
                model_obj = StructuredExplanation(
                    core_answer=str(structured.get("core_answer") or "").strip(),
                    key_facts=[str(x) for x in (structured.get("key_facts") or ["Verified exam fact."])],
                    option_elimination=[str(x) for x in (structured.get("option_elimination") or [])],
                    memory_hook=structured.get("memory_hook"),
                )
            except Exception:
                stats["skipped_invalid"] += 1
                continue
            check_text = model_obj.core_answer
            if not expl_text:
                expl_text = render_markdown(model_obj)
        else:
            check_text = expl_text

        official_ans = str(cur_df.at[i, "correct_option"] or "").strip().upper()
        if _has_answer_contradiction(official_ans, check_text):
            stats["skipped_contradiction"] += 1
            stats["contradiction_ids"].append(qid)
            continue

        if structured is not None:
            cur_df.at[i, "explanation_structured_json"] = json.dumps(structured, ensure_ascii=False)
        if expl_text:
            cur_df.at[i, "explanation_text"] = expl_text
        stats["updated"] += 1

    if not dry_run and stats["updated"] > 0:
        backup = curated_path.with_suffix(curated_path.suffix + ".bak")
        if not backup.exists():
            shutil.copyfile(curated_path, backup)
        tmp_path = curated_path.with_suffix(curated_path.suffix + ".tmp")
        cur_df.to_parquet(tmp_path, index=False)
        tmp_path.replace(curated_path)
        if rebuild_runtime:
            rebuild_runtime_bank(ROOT)
            stats["runtime_rebuilt"] = True

    return stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staging", default=str(DEFAULT_STAGING), help="Staging explanations parquet path")
    ap.add_argument("--curated", default=str(DEFAULT_CURATED), help="Target curated/QB parquet path")
    ap.add_argument("--dry-run", action="store_true", help="Validate and print stats without modifying files")
    ap.add_argument("--apply", action="store_true", help="Write validated updates to target parquet")
    ap.add_argument("--overwrite-existing", action="store_true", help="Overwrite rows that already have structured JSON")
    ap.add_argument("--rebuild-runtime", action="store_true", help="Rebuild practice_bank_runtime.parquet after merge")
    args = ap.parse_args(argv)

    dry_run = args.dry_run or not args.apply
    summary = merge_verified_explanations(
        staging_path=Path(args.staging),
        curated_path=Path(args.curated),
        dry_run=dry_run,
        rebuild_runtime=bool(args.rebuild_runtime),
        overwrite_existing=bool(args.overwrite_existing),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
