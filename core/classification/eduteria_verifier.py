"""
core/classification/eduteria_verifier.py
WP24.8.3: Chapter-Level Parity Verification & Discrepancy Triage.

Compares ExamForge's assigned (exam_cycle, eduteria_chapter_tag) counts across
66th, 67th_reexam, 68th, 69th, 70th, 70th_reexam, 71st against
data/registry/eduteria_chapter_analysis.yaml, respecting p. V Bihar-inclusion rules.
Exports data/processed/eduteria_chapter_parity_audit.csv.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from core.syllabus.registry import CanonicalBPSCRegistry


TARGET_ANALYSIS_CYCLES = ["66th", "67th_reexam", "68th", "69th", "70th", "70th_reexam", "71st"]


def verify_eduteria_chapter_parity(
    classified_df: pd.DataFrame,
    registry: CanonicalBPSCRegistry,
    out_audit_csv: Path,
) -> Dict[str, Any]:
    analysis = registry.eduteria_chapter_analysis or {}
    sections = analysis.get("sections", {}) or {}
    active = classified_df[~classified_df["is_deleted"].astype(bool)].copy()

    rows: List[Dict[str, Any]] = []
    for cyc in TARGET_ANALYSIS_CYCLES:
        sub_c = active[active["exam_cycle"].astype(str) == cyc]
        if sub_c.empty:
            continue

        # Orthogonal p. V footnote rule:
        # - Non-Bihar sections count ALL active questions assigned to that eduteria_chapter_tag
        # - Bihar Special section counts ALL is_bihar_context=True questions partitioned by eduteria_bihar_tag
        tag_vc = sub_c["eduteria_chapter_tag"].fillna("").astype(str).value_counts().to_dict()
        bhr_sub = sub_c[sub_c["is_bihar_context"].astype(bool)]
        bhr_vc = bhr_sub["eduteria_bihar_tag"].fillna("").astype(str).value_counts().to_dict()

        for sec_name, sec_info in sections.items():
            for ch in sec_info.get("chapters", []) or []:
                tag_lbl = str(ch["tag"])
                edu_cnt = int((ch.get("counts", {}) or {}).get(cyc, 0))
                if sec_name == "Bihar Special":
                    eng_cnt = int(bhr_vc.get(tag_lbl, 0))
                else:
                    eng_cnt = int(tag_vc.get(tag_lbl, 0))

                delta = eng_cnt - edu_cnt
                abs_d = abs(delta)
                if abs_d == 0:
                    status = "EXACT"
                elif abs_d == 1:
                    status = "WITHIN_1"
                else:
                    status = "DRIFT_GE_2"

                rows.append({
                    "exam_cycle": cyc,
                    "section": sec_name,
                    "eduteria_chapter_tag": tag_lbl,
                    "engine_count": eng_cnt,
                    "eduteria_count": edu_cnt,
                    "delta": delta,
                    "abs_delta": abs_d,
                    "status": status,
                })

    df_audit = pd.DataFrame(rows)
    out_audit_csv.parent.mkdir(parents=True, exist_ok=True)
    df_audit.to_csv(out_audit_csv, index=False)

    n_cells = len(df_audit)
    exact_n = int((df_audit["status"] == "EXACT").sum()) if n_cells else 0
    within1_n = int((df_audit["status"].isin(["EXACT", "WITHIN_1"])).sum()) if n_cells else 0
    drift_n = int((df_audit["status"] == "DRIFT_GE_2").sum()) if n_cells else 0
    mae = round(float(df_audit["abs_delta"].mean()), 4) if n_cells else 0.0

    l1_by_cycle = (
        {str(k): int(v) for k, v in df_audit.groupby("exam_cycle")["abs_delta"].sum().to_dict().items()}
        if n_cells else {}
    )
    top_drift = (
        df_audit[df_audit["status"] == "DRIFT_GE_2"]
        .sort_values(["abs_delta", "exam_cycle", "eduteria_chapter_tag"], ascending=[False, True, True])
        .head(15)
        .to_dict(orient="records")
    )

    return {
        "total_cells": n_cells,
        "exact_count": exact_n,
        "exact_rate": round(exact_n / max(1, n_cells), 4),
        "within_1_count": within1_n,
        "within_1_rate": round(within1_n / max(1, n_cells), 4),
        "drift_ge_2_count": drift_n,
        "mae": mae,
        "l1_drift_by_cycle": l1_by_cycle,
        "top_15_drift_ge_2": top_drift,
        "audit_csv_path": str(out_audit_csv),
    }
