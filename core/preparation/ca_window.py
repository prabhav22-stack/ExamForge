"""
core/preparation/ca_window.py
Empirical Current Affairs Lookback Window & Thematic Coverage Checklist
anchored strictly to 72nd BPSC target exam_date (2027-01-17).
"""

from __future__ import annotations

from datetime import date
import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd

EXPLICIT_MONTH_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.I,
)


def _subtract_months(d: date, months: int) -> date:
    y = d.year
    m = d.month - months
    while m <= 0:
        m += 12
        y -= 1
    day = min(d.day, 28)
    return date(y, m, day)


def _summarize_lag_split(
    sub_df: pd.DataFrame,
    ed: date,
    unit_names: Dict[str, str],
) -> Dict[str, Any]:
    lags = pd.to_numeric(sub_df["ca_lag_months"], errors="coerce").dropna().values
    lags = lags[lags >= 0]
    dated_mask = pd.to_numeric(sub_df["ca_lag_months"], errors="coerce").notna() & (pd.to_numeric(sub_df["ca_lag_months"], errors="coerce") >= 0)
    dated_df = sub_df[dated_mask]
    if len(dated_df) > 0 and "question_text" in dated_df.columns:
        has_month = dated_df["question_text"].fillna("").astype(str).str.contains(EXPLICIT_MONTH_RE)
        year_only_share = round(float((~has_month).mean()), 4)
    else:
        year_only_share = 0.0
    buckets = {
        "0_to_6_months": int(np.sum((lags >= 0) & (lags <= 6))) if len(lags) else 0,
        "7_to_12_months": int(np.sum((lags >= 7) & (lags <= 12))) if len(lags) else 0,
        "13_to_18_months": int(np.sum((lags >= 13) & (lags <= 18))) if len(lags) else 0,
        "gt_18_months": int(np.sum(lags > 18)) if len(lags) else 0,
    }
    n_dated = len(lags)
    pct_buckets = {k: round(v / max(1, n_dated) * 100.0, 2) for k, v in buckets.items()}

    p50_lag = int(round(float(np.percentile(lags, 50)))) if n_dated else 6
    p80_lag = int(round(float(np.percentile(lags, 80)))) if n_dated else 12
    p90_lag = int(round(float(np.percentile(lags, 90)))) if n_dated else 15
    p95_lag = int(round(float(np.percentile(lags, 95)))) if n_dated else 18

    start_80 = _subtract_months(ed, max(1, p80_lag))
    start_90 = _subtract_months(ed, max(1, p90_lag))
    start_95 = _subtract_months(ed, max(1, p95_lag))

    beat_rows: List[Dict[str, Any]] = []
    if len(sub_df) > 0 and "unit_id" in sub_df.columns:
        for uid, grp in sub_df.groupby("unit_id"):
            blags = pd.to_numeric(grp["ca_lag_months"], errors="coerce").dropna().values
            blags = blags[blags >= 0]
            beat_rows.append({
                "unit_id": str(uid),
                "unit_name": unit_names.get(str(uid), str(uid)),
                "total_questions": int(len(grp)),
                "dated_questions": int(len(blags)),
                "p80_lag_months": int(round(float(np.percentile(blags, 80)))) if len(blags) else None,
                "p90_lag_months": int(round(float(np.percentile(blags, 90)))) if len(blags) else None,
            })
        beat_rows.sort(key=lambda r: (-r["total_questions"], r["unit_id"]))

    return {
        "total_questions": int(len(sub_df)),
        "dated_questions": int(n_dated),
        "year_only_imputation_share": year_only_share,
        "lag_buckets_count": buckets,
        "lag_buckets_pct": pct_buckets,
        "p50_lag_months": p50_lag,
        "p80_lag_months": p80_lag,
        "p90_lag_months": p90_lag,
        "p95_lag_months": p95_lag,
        "window_80pct": {"start_date": start_80.isoformat(), "end_date": ed.isoformat(), "months": p80_lag},
        "window_90pct": {"start_date": start_90.isoformat(), "end_date": ed.isoformat(), "months": p90_lag},
        "extended_window": {"start_date": start_95.isoformat(), "end_date": ed.isoformat(), "months": p95_lag},
        "per_beat_breakdown": beat_rows,
    }


def compute_empirical_ca_window(
    classified_df: pd.DataFrame,
    gp_units: List[Dict[str, Any]],
    unit_names: Dict[str, str],
    ca_subject_ids: List[str],
    target_exam_date: str = "2027-01-17",
) -> Dict[str, Any]:
    active = classified_df[~classified_df["is_deleted"].astype(bool)].copy()
    ca_df = active[active["is_current_affairs"].astype(bool)].copy()
    ed = date.fromisoformat(target_exam_date)

    overall = _summarize_lag_split(ca_df, ed, unit_names)
    bihar_mask = ca_df["is_bihar_context"].astype(bool) if "is_bihar_context" in ca_df.columns else pd.Series(False, index=ca_df.index)
    national_intl_ca = _summarize_lag_split(ca_df[~bihar_mask], ed, unit_names)
    bihar_anchored_ca = _summarize_lag_split(ca_df[bihar_mask], ed, unit_names)

    ca_checklist = sorted(
        [
            {
                "unit_id": u["unit_id"],
                "unit_name": unit_names.get(u["unit_id"], u["unit_id"]),
                "prob_ge_1": u["prob_ge_1"],
                "expected_yield": u["expected_yield"],
                "q10": u["q10"],
                "q90": u["q90"],
                "appearances_k": u["appearances_k"],
                "total_exams_E": u["total_exams_E"],
            }
            for u in gp_units
            if u["subject_id"] in set(ca_subject_ids)
        ],
        key=lambda x: (-x["expected_yield"], -x["prob_ge_1"]),
    )

    budget_domain_split: Dict[str, int] = {}
    if "temporality_class" in ca_df.columns and "underlying_domain_subject_id" in ca_df.columns:
        b_df = ca_df[ca_df["temporality_class"].astype(str) == "BUDGET_SURVEY_DATA"]
        budget_domain_split = {str(k): int(v) for k, v in b_df["underlying_domain_subject_id"].value_counts().to_dict().items()}

    return {
        "target_exam_date": target_exam_date,
        "total_ca_questions": overall["total_questions"],
        "dated_ca_questions": overall["dated_questions"],
        "year_only_imputation_share": overall["year_only_imputation_share"],
        "lag_buckets_count": overall["lag_buckets_count"],
        "lag_buckets_pct": overall["lag_buckets_pct"],
        "p50_lag_months": overall["p50_lag_months"],
        "p80_lag_months": overall["p80_lag_months"],
        "p90_lag_months": overall["p90_lag_months"],
        "p95_lag_months": overall["p95_lag_months"],
        "core_window": overall["window_80pct"],
        "extended_window": overall["extended_window"],
        "national_intl_ca": national_intl_ca,
        "bihar_anchored_ca": bihar_anchored_ca,
        "ca_beat_breakdown": ca_checklist,
        "budget_survey_domain_split": budget_domain_split,
        "thematic_checklist": ca_checklist,
    }
