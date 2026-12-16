"""
backend/error_analyser.py
WP42.2: Dedicated deterministic PYQ Error Forensics engine (100% zero-LLM,
zero-network). Recency/severity-weighted mistake scoring, error-tag and
confidence forensics, question-format traps, elimination forensics, and
repeat-concept leak extraction over the personal attempt ledger.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.diagnostics import compute_mark_ev_table
from backend.error_schemas import (
    BehavioralClusterRow,
    ConfidenceMistakeRow,
    EliminationForensicsSummary,
    ErrorForensicsSummary,
    ErrorTagRow,
    FormatErrorRow,
    MarkEvRow,
    RepeatConceptLeak,
)

NEG_PENALTY = 1.0 / 3.0
RECENCY_HALF_LIFE_DAYS = 14.0

ERROR_TAGS = ["FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS", "UNCLASSIFIED"]
QUESTION_FORMATS = [
    "NEGATIVE_STEM",
    "STATEMENT_EVAL",
    "MATCH_LIST",
    "CHRONOLOGY",
    "ASSERTION_REASON",
    "NUMERICAL_ABILITY",
    "SINGLE_FACT",
]

# Bank columns worth joining onto attempts when the ledger lacks them.
_ENRICH_COLS = [
    "question_format",
    "repeat_cluster_id",
    "repeat_cycle_count",
    "repeat_cycles",
    "is_72nd_ca_counterpart",
    "is_bihar_context",
    "booklet_refs",
    "qa_disposition",
    "wp40_verified_status",
]

_WRONG_OUTCOMES = ("WRONG", "BLANK_PENALTY")


def _parse_date(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except Exception:
        return None


def _get_col(df: pd.DataFrame, col: str, default: Any = "") -> pd.Series:
    if df is None or col not in getattr(df, "columns", []):
        n = 0 if df is None else len(df)
        return pd.Series([default] * n, index=getattr(df, "index", None))
    return df[col]


def _as_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.fillna(False).astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def _normalize_struck(value: Any) -> List[str]:
    """Normalize a struck_options cell (list, tuple, or string) to option letters."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        out = []
        for v in value:
            t = str(v).strip().upper()
            if t in {"A", "B", "C", "D", "E"}:
                out.append(t)
        return out
    if isinstance(value, float) and np.isnan(value):
        return []
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE", "[]"}:
        return []
    return [t for t in re.findall(r"[A-E]", text)]


def enrich_attempts(attempts_df: pd.DataFrame, bank_df: pd.DataFrame) -> pd.DataFrame:
    """Join bank metadata (format, repeat clusters, CA flags) onto attempts.

    Backward-compatible: missing optional bank columns are filled with safe
    defaults, and existing attempt columns always win over bank values.
    """
    if attempts_df is None or attempts_df.empty:
        cols = list(attempts_df.columns) if attempts_df is not None else []
        base = pd.DataFrame(columns=cols)
        for c in _ENRICH_COLS:
            if c not in base.columns:
                base[c] = pd.Series(dtype="object")
        return base
    df = attempts_df.copy()
    if bank_df is not None and not bank_df.empty and "question_id" in bank_df.columns:
        have = [c for c in _ENRICH_COLS if c in bank_df.columns and c not in df.columns]
        if have:
            lk = bank_df.drop_duplicates(subset=["question_id"], keep="first")[
                ["question_id"] + have
            ].copy()
            lk["question_id"] = lk["question_id"].astype(str)
            df["question_id"] = df["question_id"].astype(str)
            df = df.merge(lk, on="question_id", how="left", suffixes=("", "_bank"))
    for c in _ENRICH_COLS:
        if c not in df.columns:
            df[c] = "" if c not in {"repeat_cycle_count"} else 0
    df["question_format"] = (
        df["question_format"].fillna("").astype(str).str.strip().replace("", "SINGLE_FACT")
    )
    df["repeat_cycle_count"] = pd.to_numeric(df["repeat_cycle_count"], errors="coerce").fillna(0)
    df["is_72nd_ca_counterpart"] = _as_bool_series(df["is_72nd_ca_counterpart"])
    df["is_bihar_context"] = _as_bool_series(df["is_bihar_context"])
    return df


def attach_mistake_severity(df: pd.DataFrame, today: Optional[str] = None) -> pd.DataFrame:
    """Attach recency-weighted per-row mistake severity (0 for non-errors).

    Base weights (deterministic): SURE wrong 1.6, repeat-missed (>=2 historical
    misses) 1.5, BLANK_PENALTY 1.3, FIFTY_FIFTY wrong 1.1, NONE wrong 1.0,
    GUESS wrong 0.9. Multiplied by 14-day recency decay and by 1.25 for
    questions in a repeat_cycle_count>=2 BPSC repeat cluster.
    """
    out = df.copy()
    n = len(out)
    if n == 0:
        out["_severity"] = pd.Series(dtype=float)
        out["_w_time"] = pd.Series(dtype=float)
        out["_is_repeat_miss"] = pd.Series(dtype=bool)
        return out
    d_today = date.fromisoformat(today[:10]) if today else date.today()

    outcomes = _get_col(out, "outcome", "").fillna("").astype(str).str.upper()
    conf = _get_col(out, "confidence_tag", "NONE").fillna("NONE").astype(str).str.upper()
    ages = np.zeros(n, dtype=float)
    for i, val in enumerate(_get_col(out, "created_at", "").astype(str).tolist()):
        d = _parse_date(val)
        ages[i] = float(max(0, (d_today - d).days)) if d else 0.0
    w_time = np.power(0.5, ages / RECENCY_HALF_LIFE_DAYS)

    miss_counts = (
        out[outcomes.isin(_WRONG_OUTCOMES)]
        .groupby(out["question_id"].astype(str))
        .size()
        if n
        else pd.Series(dtype=int)
    )
    qids = out["question_id"].astype(str)
    hist_misses = qids.map(miss_counts).fillna(0).astype(float).to_numpy() if len(miss_counts) else np.zeros(n)
    is_repeat_miss = hist_misses >= 2

    base = np.zeros(n, dtype=float)
    is_wrong = (outcomes == "WRONG").to_numpy()
    is_blank = (outcomes == "BLANK_PENALTY").to_numpy()
    conf_arr = conf.to_numpy()
    base[is_blank] = 1.3
    wrong_non_sure = is_wrong & (conf_arr != "SURE")
    base[wrong_non_sure & is_repeat_miss] = 1.5
    base[is_wrong & (conf_arr == "SURE")] = 1.6
    base[wrong_non_sure & ~is_repeat_miss & (conf_arr == "FIFTY_FIFTY")] = 1.1
    base[wrong_non_sure & ~is_repeat_miss & (conf_arr == "GUESS")] = 0.9
    base[wrong_non_sure & ~is_repeat_miss & (conf_arr == "NONE")] = 1.0
    base[wrong_non_sure & ~is_repeat_miss & ~np.isin(conf_arr, ["FIFTY_FIFTY", "GUESS", "NONE"])] = 1.0

    rep_counts = pd.to_numeric(_get_col(out, "repeat_cycle_count", 0), errors="coerce").fillna(0).to_numpy()
    mult = np.where(rep_counts >= 2, 1.25, 1.0)

    out["_severity"] = base * w_time * mult
    out["_w_time"] = w_time
    out["_is_repeat_miss"] = is_repeat_miss & (base > 0)
    return out


def _filter_window(df: pd.DataFrame, days_window: Optional[int], today: Optional[str]) -> pd.DataFrame:
    if not days_window or df.empty:
        return df
    d_today = date.fromisoformat(today[:10]) if today else date.today()
    keep = []
    for val in _get_col(df, "created_at", "").astype(str).tolist():
        d = _parse_date(val)
        keep.append(True if d is None else (d_today - d).days < int(days_window))
    return df.loc[keep].copy()


def compute_error_forensics(
    attempts_df: pd.DataFrame,
    bank_df: pd.DataFrame,
    today: Optional[str] = None,
    days_window: Optional[int] = None,
    subject_id: Optional[str] = None,
) -> ErrorForensicsSummary:
    """Full deterministic error-forensics summary over the (filtered) ledger."""
    df = enrich_attempts(attempts_df, bank_df)
    if subject_id and subject_id != "ALL" and not df.empty:
        df = df[df["subject_id"].fillna("").astype(str) == str(subject_id)].copy()
    df = _filter_window(df, days_window, today)
    df = attach_mistake_severity(df, today=today)

    if df.empty:
        return ErrorForensicsSummary()

    outcomes = df["outcome"].fillna("").astype(str).str.upper()
    n_wrong = int((outcomes == "WRONG").sum())
    n_blank = int((outcomes == "BLANK_PENALTY").sum())
    n_skip = int((outcomes == "SKIPPED_E").sum())
    total_errors = n_wrong + n_blank
    bleed = round(float(total_errors) * NEG_PENALTY, 2)
    scored_attempted = int(outcomes.isin(["CORRECT", "WRONG", "BLANK_PENALTY"]).sum())
    overall_err_rate = round(100.0 * total_errors / float(scored_attempted), 1) if scored_attempted else 0.0

    # --- Error-tag breakdown (wrong + blank only) ---
    err_df = df[outcomes.isin(_WRONG_OUTCOMES)].copy()
    tags_norm = err_df["error_tag"].fillna("").astype(str).str.upper() if not err_df.empty else pd.Series(dtype=str)
    tag_rows: List[ErrorTagRow] = []
    for tag in ERROR_TAGS:
        if tag == "UNCLASSIFIED":
            mask = ~tags_norm.isin(ERROR_TAGS[:-1]) if not err_df.empty else pd.Series(dtype=bool)
        else:
            mask = tags_norm == tag if not err_df.empty else pd.Series(dtype=bool)
        cnt = int(mask.sum()) if not err_df.empty else 0
        tag_rows.append(
            ErrorTagRow(
                error_tag=tag,
                count=cnt,
                pct_of_errors=round(100.0 * cnt / float(total_errors), 1) if total_errors else 0.0,
                marks_lost=round(cnt * NEG_PENALTY, 2),
            )
        )

    # --- Confidence mistake matrix ---
    conf_rows: List[ConfidenceMistakeRow] = []
    conf_all = df["confidence_tag"].fillna("NONE").astype(str).str.upper()
    recoverable = 0.0
    sure_misses = 0
    for tag in ["SURE", "FIFTY_FIFTY", "GUESS", "NONE"]:
        sub = df[conf_all == tag]
        sub_out = sub["outcome"].fillna("").astype(str).str.upper() if not sub.empty else pd.Series(dtype=str)
        att = int(sub_out.isin(["CORRECT", "WRONG"]).sum()) if not sub.empty else 0
        cor = int((sub_out == "CORRECT").sum()) if not sub.empty else 0
        wrg = int((sub_out == "WRONG").sum()) if not sub.empty else 0
        acc = (cor / att) if att else 0.0
        ev = ((cor - NEG_PENALTY * wrg) / att) if att else 0.0
        if att and acc < 0.25:
            recoverable += max(0.0, wrg * NEG_PENALTY - cor)
        if tag == "SURE":
            sure_misses = wrg
        conf_rows.append(
            ConfidenceMistakeRow(
                confidence_tag=tag,
                attempted=att,
                correct=cor,
                wrong=wrg,
                accuracy_pct=round(acc * 100.0, 1),
                net_ev_per_q=round(float(ev), 4),
            )
        )

    # --- Question-format error profile ---
    format_rows: List[FormatErrorRow] = []
    if not df.empty:
        times = pd.to_numeric(_get_col(df, "time_spent_sec", 0), errors="coerce").fillna(0.0)
        for fmt, grp in df.groupby(df["question_format"].fillna("SINGLE_FACT").astype(str)):
            g_out = grp["outcome"].fillna("").astype(str).str.upper()
            att = int(g_out.isin(["CORRECT", "WRONG", "BLANK_PENALTY"]).sum())
            wrg = int(g_out.isin(_WRONG_OUTCOMES).sum())
            err_rate = round(100.0 * wrg / float(att), 1) if att else 0.0
            idx = grp.index
            avg_sec = round(float(times.loc[idx].mean()), 1) if len(idx) else 0.0
            reason = ""
            if att >= 3 and err_rate >= overall_err_rate + 10.0:
                reason = (
                    f"Error rate {err_rate:.1f}% exceeds your overall {overall_err_rate:.1f}% "
                    f"by {err_rate - overall_err_rate:.1f} pts (n={att})"
                )
            format_rows.append(
                FormatErrorRow(
                    question_format=str(fmt),
                    attempted=att,
                    wrong=wrg,
                    error_rate=err_rate,
                    avg_sec_per_q=avg_sec,
                    flag_reason=reason,
                )
            )
    format_rows.sort(key=lambda r: (-r.error_rate, -r.attempted))

    # --- Elimination forensics ---
    prem_ids: List[str] = []
    if not df.empty and "struck_options" in df.columns:
        wrong_mask = outcomes == "WRONG"
        for idx in df.index[wrong_mask]:
            struck = _normalize_struck(df.at[idx, "struck_options"]) if idx in df.index else []
            cor_opt = str(df.at[idx, "correct_option"] if "correct_option" in df.columns else "").strip().upper()
            qid = str(df.at[idx, "question_id"])
            if cor_opt and cor_opt in struck and qid not in prem_ids:
                prem_ids.append(qid)
    fifty = df[conf_all == "FIFTY_FIFTY"] if not df.empty else df
    fifty_out = fifty["outcome"].fillna("").astype(str).str.upper() if not fifty.empty else pd.Series(dtype=str)
    fifty_miss = int((fifty_out == "WRONG").sum()) if not fifty.empty else 0
    fifty_cor = int((fifty_out == "CORRECT").sum()) if not fifty.empty else 0
    fifty_conv = round(fifty_cor / float(fifty_cor + fifty_miss), 4) if (fifty_cor + fifty_miss) else 0.0

    # --- Repeat-concept leaks ---
    leaks: List[RepeatConceptLeak] = []
    if not err_df.empty:
        rep = err_df[pd.to_numeric(err_df["repeat_cycle_count"], errors="coerce").fillna(0) >= 2].copy()
        cid = rep["repeat_cluster_id"].fillna("").astype(str).str.strip() if not rep.empty else pd.Series(dtype=str)
        rep = rep[cid != ""]
        if not rep.empty:
            for cluster_id, grp in rep.groupby(rep["repeat_cluster_id"].astype(str)):
                leaks.append(
                    RepeatConceptLeak(
                        repeat_cluster_id=str(cluster_id),
                        repeat_cycle_count=int(pd.to_numeric(grp["repeat_cycle_count"], errors="coerce").fillna(0).max()),
                        repeat_cycles=str(grp["repeat_cycles"].iloc[0] if "repeat_cycles" in grp.columns else ""),
                        unit_id=str(grp["unit_id"].iloc[0]) if "unit_id" in grp.columns else "",
                        subtopic_id=str(grp["subtopic_id"].iloc[0]) if "subtopic_id" in grp.columns else "",
                        question_ids=sorted({str(q) for q in grp["question_id"].astype(str)}),
                    )
                )
    leaks.sort(key=lambda r: (-r.repeat_cycle_count, -len(r.question_ids), r.repeat_cluster_id))

    # --- Behavioral mistake clustering (Phase 3) ---
    stem_lookup: Dict[str, str] = {}
    if bank_df is not None and not bank_df.empty and "question_id" in bank_df.columns and "stem_en" in bank_df.columns:
        stem_lookup = dict(zip(bank_df["question_id"].astype(str), bank_df["stem_en"].fillna("").astype(str)))

    times_all = pd.to_numeric(_get_col(df, "time_spent_sec", 0), errors="coerce").fillna(0.0)
    is_err_all = outcomes.isin(_WRONG_OUTCOMES)

    rushed_df = df[is_err_all & (times_all > 0.0) & (times_all < 15.0)]
    rushed_qids = sorted({str(q) for q in rushed_df["question_id"].astype(str)})

    sure_df = df[(outcomes == "WRONG") & (conf_all == "SURE")]
    sure_qids = sorted({str(q) for q in sure_df["question_id"].astype(str)})

    neg_re = re.compile(r"\b(?:not|incorrect|except|false)\b", re.IGNORECASE)
    neg_qids: List[str] = []
    neg_err_count = 0
    for idx in df.index[is_err_all]:
        qid = str(df.at[idx, "question_id"])
        fmt = str(df.at[idx, "question_format"] or "")
        stem_txt = str(df.at[idx, "stem_en"]) if "stem_en" in df.columns else stem_lookup.get(qid, "")
        if fmt == "NEGATIVE_STEM" or (stem_txt and neg_re.search(stem_txt)):
            neg_err_count += 1
            if qid not in neg_qids:
                neg_qids.append(qid)

    behavioral_clusters = [
        BehavioralClusterRow(
            cluster_id="RUSHED_MISS",
            label="Rushed Misses (<15s)",
            count=int(len(rushed_df)),
            marks_lost=round(float(len(rushed_df)) * NEG_PENALTY, 2),
            question_ids=rushed_qids[:30],
            recommended_fix="Enforce a 20s minimum stem-read check before locking an option.",
        ),
        BehavioralClusterRow(
            cluster_id="SURE_MISS",
            label="Overconfident SURE Misses",
            count=int(len(sure_df)),
            marks_lost=round(float(len(sure_df)) * NEG_PENALTY, 2),
            question_ids=sure_qids[:30],
            recommended_fix="Re-read source booklet notes for SURE misses before any fresh drill.",
        ),
        BehavioralClusterRow(
            cluster_id="NEGATIVE_STEM",
            label="NOT / INCORRECT Stem Traps",
            count=int(neg_err_count),
            marks_lost=round(float(neg_err_count) * NEG_PENALTY, 2),
            question_ids=sorted(neg_qids)[:30],
            recommended_fix="Circle negative keywords (NOT / INCORRECT / EXCEPT) before reading options.",
        ),
        BehavioralClusterRow(
            cluster_id="PREMATURE_ELIMINATION",
            label="Premature Correct Eliminations",
            count=len(prem_ids),
            marks_lost=round(float(len(prem_ids)) * NEG_PENALTY, 2),
            question_ids=prem_ids[:30],
            recommended_fix="Strike an option only after identifying an explicit factual contradiction.",
        ),
    ]

    mark_ev_rows: List[MarkEvRow] = compute_mark_ev_table(df)

    return ErrorForensicsSummary(
        total_attempts=int(len(df)),
        total_wrong=n_wrong,
        total_blank_penalized=n_blank,
        total_skipped_e=n_skip,
        total_negative_bleed=bleed,
        overall_error_rate_pct=overall_err_rate,
        error_tag_breakdown=tag_rows,
        confidence_mistake_matrix=conf_rows,
        overconfident_sure_misses=int(sure_misses),
        recoverable_option_e_marks=round(float(recoverable), 2),
        format_error_profile=format_rows,
        elimination_forensics=EliminationForensicsSummary(
            premature_correct_eliminations=len(prem_ids),
            premature_question_ids=prem_ids,
            fifty_fifty_miss_count=fifty_miss,
            fifty_fifty_conversion_rate=fifty_conv,
        ),
        repeat_concept_leaks=leaks,
        behavioral_clusters=behavioral_clusters,
        mark_ev_table=mark_ev_rows,
    )


def severity_for_group(
    enriched_df: pd.DataFrame, group_col: str, group_id: str
) -> Tuple[float, int, int]:
    """(summed severity, wrong count, SURE-miss count) for one group value."""
    if enriched_df is None or enriched_df.empty or group_col not in enriched_df.columns:
        return 0.0, 0, 0
    if "_severity" not in enriched_df.columns:
        enriched_df = attach_mistake_severity(enriched_df)
    grp = enriched_df[enriched_df[group_col].fillna("").astype(str) == str(group_id)]
    if grp.empty:
        return 0.0, 0, 0
    outcomes = grp["outcome"].fillna("").astype(str).str.upper()
    wrg = int(outcomes.isin(_WRONG_OUTCOMES).sum())
    sure = int(((outcomes == "WRONG") & (grp["confidence_tag"].fillna("").astype(str).str.upper() == "SURE")).sum())
    return round(float(grp["_severity"].sum()), 3), wrg, sure
