"""
core/classification/audit_queue.py
Margin-based abstention detector and manual_review_queue.csv exporter.
Exports low-margin or CA-conflict questions pre-formatted to match data/overrides/verified_labels.csv.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import pandas as pd


def export_manual_review_queue(
    classified_df: pd.DataFrame,
    out_path: Path,
    margin_threshold: float = 0.08,
) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    active = classified_df[
        (~classified_df["is_deleted"].astype(bool))
        & (classified_df["classification_source"] != "VERIFIED_OVERRIDE")
    ].copy()

    flag_mask = (active["confidence_margin"] < margin_threshold) | (active["ca_rule_conflict"].astype(bool))
    queued = active[flag_mask].copy()

    export_df = pd.DataFrame({
        "exam_cycle": queued["exam_cycle"],
        "q_num": queued["q_num"],
        "exam_date": queued["exam_date"],
        "question_text": queued["question_text"].astype(str).str.slice(0, 220),
        "raw_hi": queued["raw_hi"].fillna("") if "raw_hi" in queued.columns else "",
        "predicted_subject_id": queued["subject_id"],
        "predicted_unit_id": queued["unit_id"],
        "predicted_subtopic_id": queued["subtopic_id"],
        "confidence_margin": queued["confidence_margin"],
        "ca_rule_conflict": queued["ca_rule_conflict"],
        "verified_subject_id": "",
        "verified_unit_id": "",
        "verified_subtopic_id": "",
    })
    export_df.to_csv(out_path, index=False)

    # WP4: Per-paper lexical drift telemetry across exam cycles
    per_paper: list = []
    for cyc, grp in active.groupby("exam_cycle", sort=False):
        n_act = len(grp)
        low_c = int((grp["confidence_margin"] < margin_threshold).sum())
        tie_c = int((grp["confidence_margin"] <= 1e-4).sum())
        q_c = int(((grp["confidence_margin"] < margin_threshold) | (grp["ca_rule_conflict"].astype(bool))).sum())
        ca_grp = grp[grp["is_current_affairs"].astype(bool)] if "is_current_affairs" in grp.columns else grp.iloc[0:0]
        if len(ca_grp) > 0:
            if "ca_beat_matched" in ca_grp.columns:
                unm_c = int((~ca_grp["ca_beat_matched"].astype(bool)).sum())
            else:
                unm_c = int((ca_grp["unit_id"] == "CA_BOOKS_DAYS_MISC").sum())
            unm_pct = round(unm_c / len(ca_grp) * 100.0, 2)
        else:
            unm_c, unm_pct = 0, 0.0
        per_paper.append({
            "exam_cycle": str(cyc),
            "active_questions": int(n_act),
            "queued_count": q_c,
            "queued_pct": round(q_c / max(1, n_act) * 100.0, 2),
            "low_confidence_pct": round(low_c / max(1, n_act) * 100.0, 2),
            "tie_pct": round(tie_c / max(1, n_act) * 100.0, 2),
            "ca_count": int(len(ca_grp)),
            "ca_beat_unmatched_pct": unm_pct,
        })

    return {
        "total_active": int(len(active)),
        "queued_count": int(len(export_df)),
        "queued_pct": round(len(export_df) / max(1, len(active)), 4),
        "margin_threshold": margin_threshold,
        "per_paper_telemetry": per_paper,
        "path": str(out_path),
    }


def export_gold_label_template_250(
    classified_df: pd.DataFrame,
    out_path: Path,
    target_rows: int = 250,
    margin_threshold: float = 0.08,
) -> Path:
    """Exports stratified 250-row template prioritizing post-68th papers & ties for Stage 4 LOEO-CV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    active = classified_df[~classified_df["is_deleted"].astype(bool)].copy()
    active["_is_post68"] = (active["exam_date"].astype(str) >= "2023-02-12").astype(int)
    active["_is_tie"] = (active["confidence_margin"] <= 1e-4).astype(int)
    active["_in_queue"] = (active["confidence_margin"] < margin_threshold).astype(int)
    ordered = active.sort_values(
        by=["_is_post68", "_is_tie", "_in_queue", "confidence_margin", "exam_cycle", "q_num"],
        ascending=[False, False, False, True, True, True],
    ).head(target_rows)
    tmpl = pd.DataFrame({
        "exam_cycle": ordered["exam_cycle"],
        "q_num": ordered["q_num"],
        "exam_date": ordered["exam_date"],
        "question_text": ordered["question_text"].astype(str).str.slice(0, 240),
        "raw_hi": ordered["raw_hi"].fillna("") if "raw_hi" in ordered.columns else "",
        "predicted_subject_id": ordered["subject_id"],
        "predicted_unit_id": ordered["unit_id"],
        "predicted_subtopic_id": ordered["subtopic_id"],
        "confidence_margin": ordered["confidence_margin"],
        "verified_subject_id": "",
        "verified_unit_id": "",
        "verified_subtopic_id": "",
    })
    tmpl.to_csv(out_path, index=False)
    return out_path


def export_recent_papers_review_queue(
    classified_df: pd.DataFrame,
    out_path: Path,
    margin_threshold: float = 0.08,
    recent_cycles: tuple = ("70th", "70th_reexam", "71st"),
) -> Dict[str, Any]:
    """
    WP11: Focused review queue for 70th, 70th_reexam, and 71st prioritizing:
      1. Low-confidence / abstained rows (confidence_margin < margin_threshold)
      2. Suspected dateless CA leakage into static units.
    """
    import re

    out_path.parent.mkdir(parents=True, exist_ok=True)
    active = classified_df[
        (~classified_df["is_deleted"].astype(bool))
        & (classified_df["exam_cycle"].astype(str).isin(recent_cycles))
        & (classified_df["classification_source"] != "VERIFIED_OVERRIDE")
    ].copy()

    dateless_ca_re = re.compile(
        r"\b(?:recently|current|launched|inaugurated|won|awarded|hosted|summit|index|ranking|"
        r"operation\s+\w+|yojana|mission\s+\w+|championship|brand ambassador|chief justice|appointed)\b",
        re.I,
    )
    hist_veto_re = re.compile(r"\b(?:1[5-9]\d{2}|harappa|ashoka|akbar|mughal|gandhi|champaran|1857|1947|article\s+\d+)\b", re.I)

    low_conf_mask = active["confidence_margin"] < margin_threshold
    is_static = ~active["is_current_affairs"].astype(bool)
    has_ca_cue = active["question_text"].fillna("").astype(str).str.contains(dateless_ca_re)
    has_hist_veto = active["question_text"].fillna("").astype(str).str.contains(hist_veto_re)
    suspected_leak_mask = is_static & has_ca_cue & (~has_hist_veto)

    flagged = active[low_conf_mask | suspected_leak_mask].copy()
    leak_bucket = []
    for idx in flagged.index:
        lc = bool(low_conf_mask.loc[idx])
        sl = bool(suspected_leak_mask.loc[idx])
        if lc and sl:
            leak_bucket.append("LOW_CONF_AND_CA_LEAK")
        elif sl:
            leak_bucket.append("SUSPECTED_DATELESS_CA_LEAKAGE")
        else:
            leak_bucket.append("LOW_CONFIDENCE_MARGIN")

    out_df = pd.DataFrame({
        "exam_cycle": flagged["exam_cycle"],
        "q_num": flagged["q_num"],
        "exam_date": flagged["exam_date"],
        "leakage_bucket": leak_bucket,
        "question_text": flagged["question_text"].astype(str).str.slice(0, 240),
        "raw_hi": flagged["raw_hi"].fillna("") if "raw_hi" in flagged.columns else "",
        "predicted_subject_id": flagged["subject_id"],
        "predicted_unit_id": flagged["unit_id"],
        "predicted_subtopic_id": flagged["subtopic_id"],
        "confidence_margin": flagged["confidence_margin"],
        "verified_subject_id": "",
        "verified_unit_id": "",
        "verified_subtopic_id": "",
    })
    out_df.to_csv(out_path, index=False)
    return {
        "total_recent_active": int(len(active)),
        "queued_count": int(len(out_df)),
        "suspected_dateless_ca_leakage_count": int(suspected_leak_mask.sum()),
        "low_confidence_count": int(low_conf_mask.sum()),
        "path": str(out_path),
    }
