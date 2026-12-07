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
    reconciliation_audit_path: Path | None = None,
    multisource_audit_path: Path | None = None,
    chapter_parity_path: Path | None = None,
) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    active = classified_df[
        (~classified_df["is_deleted"].astype(bool))
        & (classified_df["classification_source"] != "VERIFIED_OVERRIDE")
    ].copy()

    rec_map: Dict[str, Dict[str, Any]] = {}
    if reconciliation_audit_path is not None and Path(reconciliation_audit_path).exists():
        rec_df = pd.read_csv(reconciliation_audit_path)
        for _, rr in rec_df.iterrows():
            rec_map[f"{rr['cycle']}_{int(rr['q_num'])}"] = rr.to_dict()

    ms_map: Dict[str, Dict[str, Any]] = {}
    if multisource_audit_path is not None and Path(multisource_audit_path).exists():
        ms_df = pd.read_csv(multisource_audit_path)
        for _, mr in ms_df.iterrows():
            ms_map[f"{mr['exam_cycle']}_{int(mr['q_num'])}"] = mr.to_dict()

    active["_rec_key"] = active["exam_cycle"].astype(str) + "_" + active["q_num"].astype(int).astype(str)
    active["agreement_level"] = active["_rec_key"].map(lambda k: rec_map.get(k, {}).get("agreement_level", ""))
    active["booklet_pdf"] = active["_rec_key"].map(lambda k: rec_map.get(k, {}).get("booklet_pdf", ""))
    active["booklet_page"] = active["_rec_key"].map(lambda k: rec_map.get(k, {}).get("booklet_page", ""))
    active["booklet_unit"] = active["_rec_key"].map(lambda k: rec_map.get(k, {}).get("booklet_unit", ""))
    active["booklet_corroborated"] = active["agreement_level"].isin(["EXACT_SUBTOPIC", "UNIT_MATCH"])

    active["agreement_type_3src"] = active["_rec_key"].map(lambda k: ms_map.get(k, {}).get("agreement_type", ""))
    active["label_quality_score"] = active["_rec_key"].map(lambda k: float(ms_map.get(k, {}).get("label_quality_score", 1.0)))
    active["is_confident_label_error"] = active["_rec_key"].map(lambda k: bool(ms_map.get(k, {}).get("is_confident_label_error", False)))
    active["consensus_verified"] = active["_rec_key"].map(lambda k: bool(ms_map.get(k, {}).get("consensus_verified", False)))

    drift_cells: set[tuple] = set()
    if chapter_parity_path is not None and Path(chapter_parity_path).exists():
        cp_df = pd.read_csv(chapter_parity_path)
        for _, cr in cp_df[(cp_df["status"] == "DRIFT_GE_2") & (cp_df["delta"] >= 2)].iterrows():
            drift_cells.add((str(cr["exam_cycle"]), str(cr["eduteria_chapter_tag"])))

    active["in_drift_ge_2_chapter"] = [
        (str(r["exam_cycle"]), str(r.get("eduteria_chapter_tag", ""))) in drift_cells
        for _, r in active.iterrows()
    ]

    conflict_mask = (active["agreement_level"] == "CONFLICT") | (active["agreement_type_3src"] == "3-WAY SPLIT") | active["is_confident_label_error"]
    flag_mask = (active["confidence_margin"] < margin_threshold) | (active["ca_rule_conflict"].astype(bool)) | conflict_mask | active["in_drift_ge_2_chapter"]
    queued = active[flag_mask].copy()
    # Rank Confident Learning errors & 3-WAY SPLIT / CONFLICT at the very top, then DRIFT_GE_2 chapter cells
    queued["_is_cl_err"] = queued["is_confident_label_error"].astype(int)
    queued["_is_conflict_prio"] = ((queued["agreement_level"] == "CONFLICT") | (queued["agreement_type_3src"] == "3-WAY SPLIT")).astype(int)
    queued["_is_ch_drift"] = queued["in_drift_ge_2_chapter"].astype(int)
    queued = queued.sort_values(
        by=["_is_cl_err", "_is_conflict_prio", "_is_ch_drift", "label_quality_score", "booklet_corroborated", "confidence_margin", "exam_cycle", "q_num"],
        ascending=[False, False, False, True, True, True, True, True],
    )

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
        "agreement_level": queued["agreement_level"],
        "agreement_type_3src": queued["agreement_type_3src"],
        "label_quality_score": queued["label_quality_score"],
        "is_confident_label_error": queued["is_confident_label_error"],
        "consensus_verified": queued["consensus_verified"],
        "booklet_corroborated": queued["booklet_corroborated"],
        "booklet_pdf": queued["booklet_pdf"],
        "booklet_page": queued["booklet_page"],
        "booklet_unit": queued["booklet_unit"],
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
    hist_veto_re = re.compile(
        r"\b(?:1[5-9]\d{2}|harappa|ashoka|akbar|mughal|gandhi|champaran|1857|1947|article\s+\d+|"
        r"ramkrishna\s+mission|ramakrishna\s+mission|cripps\s+mission|cabinet\s+mission|"
        r"strachey\s+commission|hunter\s+commission|simon\s+commission|sadler\s+commission|raleigh\s+commission)\b",
        re.I,
    )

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
