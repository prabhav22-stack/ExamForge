"""
backend/focus_recommender.py
WP42.4: Mistake-driven Unit (43) & Subtopic (134) Focus Recommender.

Units rank by recency/severity-weighted mistake score x 72nd expected weight,
net bleed and unresolved vault load (expected_q from the frozen forecast
master; reliability from the round-3 audit). Subtopics rank tested leaks by
severity x log bank density, and separately surface high-density untested
subtopics — never by noisy Stage-3 point forecasts.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.ca_theme_analyser import _active_bank
from backend.diagnostics import compute_shrunk_mastery
from backend.error_analyser import attach_mistake_severity, enrich_attempts
from backend.error_schemas import SubtopicFocusRecommendation, UnitFocusRecommendation
from backend.schemas import UnitMasteryRow

NEG_PENALTY = 1.0 / 3.0


def _dominant(series_values: pd.Series) -> str:
    s = series_values.fillna("").astype(str).str.strip()
    s = s[(s != "") & (s.str.upper() != "NONE")]
    return str(s.value_counts().index[0]) if not s.empty else ""


def _vault_maps(
    vault_df: pd.DataFrame, bank_df: pd.DataFrame
) -> tuple[Dict[str, int], Dict[str, int]]:
    """Unresolved-vault counts keyed by unit_id and subtopic_id (via bank join)."""
    unit_counts: Dict[str, int] = {}
    sub_counts: Dict[str, int] = {}
    if vault_df is None or vault_df.empty or bank_df is None or bank_df.empty:
        return unit_counts, sub_counts
    v = vault_df.copy()
    if "review_stage" in v.columns:
        v = v[pd.to_numeric(v["review_stage"], errors="coerce").fillna(0) < 3]
    if v.empty:
        return unit_counts, sub_counts
    bank_idx = bank_df.copy()
    bank_idx["question_id"] = bank_idx["question_id"].astype(str)
    bank_idx = bank_idx.drop_duplicates(subset=["question_id"], keep="first").set_index("question_id")
    for qid in v["question_id"].astype(str):
        if qid not in bank_idx.index:
            continue
        row = bank_idx.loc[qid]
        uid = str(row.get("unit_id") or "")
        sid = str(row.get("subtopic_id") or "")
        if uid:
            unit_counts[uid] = unit_counts.get(uid, 0) + 1
        if sid:
            sub_counts[sid] = sub_counts.get(sid, 0) + 1
    return unit_counts, sub_counts


def _drill_ids_for(
    enriched: pd.DataFrame,
    bank_active: pd.DataFrame,
    group_col: str,
    group_id: str,
    limit: int = 15,
    solved_qids: Optional[set] = None,
) -> List[str]:
    drill: List[str] = []
    seen: set = set()
    # Never launch quarantined/obsolete questions, even if previously attempted.
    active_qids = (
        set(bank_active["question_id"].astype(str))
        if bank_active is not None and not bank_active.empty and "question_id" in bank_active.columns
        else None
    )
    if enriched is not None and not enriched.empty and group_col in enriched.columns:
        grp = enriched[enriched[group_col].fillna("").astype(str) == str(group_id)]
        wrong = grp[grp["outcome"].fillna("").astype(str).str.upper().isin(["WRONG", "BLANK_PENALTY"])] if not grp.empty else grp
        if "_severity" in wrong.columns and not wrong.empty:
            wrong = wrong.sort_values("_severity", ascending=False)
        for qid in wrong["question_id"].astype(str):
            if qid not in seen and (active_qids is None or qid in active_qids):
                drill.append(qid); seen.add(qid)
    if bank_active is not None and not bank_active.empty and group_col in bank_active.columns:
        pool = bank_active[bank_active[group_col].fillna("").astype(str) == str(group_id)]
        solved = solved_qids or set()
        for qid in pool["question_id"].astype(str):
            if qid not in seen and qid not in solved:
                drill.append(qid); seen.add(qid)
                if len(drill) >= limit:
                    break
    return drill[:limit]


def _study_action(
    dominant_tag: str,
    dominant_format: str,
    sure_misses: int,
    avg_sec: float,
    booklet_refs: str,
) -> str:
    if sure_misses >= 3:
        return (
            "False-confidence leak: re-read the booklet pages first "
            f"({booklet_refs}), then re-attempt these from memory before any new drill"
        )
    if dominant_tag == "FACT_GAP":
        return f"Revise exact booklet pages ({booklet_refs}) + Mistake Vault flashcards, then a 15-Q re-drill"
    if dominant_tag == "CONCEPT_TRAP" or dominant_format == "STATEMENT_EVAL":
        return "Slow statement-elimination drill (verify each statement separately) + EduTeria explanation review"
    if dominant_tag == "SILLY_MISTAKE" or avg_sec < 12 or dominant_format == "NEGATIVE_STEM":
        return "Enforce a 20-second stem-keyword check (NOT / incorrect / except) before looking at options"
    if dominant_tag == "CA_MISS":
        return "Update the 2026-27 CA hook for each miss, then re-drill counterparts from recent cycles"
    return "Re-drill missed questions first, then unseen PYQs from this area"


def compute_unit_focus_recommendations(
    attempts_df: pd.DataFrame,
    bank_df: pd.DataFrame,
    vault_df: pd.DataFrame,
    unit_rows: List[UnitMasteryRow],
    today: Optional[str] = None,
    top_n: int = 8,
    subject_id: Optional[str] = None,
) -> List[UnitFocusRecommendation]:
    bank_active = _active_bank(bank_df)
    enriched = attach_mistake_severity(enrich_attempts(attempts_df, bank_df), today=today)
    vault_unit, _ = _vault_maps(vault_df, bank_df)
    solved_qids = set(enriched["question_id"].astype(str)) if not enriched.empty else set()

    miss_counts = (
        enriched[enriched["outcome"].fillna("").astype(str).str.upper().isin(["WRONG", "BLANK_PENALTY"])]
        .groupby(enriched["question_id"].astype(str))
        .size()
        if not enriched.empty
        else pd.Series(dtype=int)
    )

    recs: List[UnitFocusRecommendation] = []
    for ur in unit_rows:
        if subject_id and subject_id != "ALL" and ur.subject_id != subject_id:
            continue
        grp = enriched[enriched["unit_id"].fillna("").astype(str) == ur.unit_id] if not enriched.empty else enriched
        outcomes = grp["outcome"].fillna("").astype(str).str.upper() if grp is not None and not grp.empty else pd.Series(dtype=str)
        wrong_mask = outcomes.isin(["WRONG", "BLANK_PENALTY"]) if not grp.empty else pd.Series(dtype=bool)
        severity = round(float(grp.loc[wrong_mask, "_severity"].sum()), 3) if not grp.empty and "_severity" in grp.columns else 0.0
        wrong_c = int(wrong_mask.sum()) if not grp.empty else int(ur.wrong)
        sure_misses = 0
        repeat_misses = 0
        dom_tag = ur.dominant_error_tag if ur.dominant_error_tag not in {"", "NONE"} else "NONE"
        dom_fmt = ""
        if grp is not None and not grp.empty:
            wgrp = grp[wrong_mask]
            sure_misses = int(((wgrp["outcome"].fillna("").astype(str).str.upper() == "WRONG") & (wgrp["confidence_tag"].fillna("").astype(str).str.upper() == "SURE")).sum()) if not wgrp.empty else 0
            if not wgrp.empty:
                wq = wgrp["question_id"].astype(str)
                repeat_misses = int(sum(1 for q in wq if float(miss_counts.get(q, 0)) >= 2)) if len(miss_counts) else 0
                dt = _dominant(wgrp["error_tag"]) if "error_tag" in wgrp.columns else ""
                if dt:
                    dom_tag = dt.upper()
                dom_fmt = _dominant(wgrp["question_format"]) if "question_format" in wgrp.columns else ""

        vault_c = int(vault_unit.get(ur.unit_id, 0))
        focus_score = round(
            severity
            + 2.0 * float(ur.expected_72nd_q) * max(0.0, 0.82 - float(ur.shrunk_mastery))
            + 1.5 * float(ur.net_bleed)
            + 0.75 * float(vault_c),
            3,
        )
        why = (
            f"{wrong_c} error(s) losing {ur.net_bleed:.2f} marks, adjusted mastery "
            f"{ur.shrunk_mastery:.0%}, {vault_c} unresolved in Mistake Vault"
        )
        if dom_tag not in {"", "NONE"}:
            why += f"; dominant error: {dom_tag.replace('_', ' ').title()}"
        if sure_misses >= 3:
            why += f"; {sure_misses} overconfident SURE misses"

        recs.append(
            UnitFocusRecommendation(
                subject_id=ur.subject_id,
                unit_id=ur.unit_id,
                mistake_severity_score=float(severity),
                focus_score=float(focus_score),
                shrunk_mastery=float(ur.shrunk_mastery),
                wrong_count=wrong_c,
                repeat_miss_count=int(repeat_misses),
                sure_miss_count=int(sure_misses),
                net_bleed=float(ur.net_bleed),
                unresolved_vault_count=vault_c,
                dominant_error_tag=dom_tag,
                dominant_format_trap=dom_fmt,
                expected_72nd_q=float(ur.expected_72nd_q),
                reliability_class=str(ur.reliability_class),
                booklet_refs=str(ur.booklet_refs),
                why_focus=why,
                study_action=_study_action(dom_tag, dom_fmt, sure_misses, float(ur.avg_sec_per_q), str(ur.booklet_refs)),
                drill_question_ids=_drill_ids_for(enriched, bank_active, "unit_id", ur.unit_id, limit=15, solved_qids=solved_qids),
            )
        )
    recs.sort(key=lambda r: (-r.focus_score, -r.mistake_severity_score, r.unit_id))
    return recs[: max(1, int(top_n))]


def compute_subtopic_focus_recommendations(
    attempts_df: pd.DataFrame,
    bank_df: pd.DataFrame,
    vault_df: pd.DataFrame,
    master_json: Dict[str, Any],
    unit_rows: List[UnitMasteryRow],
    today: Optional[str] = None,
    top_n: int = 15,
    subject_id: Optional[str] = None,
) -> List[SubtopicFocusRecommendation]:
    bank_active = _active_bank(bank_df)
    enriched = attach_mistake_severity(enrich_attempts(attempts_df, bank_df), today=today)
    _, vault_sub = _vault_maps(vault_df, bank_df)
    solved_qids = set(enriched["question_id"].astype(str)) if not enriched.empty else set()

    # Subtopic universe: forecast matrix first, bank uniques as fallback/supplement
    matrix = (master_json or {}).get("subtopic_priority_matrix", []) or []
    meta: Dict[str, Dict[str, Any]] = {}
    for s in matrix:
        meta[str(s["subtopic_id"])] = {
            "unit_id": str(s.get("unit_id") or ""),
            "subject_id": str(s.get("subject_id") or ""),
            "subtopic_name": str(s.get("subtopic_name") or s["subtopic_id"]),
            "booklet_refs": str(s.get("booklet_citations") or "EXTERNAL_PREP"),
        }
    if not bank_active.empty and "subtopic_id" in bank_active.columns:
        for _, r in bank_active.iterrows():
            sid = str(r.get("subtopic_id") or "").strip()
            if sid and sid not in meta:
                meta[sid] = {
                    "unit_id": str(r.get("unit_id") or ""),
                    "subject_id": str(r.get("subject_id") or ""),
                    "subtopic_name": sid,
                    "booklet_refs": str(r.get("booklet_refs") or "EXTERNAL_PREP"),
                }

    bank_counts: Dict[str, int] = {}
    if not bank_active.empty and "subtopic_id" in bank_active.columns:
        vc = bank_active[bank_active["subtopic_id"].fillna("").astype(str) != ""]["subtopic_id"].astype(str).value_counts()
        bank_counts = {str(k): int(v) for k, v in vc.items()}

    unit_p_map = {r.unit_id: float(r.shrunk_mastery) for r in unit_rows}
    st_ids = sorted(meta.keys())
    stats_map = compute_shrunk_mastery(
        attempts_df=enriched,
        group_col="subtopic_id",
        group_ids=st_ids,
        prior_mean_map={sid: unit_p_map.get(meta[sid]["unit_id"], 0.50) for sid in st_ids},
        default_prior_mean=0.50,
        prior_strength=3.0,
        half_life_days=14.0,
        today=today,
    ) if st_ids else {}

    miss_counts = (
        enriched[enriched["outcome"].fillna("").astype(str).str.upper().isin(["WRONG", "BLANK_PENALTY"])]
        .groupby(enriched["question_id"].astype(str))
        .size()
        if not enriched.empty
        else pd.Series(dtype=int)
    )

    hotspots: List[SubtopicFocusRecommendation] = []
    untested: List[SubtopicFocusRecommendation] = []
    for sid in st_ids:
        m = meta[sid]
        if subject_id and subject_id != "ALL" and m["subject_id"] != subject_id:
            continue
        st_s = stats_map.get(sid, {})
        n_att = int(st_s.get("attempts", 0))
        wrong_c = int(st_s.get("wrong", 0))
        bleed = float(st_s.get("net_bleed", 0.0))
        mastery = float(st_s.get("shrunk_mastery", 0.5))
        b_cnt = int(bank_counts.get(sid, 0))
        v_cnt = int(vault_sub.get(sid, 0))

        grp = enriched[enriched["subtopic_id"].fillna("").astype(str) == sid] if not enriched.empty else enriched
        wgrp = grp[grp["outcome"].fillna("").astype(str).str.upper().isin(["WRONG", "BLANK_PENALTY"])] if grp is not None and not grp.empty else grp
        severity = round(float(wgrp["_severity"].sum()), 3) if wgrp is not None and not wgrp.empty and "_severity" in wgrp.columns else 0.0
        sure_misses = 0
        repeat_misses = 0
        dom_tag = "NONE"
        dom_fmt = ""
        avg_sec = float(st_s.get("avg_sec_per_q", 0.0))
        if wgrp is not None and not wgrp.empty:
            sure_misses = int(((wgrp["outcome"].fillna("").astype(str).str.upper() == "WRONG") & (wgrp["confidence_tag"].fillna("").astype(str).str.upper() == "SURE")).sum())
            repeat_misses = int(sum(1 for q in wgrp["question_id"].astype(str) if float(miss_counts.get(q, 0)) >= 2)) if len(miss_counts) else 0
            dt = _dominant(wgrp["error_tag"]) if "error_tag" in wgrp.columns else ""
            dom_tag = dt.upper() if dt else "NONE"
            dom_fmt = _dominant(wgrp["question_format"]) if "question_format" in wgrp.columns else ""

        if n_att > 0 and wrong_c > 0:
            bucket = "MISTAKE_HOTSPOTS"
            focus = round(severity * math.log1p(float(b_cnt)) + 0.5 * float(v_cnt) + float(bleed), 3)
            why = f"{wrong_c} error(s) in {n_att} attempts, adjusted mastery {mastery:.0%}, {v_cnt} unresolved in vault"
            if dom_tag != "NONE":
                why += f"; dominant error: {dom_tag.replace('_', ' ').title()}"
            rec = SubtopicFocusRecommendation(
                subject_id=m["subject_id"], unit_id=m["unit_id"], subtopic_id=sid,
                mistake_severity_score=float(severity), focus_score=float(focus),
                shrunk_mastery=mastery, wrong_count=wrong_c,
                repeat_miss_count=int(repeat_misses), sure_miss_count=int(sure_misses),
                net_bleed=bleed, unresolved_vault_count=v_cnt,
                dominant_error_tag=dom_tag, dominant_format_trap=dom_fmt,
                bank_pyq_count=b_cnt, reliability_class="", booklet_refs=m["booklet_refs"],
                bucket=bucket, why_focus=why,
                study_action=_study_action(dom_tag, dom_fmt, sure_misses, avg_sec, m["booklet_refs"]),
                drill_question_ids=_drill_ids_for(enriched, bank_active, "subtopic_id", sid, limit=15, solved_qids=solved_qids),
            )
            hotspots.append(rec)
        elif n_att == 0 and b_cnt >= 3:
            bucket = "HIGH_DENSITY_UNTESTED"
            rec = SubtopicFocusRecommendation(
                subject_id=m["subject_id"], unit_id=m["unit_id"], subtopic_id=sid,
                mistake_severity_score=0.0, focus_score=float(b_cnt),
                shrunk_mastery=mastery, wrong_count=0,
                repeat_miss_count=0, sure_miss_count=0,
                net_bleed=0.0, unresolved_vault_count=v_cnt,
                dominant_error_tag="NONE", dominant_format_trap="",
                bank_pyq_count=b_cnt, reliability_class="", booklet_refs=m["booklet_refs"],
                bucket=bucket,
                why_focus=f"Untested but dense in the bank ({b_cnt} PYQs) — calibrate with a first drill",
                study_action="First-touch drill: 15 unseen PYQs from this subtopic, then review every miss in the Vault",
                drill_question_ids=_drill_ids_for(enriched, bank_active, "subtopic_id", sid, limit=15, solved_qids=solved_qids),
            )
            untested.append(rec)

    hotspots.sort(key=lambda r: (-r.focus_score, -r.mistake_severity_score, r.subtopic_id))
    untested.sort(key=lambda r: (-r.bank_pyq_count, r.subtopic_id))
    combined = hotspots + untested
    return combined[: max(1, int(top_n))]
