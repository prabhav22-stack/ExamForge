"""
backend/diagnostics.py
WP35.1: Recency-Weighted Empirical-Bayes Mastery, 43-Unit Mark-Recovery Ranker,
134-Subtopic Focus Ranker, Guessing EV Audit, and Pacing & Fatigue Analytics.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from backend.error_schemas import MarkEvRow
from backend.schemas import (
    GuessingEVReport,
    GuessingTierRow,
    PacingFatigueReport,
    SubtopicFocusRow,
    TimeTrapUnit,
    UnitMasteryRow,
)

NEG_PENALTY = 1.0 / 3.0
BIG_4_SUBJECTS = {"HISTORY", "SCIENCE", "CURRENT_AFFAIRS", "GEOGRAPHY"}


def _mastery_tier(n_att: int, p_hat: float) -> str:
    if n_att <= 0:
        return "UNMEASURED"
    if p_hat < 0.50:
        return "CRITICAL_LEAK"
    if p_hat < 0.68:
        return "NEEDS_WORK"
    if p_hat < 0.80:
        return "DEVELOPING"
    return "SOLID"


def _compute_age_days(created_at_series: pd.Series, today_date: date) -> np.ndarray:
    ages = np.zeros(len(created_at_series), dtype=float)
    for i, val in enumerate(created_at_series.astype(str).tolist()):
        try:
            d = date.fromisoformat(val[:10])
            ages[i] = float(max(0, (today_date - d).days))
        except Exception:
            ages[i] = 0.0
    return ages


def compute_shrunk_mastery(
    attempts_df: pd.DataFrame,
    group_col: str,
    group_ids: List[str],
    prior_mean_map: Optional[Dict[str, float]] = None,
    default_prior_mean: float = 0.50,
    prior_strength: float = 4.0,
    half_life_days: float = 14.0,
    today: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Recency-weighted Empirical-Bayes Beta-Binomial mastery per group (unit or subtopic).
    Exponential recency weight: w_i = 0.5 ** (age_days / half_life_days).
    """
    d_today = date.fromisoformat(today[:10]) if today else date.today()
    p_map = prior_mean_map or {}

    if attempts_df is None or attempts_df.empty:
        out_empty: Dict[str, Dict[str, Any]] = {}
        for gid in group_ids:
            pm = float(np.clip(p_map.get(gid, default_prior_mean), 0.05, 0.95))
            a0 = max(1e-3, prior_strength * pm)
            b0 = max(1e-3, prior_strength * (1.0 - pm))
            ci_l, ci_h = beta_dist.ppf([0.10, 0.90], a0, b0)
            out_empty[gid] = {
                "attempts": 0,
                "correct": 0,
                "wrong": 0,
                "skipped_e": 0,
                "effective_attempts": 0.0,
                "raw_accuracy": 0.0,
                "shrunk_mastery": round(pm, 4),
                "ci_low_80": round(float(ci_l), 4),
                "ci_high_80": round(float(ci_h), 4),
                "net_bleed": 0.0,
                "avg_sec_per_q": 0.0,
                "mastery_tier": "UNMEASURED",
                "dominant_error_tag": "NONE",
            }
        return out_empty

    df = attempts_df.copy()
    df[group_col] = df[group_col].fillna("").astype(str)
    df["_age"] = _compute_age_days(df["created_at"], d_today)
    df["_w"] = np.power(0.5, df["_age"] / max(1.0, float(half_life_days)))
    df["_time"] = pd.to_numeric(df.get("time_spent_sec", 0.0), errors="coerce").fillna(0.0)

    grouped = {str(k): g for k, g in df.groupby(group_col)}
    results: Dict[str, Dict[str, Any]] = {}

    for gid in group_ids:
        pm = float(np.clip(p_map.get(gid, default_prior_mean), 0.05, 0.95))
        grp = grouped.get(gid)
        if grp is None or grp.empty:
            a0 = max(1e-3, prior_strength * pm)
            b0 = max(1e-3, prior_strength * (1.0 - pm))
            ci_l, ci_h = beta_dist.ppf([0.10, 0.90], a0, b0)
            results[gid] = {
                "attempts": 0,
                "correct": 0,
                "wrong": 0,
                "skipped_e": 0,
                "effective_attempts": 0.0,
                "raw_accuracy": 0.0,
                "shrunk_mastery": round(pm, 4),
                "ci_low_80": round(float(ci_l), 4),
                "ci_high_80": round(float(ci_h), 4),
                "net_bleed": 0.0,
                "avg_sec_per_q": 0.0,
                "mastery_tier": "UNMEASURED",
                "dominant_error_tag": "NONE",
            }
            continue

        is_cor = grp["outcome"] == "CORRECT"
        is_wrg = grp["outcome"].isin(["WRONG", "BLANK_PENALTY"])
        is_skp = grp["outcome"] == "SKIPPED_E"
        is_scored = is_cor | is_wrg

        cor_c = int(is_cor.sum())
        wrg_c = int(is_wrg.sum())
        skp_c = int(is_skp.sum())
        n_scored = cor_c + wrg_c

        w_cor = float(grp.loc[is_cor, "_w"].sum())
        w_wrg = float(grp.loc[is_wrg, "_w"].sum())
        eff_att = w_cor + w_wrg

        alpha = max(1e-3, prior_strength * pm + w_cor)
        beta_v = max(1e-3, prior_strength * (1.0 - pm) + w_wrg)
        p_hat = float(alpha / (alpha + beta_v))
        ci_l, ci_h = beta_dist.ppf([0.10, 0.90], alpha, beta_v)

        raw_acc = (float(cor_c) / float(n_scored)) if n_scored > 0 else 0.0
        bleed = float(wrg_c) * NEG_PENALTY
        timed_pos = grp.loc[grp["_time"] > 0, "_time"]
        avg_sec = float(timed_pos.mean()) if not timed_pos.empty else 0.0

        dom_err = "NONE"
        bad_tags = grp.loc[is_wrg, "error_tag"].fillna("NONE").astype(str)
        bad_non_none = bad_tags[bad_tags != "NONE"]
        if not bad_non_none.empty:
            dom_err = str(bad_non_none.value_counts().index[0])

        results[gid] = {
            "attempts": n_scored,
            "correct": cor_c,
            "wrong": wrg_c,
            "skipped_e": skp_c,
            "effective_attempts": round(eff_att, 2),
            "raw_accuracy": round(raw_acc, 4),
            "shrunk_mastery": round(p_hat, 4),
            "ci_low_80": round(float(ci_l), 4),
            "ci_high_80": round(float(ci_h), 4),
            "net_bleed": round(bleed, 2),
            "avg_sec_per_q": round(avg_sec, 1),
            "mastery_tier": _mastery_tier(n_scored, p_hat),
            "dominant_error_tag": dom_err,
        }
    return results


def rank_unit_focus(
    attempts_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    master_json: Dict[str, Any],
    audit_json: Optional[Dict[str, Any]] = None,
    today: Optional[str] = None,
) -> List[UnitMasteryRow]:
    units_meta = master_json.get("unit", master_json.get("unit_forecast", {}).get("units", []))
    brief_map = {str(b["unit_id"]): b for b in master_json.get("unit_intelligence_briefs", [])}
    r3_map = {str(u["unit_id"]): u for u in (audit_json or {}).get("p3_unit_classifications", [])}

    # Subject-level prior means (fallback 0.50 cold-start)
    subj_prior: Dict[str, float] = {}
    if attempts_df is not None and not attempts_df.empty:
        scored = attempts_df[attempts_df["outcome"].isin(["CORRECT", "WRONG", "BLANK_PENALTY"])]
        for sid, grp in scored.groupby("subject_id"):
            if len(grp) >= 5:
                subj_prior[str(sid)] = float((grp["outcome"] == "CORRECT").mean())

    unit_ids = [str(u["unit_id"]) for u in units_meta]
    unit_prior_map = {str(u["unit_id"]): subj_prior.get(str(u["subject_id"]), 0.50) for u in units_meta}

    stats_map = compute_shrunk_mastery(
        attempts_df=attempts_df,
        group_col="unit_id",
        group_ids=unit_ids,
        prior_mean_map=unit_prior_map,
        default_prior_mean=0.50,
        prior_strength=4.0,
        half_life_days=14.0,
        today=today,
    )

    rows: List[UnitMasteryRow] = []

    for u in units_meta:
        uid = str(u["unit_id"])
        sid = str(u["subject_id"])
        exp_q = float(u.get("mean", u.get("expected_q_reconciled", 0.0)))
        br = brief_map.get(uid, {})
        refs = [r["citation"] for r in br.get("booklet_refs", []) if r.get("citation")]
        bk_str = "; ".join(refs) if refs else "EXTERNAL_PREP"
        rel_cls = str(r3_map.get(uid, {}).get("reliability_class", "N/A"))

        st_u = stats_map[uid]
        n_att = int(st_u["attempts"])
        p_hat = float(st_u["shrunk_mastery"])
        bleed = float(st_u["net_bleed"])

        if "appearances" in u and master_json.get("cycles"):
            rel_cls = f"{u['appearances']}/{len(master_json['cycles'])} cycles"
        blindspot = "UNMEASURED_CORE" if n_att == 0 and exp_q > 0 else ""

        rec_marks = 0.0
        if attempts_df is not None and not attempts_df.empty and "unit_id" in attempts_df.columns:
            u_att = attempts_df[attempts_df["unit_id"].fillna("").astype(str) == uid]
            if not u_att.empty:
                blk_u = int((u_att["outcome"] == "BLANK_PENALTY").sum())
                rec_marks += float(blk_u) * NEG_PENALTY
                conf_u = u_att.get("confidence_tag", pd.Series("NONE", index=u_att.index)).fillna("NONE").astype(str).str.upper()
                for ctag in ("GUESS", "FIFTY_FIFTY"):
                    sub_c = u_att[conf_u == ctag]
                    att_c = int(sub_c["outcome"].isin(["CORRECT", "WRONG"]).sum()) if not sub_c.empty else 0
                    if att_c > 0:
                        cor_c = int((sub_c["outcome"] == "CORRECT").sum())
                        wrg_c = int((sub_c["outcome"] == "WRONG").sum())
                        if (float(cor_c) / float(att_c)) < 0.25:
                            rec_marks += max(0.0, float(wrg_c) * NEG_PENALTY - float(cor_c))

        rows.append(
            UnitMasteryRow(
                unit_id=uid,
                subject_id=sid,
                unit_name=str(br.get("unit_name", uid)),
                attempts=n_att,
                correct=st_u["correct"],
                wrong=st_u["wrong"],
                skipped_e=st_u["skipped_e"],
                effective_attempts=st_u["effective_attempts"],
                raw_accuracy=st_u["raw_accuracy"],
                shrunk_mastery=p_hat,
                ci_low_80=st_u["ci_low_80"],
                ci_high_80=st_u["ci_high_80"],
                net_bleed=bleed,
                avg_sec_per_q=st_u["avg_sec_per_q"],
                expected_72nd_q=round(exp_q, 2),
                recoverable_marks=round(rec_marks, 2),
                mastery_tier=st_u["mastery_tier"],
                blindspot_priority=blindspot,
                reliability_class=rel_cls,
                dominant_error_tag=st_u["dominant_error_tag"],
                booklet_refs=bk_str,
            )
        )

    rows.sort(key=lambda r: (r.wrong, r.expected_72nd_q), reverse=True)
    return rows


def rank_subtopic_focus(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    vault_df: pd.DataFrame,
    unit_rows: List[UnitMasteryRow],
    master_json: Dict[str, Any],
    today: Optional[str] = None,
) -> List[SubtopicFocusRow]:
    st_matrix = master_json.get("subtopic", master_json.get("subtopic_priority_matrix", []))
    unit_p_map = {r.unit_id: r.shrunk_mastery for r in unit_rows}

    bank_counts: Dict[str, int] = {}
    if bank_df is not None and not bank_df.empty and "subtopic_id" in bank_df.columns:
        vc = bank_df[bank_df["subtopic_id"].fillna("").astype(str) != ""]["subtopic_id"].astype(str).value_counts()
        bank_counts = {str(k): int(v) for k, v in vc.items()}

    # Map subtopics in unresolved vault
    unres_vault_counts: Dict[str, int] = {}
    if vault_df is not None and not vault_df.empty and bank_df is not None and not bank_df.empty:
        unres_stages = pd.to_numeric(vault_df["review_stage"], errors="coerce").fillna(0).astype(int)
        unres_qids = set(vault_df[unres_stages < 3]["question_id"].astype(str).tolist())
        if unres_qids:
            q_st = bank_df[bank_df["question_id"].astype(str).isin(unres_qids)]
            vc_v = q_st[q_st["subtopic_id"].fillna("").astype(str) != ""]["subtopic_id"].astype(str).value_counts()
            unres_vault_counts = {str(k): int(v) for k, v in vc_v.items()}

    st_ids = [str(s["subtopic_id"]) for s in st_matrix]
    st_prior_map = {str(s["subtopic_id"]): unit_p_map.get(str(s["unit_id"]), 0.50) for s in st_matrix}

    stats_map = compute_shrunk_mastery(
        attempts_df=attempts_df,
        group_col="subtopic_id",
        group_ids=st_ids,
        prior_mean_map=st_prior_map,
        default_prior_mean=0.50,
        prior_strength=3.0,
        half_life_days=14.0,
        today=today,
    )

    rows: List[SubtopicFocusRow] = []
    for s in st_matrix:
        stid = str(s["subtopic_id"])
        uid = str(s["unit_id"])
        sid = str(s["subject_id"])
        bk_c = str(s.get("booklet_citations", "") or "EXTERNAL_PREP")
        b_cnt = bank_counts.get(stid, 0)
        v_cnt = unres_vault_counts.get(stid, 0)

        st_s = stats_map[stid]
        n_att = int(st_s["attempts"])
        wrg_c = int(st_s["wrong"])
        bleed = float(st_s["net_bleed"])
        p_hat = float(st_s["shrunk_mastery"])

        if wrg_c:
            bucket = "FIX_NOW"
        elif not n_att:
            bucket = "TEST_NEXT"
        else:
            bucket = "ON_TRACK"
        focus_score = float(s.get("mean", b_cnt))

        rows.append(
            SubtopicFocusRow(
                subtopic_id=stid,
                unit_id=uid,
                subject_id=sid,
                subtopic_name=str(s.get("subtopic_name", stid)),
                bank_pyq_count=b_cnt,
                solved=n_att,
                wrong_count=wrg_c,
                net_bleed=bleed,
                shrunk_mastery=p_hat,
                unresolved_vault_count=v_cnt,
                focus_score=focus_score,
                bucket=bucket,
                booklet_refs=bk_c,
            )
        )

    bucket_rank = {"FIX_NOW": 0, "TEST_NEXT": 1, "ON_TRACK": 2}
    rows.sort(key=lambda r: (bucket_rank[r.bucket], -r.focus_score, -r.bank_pyq_count))
    return rows


def compute_mark_ev_table(attempts_df: pd.DataFrame) -> List[MarkEvRow]:
    """BPSC -1/3 calibration per confidence tier (breakeven = 25%)."""
    rows: List[MarkEvRow] = []
    for tag in ("SURE", "FIFTY_FIFTY", "GUESS", "NONE"):
        if attempts_df is not None and not attempts_df.empty and "confidence_tag" in attempts_df.columns:
            conf_s = attempts_df["confidence_tag"].fillna("NONE").astype(str).str.upper()
            sub = attempts_df[conf_s == tag]
        else:
            sub = pd.DataFrame()
        sub_out = sub["outcome"].fillna("").astype(str).str.upper() if not sub.empty else pd.Series(dtype=str)
        att = int(sub_out.isin(["CORRECT", "WRONG"]).sum()) if not sub.empty else 0
        cor = int((sub_out == "CORRECT").sum()) if not sub.empty else 0
        wrg = int((sub_out == "WRONG").sum()) if not sub.empty else 0
        acc = (float(cor) / float(att)) if att > 0 else 0.0
        yld = ((float(cor) - NEG_PENALTY * float(wrg)) / float(att)) if att > 0 else 0.0
        should_skip = bool(att > 0 and acc < 0.25)
        gain_vs_skip = max(0.0, float(wrg) * NEG_PENALTY - float(cor)) if should_skip else 0.0
        rows.append(
            MarkEvRow(
                tier=tag,
                attempted=att,
                correct=cor,
                wrong=wrg,
                accuracy=round(acc, 4),
                expected_mark_yield=round(yld, 4),
                breakeven_accuracy=0.25,
                should_skip_e=should_skip,
                net_gain_vs_skip_e=round(gain_vs_skip, 2),
            )
        )
    return rows


def compute_guessing_ev_report(attempts_df: pd.DataFrame) -> GuessingEVReport:
    tiers = ["SURE", "FIFTY_FIFTY", "GUESS", "NONE"]
    tier_rows: List[GuessingTierRow] = []
    tot_rec_skip = 0.0

    for tag in tiers:
        sub = (
            attempts_df[attempts_df["confidence_tag"].fillna("NONE").astype(str) == tag]
            if attempts_df is not None and not attempts_df.empty
            else pd.DataFrame()
        )
        att = int((sub["outcome"].isin(["CORRECT", "WRONG"])).sum()) if not sub.empty else 0
        cor = int((sub["outcome"] == "CORRECT").sum()) if not sub.empty else 0
        wrg = int((sub["outcome"] == "WRONG").sum()) if not sub.empty else 0
        acc = (float(cor) / float(att)) if att > 0 else 0.0
        net_ev = ((float(cor) - NEG_PENALTY * float(wrg)) / float(att)) if att > 0 else 0.0
        below_25 = bool(att > 0 and acc < 0.25)
        rec_skip = max(0.0, float(wrg) * NEG_PENALTY - float(cor)) if below_25 else 0.0
        tot_rec_skip += rec_skip

        tier_rows.append(
            GuessingTierRow(
                confidence_tag=tag,
                attempted=att,
                correct=cor,
                wrong=wrg,
                accuracy_pct=round(acc * 100.0, 1),
                net_ev_per_q=round(net_ev, 4),
                below_25pct_breakeven=below_25,
                recoverable_by_skip_e=round(rec_skip, 2),
            )
        )

    blk_cnt = int((attempts_df["outcome"] == "BLANK_PENALTY").sum()) if attempts_df is not None and not attempts_df.empty else 0
    return GuessingEVReport(
        tiers=tier_rows,
        total_recoverable_by_skip_e=round(tot_rec_skip, 2),
        blank_penalized_count=blk_cnt,
        blank_marks_lost=round(float(blk_cnt) * NEG_PENALTY, 2),
    )


def compute_pacing_and_fatigue(
    attempts_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
) -> PacingFatigueReport:
    if attempts_df is None or attempts_df.empty:
        return PacingFatigueReport()

    df = attempts_df.copy()
    df["time_spent_sec"] = pd.to_numeric(df["time_spent_sec"], errors="coerce").fillna(0.0)

    traps: List[TimeTrapUnit] = []
    for uid, grp in df[df["unit_id"].fillna("").astype(str) != ""].groupby("unit_id"):
        att = int((grp["outcome"].isin(["CORRECT", "WRONG"])).sum())
        cor = int((grp["outcome"] == "CORRECT").sum())
        acc = (float(cor) / float(att)) if att > 0 else 0.0
        timed_grp = grp[grp["time_spent_sec"] > 0]
        avg_t = float(timed_grp["time_spent_sec"].mean()) if not timed_grp.empty else 0.0
        if avg_t > 55.0 and acc < 0.50 and att > 0:
            traps.append(
                TimeTrapUnit(
                    unit_id=str(uid),
                    attempted=att,
                    accuracy_pct=round(acc * 100.0, 1),
                    avg_sec_per_q=round(avg_t, 1),
                )
            )

    rushed_cnt = int(((df["time_spent_sec"] > 0.0) & (df["time_spent_sec"] < 12.0) & (df["outcome"] == "WRONG")).sum())
    tot_scored = int((df["outcome"].isin(["CORRECT", "WRONG"])).sum())
    rushed_rate = round(100.0 * float(rushed_cnt) / float(max(1, tot_scored)), 1)

    # Fatigue delta across sessions with >= 20 questions
    excluded_sids: set = set()
    if sessions_df is not None and not sessions_df.empty and "exclude_from_score_pace" in sessions_df.columns:
        excl_mask = sessions_df["exclude_from_score_pace"].fillna(False).astype(bool)
        excluded_sids = set(sessions_df.loc[excl_mask, "session_id"].astype(str).tolist())

    deltas: List[float] = []
    if sessions_df is not None and not sessions_df.empty:
        for sid, sgrp in df.groupby("session_id"):
            if str(sid) in excluded_sids:
                continue
            if "created_at" in sgrp.columns:
                sgrp = sgrp.sort_values("created_at", kind="stable")
            scored = sgrp[sgrp["outcome"].isin(["CORRECT", "WRONG"])]
            if len(scored) >= 20:
                mid = len(scored) // 2
                acc1 = float((scored.iloc[:mid]["outcome"] == "CORRECT").mean())
                acc2 = float((scored.iloc[mid:]["outcome"] == "CORRECT").mean())
                deltas.append((acc2 - acc1) * 100.0)

    fatigue_delta = round(float(np.mean(deltas)), 1) if deltas else None
    return PacingFatigueReport(
        time_trap_units=traps,
        rushed_mistake_count=rushed_cnt,
        rushed_error_rate_pct=rushed_rate,
        fatigue_delta_pct=fatigue_delta,
        sessions_analyzed_for_fatigue=len(deltas),
    )
