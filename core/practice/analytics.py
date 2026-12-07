"""
core/practice/analytics.py
WP30.2: Pure, Unit-Testable Performance Analytics & Adaptive Question Selector.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core.practice.attempt_store import NEG_PENALTY


def compute_score_summary(
    attempts_df: pd.DataFrame,
    cutoffs: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Computes exact +1 / -1/3 / 0 net score, bleed, drag, and cutoff comparisons."""
    thr = cutoffs or [88.0, 91.67, 95.0]
    if attempts_df.empty:
        return {
            "total_questions": 0,
            "attempted": 0,
            "correct": 0,
            "wrong": 0,
            "skipped_e": 0,
            "blank_penalized": 0,
            "net_score": 0.0,
            "scaled_150_net": 0.0,
            "accuracy_pct": 0.0,
            "attempt_rate_pct": 0.0,
            "neg_marking_bleed": 0.0,
            "blank_penalty_drag": 0.0,
            "vs_cutoffs": {f"{c:.2f}": round(-c, 2) for c in thr},
        }

    tot = int(len(attempts_df))
    cor = int((attempts_df["outcome"] == "CORRECT").sum())
    wrg = int((attempts_df["outcome"] == "WRONG").sum())
    skp = int((attempts_df["outcome"] == "SKIPPED_E").sum())
    blk = int((attempts_df["outcome"] == "BLANK_PENALTY").sum())
    att = cor + wrg

    wrong_bleed = float(wrg) * NEG_PENALTY
    blank_drag = float(blk) * NEG_PENALTY
    net = float(cor) - wrong_bleed - blank_drag
    scaled = (net * 150.0 / float(tot)) if tot > 0 else 0.0
    acc = (100.0 * float(cor) / float(att)) if att > 0 else 0.0
    att_rate = (100.0 * float(att) / float(tot)) if tot > 0 else 0.0

    return {
        "total_questions": tot,
        "attempted": att,
        "correct": cor,
        "wrong": wrg,
        "skipped_e": skp,
        "blank_penalized": blk,
        "net_score": round(net, 4),
        "scaled_150_net": round(scaled, 2),
        "accuracy_pct": round(acc, 2),
        "attempt_rate_pct": round(att_rate, 2),
        "neg_marking_bleed": round(wrong_bleed, 4),
        "blank_penalty_drag": round(blank_drag, 4),
        "vs_cutoffs": {f"{c:.2f}": round(scaled - c, 2) for c in thr},
    }


def compute_unit_diagnostics(
    attempts_df: pd.DataFrame,
    master_json: Dict[str, Any],
) -> pd.DataFrame:
    """
    Produces a 43-unit diagnostic table combining practiced attempts with 72nd expected Qs,
    priority_fix_score = expected_72nd_q * (1 - accuracy), and exact WP22 booklet citations.
    """
    brief_map = {b["unit_id"]: b for b in master_json.get("unit_intelligence_briefs", [])}
    units_meta = master_json.get("unit_forecast", {}).get("units", [])

    rows: List[Dict[str, Any]] = []
    for u in units_meta:
        uid = str(u["unit_id"])
        sid = str(u["subject_id"])
        exp_q = float(u.get("expected_q_reconciled", 0.0))
        br = brief_map.get(uid, {})
        refs = [r["citation"] for r in br.get("booklet_refs", []) if r.get("citation")]
        bk_str = "; ".join(refs) if refs else "EXTERNAL_PREP"

        if not attempts_df.empty:
            sub = attempts_df[attempts_df["unit_id"].fillna("").astype(str) == uid]
        else:
            sub = pd.DataFrame()

        if sub.empty:
            att_c, cor_c, wrg_c, skp_c = 0, 0, 0, 0
            acc, bleed, avg_sec, pfix = 0.0, 0.0, 0.0, 0.0
        else:
            cor_c = int((sub["outcome"] == "CORRECT").sum())
            wrg_c = int((sub["outcome"].isin(["WRONG", "BLANK_PENALTY"])).sum())
            skp_c = int((sub["outcome"] == "SKIPPED_E").sum())
            att_c = int((sub["outcome"].isin(["CORRECT", "WRONG"])).sum())
            acc = (float(cor_c) / float(att_c)) if att_c > 0 else 0.0
            bleed = round(float(wrg_c) * NEG_PENALTY, 2)
            avg_sec = round(float(pd.to_numeric(sub["time_spent_sec"], errors="coerce").fillna(0.0).mean()), 1)
            pfix = round(exp_q * (1.0 - acc), 3) if att_c > 0 else 0.0

        rows.append({
            "unit_id": uid,
            "subject_id": sid,
            "attempted": att_c,
            "correct": cor_c,
            "wrong": wrg_c,
            "skipped_e": skp_c,
            "accuracy": round(acc, 4),
            "accuracy_pct": round(acc * 100.0, 1),
            "net_bleed": bleed,
            "avg_sec_per_q": avg_sec,
            "expected_72nd_q": round(exp_q, 2),
            "priority_fix_score": pfix,
            "booklet_refs": bk_str,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["priority_fix_score", "net_bleed", "expected_72nd_q"], ascending=[False, False, False]).reset_index(drop=True)
    return df


def compute_confidence_ev_audit(attempts_df: pd.DataFrame) -> pd.DataFrame:
    """
    Breaks down realized accuracy & net EV per question across SURE, FIFTY_FIFTY, GUESS tags,
    flagging any confidence tier falling below the 25.0% (-1/3) breakeven threshold.
    """
    tiers = ["SURE", "FIFTY_FIFTY", "GUESS", "NONE"]
    rows: List[Dict[str, Any]] = []
    for tag in tiers:
        if attempts_df.empty:
            sub = pd.DataFrame()
        else:
            sub = attempts_df[attempts_df["confidence_tag"].fillna("NONE").astype(str) == tag]
        att = int((sub["outcome"].isin(["CORRECT", "WRONG"])).sum()) if not sub.empty else 0
        cor = int((sub["outcome"] == "CORRECT").sum()) if not sub.empty else 0
        wrg = int((sub["outcome"] == "WRONG").sum()) if not sub.empty else 0
        acc = (float(cor) / float(att)) if att > 0 else 0.0
        net_ev = ((float(cor) - NEG_PENALTY * float(wrg)) / float(att)) if att > 0 else 0.0
        rows.append({
            "confidence_tag": tag,
            "attempted": att,
            "correct": cor,
            "wrong": wrg,
            "accuracy_pct": round(acc * 100.0, 1),
            "net_ev_per_q": round(net_ev, 4),
            "below_25pct_breakeven": bool(att > 0 and acc < 0.25),
        })
    return pd.DataFrame(rows)


def select_adaptive_questions(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    mode: str,
    filters: Optional[Dict[str, Any]] = None,
    n_questions: int = 25,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Selects questions deterministically for FULL_MOCK, WEAK_UNIT_DRILL, TOPIC_PRACTICE, or MISTAKE_REDRILL.
    """
    flt = filters or {}
    if bank_df.empty:
        return bank_df.copy()

    m = str(mode).upper().strip()
    rng = np.random.default_rng(seed)

    if m == "FULL_MOCK":
        cyc = str(flt.get("exam_cycle") or "71st")
        sub = bank_df[(bank_df["exam_cycle"].astype(str) == cyc) & (~bank_df["is_pre_66th"].astype(bool))].copy()
        return sub.sort_values("q_num").head(150).reset_index(drop=True)

    if m == "MISTAKE_REDRILL":
        if attempts_df.empty:
            return bank_df.iloc[0:0].copy()
        att_s = attempts_df.sort_values("created_at")
        latest = att_s.drop_duplicates(subset=["question_id"], keep="last")
        bad_qids = latest[
            latest["outcome"].isin(["WRONG", "BLANK_PENALTY"])
            | (latest["confidence_tag"].astype(str) == "GUESS")
        ]["question_id"].tolist()
        sub = bank_df[bank_df["question_id"].isin(bad_qids)].copy()
        order_map = {qid: i for i, qid in enumerate(bad_qids)}
        sub["_ord"] = sub["question_id"].map(order_map)
        return sub.sort_values("_ord").drop(columns=["_ord"]).head(n_questions).reset_index(drop=True)

    if m == "WEAK_UNIT_DRILL":
        sub = bank_df[~bank_df["is_pre_66th"].astype(bool)].copy()
        if sub.empty:
            sub = bank_df.copy()
        unit_acc: Dict[str, float] = {}
        if not attempts_df.empty:
            for uid, grp in attempts_df.groupby("unit_id"):
                att_u = int((grp["outcome"].isin(["CORRECT", "WRONG"])).sum())
                cor_u = int((grp["outcome"] == "CORRECT").sum())
                if att_u > 0:
                    unit_acc[str(uid)] = float(cor_u) / float(att_u)
        # Prioritize units with accuracy < 0.65 or 0 attempts
        weights = np.array([
            2.0 if str(uid) not in unit_acc else (3.0 - 2.0 * unit_acc[str(uid)] if unit_acc[str(uid)] < 0.65 else 0.4)
            for uid in sub["unit_id"]
        ], dtype=float)
        weights = np.maximum(0.1, weights)
        probs = weights / float(np.sum(weights))
        k = min(int(n_questions), len(sub))
        chosen = rng.choice(len(sub), size=k, replace=False, p=probs)
        return sub.iloc[chosen].reset_index(drop=True)

    # Default: TOPIC_PRACTICE
    sub = bank_df.copy()
    if not bool(flt.get("include_pre66", False)):
        sub = sub[~sub["is_pre_66th"].astype(bool)]
    if flt.get("subject_id") and flt["subject_id"] != "ALL":
        sub = sub[sub["subject_id"].astype(str) == str(flt["subject_id"])]
    if flt.get("unit_id") and flt["unit_id"] != "ALL":
        sub = sub[sub["unit_id"].astype(str) == str(flt["unit_id"])]
    if flt.get("subtopic_id") and flt["subtopic_id"] != "ALL":
        sub = sub[sub["subtopic_id"].astype(str) == str(flt["subtopic_id"])]
    if flt.get("exam_cycle") and flt["exam_cycle"] != "ALL":
        sub = sub[sub["exam_cycle"].astype(str) == str(flt["exam_cycle"])]
    if bool(flt.get("bihar_only", False)):
        sub = sub[sub["is_bihar_context"].astype(bool)]
    if sub.empty:
        return sub
    k = min(int(n_questions), len(sub))
    chosen = rng.choice(len(sub), size=k, replace=False)
    return sub.iloc[chosen].reset_index(drop=True)
