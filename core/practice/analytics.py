"""
core/practice/analytics.py
WP31.3: Smart Question Selector, Spaced Repetition, Streak/Coverage & Pacing Radar.
"""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.practice.attempt_store import NEG_PENALTY
from core.practice.release_holds import held_question_ids

CA_ARCHETYPE_UNITS: List[str] = [
    "CA_BIHAR_STATE",
    "CA_BUDGET_SURVEY",
    "CA_NATIONAL_SCHEMES",
    "CA_AWARDS_SPORTS",
    "CA_SUMMITS_INTL",
    "CA_SCI_SPACE_DEFENCE",
    "CA_INDICES_REPORTS",
    "CA_ENV_CONSERVATION",
    "CA_APPOINTMENTS_PERSONS",
    "CA_BOOKS_DAYS_MISC",
]


# Minimum daily PYQ dose: 50 questions every day (20 same-day + 30 mixed
# under the 60/40 hybrid plan). See compute_optimal_daily_target.
DAILY_MIN_QS = 50


def _cycle_num(cycle_label: Any) -> int:
    text = str(cycle_label or "")
    # 72nd_CA_2027-style counterparts are identified by their CA year (2027),
    # not the ordinal prefix (72) — otherwise they sort below year-labelled
    # cycles such as CDPO_2022 in recency-first selection.
    ca_year = re.search(r"_CA_(\d{4})\b", text, flags=re.IGNORECASE)
    if ca_year:
        return int(ca_year.group(1))
    m = re.search(r"(\d+)", text)
    return int(m.group(1)) if m else 0


def compute_daily_routine_plan(
    today: Optional[str] = None,
    exam_date: date = date(2027, 1, 17),
    optimal_daily_qs: int = 50,
) -> Dict[str, Any]:
    """
    60/40 Hybrid Daily Routine when >15 days remain:
      - same_day_target = round(0.40 * optimal_daily_qs) (20 for 50)
      - mixed_target = optimal_daily_qs - same_day_target (30 for 50)
    Auto-tapers to 100% Mixed Capsules + Mocks when <=15 days remain.
    """
    d_today = date.fromisoformat(today[:10]) if today else date.today()
    days_remaining = max(1, (exam_date - d_today).days)
    opt_q = max(1, int(optimal_daily_qs))

    if days_remaining > 15:
        same_day = int(round(0.40 * float(opt_q)))
        mixed = max(0, opt_q - same_day)
        phase = "HYBRID_60_40"
        phase_label = "Phase: 60/40 Hybrid"
    else:
        same_day = 0
        mixed = opt_q
        phase = "FINAL_TAPER_MIXED"
        phase_label = "Phase: Final 15-Day Mixed Taper"

    return {
        "days_remaining": days_remaining,
        "phase": phase,
        "phase_label": phase_label,
        "optimal_daily_qs": opt_q,
        "same_day_target": same_day,
        "mixed_target": mixed,
    }


def compute_today_split_progress(
    sessions_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    today: Optional[str] = None,
) -> Dict[str, int]:
    """Counts today's solved questions split by Same-Day 2-Subject, Mixed Capsule, and CA Lab."""
    d_today = date.fromisoformat(today[:10]) if today else date.today()
    today_str = d_today.isoformat()

    if attempts_df is None or attempts_df.empty:
        return {"same_day_done": 0, "mixed_done": 0, "ca_lab_done": 0, "total_done": 0}

    att_today = attempts_df[attempts_df["created_at"].astype(str).str.slice(0, 10) == today_str].copy()
    if att_today.empty:
        return {"same_day_done": 0, "mixed_done": 0, "ca_lab_done": 0, "total_done": 0}

    mode_map: Dict[str, str] = {}
    if sessions_df is not None and not sessions_df.empty:
        mode_map = dict(zip(sessions_df["session_id"].astype(str), sessions_df["mode"].astype(str)))

    modes = att_today["session_id"].astype(str).map(lambda sid: mode_map.get(sid, "").upper())
    same_day_done = int((modes == "SAME_DAY_TWO_SUBJECT").sum())
    # Only timed/mixed work counts toward the evening-capsule goal. Feedback
    # drills (WEAK_UNIT_SNIPER, DAILY_SUBJECT_DRILL, targeted handoffs) are
    # deliberately excluded — they still count in total_done via len(att_today).
    mixed_done = int((modes.isin(["DAILY_MIXED_CAPSULE", "FULL_150_MOCK", "FULL_MOCK", "RECONSTRUCTED_MOCK"])).sum())
    ca_lab_done = int((modes == "CA_PATTERN_LAB").sum())

    return {
        "same_day_done": same_day_done,
        "mixed_done": mixed_done,
        "ca_lab_done": ca_lab_done,
        "total_done": int(len(att_today)),
    }

SUBJECT_WEIGHTS_72ND: Dict[str, float] = {
    "HISTORY": 0.225,
    "SCIENCE": 0.187,
    "CURRENT_AFFAIRS": 0.175,
    "GEOGRAPHY": 0.121,
    "POLITY": 0.088,
    "BIHAR_SPECIAL": 0.072,
    "ECONOMY": 0.068,
    "MENTAL_ABILITY": 0.064,
}


def compute_optimal_daily_target(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    vault_df: Optional[pd.DataFrame] = None,
    exam_date: date = date(2027, 1, 17),
    today: Optional[str] = None,
) -> Dict[str, Any]:
    """Computes dynamic daily question target to clear unseen bank + spaced reviews by exam_date."""
    d_today = date.fromisoformat(today[:10]) if today else date.today()
    today_str = d_today.isoformat()
    days_remaining = max(1, (exam_date - d_today).days)

    total_bank = int(len(bank_df))
    if attempts_df is not None and not attempts_df.empty and total_bank > 0:
        solved_qids = set(attempts_df["question_id"].astype(str).unique().tolist())
        unique_solved = int(bank_df["question_id"].astype(str).isin(solved_qids).sum())
    else:
        unique_solved = 0
    unseen_count = max(0, total_bank - unique_solved)

    due_review_count = 0
    if vault_df is not None and not vault_df.empty:
        stages = pd.to_numeric(vault_df["review_stage"], errors="coerce").fillna(0).astype(int)
        due_mask = (stages < 3) & (
            vault_df["next_review_date"].fillna("").astype(str) <= today_str
        )
        due_review_count = int(due_mask.sum())

    # Daily floor of 50 PYQs ("50 a day, every day"): the routine plan splits
    # this into 20 same-day + 30 mixed while >15 days remain. The floor rises
    # above 50 automatically only if the remaining bank/reviews no longer fit.
    recommended = min(
        150,
        max(DAILY_MIN_QS, math.ceil((float(unseen_count) + 1.25 * float(due_review_count)) / float(days_remaining))),
    )
    pct_cleared = round(100.0 * float(unique_solved) / float(max(1, total_bank)), 1)
    return {
        "days_remaining": days_remaining,
        "total_bank": total_bank,
        "unique_solved": unique_solved,
        "unseen_count": unseen_count,
        "due_review_count": due_review_count,
        "recommended_daily_qs": int(recommended),
        "pct_cleared": pct_cleared,
    }


def update_spaced_review(
    vault_row: Any,
    outcome: str,
    today: Optional[str] = None,
    recall: str = "",
    confidence_tag: str = "",
) -> Any:
    """
    Confidence-weighted spaced repetition schedule:
      - Wrong / Blank-penalized: reset review_stage = 0, next_review_date = today + 1 day
      - Correct + GUESS: stage = 0, next_review_date = today (immediate verification)
      - Correct + FIFTY_FIFTY: shorter +2d confidence-building step before full advance
      - Correct + SURE/NONE: advance stage (0->1: +3d, 1->2: +7d, 2->3: mastered '9999-12-31')
      - Skipped E: keep existing stage & date

    Accepts either `(vault_row_dict, outcome, today=..., recall=..., confidence_tag=...) -> (stage, date)`
    or `(vault_rows_list, question_id, outcome, today_str, confidence_tag=...) -> updated_vault_list`.
    """
    if isinstance(vault_row, list):
        vault_list = [dict(r) for r in vault_row]
        qid = str(outcome)
        real_outcome = str(today or "")
        real_today = str(recall or "") or None
        existing = next((r for r in vault_list if str(r.get("question_id")) == qid), {"question_id": qid, "review_stage": 0})
        stage, next_dt = update_spaced_review(existing, real_outcome, today=real_today, confidence_tag=confidence_tag)
        updated_row = {
            **existing,
            "question_id": qid,
            "review_stage": int(stage),
            "next_review_date": next_dt,
            "last_outcome": str(real_outcome).upper().strip(),
        }
        out_list = [r for r in vault_list if str(r.get("question_id")) != qid]
        out_list.append(updated_row)
        return out_list

    d_today = date.fromisoformat(today[:10]) if today else date.today()
    cur_stage = int(vault_row.get("review_stage", 0) or 0)
    out = str(outcome).upper().strip()
    conf = str(confidence_tag or "").upper().strip()

    if out in {"WRONG", "BLANK_PENALTY"}:
        return (0, (d_today + timedelta(days=1)).isoformat())
    if out == "CORRECT":
        if recall == "Again":
            return 0, (d_today + timedelta(days=1)).isoformat()
        if recall == "Hard":
            return min(cur_stage, 2), (d_today + timedelta(days=2)).isoformat()
        if recall == "Easy" and cur_stage < 2:
            return cur_stage + 1, (d_today + timedelta(days=(5, 10)[cur_stage])).isoformat()
        if not recall:
            if conf == "GUESS":
                return (0, d_today.isoformat())
            if conf == "FIFTY_FIFTY":
                if cur_stage < 2:
                    return (cur_stage + 1, (d_today + timedelta(days=2)).isoformat())
                return (3, "9999-12-31")
        if cur_stage <= 0:
            return (1, (d_today + timedelta(days=3)).isoformat())
        if cur_stage == 1:
            return (2, (d_today + timedelta(days=7)).isoformat())
        return (3, "9999-12-31")
    cur_dt = str(vault_row.get("next_review_date") or (d_today + timedelta(days=1)).isoformat())
    return (cur_stage, cur_dt)


def compute_score_summary(
    attempts_df: pd.DataFrame,
    cutoffs: Optional[List[float]] = None,
) -> Dict[str, Any]:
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


def activity_streak(attempt_dates: pd.Series, today: date) -> int:
    """Consecutive study days ending today or yesterday, using ISO date strings."""
    active_dates = set(attempt_dates.unique())
    streak = 0
    cur = today if today.isoformat() in active_dates else (today - timedelta(days=1))
    while cur.isoformat() in active_dates:
        streak += 1
        cur -= timedelta(days=1)
    return streak


def compute_streak_and_coverage(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    daily_target: int = 30,
    today: Optional[str] = None,
) -> Dict[str, Any]:
    d_today = date.fromisoformat(today[:10]) if today else date.today()
    today_str = d_today.isoformat()

    if attempts_df.empty:
        subj_cov = {
            str(sid): {"cleared": 0, "total": int(cnt), "pct": 0.0}
            for sid, cnt in bank_df["subject_id"].value_counts().items()
        }
        return {"today_qs": 0, "daily_target": int(daily_target), "streak_days": 0, "subject_coverage": subj_cov}

    dates_col = attempts_df["created_at"].astype(str).str.slice(0, 10)
    today_qs = int((dates_col == today_str).sum())

    streak = activity_streak(dates_col, d_today)

    solved_qids = set(attempts_df["question_id"].astype(str).unique().tolist())
    subj_cov: Dict[str, Dict[str, Any]] = {}
    for sid, sub in bank_df.groupby("subject_id"):
        tot_s = int(len(sub))
        clr_s = int(sub["question_id"].astype(str).isin(solved_qids).sum())
        subj_cov[str(sid)] = {"cleared": clr_s, "total": tot_s, "pct": round(100.0 * clr_s / max(1, tot_s), 1)}

    return {
        "today_qs": today_qs,
        "daily_target": int(daily_target),
        "streak_days": int(streak),
        "subject_coverage": subj_cov,
    }


def compute_unit_diagnostics(
    attempts_df: pd.DataFrame,
    master_json: Dict[str, Any],
) -> pd.DataFrame:
    brief_map = {b["unit_id"]: b for b in master_json.get("unit_intelligence_briefs", [])}
    units_meta = master_json.get("unit", master_json.get("unit_forecast", {}).get("units", []))

    rows: List[Dict[str, Any]] = []
    for u in units_meta:
        uid = str(u["unit_id"])
        sid = str(u["subject_id"])
        exp_q = float(u.get("mean", u.get("expected_q_reconciled", 0.0)))
        br = brief_map.get(uid, {})
        refs = [r["citation"] for r in br.get("booklet_refs", []) if r.get("citation")]
        bk_str = "; ".join(refs) if refs else "EXTERNAL_PREP"

        sub = attempts_df[attempts_df["unit_id"].fillna("").astype(str) == uid] if not attempts_df.empty else pd.DataFrame()
        if sub.empty:
            att_c, cor_c, wrg_c, skp_c = 0, 0, 0, 0
            acc, att_rate, bleed, avg_sec = 0.0, 0.0, 0.0, 0.0
        else:
            tot_u = int(len(sub))
            cor_c = int((sub["outcome"] == "CORRECT").sum())
            wrg_c = int((sub["outcome"].isin(["WRONG", "BLANK_PENALTY"])).sum())
            skp_c = int((sub["outcome"] == "SKIPPED_E").sum())
            att_c = int((sub["outcome"].isin(["CORRECT", "WRONG"])).sum())
            acc = (float(cor_c) / float(att_c)) if att_c > 0 else 0.0
            att_rate = (100.0 * float(att_c) / float(tot_u)) if tot_u > 0 else 0.0
            bleed = round(float(wrg_c) * NEG_PENALTY, 2)
            avg_sec = round(float(pd.to_numeric(sub["time_spent_sec"], errors="coerce").fillna(0.0).mean()), 1)

        rows.append({
            "unit_id": uid,
            "subject_id": sid,
            "attempted": att_c,
            "correct": cor_c,
            "wrong": wrg_c,
            "skipped_e": skp_c,
            "attempt_rate_pct": round(att_rate, 1),
            "accuracy": round(acc, 4),
            "accuracy_pct": round(acc * 100.0, 1),
            "net_bleed": bleed,
            "avg_sec_per_q": avg_sec,
            "expected_72nd_q": round(exp_q, 2),
            "priority_fix_score": wrg_c,
            "booklet_refs": bk_str,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["priority_fix_score", "net_bleed", "expected_72nd_q"], ascending=[False, False, False]).reset_index(drop=True)
    return df


def compute_confidence_ev_audit(attempts_df: pd.DataFrame) -> pd.DataFrame:
    tiers = ["SURE", "FIFTY_FIFTY", "GUESS", "NONE"]
    rows: List[Dict[str, Any]] = []
    for tag in tiers:
        sub = attempts_df[attempts_df["confidence_tag"].fillna("NONE").astype(str) == tag] if not attempts_df.empty else pd.DataFrame()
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


def compute_pacing_radar(attempts_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Flags Time-Trap units (avg_sec_per_q > 55 and accuracy < 0.50)
    and Rushed Silly Mistakes (time_spent_sec < 12 and outcome == WRONG).
    """
    if attempts_df.empty:
        return {"time_trap_units": pd.DataFrame(), "rushed_mistakes": pd.DataFrame(), "rushed_mistake_count": 0}

    df = attempts_df.copy()
    df["time_spent_sec"] = pd.to_numeric(df["time_spent_sec"], errors="coerce").fillna(0.0)

    trap_rows: List[Dict[str, Any]] = []
    for uid, grp in df[df["unit_id"].fillna("").astype(str) != ""].groupby("unit_id"):
        att = int((grp["outcome"].isin(["CORRECT", "WRONG"])).sum())
        cor = int((grp["outcome"] == "CORRECT").sum())
        acc = (float(cor) / float(att)) if att > 0 else 0.0
        avg_t = float(grp.loc[grp["time_spent_sec"] > 0, "time_spent_sec"].mean()) if (grp["time_spent_sec"] > 0).any() else 0.0
        if avg_t > 55.0 and acc < 0.50 and att > 0:
            trap_rows.append({
                "unit_id": str(uid),
                "attempted": att,
                "accuracy_pct": round(acc * 100.0, 1),
                "avg_sec_per_q": round(avg_t, 1),
            })

    rushed = df[(df["time_spent_sec"] > 0.0) & (df["time_spent_sec"] < 12.0) & (df["outcome"] == "WRONG")].copy()
    return {
        "time_trap_units": pd.DataFrame(trap_rows),
        "rushed_mistakes": rushed,
        "rushed_mistake_count": int(len(rushed)),
    }


def playable_questions(bank: pd.DataFrame) -> pd.DataFrame:
    """Preserve the source bank for audit. Only complete choices enter a test."""
    if bank.empty:
        return bank
    required = ["stem_en", "option_a", "option_b", "option_c", "option_d"]
    usable = bank[required].fillna("").astype(str).apply(lambda col: col.str.strip().ne("")).all(axis=1)
    key = bank["correct_option"].fillna("").str.strip().str.upper()
    fifth = bank["option_e"].fillna("").str.strip()
    real_e = fifth.ne("") & ~fifth.str.lower().str.startswith(("skip", "unattempted"))
    usable &= key.isin(list("ABCD")) | (key.eq("E") & real_e)
    if "garble_quarantined" in bank:
        usable &= ~bank["garble_quarantined"].fillna(False).astype(bool)
    return eligible_questions(bank.loc[usable]).reset_index(drop=True)


def select_questions(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    vault_df: Optional[pd.DataFrame] = None,
    mode: str = "DAILY_SUBJECT_DRILL",
    filters: Optional[Dict[str, Any]] = None,
    n_questions: int = 30,
    unseen_first: bool = True,
    seed: int = 42,
    today: Optional[str] = None,
) -> pd.DataFrame:
    flt = filters or {}
    if bank_df.empty:
        return bank_df.copy()

    m = str(mode).upper().strip()
    rng = np.random.default_rng(seed)
    today_str = today[:10] if today else date.today().isoformat()
    solved_qids = set(attempts_df["question_id"].astype(str).tolist()) if not attempts_df.empty else set()

    bank_df = eligible_questions(bank_df, today_str)
    if bank_df.empty:
        return bank_df.copy()

    if m == "RECONSTRUCTED_MOCK":
        pool = bank_df[~bank_df["is_pre_66th"].astype(bool)].copy()
        pool = pool.drop_duplicates("stem_en")
        return pool.sample(n=min(150, len(pool)), random_state=seed).reset_index(drop=True)

    if m in {"FULL_150_MOCK", "FULL_MOCK"}:
        cyc = str(flt.get("exam_cycle") or "71st")
        sub = bank_df[(bank_df["exam_cycle"].astype(str) == cyc) & (~bank_df["is_pre_66th"].astype(bool))].copy()
        return sub.sort_values("q_num").head(150).reset_index(drop=True)

    if m == "SAME_DAY_TWO_SUBJECT":
        subjs = [str(s) for s in (flt.get("subjects") or []) if s and s != "ALL"]
        if len(subjs) < 2:
            avail = sorted(bank_df["subject_id"].astype(str).unique().tolist())
            for s in avail:
                if s not in subjs:
                    subjs.append(s)
                if len(subjs) >= 2:
                    break
        s_a, s_b = subjs[0], subjs[1] if len(subjs) > 1 else subjs[0]
        n_a = int(n_questions) // 2
        n_b = int(n_questions) - n_a

        def _pick_subj(sid: str, need: int, exclude: set[str]) -> List[str]:
            sp = bank_df[(bank_df["subject_id"].astype(str) == sid) & (~bank_df["question_id"].astype(str).isin(exclude))]
            if not bool(flt.get("include_pre66", False)):
                sp_post = sp[~sp["is_pre_66th"].astype(bool)]
                if len(sp_post) >= need:
                    sp = sp_post
            if sp.empty or need <= 0:
                return []
            if unseen_first and solved_qids:
                u = sp[~sp["question_id"].astype(str).isin(solved_qids)]
                s = sp[sp["question_id"].astype(str).isin(solved_qids)]
                picked: List[str] = []
                if not u.empty:
                    tu = min(need, len(u))
                    picked.extend(u.iloc[rng.choice(len(u), size=tu, replace=False)]["question_id"].astype(str).tolist())
                rem = need - len(picked)
                if rem > 0 and not s.empty:
                    picked.extend(s.iloc[rng.choice(len(s), size=min(rem, len(s)), replace=False)]["question_id"].astype(str).tolist())
                return picked
            return sp.iloc[rng.choice(len(sp), size=min(need, len(sp)), replace=False)]["question_id"].astype(str).tolist()

        picked_a = _pick_subj(s_a, n_a, set())
        picked_b = _pick_subj(s_b, n_b, set(picked_a))
        chosen_qids = picked_a + picked_b
        # Backfill if either subject was short
        short = int(n_questions) - len(chosen_qids)
        if short > 0:
            chosen_qids.extend(_pick_subj(s_b if len(picked_a) < n_a else s_a, short, set(chosen_qids)))

        sub = bank_df[bank_df["question_id"].astype(str).isin(chosen_qids)].copy()
        ord_map = {q: i for i, q in enumerate(chosen_qids)}
        sub["_ord"] = sub["question_id"].astype(str).map(ord_map)
        return sub.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    if m == "CA_PATTERN_LAB":
        return select_ca_pattern_questions(
            bank_df=bank_df,
            attempts_df=attempts_df,
            today=today_str,
            recency=str(flt.get("ca_recency") or "72nd Updated"),
            scope=str(flt.get("ca_scope") or "All CA"),
            ca_units=flt.get("ca_units") or flt.get("units"),
            n_questions=int(n_questions),
            unseen_first=unseen_first,
            seed=seed,
        )

    if m == "DAILY_MIXED_CAPSULE":
        chosen_qids: List[str] = []
        # 1. Up to 25% from due spaced-repetition reviews (oldest due first)
        due_cap = max(0, int(n_questions) // 4)
        if due_cap > 0 and vault_df is not None and not vault_df.empty:
            stages = pd.to_numeric(vault_df["review_stage"], errors="coerce").fillna(0).astype(int)
            due = vault_df[
                (stages < 3)
                & (vault_df["next_review_date"].fillna("").astype(str) <= today_str)
            ].sort_values("next_review_date", ascending=True)
            valid_bank_qids = set(bank_df["question_id"].astype(str).tolist())
            for q in due["question_id"].astype(str).tolist():
                if q in valid_bank_qids and q not in chosen_qids:
                    chosen_qids.append(q)
                if len(chosen_qids) >= due_cap:
                    break

        # 2. Fill remaining slots proportionally to 72nd BPSC subject weights (unseen first)
        rem_slots = max(0, int(n_questions) - len(chosen_qids))
        if rem_slots > 0:
            pool = bank_df[~bank_df["question_id"].astype(str).isin(chosen_qids)].copy()
            quotas: Dict[str, int] = {sid: int(math.floor(w * rem_slots)) for sid, w in SUBJECT_WEIGHTS_72ND.items()}
            leftover = rem_slots - sum(quotas.values())
            for sid, _ in sorted(SUBJECT_WEIGHTS_72ND.items(), key=lambda kv: (kv[1] * rem_slots) - quotas[kv[0]], reverse=True):
                if leftover <= 0:
                    break
                quotas[sid] += 1
                leftover -= 1

            for sid, q_need in quotas.items():
                if q_need <= 0:
                    continue
                s_pool = pool[(pool["subject_id"].astype(str) == sid) & (~pool["question_id"].astype(str).isin(chosen_qids))]
                if s_pool.empty:
                    continue
                if unseen_first and solved_qids:
                    unseen_s = s_pool[~s_pool["question_id"].astype(str).isin(solved_qids)]
                    seen_s = s_pool[s_pool["question_id"].astype(str).isin(solved_qids)]
                    take_u = min(q_need, len(unseen_s))
                    if take_u > 0:
                        idx_u = rng.choice(len(unseen_s), size=take_u, replace=False)
                        chosen_qids.extend(unseen_s.iloc[idx_u]["question_id"].astype(str).tolist())
                    still = q_need - take_u
                    if still > 0 and not seen_s.empty:
                        idx_s = rng.choice(len(seen_s), size=min(still, len(seen_s)), replace=False)
                        chosen_qids.extend(seen_s.iloc[idx_s]["question_id"].astype(str).tolist())
                else:
                    idx_a = rng.choice(len(s_pool), size=min(q_need, len(s_pool)), replace=False)
                    chosen_qids.extend(s_pool.iloc[idx_a]["question_id"].astype(str).tolist())

            # Top up any shortfall from remaining unseen then seen pool
            short = int(n_questions) - len(chosen_qids)
            if short > 0:
                rem_pool = pool[~pool["question_id"].astype(str).isin(chosen_qids)]
                if unseen_first and solved_qids:
                    rem_u = rem_pool[~rem_pool["question_id"].astype(str).isin(solved_qids)]
                    if not rem_u.empty:
                        take_ru = min(short, len(rem_u))
                        chosen_qids.extend(rem_u.iloc[rng.choice(len(rem_u), size=take_ru, replace=False)]["question_id"].astype(str).tolist())
                        short = int(n_questions) - len(chosen_qids)
                if short > 0:
                    rem_pool = pool[~pool["question_id"].astype(str).isin(chosen_qids)]
                    if not rem_pool.empty:
                        chosen_qids.extend(rem_pool.iloc[rng.choice(len(rem_pool), size=min(short, len(rem_pool)), replace=False)]["question_id"].astype(str).tolist())

        sub = bank_df[bank_df["question_id"].astype(str).isin(chosen_qids)].copy()
        ord_map = {q: i for i, q in enumerate(chosen_qids)}
        sub["_ord"] = sub["question_id"].astype(str).map(ord_map)
        return sub.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    if m == "MISTAKE_REDRILL" and flt.get("due_only"):
        if vault_df is None or vault_df.empty:
            return bank_df.iloc[:0]
        stages = pd.to_numeric(vault_df["review_stage"], errors="coerce").fillna(0).astype(int)
        due = vault_df[(stages < 3) & (vault_df["next_review_date"].fillna("").astype(str) <= today_str)]
        ids = due.sort_values("next_review_date")["question_id"].astype(str).drop_duplicates()
        dedup_bank = bank_df.drop_duplicates(subset=["question_id"])
        return dedup_bank.set_index("question_id").reindex(ids).dropna(subset=["stem_en"]).head(n_questions).reset_index()

    if m == "MISTAKE_REDRILL":
        due_qids: List[str] = []
        if vault_df is not None and not vault_df.empty:
            stages = pd.to_numeric(vault_df["review_stage"], errors="coerce").fillna(0).astype(int)
            bookmarked = vault_df["bookmarked"].fillna(False).astype(bool)
            due = vault_df[
                (stages < 3)
                & (
                    (vault_df["next_review_date"].fillna("").astype(str) <= today_str)
                    | bookmarked
                )
            ]
            due_qids.extend(due["question_id"].astype(str).tolist())
        if not attempts_df.empty:
            att_s = attempts_df.sort_values("created_at")
            latest = att_s.drop_duplicates(subset=["question_id"], keep="last")
            bad = latest[latest["outcome"].isin(["WRONG", "BLANK_PENALTY"])]["question_id"].astype(str).tolist()
            for q in bad:
                if q not in due_qids:
                    due_qids.append(q)
        if not due_qids:
            return bank_df.iloc[0:0].copy()
        sub = bank_df[bank_df["question_id"].astype(str).isin(due_qids)].copy()
        ord_map = {q: i for i, q in enumerate(due_qids)}
        sub["_ord"] = sub["question_id"].astype(str).map(ord_map)
        return sub.sort_values("_ord").drop(columns=["_ord"]).head(n_questions).reset_index(drop=True)

    if m in {"WEAK_UNIT_SNIPER", "WEAK_UNIT_DRILL"}:
        sub = bank_df[~bank_df["is_pre_66th"].astype(bool)].copy()
        if sub.empty:
            sub = bank_df.copy()
        unit_bleed: Dict[str, float] = {}
        unit_acc: Dict[str, float] = {}
        if not attempts_df.empty:
            for uid, grp in attempts_df.groupby("unit_id"):
                wrg = int((grp["outcome"].isin(["WRONG", "BLANK_PENALTY"])).sum())
                cor = int((grp["outcome"] == "CORRECT").sum())
                att = int((grp["outcome"].isin(["CORRECT", "WRONG"])).sum())
                unit_bleed[str(uid)] = float(wrg) * NEG_PENALTY
                if att > 0:
                    unit_acc[str(uid)] = float(cor) / float(att)
        weights = np.array([
            1.5 + 3.0 * unit_bleed.get(str(uid), 0.0) + (2.0 * (1.0 - unit_acc[str(uid)]) if str(uid) in unit_acc else 1.0)
            for uid in sub["unit_id"]
        ], dtype=float)
        if unseen_first:
            weights = np.where(sub["question_id"].astype(str).isin(solved_qids), weights * 0.2, weights * 2.0)
        probs = weights / max(1e-12, float(np.sum(weights)))
        k = min(int(n_questions), len(sub))
        chosen = rng.choice(len(sub), size=k, replace=False, p=probs)
        return sub.iloc[chosen].reset_index(drop=True)

    # DAILY_SUBJECT_DRILL, TOPIC_PRACTICE, or DISTRACTOR_WATCHLIST
    sub = bank_df.copy()
    if m == "DISTRACTOR_WATCHLIST" and "is_distractor_watchlist" in sub.columns:
        sub = sub[sub["is_distractor_watchlist"].astype(bool)]
    elif not bool(flt.get("include_pre66", False)):
        sub = sub[~sub["is_pre_66th"].astype(bool)]

    subj_flt = flt.get("subjects") or ([flt["subject_id"]] if flt.get("subject_id") and flt["subject_id"] != "ALL" else [])
    subj_flt = [s for s in subj_flt if s and s != "ALL"]
    if subj_flt:
        sub = sub[sub["subject_id"].astype(str).isin(subj_flt)]

    if flt.get("branches"):
        from core.branches import branch_labels
        sub = sub[branch_labels(sub).isin(flt["branches"])]

    unit_flt = flt.get("units") or ([flt["unit_id"]] if flt.get("unit_id") and flt["unit_id"] != "ALL" else [])
    unit_flt = [u for u in unit_flt if u and u != "ALL"]
    if unit_flt:
        sub = sub[sub["unit_id"].astype(str).isin(unit_flt)]

    subtopic_flt = flt.get("subtopics") or ([flt["subtopic_id"]] if flt.get("subtopic_id") and flt["subtopic_id"] != "ALL" else [])
    subtopic_flt = [s for s in subtopic_flt if s and s != "ALL"]
    if subtopic_flt and "subtopic_id" in sub.columns:
        sub = sub[sub["subtopic_id"].astype(str).isin(subtopic_flt)]

    if flt.get("exam_cycle") and flt["exam_cycle"] != "ALL":
        sub = sub[sub["exam_cycle"].astype(str) == str(flt["exam_cycle"])]
    if bool(flt.get("bihar_only", False)):
        sub = sub[sub["is_bihar_context"].astype(bool)]

    if sub.empty:
        return sub

    if unseen_first and solved_qids:
        unseen_sub = sub[~sub["question_id"].astype(str).isin(solved_qids)]
        if len(unseen_sub) >= int(n_questions):
            sub = unseen_sub
        elif not unseen_sub.empty:
            seen_sub = sub[sub["question_id"].astype(str).isin(solved_qids)]
            need = int(n_questions) - len(unseen_sub)
            extra = seen_sub.iloc[rng.choice(len(seen_sub), size=min(need, len(seen_sub)), replace=False)]
            return pd.concat([unseen_sub.iloc[rng.permutation(len(unseen_sub))], extra], ignore_index=True)

    k = min(int(n_questions), len(sub))
    chosen = rng.choice(len(sub), size=k, replace=False)
    return sub.iloc[chosen].reset_index(drop=True)


def fresh_ca_mask(frame: pd.DataFrame, today=None) -> pd.Series:
    """Require a dated event, recent editorial check and an approved publisher."""
    now = pd.Timestamp(today or date.today()).normalize()

    def field(name, default=""):
        return frame.get(name, pd.Series(default, index=frame.index)).fillna(default)

    def day(name):
        raw = field(name).astype(str).str.strip()
        raw = raw.where(~raw.str.fullmatch(r"\d{4}-\d{2}"), raw + "-01")
        return pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")

    event, checked = day("ca_event_date"), day("verified_as_of")
    trusted = field("ca_source_url").astype(str).str.match(
        r"https://(?:www\.)?(?:pib\.gov\.in|isro\.gov\.in|asean\.org|rbi\.org\.in|(?:beta)?state\.bihar\.gov\.in|mospi\.gov\.in)/[^/]+"
    )
    return (field("subject_id").eq("CURRENT_AFFAIRS")
            & field("is_active_practice", True).eq(True)
            & field("wp43_quarantined", False).eq(False)
            & field("is_72nd_ca_counterpart", False).eq(True)
            & trusted & event.between(now - pd.Timedelta(days=365), checked)
            & checked.between(now - pd.Timedelta(days=90), now))


def eligible_questions(bank, today=None):
    """Apply retirement and expiry to all draws, including mocks and revision."""
    if bank.empty:
        return bank
    keep = pd.Series(True, index=bank.index)
    if "question_id" in bank:
        keep &= ~bank["question_id"].isin(held_question_ids())
    for field in ("wp43_quarantined", "garble_quarantined"):
        if field in bank:
            keep &= ~bank[field].eq(True)
    if "is_active_practice" in bank:
        keep &= ~bank["is_active_practice"].eq(False)
    if "subject_id" in bank:
        ca = bank["subject_id"].eq("CURRENT_AFFAIRS")
        if "is_72nd_ca_counterpart" in bank:
            ca |= bank["is_72nd_ca_counterpart"].eq(True)
        if ca.any():
            keep.loc[ca] &= fresh_ca_mask(bank.loc[ca], today)
    return bank.loc[keep]


def select_ca_pattern_questions(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    recency: str = "72nd Updated",
    scope: str = "All CA",
    ca_units: Optional[List[str]] = None,
    n_questions: int = 15,
    unseen_first: bool = True,
    seed: int = 42,
    today: Optional[str] = None,
) -> pd.DataFrame:
    """
    Legacy recency settings also use the current verified pool.
    """
    if bank_df.empty:
        return bank_df.copy()

    sub = bank_df[bank_df["subject_id"].astype(str) == "CURRENT_AFFAIRS"].copy()
    if sub.empty:
        return sub

    sub["_cyc_num"] = sub["exam_cycle"].map(_cycle_num)
    if "is_72nd_ca_counterpart" in sub.columns:
        sub["_is_72_cp"] = sub["is_72nd_ca_counterpart"].astype(bool).astype(int)
    else:
        sub["_is_72_cp"] = 0

    sub = sub[fresh_ca_mask(sub, today)]

    sc_low = str(scope).lower()
    if "bihar" in sc_low:
        sub = sub[sub["is_bihar_context"].astype(bool)]
    elif "national" in sc_low:
        sub = sub[~sub["is_bihar_context"].astype(bool)]

    unit_flt = [u for u in (ca_units or []) if u and u != "ALL"]
    if unit_flt:
        sub = sub[sub["unit_id"].astype(str).isin(unit_flt)]

    if sub.empty:
        return sub.drop(columns=["_cyc_num", "_is_72_cp"], errors="ignore")

    solved_qids = set(attempts_df["question_id"].astype(str).tolist()) if attempts_df is not None and not attempts_df.empty else set()
    sub["_is_seen"] = sub["question_id"].astype(str).isin(solved_qids).astype(int) if unseen_first else 0
    rng = np.random.default_rng(seed)
    sub["_tie"] = rng.random(len(sub))

    sub = sub.sort_values(
        ["_is_seen", "_is_72_cp", "_cyc_num", "q_num", "_tie"],
        ascending=[True, False, False, True, True],
    )
    return sub.drop(columns=["_cyc_num", "_is_72_cp", "_is_seen", "_tie"], errors="ignore").head(int(n_questions)).reset_index(drop=True)


def select_adaptive_questions(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    mode: str,
    filters: Optional[Dict[str, Any]] = None,
    n_questions: int = 25,
    seed: int = 42,
) -> pd.DataFrame:
    """Backward-compatible wrapper around select_questions."""
    return select_questions(
        bank_df=bank_df,
        attempts_df=attempts_df,
        vault_df=None,
        mode=mode,
        filters=filters,
        n_questions=n_questions,
        unseen_first=False,
        seed=seed,
    )
