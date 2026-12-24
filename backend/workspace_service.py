"""
backend/workspace_service.py
Fast, cached workspace data & session orchestration layer for the Next.js + FastAPI app.
Zero LLM imports (passes test_zero_llm_enforcement.py).
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.diagnostics import (
    compute_guessing_ev_report,
    compute_pacing_and_fatigue,
    compute_shrunk_mastery,
    rank_subtopic_focus,
    rank_unit_focus,
)
from backend.learning_focus import (
    assessment_bank,
    check_priorities,
    drill_ids as focus_drill_ids,
    inventory,
    item_evidence,
    rank_topics,
    summarize as summarize_focus,
)
from core.branches import branch_labels
from core.event_registry import events as load_ca_events
from core.practice.analytics import (
    activity_streak,
    compute_daily_routine_plan,
    compute_optimal_daily_target,
    compute_score_summary,
    compute_streak_and_coverage,
    compute_today_split_progress,
    eligible_questions,
    fresh_ca_mask,
    playable_questions,
    select_questions,
)
from core.practice.attempt_store import (
    NEG_PENALTY,
    AttemptStore,
    _default_ledger_path,
    is_substantive_option_e,
    score_response,
)
from core.practice.question_bank import (
    load_bank_quality_summary,
    load_qb_facts,
    load_qb_practice_bank,
    load_question_bank,
)
from core.practice.random_sampler import (
    apply_option_order,
    fresh_session_seed,
    maybe_shuffle_options,
    proportional_subject_strata,
    sample_session_questions,
)
from core.priorities import build_priorities
from core.unit_priority import rank_units
from core.forecast_snapshot import load_snapshot
from core.study_plan import plan as build_study_plan
from backend.labels import booklet_label, cycle_label, subject_label, unit_label

ROOT = Path(__file__).resolve().parent.parent
_LOCK = threading.Lock()
_STORE_CACHE: Optional[AttemptStore] = None
_STORE_CACHE_PERSONAL_DIR: Optional[str] = None


def _has_gemini_api_key() -> bool:
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return True
    try:
        import tomllib

        sec_p = ROOT / ".streamlit" / "secrets.toml"
        if sec_p.is_file():
            data = tomllib.loads(sec_p.read_text(encoding="utf-8"))
            if str(data.get("GEMINI_API_KEY", "") or "").strip():
                return True
    except Exception:
        pass
    return False


@lru_cache(maxsize=1)
def _original_pyq_bank() -> pd.DataFrame:
    return playable_questions(load_question_bank(ROOT)).reset_index(drop=True)


@lru_cache(maxsize=1)
def _original_qb_bank() -> pd.DataFrame:
    return load_qb_practice_bank(ROOT).reset_index(drop=True)


# Keep damaged source scans accessible by ID for old attempts and saved drafts.
# Do not assign them to new tests until the original source is reconciled.
REVIEW_REQUIRED = {
    "QB_ET-5423",  # Bihar PDF flags all four as participants, leaving no valid answer
    "70th_reexam_Q147", "EDU_EDU_INDIAN_GEOGRAPHY_60-62nd_Q104",  # unrelated or truncated options
    "QB_ET-1411", "QB_ET-1529", "QB_ET-2032", "QB_ET-2512",  # missing list cells
    "QB_ET-5508", "QB_ET-2826",  # unreadable or out-of-range codes
    "QB_ET-6003", "QB_ET-6660",  # duplicate statement numbers
}


def _reviewed(bank):
    return bank.loc[~bank.question_id.isin(REVIEW_REQUIRED)].reset_index(drop=True)


@lru_cache(maxsize=1)
def get_pyq_bank() -> pd.DataFrame:
    return _reviewed(_original_pyq_bank())


@lru_cache(maxsize=1)
def get_qb_bank() -> pd.DataFrame:
    return _reviewed(_original_qb_bank())


@lru_cache(maxsize=1)
def get_qb_facts() -> pd.DataFrame:
    return load_qb_facts(ROOT)


@lru_cache(maxsize=1)
def get_master_priorities() -> Dict[str, Any]:
    res = build_priorities(ROOT)
    res["paper_model"] = load_snapshot(ROOT, res)
    rank_units(res)
    # Retain separate sittings for coverage checks, without exposing raw question text.
    rolls = {paper: {} for paper in res["papers"]}
    for row in res.pop("trace", []):
        if row["status"] in ("curated", "corpus_only"):
            counts = rolls[row["question_id"].rsplit("_Q", 1)[0]]
            uid = row["unit_id"]
            counts[uid] = counts.get(uid, 0) + 1
    res["unit_rolls"] = rolls
    return res


@lru_cache(maxsize=1)
def _correction_sources() -> Dict[str, str]:
    path = ROOT / "data" / "registry" / "correction_history.jsonl"
    if not path.exists():
        return {}
    out: Dict[str, str] = {}
    for line in path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            out[str(item["question_id"])] = str(item.get("source") or "")
        except Exception:
            continue
    return out


def get_store(force_reload: bool = False) -> AttemptStore:
    global _STORE_CACHE, _STORE_CACHE_PERSONAL_DIR
    cur_personal_dir = os.environ.get("EXAMFORGE_PERSONAL_DIR", "").strip()
    with _LOCK:
        if _STORE_CACHE is not None and _STORE_CACHE_PERSONAL_DIR is not None and cur_personal_dir and cur_personal_dir != _STORE_CACHE_PERSONAL_DIR:
            _STORE_CACHE = None
        if _STORE_CACHE is None:
            ledger_path = _default_ledger_path() if (cur_personal_dir or os.environ.get("VERCEL")) else (ROOT / "data" / "personal" / "pyq_ledger.json")
            _STORE_CACHE = AttemptStore(json_path=ledger_path)
            _STORE_CACHE_PERSONAL_DIR = cur_personal_dir or None
        elif force_reload:
            _STORE_CACHE.reload()
        else:
            if not _STORE_CACHE.is_postgres:
                _STORE_CACHE.maybe_recover_postgres()
            if _STORE_CACHE.is_postgres:
                if (time.monotonic() - getattr(_STORE_CACHE, "_pg_last_sync_mono", 0.0)) > 2.0:
                    _STORE_CACHE.refresh_postgres()
        return _STORE_CACHE


def clear_runtime_caches() -> None:
    global _STORE_CACHE, _STORE_CACHE_PERSONAL_DIR
    with _LOCK:
        _STORE_CACHE = None
        _STORE_CACHE_PERSONAL_DIR = None
    get_pyq_bank.cache_clear()
    get_qb_bank.cache_clear()
    get_qb_facts.cache_clear()
    get_master_priorities.cache_clear()
    _practice_filters_for_day.cache_clear()


def _serialize_question(row: Dict[str, Any]) -> Dict[str, Any]:
    options: Dict[str, str] = {}
    for letter in ("A", "B", "C", "D", "E"):
        val = str(row.get(f"option_{letter.lower()}") or "").strip()
        if letter == "E" and not is_substantive_option_e(val):
            continue
        if val:
            options[letter] = val

    options_hi: Dict[str, str] = {}
    for letter in ("A", "B", "C", "D", "E"):
        val_hi = str(row.get(f"option_{letter.lower()}_hi") or "").strip()
        if val_hi:
            options_hi[letter] = val_hi

    structured: Optional[Dict[str, Any]] = None
    raw_struct = row.get("explanation_structured_json")
    if isinstance(raw_struct, str) and raw_struct.strip() not in ("", "nan", "None", "{}"):
        try:
            parsed = json.loads(raw_struct)
            if isinstance(parsed, dict) and str(parsed.get("core_answer") or "").strip():
                structured = parsed
        except Exception:
            structured = None
    elif isinstance(raw_struct, dict) and str(raw_struct.get("core_answer") or "").strip():
        structured = raw_struct

    qid = str(row.get("question_id", ""))
    src_url = str(row.get("ca_source_url") or "").strip() or _correction_sources().get(qid, "")
    b_ref = str(row.get("booklet_refs") or "").strip()

    raw_cycles = row.get("repeat_cycles")
    if isinstance(raw_cycles, (list, tuple)):
        repeat_cycles = ", ".join(str(c).strip() for c in raw_cycles if str(c).strip())
    else:
        repeat_cycles = str(raw_cycles or "").strip()

    try:
        rep_cnt = int(row.get("repeat_cycle_count") or 0)
    except (TypeError, ValueError):
        rep_cnt = 0

    expl_text = str(row.get("explanation_text", "") or "")
    expl_src = str(row.get("explanation_source") or "").strip()
    if not expl_src:
        if structured is not None:
            expl_src = "structured_wp43"
        elif expl_text.strip():
            expl_src = "qb_inline" if qid.startswith("QB_") else "eduteria"
        else:
            expl_src = "none"
    raw_verified = row.get("has_verified_explanation")
    if raw_verified is None or raw_verified == "":
        has_verified = expl_src != "none" and (structured is not None or bool(expl_text.strip()))
    else:
        has_verified = bool(raw_verified)

    return {
        "question_id": qid,
        "exam_cycle": str(row.get("exam_cycle", "")),
        "cycle_label": (str(row["exam_cycle"]) if qid.startswith(("PLAN_CA_", "PLAN_X_")) else cycle_label(row.get("exam_cycle", ""))),
        "q_num": str(row.get("q_num", "")),
        "subject_id": str(row.get("subject_id", "")),
        "subject_name": subject_label(row.get("subject_id", ""), get_master_priorities()),
        "unit_id": str(row.get("unit_id", "")),
        "unit_name": unit_label(row.get("unit_id", "")),
        "subtopic_id": str(row.get("subtopic_id", "")),
        "stem_en": str(row.get("stem_en", "")),
        "stem_hi": str(row.get("stem_hi", "")),
        "options": options,
        "options_hi": options_hi,
        "option_order": str(row.get("option_order") or "".join(options.keys())),
        "option_e_substantive": is_substantive_option_e(row.get("option_e")),
        "correct_option": str(row.get("correct_option", "")).strip().upper(),
        "explanation_text": expl_text,
        "explanation_structured": structured,
        "explanation_source": expl_src,
        "has_verified_explanation": has_verified,
        "distractor_explanation": str(row.get("distractor_explanation") or ""),
        "key_takeaway": str(row.get("key_takeaway") or ""),
        "booklet_refs": b_ref,
        "booklet_label": booklet_label(b_ref) if b_ref else "",
        "booklet_keys": str(row.get("booklet_keys") or ""),
        "ca_source_url": src_url,
        "ca_event_date": str(row.get("ca_event_date") or ""),
        "verified_as_of": str(row.get("verified_as_of") or ""),
        "is_72nd_ca_counterpart": bool(row.get("is_72nd_ca_counterpart", False)),
        "question_format": str(row.get("question_format") or ""),
        "repeat_cycle_count": rep_cnt,
        "repeat_cycles": repeat_cycles,
        "wp40_verified_status": str(row.get("wp40_verified_status") or ""),
        "difficulty": str(row.get("difficulty", "")),
    }


def _find_questions_by_ids(qids: List[str]) -> pd.DataFrame:
    pyq = _original_pyq_bank()
    qb = _original_qb_bank()
    parts = [df[df["question_id"].astype(str).isin(qids)] for df in (pyq, qb) if not df.empty]
    if any(q.startswith("PLAN_X_") for q in qids):
        from backend.plan_pool import extras
        extra = extras()
        parts.append(extra[extra.question_id.isin(qids)])
    if any(q.startswith("PLAN_CA_") for q in qids):
        from backend.routine import ca_bank
        ca = ca_bank()
        parts.append(ca[ca.question_id.isin(qids)])
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts, ignore_index=True).drop_duplicates("question_id")
    order = {q: i for i, q in enumerate(qids)}
    combined = combined.astype(object).fillna("")
    combined["_ord"] = combined["question_id"].map(lambda x: order.get(str(x), 10**9))
    return combined.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


def _today_subject_pair(bank_df: pd.DataFrame, store: AttemptStore) -> List[str]:
    subjects = sorted(bank_df["subject_id"].dropna().astype(str).unique().tolist()) if not bank_df.empty else []
    saved = [s for s in store.get_setting("today_subjects", "HISTORY,POLITY").split(",") if s in subjects]
    if len(saved) >= 2:
        return saved[:2]
    if {"HISTORY", "POLITY"}.issubset(subjects):
        return ["HISTORY", "POLITY"]
    return subjects[:2]


def _trend_payload(attempts_df: pd.DataFrame, master: Dict[str, Any]) -> Dict[str, Any]:
    if attempts_df.empty or "outcome" not in attempts_df.columns:
        return {"accuracy_daily": [], "subject_scores": [], "pace_sessions": []}
    picks = attempts_df[attempts_df["outcome"].isin(["CORRECT", "WRONG"])].copy()
    if picks.empty:
        return {"accuracy_daily": [], "subject_scores": [], "pace_sessions": []}
    picks["day"] = picks["created_at"].astype(str).str[:10]
    picks["hit"] = picks["outcome"].eq("CORRECT")

    daily = picks.groupby("day")["hit"].agg(["mean", "size"]).tail(30)
    accuracy_daily = [
        {"day": str(d), "accuracy_pct": round(float(r["mean"]) * 100, 1), "count": int(r["size"])}
        for d, r in daily.iterrows()
    ]

    scores = picks.groupby("subject_id")["hit"].agg(["mean", "size"]).sort_values("mean")
    subject_scores = [
        {
            "subject_id": str(sid),
            "subject_name": subject_label(sid, master),
            "accuracy_pct": round(float(r["mean"]) * 100, 1),
            "count": int(r["size"]),
        }
        for sid, r in scores.iterrows()
    ]

    picks["time_spent_sec"] = pd.to_numeric(picks["time_spent_sec"], errors="coerce").fillna(0)
    timed_picks = picks[picks["time_spent_sec"] > 0]
    pace_sessions = []
    if not timed_picks.empty:
        pace = timed_picks.groupby("session_id").agg(
            seconds=("time_spent_sec", "mean"),
            accuracy=("hit", "mean"),
            answers=("hit", "size"),
        )
        pace_sessions = [
            {
                "session_id": str(sid),
                "seconds": round(float(r["seconds"]), 1),
                "accuracy_pct": round(float(r["accuracy"]) * 100, 1),
                "answers": int(r["answers"]),
            }
            for sid, r in pace.iterrows()
        ]

    return {
        "accuracy_daily": accuracy_daily,
        "subject_scores": subject_scores,
        "pace_sessions": pace_sessions,
    }


def get_workspace_overview() -> Dict[str, Any]:
    store = get_store()
    bank_df = get_pyq_bank()
    qb_df = get_qb_bank()
    attempts_df = store.load_attempts_df()
    sessions_df = store.load_sessions_df()
    vault_df = store.load_vault_df()
    master = get_master_priorities()

    today = date.today()
    today_iso = today.isoformat()
    raw_target = store.get_setting("daily_q_target", "") or store.get_setting("daily_target", "")
    opt = compute_optimal_daily_target(bank_df, attempts_df, vault_df)
    daily_target = int(raw_target) if raw_target.isdigit() else opt["recommended_daily_qs"]

    exam_date_str = str((master or {}).get("target_exam", {}).get("exam_date", ""))[:10]
    if not exam_date_str:
        exam_date_str = store.get_setting("exam_date", "2027-01-17") or "2027-01-17"
    try:
        days_left = (date.fromisoformat(exam_date_str) - today).days
    except ValueError:
        days_left = 30

    start_day = pd.Timestamp(today) - pd.Timedelta(days=83)
    idx = pd.date_range(start_day, pd.Timestamp(today), freq="D")
    counts = pd.Series(0, index=idx)
    if not attempts_df.empty and "created_at" in attempts_df.columns:
        dt_series = pd.to_datetime(attempts_df["created_at"], errors="coerce", utc=True)
        local_days = dt_series.dropna().dt.tz_convert("Asia/Kolkata").dt.normalize().dt.tz_localize(None)
        vc = local_days.value_counts()
        for day_ts, cnt in vc.items():
            if day_ts in counts.index:
                counts.loc[day_ts] = int(cnt)

    streak = 0
    if not attempts_df.empty and "created_at" in attempts_df.columns:
        streak = int(activity_streak(attempts_df["created_at"].astype(str).str[:10], today))

    due_df = select_questions(
        bank_df, attempts_df, vault_df, mode="MISTAKE_REDRILL", filters={"due_only": True}, n_questions=len(bank_df)
    )
    due_count = int(len(due_df))
    bookmark_count = int(vault_df["bookmarked"].astype(bool).sum()) if not vault_df.empty else 0

    summary = compute_score_summary(attempts_df)
    plan_info = compute_daily_routine_plan(today=today_iso, exam_date=date.fromisoformat(exam_date_str) if days_left is not None else date(2027, 1, 17), optimal_daily_qs=daily_target)
    split = compute_today_split_progress(sessions_df, attempts_df)
    pair = _today_subject_pair(bank_df, store)
    draft = store.load_draft_session()
    if draft:
        draft["question_ids"] = [q["question_id"] for q in draft["questions"]]
        draft["current_index"] = draft.get("q_idx", 0)

    mocks = sessions_df[sessions_df["mode"].isin(["FULL_150_MOCK", "FULL_MOCK"])] if not sessions_df.empty else pd.DataFrame()
    reconstructed = sessions_df[sessions_df["mode"].eq("RECONSTRUCTED_MOCK")] if not sessions_df.empty else pd.DataFrame()
    past_mock_avg = round(float(mocks.tail(5)["scaled_150_score"].mean()), 1) if len(mocks) else None
    past_mock_best = round(float(mocks["scaled_150_score"].max()), 1) if len(mocks) else None
    recon_best = round(float(reconstructed["scaled_150_score"].max()), 1) if len(reconstructed) else None

    recent_sessions = []
    if not sessions_df.empty:
        for row in sessions_df.sort_values("completed_at", ascending=False).head(4).to_dict("records"):
            recent_sessions.append({
                "session_id": str(row.get("session_id", "")),
                "mode": str(row.get("mode", "")),
                "mode_label": str(row.get("mode", "")).replace("_", " ").title().replace("Ca ", "CA "),
                "date": str(row.get("completed_at", ""))[:10],
                "correct": int(row.get("correct", 0) or 0),
                "total_questions": int(row.get("total_questions", 0) or 0),
            })

    briefs = {b["unit_id"]: b for b in (master.get("unit_intelligence_briefs") or [])} if isinstance(master, dict) else {}
    where_to_focus = []
    if not attempts_df.empty and not bank_df.empty:
        misses = attempts_df[attempts_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])]
        if not misses.empty:
            valid_misses = misses[misses["unit_id"].isin(bank_df["unit_id"])]
            for uid, n in valid_misses["unit_id"].value_counts().head(3).items():
                where_to_focus.append({
                    "unit_id": str(uid),
                    "unit_name": unit_label(uid, briefs),
                    "missed": int(n),
                })

    seen_in_bank = int(len(set(attempts_df["question_id"]).intersection(set(bank_df["question_id"])))) if not attempts_df.empty and not bank_df.empty else 0
    fresh_ca_count = int(fresh_ca_mask(bank_df).sum()) if not bank_df.empty else 0

    return {
        "today": today_iso,
        "today_pretty": f"{today:%A, %d %B}",
        "exam_date": exam_date_str,
        "exam_date_pretty": f"{date.fromisoformat(exam_date_str):%d %b %Y}",
        "days_left": days_left,
        "display_name": store.get_setting("display_name", "").strip(),
        "daily_target": daily_target,
        "today_count": int(split["total_done"]),
        "week_count": int(counts.tail(7).sum()),
        "active_days_7d": int(counts.tail(7).gt(0).sum()),
        "best_day_84d": int(counts.max()),
        "streak_days": streak,
        "pyq_bank_size": int(len(bank_df)),
        "qb_bank_size": int(len(qb_df)),
        "seen_pyq_count": seen_in_bank,
        "fresh_ca_count": fresh_ca_count,
        "due_revision_count": due_count,
        "bookmark_count": bookmark_count,
        "total_attempts": int(len(attempts_df)),
        "total_sessions": int(len(sessions_df)),
        "today_subjects": [
            {"id": s, "label": subject_label(s, master)} for s in pair
        ],
        "split": split,
        "summary": summary,
        "routine_plan": plan_info,
        "mocks": {
            "past_count": int(len(mocks)),
            "past_avg_last5": past_mock_avg,
            "past_best": past_mock_best,
            "reconstructed_count": int(len(reconstructed)),
            "reconstructed_best": recon_best,
        },
        "recent_sessions": recent_sessions,
        "where_to_focus": where_to_focus,
        "trends": _trend_payload(attempts_df, master),
        "backend_mode": store.backend_label,
        "save_status": store.save_status(),
        "active_draft": draft,
        "activity_7d": [
            {"date": d.strftime("%Y-%m-%d"), "label": d.strftime("%a"), "date_short": d.strftime("%d %b"), "count": int(v)}
            for d, v in counts.tail(7).items()
        ],
        "activity_84d": [
            {"date": d.strftime("%Y-%m-%d"), "date_short": d.strftime("%d %b"), "count": int(v)}
            for d, v in counts.items()
        ],
    }


def search_questions(query: str, source: str = "PYQs and QB") -> Dict[str, Any]:
    q = (query or "").strip()
    if len(q) < 2:
        return {"total_matches": 0, "results": []}
    needle = q.casefold()
    pyq = get_pyq_bank()
    qb = get_qb_bank()
    banks = []
    if source != "QB" and not pyq.empty:
        banks.append(pyq)
    if source != "PYQs" and not qb.empty:
        banks.append(qb)

    exact, partial = [], []
    seen = set()
    for bank in banks:
        ids = bank["question_id"].astype(str).str.casefold()
        mask = ids.str.contains(needle, regex=False)
        for field in ("stem_en", "stem_hi", "option_a", "option_b", "option_c", "option_d", "option_e"):
            if field in bank.columns:
                mask |= bank[field].astype("string").str.casefold().str.contains(needle, regex=False, na=False)
        for index in mask.to_numpy(dtype=bool).nonzero()[0]:
            uid = ids.iat[index]
            if uid not in seen:
                seen.add(uid)
                bucket = exact if uid == needle else partial
                if len(bucket) < 50:
                    bucket.append(bank.iloc[index].to_dict())

    matches = (exact + partial)[:50]
    return {
        "total_matches": len(seen),
        "results": [_serialize_question(r) for r in matches],
    }


def _pool_counts(bank: pd.DataFrame, facet: str) -> list:
    """One row per filter combination. Keep question text and personal history out."""
    if bank.empty:
        return []
    keys = ["subject_id", "_branch", "unit_id", "_facet"]
    groups = bank.assign(
        _branch=branch_labels(bank),
        _facet=bank[facet].astype(str) if facet in bank else "",
        _watch=bank["is_distractor_watchlist"].astype(bool) if "is_distractor_watchlist" in bank else False,
    ).groupby(keys, sort=False, dropna=False)["_watch"].agg(["size", "sum"])
    return [[*map(str, key), int(size), int(watch)] for key, size, watch in groups.itertuples(name=None)]


def get_practice_filters() -> Dict[str, Any]:
    return _practice_filters_for_day(date.today())


@lru_cache(maxsize=1)
def _practice_filters_for_day(day: date) -> Dict[str, Any]:
    # Expiring current affairs change daily. Nothing here depends on the ledger.
    pyq = eligible_questions(get_pyq_bank(), day.isoformat())
    qb = get_qb_bank()
    master = get_master_priorities()
    briefs = {b["unit_id"]: b for b in (master.get("unit_intelligence_briefs") or [])}

    pyq_subjects = sorted(
        [{"id": s, "label": subject_label(s, master), "count": int((pyq["subject_id"] == s).sum())}
         for s in pyq["subject_id"].dropna().unique() if str(s).strip()],
        key=lambda x: x["label"],
    )
    pyq_units_by_subj: Dict[str, List[Dict[str, Any]]] = {}
    pyq_branches_by_subj: Dict[str, List[str]] = {}
    if not pyq.empty:
        b_series = branch_labels(pyq)
        pyq_with_b = pyq.assign(_branch=b_series)
        for sid, grp in pyq_with_b.groupby("subject_id"):
            pyq_units_by_subj[str(sid)] = [
                {"id": str(uid), "label": unit_label(uid, briefs), "count": int(cnt)}
                for uid, cnt in grp["unit_id"].value_counts().items()
                if str(uid).strip()
            ]
            brs = sorted(b for b in grp["_branch"].unique() if b and b != "Unclassified")
            if len(brs) > 1:
                pyq_branches_by_subj[str(sid)] = brs

    cycles = []
    if not pyq.empty and "exam_cycle" in pyq.columns:
        non_pre = pyq[~pyq["is_pre_66th"].astype(bool) & ~pyq["is_72nd_ca_counterpart"].astype(bool)]
        for cyc in sorted(non_pre["exam_cycle"].dropna().unique(), reverse=True):
            cnt = int((non_pre["exam_cycle"] == cyc).sum())
            cycles.append({"cycle": str(cyc), "label": cycle_label(cyc), "count": cnt})

    qb_subjects = []
    qb_units_by_subj: Dict[str, List[Dict[str, Any]]] = {}
    qb_branches_by_subj: Dict[str, List[str]] = {}
    qb_difficulties: List[str] = []
    if not qb.empty:
        qb_subjects = sorted(
            [{"id": s, "label": subject_label(s, master), "count": int((qb["subject_id"] == s).sum())}
             for s in qb["subject_id"].dropna().unique() if str(s).strip()],
            key=lambda x: x["label"],
        )
        qb_with_b = qb.assign(_branch=branch_labels(qb))
        for sid, grp in qb_with_b.groupby("subject_id"):
            qb_units_by_subj[str(sid)] = [
                {"id": str(uid), "label": unit_label(uid, briefs), "count": int(cnt)}
                for uid, cnt in grp["unit_id"].value_counts().items()
                if str(uid).strip()
            ]
            brs = sorted(b for b in grp["_branch"].unique() if b and b != "Unclassified")
            if len(brs) > 1:
                qb_branches_by_subj[str(sid)] = brs
        if "difficulty" in qb.columns:
            qb_difficulties = sorted([str(d) for d in qb["difficulty"].dropna().unique() if str(d).strip()])

    # CA pools for 72nd Updated vs Bihar CA
    ca_sources = {}
    ca_all_pool = select_questions(
        pyq, pd.DataFrame(), mode="CA_PATTERN_LAB",
        filters={"ca_recency": "72nd Updated", "ca_scope": "All CA"}, n_questions=len(pyq),
    )
    for scope_lbl in ("72nd Updated", "Bihar CA"):
        ca_pool = ca_all_pool
        if scope_lbl == "Bihar CA" and not ca_pool.empty:
            ca_pool = ca_pool[ca_pool["is_bihar_context"].astype(bool)]
        pool_units = set(ca_pool["unit_id"].astype(str)) if not ca_pool.empty else set()
        ordered = [u["unit_id"] for u in master.get("unit", []) if u["subject_id"] == "CURRENT_AFFAIRS"]
        avail = [u for u in ordered if u in pool_units] + sorted(pool_units.difference(ordered))
        ca_sources[scope_lbl] = {
            "total": int(len(ca_pool)),
            "units": [
                {"id": uid, "label": unit_label(uid, briefs), "count": int((ca_pool["unit_id"] == uid).sum())}
                for uid in avail
            ],
        }

    # CA themes summary & primary events
    ca_theme_rows = []
    for r in master.get("unit", []):
        if r.get("subject_id") != "CURRENT_AFFAIRS":
            continue
        fresh = ca_all_pool[ca_all_pool["unit_id"].eq(r["unit_id"])] if not ca_all_pool.empty else pd.DataFrame()
        ca_theme_rows.append({
            "rank": r["rank"],
            "theme": r["unit_name"],
            "mean_q": round(float(r["mean"]), 2),
            "cycles_seen": r["appearances"],
            "fresh_q": int(len(fresh)),
            "last_checked": str(fresh["verified_as_of"].max()) if len(fresh) else "Gap",
        })

    try:
        ca_events = sorted(list(load_ca_events(ROOT, master, day)), key=lambda x: str(x.get("published", "")), reverse=True)[:50]
    except Exception:
        ca_events = []

    facts_df = get_qb_facts()
    fact_subjects = sorted(facts_df["subject"].dropna().astype(str).unique().tolist()) if not facts_df.empty and "subject" in facts_df.columns else []

    return {
        "pyq_counts": _pool_counts(pyq, "exam_cycle"),
        "qb_counts": _pool_counts(qb, "difficulty"),
        "pyq_subjects": pyq_subjects,
        "pyq_units_by_subject": pyq_units_by_subj,
        "pyq_branches_by_subject": pyq_branches_by_subj,
        "mock_cycles": cycles,
        "qb_subjects": qb_subjects,
        "qb_units_by_subject": qb_units_by_subj,
        "qb_branches_by_subject": qb_branches_by_subj,
        "qb_difficulties": qb_difficulties,
        "ca_sources": ca_sources,
        "ca_themes": ca_theme_rows,
        "ca_events": ca_events,
        "fact_subjects": fact_subjects,
    }


def resume_practice_session() -> Dict[str, Any]:
    draft = get_store().load_draft_session()
    if not draft:
        raise ValueError("No saved session. Refresh Today.")
    ids = [q["question_id"] for q in draft["questions"]]
    rows = _find_questions_by_ids(ids).to_dict("records")
    if len(rows) != len(ids):
        raise ValueError("Some saved questions are unavailable. Check your draft on Today.")
    orders = draft.get("option_orders", {})
    questions = [_serialize_question(apply_option_order(row, orders.get(row["question_id"], "ABCD")))
                 for row in rows]
    elapsed = draft.get("elapsed_sec", sum(draft.get("q_times", {}).values()))
    feedback = draft.get("feedback_mode", False)
    return {
        **draft, "questions": questions, "instant_feedback": feedback,
        "timed": draft.get("timed", not feedback),
        "duration_limit_sec": draft.get("duration_limit_sec", 0 if feedback else len(ids)*48),
        "enforce_blank_penalty": draft.get("enforce_blank", False),
        "resume": {**draft, "elapsed_sec": elapsed, "current_index": draft.get("q_idx", 0),
                   "confidence": draft.get("confidences", {}), "struck": draft.get("eliminated", {})},
    }


def start_practice_session(
    mode: str = "LEARN",
    pool: str = "PYQ",
    subject_id: Optional[str] = None,
    subjects: Optional[List[str]] = None,
    branches: Optional[List[str]] = None,
    unit_id: Optional[str] = None,
    units: Optional[List[str]] = None,
    subtopic_id: Optional[str] = None,
    subtopics: Optional[List[str]] = None,
    exam_cycle: Optional[str] = None,
    ca_scope: Optional[str] = None,
    difficulty: Optional[str] = None,
    question_ids: Optional[List[str]] = None,
    count: Optional[int] = None,
    timed: bool = False,
    duration_minutes: Optional[int] = None,
    shuffle_options: Optional[bool] = None,
    unseen_first: Optional[bool] = None,
    enforce_blank_penalty: Optional[bool] = None,
    feedback: Optional[bool] = None,
    watchlist_only: bool = False,
    background_tasks: Optional[Any] = None,
) -> Dict[str, Any]:
    store = get_store()
    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()

    if shuffle_options is None:
        shuffle_options = store.get_setting("shuffle_options", "0") == "1"
    if unseen_first is None:
        unseen_first = store.get_setting("default_unseen_first", "1") == "1"
    if enforce_blank_penalty is None:
        enforce_blank_penalty = timed or (store.get_setting("default_blank_penalty", "0") == "1")

    subj_list = list(subjects or [])
    if subject_id and subject_id.upper() != "ALL" and subject_id not in subj_list:
        subj_list.append(subject_id)
    unit_list = list(units or [])
    if unit_id and unit_id.upper() != "ALL" and unit_id not in unit_list:
        unit_list.append(unit_id)
    subtopic_list = list(subtopics or [])
    if subtopic_id and subtopic_id.upper() != "ALL" and subtopic_id not in subtopic_list:
        subtopic_list.append(subtopic_id)

    eff_count_default = int(count) if count is not None else 20
    if question_ids:
        selected_df = _find_questions_by_ids(question_ids[:150])
        session_mode = mode or "TARGETED_DRILL"
        instant_feedback = True if feedback is None else bool(feedback)
    elif pool.upper() == "QB":
        df = get_qb_bank()
        is_mini_mock = str(mode or "").upper() in {"QB_MINI_MOCK", "MINI_MOCK_QB"}
        qb_count = int(count) if count is not None else (50 if is_mini_mock else 20)
        if subj_list:
            df = df[df["subject_id"].astype(str).isin(subj_list)]
        if branches and not df.empty:
            df = df[branch_labels(df).isin(branches)]
        if unit_list:
            df = df[df["unit_id"].astype(str).isin(unit_list)]
        if subtopic_list and "subtopic_id" in df.columns:
            df = df[df["subtopic_id"].astype(str).isin(subtopic_list)]
        if difficulty and difficulty.lower() not in ("all", "any") and "difficulty" in df.columns:
            df = df[df["difficulty"].astype(str).str.lower() == difficulty.lower()]
        target_n = min(qb_count, len(df)) if not df.empty else 0
        strata = None
        if is_mini_mock and len(subj_list) != 1 and target_n > 0:
            master = get_master_priorities()
            subj_weights = {
                str(s["subject_id"]): float(s.get("mean") or 0.0)
                for s in master.get("subject", [])
                if s.get("subject_id")
            }
            strata = proportional_subject_strata(df, target_n, subj_weights)
        selected_df, _ = sample_session_questions(
            df,
            target_n,
            attempts_df=attempts_df,
            seed=fresh_session_seed(),
            recent_draws=store.load_recent_draws(),
            strata_counts=strata,
        )
        if is_mini_mock:
            session_mode = "QB_MINI_MOCK"
            timed = True
            enforce_blank_penalty = True
            instant_feedback = False if feedback is None else bool(feedback)
        else:
            session_mode = "QB_PRACTICE"
            instant_feedback = True if feedback is None else bool(feedback)
    elif pool.upper() == "CA":
        pyq = get_pyq_bank()
        filters: Dict[str, Any] = {
            "ca_recency": "72nd Updated",
            "ca_scope": "Bihar" if ca_scope == "Bihar CA" else "All CA",
        }
        if unit_list:
            filters["ca_units"] = unit_list
        cand = select_questions(pyq, attempts_df, vault_df, mode="CA_PATTERN_LAB", filters=filters, n_questions=len(pyq))
        selected_df, _ = sample_session_questions(
            cand,
            min(eff_count_default, len(cand)) if not cand.empty else 0,
            attempts_df=attempts_df,
            seed=fresh_session_seed(),
            recent_draws=store.load_recent_draws(),
        )
        session_mode = "CA_PATTERN_LAB"
        instant_feedback = True if feedback is None else bool(feedback)
    elif pool.upper() == "MOCK":
        pyq = get_pyq_bank()
        cyc = exam_cycle or "Reconstructed"
        if cyc == "Reconstructed":
            session_mode = "RECONSTRUCTED_MOCK"
            # Sampling a seeded 150-item shortlist a second time only changed order.
            # Balance the full eligible pool first and prefer new items within each subject.
            cand = eligible_questions(pyq)
            cand = cand[~cand["is_pre_66th"].astype(bool)].drop_duplicates("stem_en")
            weights = {row["subject_id"]: float(row["mean"]) for row in get_master_priorities()["subject"]}
            count = min(150, len(cand))
            selected_df, _ = sample_session_questions(
                cand, count, attempts_df=attempts_df, seed=fresh_session_seed(),
                strata_counts=proportional_subject_strata(cand, count, weights),
                prefer_unseen=True, recent_draws=store.load_recent_draws(),
            )
        else:
            session_mode = "FULL_150_MOCK"
            selected_df = select_questions(
                pyq, attempts_df, vault_df, mode=session_mode, filters={"exam_cycle": cyc}, n_questions=150,
            )
        timed = True
        enforce_blank_penalty = True
        instant_feedback = False
    elif pool.upper() == "REVISION":
        pyq = get_pyq_bank()
        qb = get_qb_bank()
        combined = pd.concat([pyq, qb], ignore_index=True) if not qb.empty else pyq
        selected_df = select_questions(
            combined, attempts_df, vault_df, mode="MISTAKE_REDRILL", filters={"due_only": True}, n_questions=eff_count_default
        )
        session_mode = "MISTAKE_REDRILL"
        instant_feedback = True
    else:
        pyq = get_pyq_bank()
        eff_mode = mode if mode in ("SAME_DAY_TWO_SUBJECT", "DAILY_MIXED_CAPSULE", "DISTRACTOR_WATCHLIST") else (
            "DISTRACTOR_WATCHLIST" if watchlist_only else ("DAILY_MIXED_CAPSULE" if timed else "DAILY_SUBJECT_DRILL")
        )
        eff_count = int(count) if count is not None else (50 if eff_mode == "DAILY_MIXED_CAPSULE" else 20)
        filters = {"include_pre66": True}
        if subj_list:
            filters["subjects"] = subj_list
        if branches:
            filters["branches"] = branches
        if unit_list:
            filters["units"] = unit_list
        if subtopic_list:
            filters["subtopics"] = subtopic_list
        if exam_cycle and exam_cycle != "ALL":
            filters["exam_cycle"] = exam_cycle
        cand = select_questions(
            pyq, attempts_df, vault_df, mode=eff_mode, filters=filters,
            n_questions=len(pyq), unseen_first=unseen_first,
        )
        target_n = min(eff_count, len(cand)) if not cand.empty else 0
        strata = None
        if eff_mode == "SAME_DAY_TWO_SUBJECT" and len(subj_list) >= 2:
            n_a = eff_count // 2
            strata = {subj_list[0]: n_a, subj_list[1]: eff_count - n_a}
        elif eff_mode == "DAILY_MIXED_CAPSULE" and len(subj_list) != 1 and target_n > 0:
            master = get_master_priorities()
            subj_weights = {
                str(s["subject_id"]): float(s.get("mean") or 0.0)
                for s in master.get("subject", [])
                if s.get("subject_id")
            }
            strata = proportional_subject_strata(cand, target_n, subj_weights)
        selected_df, _ = sample_session_questions(
            cand,
            target_n,
            attempts_df=attempts_df,
            seed=fresh_session_seed(),
            recent_draws=store.load_recent_draws(),
            strata_counts=strata,
        )
        session_mode = eff_mode
        instant_feedback = (not timed) if feedback is None else bool(feedback)

    rows = selected_df.to_dict("records") if not selected_df.empty else []
    rng = random.Random(fresh_session_seed())
    if shuffle_options and session_mode not in {"FULL_150_MOCK", "RECONSTRUCTED_MOCK"}:
        rows = [maybe_shuffle_options(r, rng) for r in rows]

    questions = [_serialize_question(r) for r in rows]
    if questions:
        drawn_ids = [q["question_id"] for q in questions]
        if session_mode.startswith("PLAN_"):
            store.record_question_draws(drawn_ids, plan=True)
            store.flush_pending()
        elif background_tasks is not None:
            background_tasks.add_task(store.record_question_draws, drawn_ids)
        else:
            store.record_question_draws(drawn_ids)

    sid = f"S_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    dur_sec = (
        (duration_minutes * 60)
        if duration_minutes
        else (max(600, len(questions) * 48) if timed and session_mode in {"DAILY_MIXED_CAPSULE", "QB_MINI_MOCK"} else len(questions) * 48 if timed else 0)
    )
    return {
        "session_id": sid,
        "mode": session_mode,
        "pool": pool.upper(),
        "subject_filter": ",".join(subj_list) or "ALL",
        "timed": bool(timed),
        "instant_feedback": bool(instant_feedback),
        "enforce_blank_penalty": bool(enforce_blank_penalty),
        "duration_limit_sec": int(dur_sec),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "questions": questions,
    }


def submit_practice_session(payload: Dict[str, Any]) -> Dict[str, Any]:
    store = get_store()
    session_id = str(payload["session_id"])
    mode = str(payload.get("mode") or "DAILY_SUBJECT_DRILL")
    subject_filter = str(payload.get("subject_filter") or "ALL")
    started_at = payload.get("started_at")
    duration_sec = float(payload.get("duration_sec") or 0.0)
    enforce_blank = bool(payload.get("enforce_blank_penalty", mode in {"TIMED_PRACTICE", "DAILY_MIXED_CAPSULE", "FULL_150_MOCK", "RECONSTRUCTED_MOCK", "QB_MINI_MOCK"}))
    answers: List[Dict[str, Any]] = list(payload.get("answers") or [])

    qids = [str(a["question_id"]) for a in answers if a.get("question_id")]
    q_df = _find_questions_by_ids(qids)
    q_map = {str(r["question_id"]): r for r in q_df.to_dict("records")} if not q_df.empty else {}
    if not answers or len(q_map) != len(answers):
        raise ValueError("Session contains duplicate or unavailable questions.")

    attempt_rows: List[Dict[str, Any]] = []
    per_question: List[Dict[str, Any]] = []
    by_subject: Dict[str, Dict[str, Any]] = {}
    for item in answers:
        qid = str(item["question_id"])
        meta = q_map.get(qid, {})
        restored = apply_option_order(meta, str(item.get("option_order") or "ABCD"))
        cor = str(restored.get("correct_option") or "").strip().upper()
        sel = str(item.get("selected_option") or "").strip().upper()
        sub_e = is_substantive_option_e(meta.get("option_e"))
        outcome, delta = score_response(
            selected_option=sel,
            correct_option=cor,
            enforce_blank_penalty=enforce_blank,
            option_e_is_substantive=sub_e,
        )
        sid = str(meta.get("subject_id", ""))
        attempt_rows.append(
            {
                "question_id": qid,
                "exam_cycle": str(meta.get("exam_cycle", "")),
                "subject_id": sid,
                "unit_id": str(meta.get("unit_id", "")),
                "subtopic_id": str(meta.get("subtopic_id", "")),
                "option_order": str(item.get("option_order") or "ABCD"),
                "selected_option": sel,
                "correct_option": cor,
                "outcome": outcome,
                "confidence_tag": str(item.get("confidence_tag") or "NONE"),
                "error_tag": str(item.get("error_tag") or "NONE"),
                "time_spent_sec": float(item.get("time_spent_sec") or 0.0),
                "struck_options": list(item.get("struck_options") or []),
                "recall": str(item.get("recall") or ""),
            }
        )
        per_question.append(
            {
                "question_id": qid,
                "selected_option": sel,
                "correct_option": cor,
                "outcome": outcome,
                "marks": round(delta, 4),
            }
        )
        sb = by_subject.setdefault(sid, {"subject_id": sid, "subject_name": subject_label(sid), "total": 0, "correct": 0, "wrong": 0, "skipped": 0, "marks": 0.0})
        sb["total"] += 1
        if outcome == "CORRECT":
            sb["correct"] += 1
        elif outcome == "WRONG":
            sb["wrong"] += 1
        elif sel == "SKIP":
            sb["skipped"] += 1
        sb["marks"] += delta

    for subject in by_subject.values():
        subject["marks"] = round(subject["marks"], 2)
    from backend.routine import plan_day, cycle
    if plan_day(mode) >= 14:
        previous = {s.session_id for s in store.load_sessions_df().itertuples()
                    if 0 < plan_day(s.mode) and cycle(plan_day(s.mode)) < cycle(plan_day(mode))}
        missed = {a.question_id for a in store.load_attempts_df().itertuples()
                  if a.session_id in previous and a.outcome == "WRONG"}
        for result in per_question:
            result["prior_miss"] = result["question_id"] in missed
    summary = store.save_session_attempts(
        session_id=session_id,
        mode=mode,
        attempt_rows=attempt_rows,
        duration_sec=duration_sec,
        subject_filter=subject_filter,
        started_at=started_at,
    )
    draft = store.load_draft_session()
    if draft and draft["session_id"] == session_id:
        store.clear_draft_session()
    return {
        "summary": summary,
        "results": per_question,
        "subject_breakdown": sorted(by_subject.values(), key=lambda x: x["subject_name"]),
    }


def get_performance_focus(
    pool: str = "PYQ",
    level: str = "unit",
    subject_id: Optional[str] = None,
    branch_id: Optional[str] = None,
    historical: bool = True,
) -> Dict[str, Any]:
    store = get_store()
    attempts_df = store.load_attempts_df()
    sessions_df = store.load_sessions_df()
    master = get_master_priorities()

    pool_up = pool.upper()
    if pool_up == "QB":
        bank_df = get_qb_bank()
        use_historical = False
    elif pool_up == "CA":
        pyq = assessment_bank(get_pyq_bank(), store.get_classification_overrides())
        current = pyq["question_id"].str.startswith("CA72_", na=False) | pyq["subject_id"].eq("CURRENT_AFFAIRS")
        bank_df = eligible_questions(pyq[current]).reset_index(drop=True)
        use_historical = False
    else:
        pyq = assessment_bank(get_pyq_bank(), store.get_classification_overrides())
        is_ca72 = pyq["question_id"].str.startswith("CA72_", na=False)
        if "is_72nd_ca_counterpart" in pyq.columns:
            is_ca72 = is_ca72 | pyq["is_72nd_ca_counterpart"].eq(True)
        non_ca72 = pyq[~is_ca72].copy()
        # Keep historical CA PYQs in PYQ focus instead of dropping them via fresh_ca_mask.
        is_hist_ca = non_ca72["subject_id"].eq("CURRENT_AFFAIRS")
        clean_static = eligible_questions(non_ca72[~is_hist_ca])
        hist_ca = non_ca72[is_hist_ca]
        if not hist_ca.empty:
            for col in ("wp43_quarantined", "garble_quarantined"):
                if col in hist_ca.columns:
                    hist_ca = hist_ca[~hist_ca[col].eq(True)]
            if "is_active_practice" in hist_ca.columns:
                hist_ca = hist_ca[~hist_ca["is_active_practice"].eq(False)]
        bank_df = pd.concat([clean_static, hist_ca], ignore_index=True).reset_index(drop=True)
        use_historical = historical

    items = inventory(bank_df) if not bank_df.empty else pd.DataFrame(columns=["question_id", "subject_id", "branch_id", "unit_id", "subtopic_id"])
    subjects = [{"id": s, "label": subject_label(s, master)} for s in sorted(items["subject_id"].unique())] if not items.empty else []

    if subject_id and subject_id.upper() != "ALL" and not items.empty:
        items = items[items["subject_id"].astype(str) == subject_id]

    available_branches = sorted(set(items["branch_id"]) - {""}) if not items.empty else []
    if branch_id and branch_id != "All branches" and not items.empty:
        items = items[items["branch_id"].astype(str) == branch_id]

    scoped_attempts = attempts_df[attempts_df["question_id"].isin(items["question_id"])] if not attempts_df.empty and not items.empty else pd.DataFrame(columns=attempts_df.columns)
    records = item_evidence(scoped_attempts)
    headline = summarize_focus(items["question_id"], records) if not items.empty else summarize_focus([], {})

    missing_count = int(items[f"{level}_id"].eq("").sum()) if not items.empty and f"{level}_id" in items.columns else 0
    unassigned_seen = int((items[f"{level}_id"].eq("") & items["question_id"].isin(records)).sum()) if not items.empty and f"{level}_id" in items.columns else 0

    ranked = rank_topics(items, records, master, level=level, historical=use_historical) if not items.empty else []
    if use_historical and any(r["mean"] is None for r in ranked):
        use_historical = False
        ranked = rank_topics(items, records, master, level=level, historical=False)

    replay = check_priorities(attempts_df, items, master, level=level, historical=use_historical) if not items.empty else {}

    stems_map = dict(zip(bank_df["question_id"].astype(str), bank_df["stem_en"].astype(str))) if not bank_df.empty else {}
    topics_out = []
    for r in ranked:
        drill_opts = {}
        for kind_name in ("Delayed retest", "Review mistakes", "Check guesses", "Unanswered", "Fresh questions"):
            d_ids = focus_drill_ids(r, records, kind_name, limit=20)
            if d_ids:
                drill_opts[kind_name] = d_ids
        samples = []
        for q in r["ids"]:
            ev = records.get(q)
            if ev is not None:
                samples.append({
                    "question_id": q,
                    "stem": stems_map.get(q, ""),
                    "first_answer": ev.first.title() or "-",
                    "latest": ev.last.title(),
                    "misses": ev.misses,
                    "open_mistake": ev.open_error,
                    "error_tag": ev.tag.replace("_", " ").title() if ev.tag != "NONE" else "",
                })
        topics_out.append({
            **{k: v for k, v in r.items() if k != "ids" and k != "path"},
            "path": list(r["path"]),
            "subject_name": subject_label(r["subject"], master),
            "drill_options": drill_opts,
            "drill_ids": list(r["ids"][:15]),
            "samples": sorted(samples, key=lambda x: (-int(x["open_mistake"]), -int(x["misses"])))[:50],
        })

    sessions_list = []
    if not sessions_df.empty:
        sessions_list = sessions_df.sort_values("completed_at", ascending=False).head(50).to_dict("records")

    return {
        "pool": pool_up,
        "level": level,
        "historical_applied": use_historical,
        "subjects": subjects,
        "branches": available_branches,
        "headline": headline,
        "missing_label_count": missing_count,
        "unassigned_seen_count": unassigned_seen,
        "topics": topics_out,
        "backtest": replay,
        "sessions": sessions_list,
    }


def get_performance_trends() -> Dict[str, Any]:
    store = get_store()
    bank_df = get_pyq_bank()
    attempts_df = store.load_attempts_df()
    sessions_df = store.load_sessions_df()
    vault_df = store.load_vault_df()
    master = get_master_priorities()

    svc = None
    if not attempts_df.empty:
        from backend.service import DiagnosticService

        svc = DiagnosticService(
            bank_df=bank_df, attempts_df=attempts_df, sessions_df=sessions_df,
            vault_df=vault_df, master_json=master, audit_json={},
        )
        rep = svc.get_full_report().model_dump()
        guessing_tiers = rep["guessing_ev"]["tiers"]
        pacing_fatigue = rep["pacing_fatigue"]
    else:
        guessing_tiers = []
        pacing_fatigue = {"rushed_mistake_count": 0, "rushed_error_rate_pct": 0, "fatigue_delta_pct": None, "sessions_analyzed_for_fatigue": 0, "time_trap_units": []}

    error_tag_split = []
    penalties = []
    if not attempts_df.empty:
        losses = attempts_df[attempts_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])]
        if not losses.empty:
            vc = losses["error_tag"].fillna("NONE").value_counts()
            error_tag_split = [
                {"error_tag": str(k).replace("_", " ").title().replace("None", "Untagged"), "count": int(v), "penalty_marks": round(float(v) / 3.0, 2)}
                for k, v in vc.items()
            ]
            p_vc = losses["outcome"].value_counts()
            penalties = [
                {"outcome": str(k).replace("_", " ").title(), "marks": round(float(v) * NEG_PENALTY, 2), "count": int(v)}
                for k, v in p_vc.items()
            ]

    mode_series: Dict[str, List[Dict[str, Any]]] = {}
    if not sessions_df.empty:
        for label, group in [
            ("Past papers", ["FULL_150_MOCK", "FULL_MOCK"]),
            ("Reconstructed", ["RECONSTRUCTED_MOCK"]),
            ("Timed mixed", ["DAILY_MIXED_CAPSULE"]),
            ("Learning", ["DAILY_SUBJECT_DRILL", "SAME_DAY_TWO_SUBJECT"]),
        ]:
            rows = sessions_df[sessions_df["mode"].isin(group) & sessions_df["completed_at"].notna()].sort_values("completed_at")
            if not rows.empty:
                mode_series[label] = [
                    {"x": str(r["completed_at"])[:16], "score": float(r["scaled_150_score"])}
                    for r in rows.to_dict("records")
                ]

    coverage_rows = []
    if not bank_df.empty:
        seen_ids = set(attempts_df["question_id"]) if not attempts_df.empty else set()
        frame = bank_df.assign(seen=bank_df["question_id"].isin(seen_ids))
        tbl = frame.groupby(["subject_id", "unit_id"])["seen"].agg(["sum", "size"]).reset_index()
        tbl["coverage"] = (100 * tbl["sum"] / tbl["size"]).round(1)
        tbl = tbl.sort_values("coverage")
        for r in tbl.to_dict("records"):
            coverage_rows.append({
                "subject": subject_label(r["subject_id"], master),
                "topic": unit_label(r["unit_id"]),
                "seen": int(r["sum"]),
                "available": int(r["size"]),
                "coverage": float(r["coverage"]),
            })

    # CA archetype coverage & recent attempts for History tab
    ca_coverage = []
    if not bank_df.empty:
        ca_bank = bank_df[bank_df["subject_id"].astype(str) == "CURRENT_AFFAIRS"]
        solved_qids = set(attempts_df["question_id"].astype(str)) if not attempts_df.empty else set()
        for uid, grp in ca_bank.groupby(ca_bank["unit_id"].fillna("CA_GENERAL").replace("", "CA_GENERAL")):
            tot_u = int(len(grp))
            rev_u = int(grp["question_id"].astype(str).isin(solved_qids).sum())
            ca_coverage.append({
                "ca_archetype": str(uid),
                "reviewed": rev_u,
                "total_pyqs": tot_u,
                "coverage_pct": round(100.0 * rev_u / max(1, tot_u), 1),
            })
        ca_coverage.sort(key=lambda x: -x["coverage_pct"])

    recent_attempts = []
    if not attempts_df.empty:
        recent_attempts = attempts_df.sort_values("created_at", ascending=False).head(300).fillna("").to_dict("records")

    return {
        "trends": _trend_payload(attempts_df, master),
        "mode_series": mode_series,
        "safety_net_target": (master or {}).get("target_exam", {}).get("safety_net_target_net"),
        "guessing_tiers": guessing_tiers,
        "error_tag_split": error_tag_split,
        "penalties": penalties,
        "pacing_fatigue": pacing_fatigue,
        "coverage_table": coverage_rows,
        "ca_coverage": ca_coverage,
        "recent_attempts": recent_attempts,
    }


def get_revision_vault(
    filter_kind: str = "due",
    subject_id: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> Dict[str, Any]:
    store = get_store()
    vault_df = store.load_vault_df()
    att_df = store.load_attempts_df()
    if vault_df.empty:
        return {
            "items": [],
            "total_filtered": 0,
            "limit": int(limit),
            "offset": int(offset),
            "counts": {"due": 0, "overdue": 0, "unresolved": 0, "bookmarked": 0, "mastered": 0, "repeated": 0, "all": 0},
        }

    all_qids = vault_df["question_id"].astype(str).tolist()
    q_df = _find_questions_by_ids(all_qids)
    q_map = {str(r["question_id"]): _serialize_question(r) for r in q_df.to_dict("records")} if not q_df.empty else {}

    work_df = vault_df.copy()
    if subject_id and subject_id.upper() != "ALL":
        keep_mask = work_df["question_id"].astype(str).map(
            lambda q: (q_map.get(q) or {}).get("subject_id") == subject_id
        )
        work_df = work_df[keep_mask].copy()

    if work_df.empty:
        return {
            "items": [],
            "total_filtered": 0,
            "limit": int(limit),
            "offset": int(offset),
            "counts": {"due": 0, "overdue": 0, "unresolved": 0, "bookmarked": 0, "mastered": 0, "repeated": 0, "all": 0},
        }

    ist_tz = timezone(timedelta(hours=5, minutes=30))
    today_iso = datetime.now(ist_tz).date().isoformat()
    stages = pd.to_numeric(work_df["review_stage"], errors="coerce").fillna(0).astype(int)
    next_dates = work_df["next_review_date"].fillna("").astype(str)
    due_mask = (stages < 3) & (next_dates <= today_iso)
    unres_mask = stages < 3
    bm_mask = work_df["bookmarked"].fillna(False).astype(bool)
    overdue_mask = due_mask & next_dates.lt(today_iso)

    repeated_count = 0
    if not att_df.empty:
        scoped_qids = set(work_df["question_id"].astype(str))
        failures = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"]) & att_df["question_id"].astype(str).isin(scoped_qids)]
        if not failures.empty:
            repeated_count = int((failures["question_id"].value_counts() >= 2).sum())

    counts = {
        "due": int(due_mask.sum()),
        "overdue": int(overdue_mask.sum()),
        "unresolved": int(unres_mask.sum()),
        "bookmarked": int(bm_mask.sum()),
        "mastered": int((~unres_mask).sum()),
        "repeated": repeated_count,
        "all": int(len(work_df)),
    }

    if filter_kind == "due":
        sub = work_df[due_mask]
    elif filter_kind == "bookmarked":
        sub = work_df[bm_mask]
    elif filter_kind == "notes":
        sub = work_df[work_df["personal_note"].fillna("").astype(str).str.strip() != ""]
    else:
        sub = work_df

    items = []
    for row in sub.to_dict("records"):
        qid = str(row["question_id"])
        items.append({**row, "question": q_map.get(qid)})

    total_filtered = len(items)
    lim = max(1, min(500, int(limit)))
    off = max(0, int(offset))
    return {
        "items": items[off : off + lim],
        "total_filtered": total_filtered,
        "limit": lim,
        "offset": off,
        "counts": counts,
    }


def list_scheduled_retests(status: Optional[str] = None) -> Dict[str, Any]:
    return {"items": get_store().list_scheduled_retests(status=status)}


def upsert_scheduled_retest(payload: Dict[str, Any]) -> Dict[str, Any]:
    store = get_store()
    saved = store.upsert_scheduled_retest(payload)
    return {"retest": saved, "items": store.list_scheduled_retests()}


def delete_scheduled_retest(retest_id: str) -> Dict[str, Any]:
    store = get_store()
    deleted = store.delete_scheduled_retest(retest_id)
    return {"deleted": deleted, "retest_id": retest_id}


def list_saved_flashcards(unit_id: Optional[str] = None) -> Dict[str, Any]:
    return {"items": get_store().list_saved_flashcards(unit_id=unit_id)}


def upsert_saved_flashcards(cards: List[Dict[str, Any]]) -> Dict[str, Any]:
    store = get_store()
    saved = store.upsert_saved_flashcards(cards)
    return {"saved": len(saved), "items": store.list_saved_flashcards()}


def delete_saved_flashcard(card_id: str) -> Dict[str, Any]:
    store = get_store()
    deleted = store.delete_saved_flashcard(card_id)
    return {"deleted": deleted, "card_id": card_id}


def search_qb_facts(query: str = "", subject_id: Optional[str] = None, limit: int = 20, page: int = 0) -> Dict[str, Any]:
    df = get_qb_facts()
    if df.empty:
        return {"facts": [], "total": 0, "pages": 0}
    work = df.copy()
    if subject_id and subject_id.upper() not in ("ALL", "") and "subject" in work.columns:
        work = work[work["subject"].astype(str) == subject_id]
    if query.strip() and "fact" in work.columns:
        work = work[work["fact"].astype(str).str.contains(query.strip(), case=False, regex=False, na=False)]
    total = int(len(work))
    pages = (total + limit - 1) // limit if total else 0
    start = max(0, page) * limit
    slice_df = work.iloc[start : start + limit].fillna("")
    return {
        "facts": slice_df.to_dict("records"),
        "total": total,
        "pages": pages,
    }


@lru_cache(maxsize=2)
def _research_comparison(inputs):
    """Hide stale or incomplete optional research without breaking the live plan."""
    if not inputs:
        return None
    try:
        report = json.loads((ROOT / "data/processed/v5_research.json").read_bytes())
        if report["inputs"] != inputs:
            return None
        rows = ("A", "B")
        return {
            "metrics": {k: {m: float(report["metrics"][k][m]) for m in ("top30", "unit_energy", "crps")}
                        for k in rows},
            "gates": {k: report["gates"][k] for k in ("joint", "calibration", "regret", "effort")},
            "plan": {k: {m: float(report["budgets"]["250"][k][m]) for m in ("capture100", "score", "worst_regret")}
                     for k in rows},
        }
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _forecast_view(master, attempts, pool, sessions=None):
    report = master.get("paper_model")
    if not report:
        return None
    # Never write personal data to the shared cached snapshot. Remap attempts
    # to current reviewed labels even if the attempt predates a correction.
    view = {k: report[k] for k in ("target", "as_of", "inputs", "metrics", "weights", "model", "version","classification",
                                  "penalty", "evidence", "events", "draws_per_variant", "forecast", "diagnostics", "static_choice")}
    if "v4" in report:
        candidate = report["v4"]
        view["v4"] = {k:candidate[k] for k in ("gates","metrics","draws","decisions")}
        view["v4"]["plan"] = candidate["plans"]["250/0.75"] if "250/0.75" in candidate["plans"] else None
        research = _research_comparison(candidate.get("inputs"))
        if research:
            view["v5"] = research
    view["folds"] = [{"cycle": f["cycle"], **{
        l: {k: f[l][k]["top10"] for k in ("mean", "blend", "log", "panel", "stack", "appearance")}
        for l in ("unit", "subtopic")}} for f in report["folds"]]
    mastery = {}
    mock_ids = set()
    if sessions is not None and not sessions.empty:
        modes = {"FULL_150_MOCK", "FULL_MOCK", "RECONSTRUCTED_MOCK", "QB_MINI_MOCK", "MINI_MOCK_QB"}
        mock_ids = set(sessions.loc[sessions["mode"].isin(modes), "session_id"])
    for level in ("unit", "subtopic"):
        field = level + "_id"
        rows = attempts.copy()
        rates = {}
        if not rows.empty:
            labels = pool.drop_duplicates("question_id").set_index("question_id")[field]
            rows[field] = rows["question_id"].map(labels)
            rows = rows[rows.outcome.isin(["CORRECT", "WRONG", "BLANK_PENALTY", "SKIPPED_E"])].copy()
            misses = rows[rows.outcome != "CORRECT"]
            for key, group in misses.groupby(field):
                mocks = group[group.session_id.isin(mock_ids)]
                sample = mocks if len(mocks) else group
                rates[key] = dict(penalized_rate=float(sample.outcome.ne("SKIPPED_E").mean()),
                                  observations=len(sample), mock=bool(len(mocks)))
            # The scenario models correctness per presented question, including skips.
            # Keep the shared diagnostics' attempted-only definition intact.
            rows.loc[rows.outcome == "SKIPPED_E", "outcome"] = "WRONG"
        stats = compute_shrunk_mastery(rows, field, list(report["forecast"][level]))
        mastery[level] = {
            key: {**{k: value[k] for k in ("attempts", "shrunk_mastery", "ci_high_80")},
                  **rates.get(key, dict(penalized_rate=0., observations=0, mock=False))}
            for key, value in stats.items()
        }
    parents = {r["subtopic_id"]: r["unit_id"] for r in master["subtopic"]
               if r["subject_id"] != "CURRENT_AFFAIRS"}
    return {**view, "mastery": mastery, "parents": parents, "scenarios": report["scenarios"]}


def get_current_readiness(accuracy):
    from core.portfolio_optimisation.target_score import readiness

    store = get_store()
    bank = get_pyq_bank()
    report = readiness(get_master_priorities(), store.load_attempts_df(), store.load_sessions_df(),
                       dict(zip(bank.question_id, bank.unit_id)), accuracy)
    playable = eligible_questions(bank).unit_id.value_counts()
    for row in report["units"] + report["focus"]:
        row["playable"] = int(playable.get(row["id"], 0))
    return report


def get_target_score_plan(hours: float, correct: int, skips: int, include_mocks: bool):
    from core.portfolio_optimisation.target_score import build_plan

    master = get_master_priorities()
    if not master.get("paper_model"):
        raise ValueError("Forecast inputs have changed. Rebuild the paper forecast before planning.")
    store = get_store()
    bank = get_pyq_bank()
    labels = dict(zip(bank.question_id, bank.unit_id))
    config = json.loads((ROOT / "data/syllabus_effort_config.json").read_bytes())
    exam = store.get_setting("exam_date", "") or master["target_exam"]["exam_date"]
    today = datetime.now(timezone(timedelta(hours=5, minutes=30))).date()
    plan = build_plan(master, config, store.load_attempts_df(), store.load_sessions_df(), labels,
                      hours, correct=correct, skips=skips, include_mocks=include_mocks,
                      exam_date=date.fromisoformat(exam), today=today)
    playable = eligible_questions(bank).subtopic_id.value_counts()
    for row in plan["rows"]:
        row["playable"] = int(playable.get(row["id"], 0))
    return plan


def get_syllabus_priorities(level: str = "unit", subject_id: Optional[str] = None, budget: Optional[int] = None) -> Dict[str, Any]:
    master = get_master_priorities()
    bank_df = get_pyq_bank()
    store = get_store()
    attempts_df = store.load_attempts_df()

    subj = None if not subject_id or subject_id.upper() == "ALL" else subject_id
    res = build_study_plan(master, level=level, budget=budget, subject=subj)

    pool = eligible_questions(bank_df)
    field = f"{level}_id"
    playable_vc = pool[field].value_counts() if not pool.empty and field in pool.columns else pd.Series(dtype=int)
    att = attempts_df[attempts_df["question_id"].isin(pool["question_id"])] if not attempts_df.empty and not pool.empty else pd.DataFrame()
    missed_ids = att[att["outcome"].isin(["WRONG", "BLANK_PENALTY"])]["question_id"].unique() if not att.empty else []
    missed_vc = pool[pool["question_id"].isin(missed_ids)][field].value_counts() if len(missed_ids) and field in pool.columns else pd.Series(dtype=int)

    scenario_pool = pool
    if not attempts_df.empty and attempts_df["question_id"].str.startswith("QB_", na=False).any():
        scenario_pool = pd.concat([pool, get_qb_bank()], ignore_index=True)
    names = {s["subject_id"]: s["subject_name"] for s in master.get("subject", [])}
    row_ids = [str(r["id"]) for r in res.get("rows", [])]
    mastery_map = (
        compute_shrunk_mastery(
            attempts_df=att,
            group_col=field,
            group_ids=row_ids,
            prior_strength=4.0,
            half_life_days=14.0,
        )
        if row_ids
        else {}
    )
    total_cycles = len(master.get("cycles") or [])
    enriched_rows = []
    for r in res.get("rows", []):
        tid = str(r["id"])
        st = mastery_map.get(tid, {})
        shrunk_m = float(st.get("shrunk_mastery", 0.5))
        n_att = int(st.get("attempts", 0))
        mean_val = float(r.get("mean") or 0.0)
        missed_q = int(missed_vc.get(tid, 0))
        if n_att == 0 and mean_val >= 1.0:
            gap_tier = "UNMEASURED_HIGH_YIELD"
        elif (mean_val >= 1.0 and shrunk_m < 0.65) or (missed_q > 0 and mean_val >= 1.0):
            gap_tier = "HIGH_YIELD_GAP"
        elif n_att > 0 and shrunk_m < 0.80:
            gap_tier = "CLOSING"
        else:
            gap_tier = "COVERED"
        enriched_rows.append({
            **r,
            "subject_name": names.get(r["subject"], r["subject"]),
            "playable": int(playable_vc.get(tid, 0)),
            "missed_q": missed_q,
            "shrunk_mastery": round(shrunk_m, 4),
            "attempted": n_att,
            "cycle_appearances": int(r.get("seen", 0)),
            "total_cycles": total_cycles,
            "gap_score": round(mean_val * (1.0 - shrunk_m), 3),
            "gap_tier": gap_tier,
        })

    # Blind spots & watchlist CSVs
    blind_spots: List[Dict[str, Any]] = []
    bs_p = ROOT / "data" / "processed" / "booklet_blind_spots.csv"
    if bs_p.exists():
        blind_spots = pd.read_csv(bs_p).fillna("").head(100).to_dict("records")
    watchlist: List[Dict[str, Any]] = []
    dw_p = ROOT / "outputs" / "72nd_distractor_watchlist.csv"
    if dw_p.exists():
        watchlist = pd.read_csv(dw_p).fillna("").head(150).to_dict("records")

    briefs = {
        b["unit_id"]: " · ".join(r["citation"] for r in b.get("booklet_refs", []) if r.get("citation"))
        for b in master.get("unit_intelligence_briefs", [])
    }
    cov = compute_streak_and_coverage(pool, attempts_df) if not pool.empty else {"subject_coverage": {}}

    # Keep the historical subject ranks intact for legacy study planners.
    # The syllabus index is global even when a planner filter is active.
    unit_sizes = pool["unit_id"].value_counts() if "unit_id" in pool else {}
    ranked_units = [
        dict(unit, playable=int(unit_sizes.get(unit["unit_id"], 0)))
        for unit in sorted(master["unit"], key=lambda u: u["priority_rank"])
    ]
    return {
        "level": level,
        "subject": subject_id or "ALL",
        "usable": master.get("usable", 0),
        "papers": master.get("papers", []),
        "cycles": master.get("cycles", []),
        "audit": master.get("audit", {}),
        "subjects": master.get("subject", []),
        "branches": master.get("branch", []),
        "units": ranked_units,
        "subtopics": master.get("subtopic", []),
        "appearance_validation": master["appearance_validation"],
        "paper_model": _forecast_view(master, attempts_df, scenario_pool, store.load_sessions_df()),
        "backtests": master.get("backtests", []),
        "unit_citations": briefs,
        "subject_coverage": cov.get("subject_coverage", {}),
        "rows": enriched_rows,
        "folds": res.get("folds", []),
        "fixed": res.get("fixed", []),
        "tied": res.get("tied", []),
        "budget": res.get("budget", 1),
        "default_budget": res.get("default", 1),
        "curve": res.get("curve", []),
        "blind_spots": blind_spots,
        "watchlist": watchlist,
    }


def get_settings_payload() -> Dict[str, Any]:
    store = get_store()
    bank_df = get_pyq_bank()
    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()
    sessions_df = store.load_sessions_df()

    opt = compute_optimal_daily_target(bank_df, attempts_df, vault_df)
    rec_target = opt["recommended_daily_qs"]
    raw_saved = store.get_setting("daily_q_target", "") or store.get_setting("daily_target", "")
    cur_target = int(raw_saved) if raw_saved.isdigit() else rec_target

    last_ts = store.get_setting("last_sync_at", "")
    if not last_ts and not sessions_df.empty and sessions_df["completed_at"].notna().any():
        last_ts = str(sessions_df["completed_at"].dropna().iloc[-1])[:19].replace("T", " ") + " UTC"

    subj_list = sorted(bank_df["subject_id"].astype(str).unique().tolist()) if not bank_df.empty else []
    saved_two = [s for s in store.get_setting("today_subjects", "HISTORY,POLITY").split(",") if s in subj_list]
    if len(saved_two) < 2:
        saved_two = ["HISTORY", "POLITY"] if {"HISTORY", "POLITY"}.issubset(subj_list) else subj_list[:2]

    master = get_master_priorities()
    quality_summary = load_bank_quality_summary(ROOT)

    return {
        "backend_mode": store.backend_label,
        "is_postgres": bool(getattr(store, "is_postgres", False)),
        "pg_version": getattr(store, "_pg_version", None),
        "pg_error": getattr(store, "_pg_error", None),
        "save_status": store.save_status(),
        "last_sync_at": last_ts or "Not synced yet",
        "sessions_count": int(len(sessions_df)),
        "attempts_count": int(len(attempts_df)),
        "daily_target": cur_target,
        "recommended_daily_qs": rec_target,
        "opt_pacing": opt,
        "exam_date": store.get_setting("exam_date", "2027-01-17") or "2027-01-17",
        "default_unseen_first": store.get_setting("default_unseen_first", "1") == "1",
        "default_blank_penalty": store.get_setting("default_blank_penalty", "0") == "1",
        "default_palette_expanded": store.get_setting("default_palette_expanded", "1") == "1",
        "shuffle_options": store.get_setting("shuffle_options", "0") == "1",
        "today_subjects": saved_two[:2],
        "available_subjects": [{"id": s, "label": subject_label(s, master)} for s in subj_list],
        "display_name": store.get_setting("display_name", ""),
        "font_scale": store.get_setting("font_scale", "1.0") or "1.0",
        "stem_language": store.get_setting("stem_language", "Both") or "Both",
        "reading_appearance": store.get_setting("reading_appearance", "System") or "System",
        "exam_density": store.get_setting("exam_density", "Comfortable") or "Comfortable",
        "shortcuts": store.get_setting("shortcuts", "1") == "1",
        "practice_pace": store.get_setting("practice_pace", "0") == "1",
        "focus_mode": store.get_setting("focus_mode", "0") == "1",
        "ai_deep_model": store.get_setting("ai_deep_model", "") or (os.environ.get("EXAMFORGE_GEMINI_DEEP_MODEL", "").strip() or "gemini-4-hydrogen"),
        "ai_fast_model": store.get_setting("ai_fast_model", "") or (os.environ.get("EXAMFORGE_GEMINI_FAST_MODEL", "").strip() or "gemini-3.5-flash-lite"),
        "ai_usage_today": store.get_ai_usage_today(),
        "gemini_connected": _has_gemini_api_key(),
        "bank_quality": quality_summary,
        "classification_overrides_count": len(store.get_classification_overrides()),
    }


def update_settings_payload(updates: Dict[str, Any]) -> Dict[str, Any]:
    store = get_store()
    changes = {}
    if updates.get("daily_target") is not None:
        val = str(int(updates["daily_target"]))
        changes["daily_q_target"] = val
        changes["daily_target"] = val
    if updates.get("exam_date"):
        changes["exam_date"] = str(updates["exam_date"])
    for b_key in (
        "default_unseen_first",
        "default_blank_penalty",
        "default_palette_expanded",
        "shuffle_options",
        "shortcuts",
        "practice_pace",
        "focus_mode",
    ):
        if updates.get(b_key) is not None:
            changes[b_key] = "1" if updates[b_key] else "0"
    for s_key in (
        "display_name",
        "font_scale",
        "stem_language",
        "reading_appearance",
        "exam_density",
        "ai_deep_model",
        "ai_fast_model",
    ):
        if updates.get(s_key) is not None:
            changes[s_key] = str(updates[s_key])
    if updates.get("today_subjects") and len(updates["today_subjects"]) == 2:
        changes["today_subjects"] = ",".join(str(x) for x in updates["today_subjects"])
    store.set_settings(changes)
    store.flush_pending(timeout=10.0)
    return get_settings_payload()
