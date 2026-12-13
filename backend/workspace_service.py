"""
backend/workspace_service.py
Fast, cached workspace data & session orchestration layer for the Next.js + FastAPI app.
Zero LLM imports (passes test_zero_llm_enforcement.py).
"""

from __future__ import annotations

import json
import random
import threading
import uuid
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from backend.learning_focus import (
    assessment_bank,
    check_priorities,
    inventory,
    item_evidence,
    rank_topics,
)
from core.practice.analytics import (
    activity_streak,
    compute_daily_routine_plan,
    compute_score_summary,
    eligible_questions,
    fresh_ca_mask,
    playable_questions,
    select_questions,
)
from core.practice.attempt_store import (
    AttemptStore,
    is_substantive_option_e,
    score_response,
)
from core.practice.question_bank import (
    load_qb_facts,
    load_qb_practice_bank,
    load_question_bank,
)
from core.practice.random_sampler import (
    fresh_session_seed,
    maybe_shuffle_options,
    sample_session_questions,
)
from core.priorities import build_priorities
from core.study_plan import plan as build_study_plan
from ui.labels import subject_label, unit_label

ROOT = Path(__file__).resolve().parent.parent
_LOCK = threading.Lock()
_STORE_CACHE: Optional[AttemptStore] = None


@lru_cache(maxsize=1)
def get_pyq_bank() -> pd.DataFrame:
    return playable_questions(load_question_bank(ROOT)).reset_index(drop=True)


@lru_cache(maxsize=1)
def get_qb_bank() -> pd.DataFrame:
    return load_qb_practice_bank(ROOT).reset_index(drop=True)


@lru_cache(maxsize=1)
def get_qb_facts() -> pd.DataFrame:
    return load_qb_facts(ROOT)


@lru_cache(maxsize=1)
def get_master_priorities() -> Dict[str, Any]:
    res = build_priorities(ROOT)
    res.pop("trace", None)
    return res


def get_store(force_reload: bool = False) -> AttemptStore:
    global _STORE_CACHE
    with _LOCK:
        if _STORE_CACHE is None:
            import os

            ledger_path = (
                Path("/tmp/examforge_ledger.json")
                if os.environ.get("VERCEL")
                else ROOT / "data" / "personal" / "pyq_ledger.json"
            )
            _STORE_CACHE = AttemptStore(json_path=ledger_path)
        elif force_reload:
            _STORE_CACHE.reload()
        return _STORE_CACHE


def clear_runtime_caches() -> None:
    global _STORE_CACHE
    with _LOCK:
        _STORE_CACHE = None
    get_pyq_bank.cache_clear()
    get_qb_bank.cache_clear()
    get_qb_facts.cache_clear()
    get_master_priorities.cache_clear()


def _serialize_question(row: Dict[str, Any]) -> Dict[str, Any]:
    options: Dict[str, str] = {}
    for letter in ("A", "B", "C", "D", "E"):
        val = str(row.get(f"option_{letter.lower()}") or "").strip()
        if letter == "E" and not is_substantive_option_e(val):
            continue
        if val:
            options[letter] = val

    structured: Optional[Dict[str, Any]] = None
    raw_struct = row.get("explanation_structured_json")
    if isinstance(raw_struct, str) and raw_struct.strip():
        try:
            structured = json.loads(raw_struct)
        except Exception:
            structured = None
    elif isinstance(raw_struct, dict):
        structured = raw_struct

    return {
        "question_id": str(row.get("question_id", "")),
        "exam_cycle": str(row.get("exam_cycle", "")),
        "q_num": str(row.get("q_num", "")),
        "subject_id": str(row.get("subject_id", "")),
        "subject_name": subject_label(row.get("subject_id", "")),
        "unit_id": str(row.get("unit_id", "")),
        "unit_name": unit_label(row.get("unit_id", "")),
        "subtopic_id": str(row.get("subtopic_id", "")),
        "stem_en": str(row.get("stem_en", "")),
        "stem_hi": str(row.get("stem_hi", "")),
        "options": options,
        "option_order": str(row.get("option_order") or "".join(options.keys())),
        "option_e_substantive": is_substantive_option_e(row.get("option_e")),
        "correct_option": str(row.get("correct_option", "")).strip().upper(),
        "explanation_text": str(row.get("explanation_text", "")),
        "explanation_structured": structured,
        "booklet_refs": str(row.get("booklet_refs", "")),
        "difficulty": str(row.get("difficulty", "")),
    }


def _find_questions_by_ids(qids: List[str]) -> pd.DataFrame:
    pyq = get_pyq_bank()
    qb = get_qb_bank()
    parts = [df[df["question_id"].astype(str).isin(qids)] for df in (pyq, qb) if not df.empty]
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts, ignore_index=True).drop_duplicates("question_id")
    order = {q: i for i, q in enumerate(qids)}
    combined["_ord"] = combined["question_id"].map(lambda x: order.get(str(x), 10**9))
    return combined.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


def get_workspace_overview() -> Dict[str, Any]:
    store = get_store()
    bank_df = get_pyq_bank()
    qb_df = get_qb_bank()
    attempts_df = store.load_attempts_df()
    sessions_df = store.load_sessions_df()
    vault_df = store.load_vault_df()

    today = date.today()
    today_iso = today.isoformat()
    daily_target = int(store.get_setting("daily_target", "50") or "50")
    exam_date_str = store.get_setting("exam_date", "2027-01-17") or "2027-01-17"
    try:
        days_left = max(1, (date.fromisoformat(exam_date_str) - today).days)
    except ValueError:
        days_left = 30

    # Activity series over the last 84 days (12 weeks)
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
        dt_vals = pd.to_datetime(attempts_df["created_at"], errors="coerce").dt.date.dropna()
        streak = int(activity_streak(pd.Series(dt_vals), today))

    due_count = 0
    bookmark_count = 0
    if not vault_df.empty:
        due_mask = vault_df["next_review_date"].astype(str) <= today_iso
        due_mask &= vault_df["review_stage"].astype(int) < 3
        due_count = int(due_mask.sum())
        bookmark_count = int(vault_df["bookmarked"].astype(bool).sum())

    summary = compute_score_summary(attempts_df)
    try:
        exam_d = date.fromisoformat(exam_date_str)
    except ValueError:
        exam_d = date(2027, 1, 17)
    plan_info = compute_daily_routine_plan(today=today_iso, exam_date=exam_d, optimal_daily_qs=daily_target)
    draft = store.load_draft_session()

    fresh_ca_count = int(fresh_ca_mask(bank_df).sum()) if not bank_df.empty else 0

    return {
        "today": today_iso,
        "exam_date": exam_date_str,
        "days_left": days_left,
        "daily_target": daily_target,
        "today_count": int(counts.iloc[-1]) if not counts.empty else 0,
        "week_count": int(counts.tail(7).sum()),
        "streak_days": streak,
        "pyq_bank_size": int(len(bank_df)),
        "qb_bank_size": int(len(qb_df)),
        "fresh_ca_count": fresh_ca_count,
        "due_revision_count": due_count,
        "bookmark_count": bookmark_count,
        "total_attempts": int(len(attempts_df)),
        "total_sessions": int(len(sessions_df)),
        "summary": summary,
        "routine_plan": plan_info,
        "backend_mode": store.backend_label,
        "active_draft": draft,
        "activity_7d": [
            {"date": d.strftime("%Y-%m-%d"), "label": d.strftime("%a"), "count": int(v)}
            for d, v in counts.tail(7).items()
        ],
        "activity_84d": [
            {"date": d.strftime("%Y-%m-%d"), "count": int(v)}
            for d, v in counts.items()
        ],
    }


def get_practice_filters() -> Dict[str, Any]:
    pyq = get_pyq_bank()
    qb = get_qb_bank()

    pyq_subjects = sorted(
        [{"id": s, "label": subject_label(s), "count": int((pyq["subject_id"] == s).sum())}
         for s in pyq["subject_id"].dropna().unique() if str(s).strip()],
        key=lambda x: -x["count"],
    )
    pyq_units_by_subj: Dict[str, List[Dict[str, Any]]] = {}
    for sid, grp in pyq.groupby("subject_id"):
        pyq_units_by_subj[str(sid)] = [
            {"id": str(uid), "label": unit_label(uid), "count": int(cnt)}
            for uid, cnt in grp["unit_id"].value_counts().items()
            if str(uid).strip()
        ]

    cycles = []
    if not pyq.empty and "exam_cycle" in pyq.columns:
        non_pre = pyq[~pyq["is_pre_66th"].astype(bool)] if "is_pre_66th" in pyq.columns else pyq
        for cyc, cnt in non_pre["exam_cycle"].value_counts().items():
            if str(cyc).strip():
                cycles.append({"cycle": str(cyc), "count": int(cnt)})

    qb_subjects = []
    qb_units_by_subj: Dict[str, List[Dict[str, Any]]] = {}
    qb_difficulties: List[str] = []
    if not qb.empty:
        qb_subjects = sorted(
            [{"id": s, "label": subject_label(s), "count": int((qb["subject_id"] == s).sum())}
             for s in qb["subject_id"].dropna().unique() if str(s).strip()],
            key=lambda x: -x["count"],
        )
        for sid, grp in qb.groupby("subject_id"):
            qb_units_by_subj[str(sid)] = [
                {"id": str(uid), "label": unit_label(uid), "count": int(cnt)}
                for uid, cnt in grp["unit_id"].value_counts().items()
                if str(uid).strip()
            ]
        if "difficulty" in qb.columns:
            qb_difficulties = sorted([str(d) for d in qb["difficulty"].dropna().unique() if str(d).strip()])

    ca_pool = pyq[fresh_ca_mask(pyq)] if not pyq.empty else pd.DataFrame()
    ca_units = []
    if not ca_pool.empty:
        ca_units = [
            {"id": str(uid), "label": unit_label(uid), "count": int(cnt)}
            for uid, cnt in ca_pool["unit_id"].value_counts().items()
            if str(uid).strip()
        ]

    return {
        "pyq_subjects": pyq_subjects,
        "pyq_units_by_subject": pyq_units_by_subj,
        "mock_cycles": cycles,
        "qb_subjects": qb_subjects,
        "qb_units_by_subject": qb_units_by_subj,
        "qb_difficulties": qb_difficulties,
        "ca_total": int(len(ca_pool)),
        "ca_units": ca_units,
    }


def start_practice_session(
    mode: str = "LEARN",
    pool: str = "PYQ",
    subject_id: Optional[str] = None,
    unit_id: Optional[str] = None,
    exam_cycle: Optional[str] = None,
    difficulty: Optional[str] = None,
    question_ids: Optional[List[str]] = None,
    count: int = 20,
    timed: bool = False,
    duration_minutes: Optional[int] = None,
    shuffle_options: bool = False,
) -> Dict[str, Any]:
    store = get_store()
    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()

    if question_ids:
        selected_df = _find_questions_by_ids(question_ids[:150])
        session_mode = mode or "TARGETED_DRILL"
    elif pool.upper() == "QB":
        df = get_qb_bank()
        if subject_id and subject_id.upper() != "ALL":
            df = df[df["subject_id"].astype(str) == subject_id]
        if unit_id and unit_id.upper() != "ALL":
            df = df[df["unit_id"].astype(str) == unit_id]
        if difficulty and difficulty.upper() != "ALL" and "difficulty" in df.columns:
            df = df[df["difficulty"].astype(str).str.lower() == difficulty.lower()]
        seed = fresh_session_seed()
        selected_df, _ = sample_session_questions(
            df,
            min(count, len(df)) if not df.empty else 0,
            attempts_df=attempts_df,
            seed=seed,
            recent_draws=store.load_recent_draws(),
        )
        session_mode = mode or "QB_PRACTICE"
    elif pool.upper() == "CA":
        pyq = get_pyq_bank()
        filters: Dict[str, Any] = {"ca_recency": "72nd Updated"}
        if unit_id and unit_id.upper() != "ALL":
            filters["ca_units"] = [unit_id]
        cand = select_questions(pyq, attempts_df, mode="CA_PATTERN_LAB", filters=filters, n_questions=len(pyq))
        selected_df, _ = sample_session_questions(
            cand,
            min(count, len(cand)) if not cand.empty else 0,
            attempts_df=attempts_df,
            seed=fresh_session_seed(),
            recent_draws=store.load_recent_draws(),
        )
        session_mode = "CA_PATTERN_LAB"
    elif pool.upper() == "MOCK" and exam_cycle:
        pyq = get_pyq_bank()
        selected_df = select_questions(
            pyq,
            attempts_df,
            mode="RECONSTRUCTED_MOCK",
            filters={"exam_cycle": exam_cycle},
            n_questions=150,
        )
        session_mode = "RECONSTRUCTED_MOCK"
    elif pool.upper() == "REVISION":
        today_iso = date.today().isoformat()
        due_ids: List[str] = []
        if not vault_df.empty:
            due = vault_df[
                (vault_df["next_review_date"].astype(str) <= today_iso)
                & (vault_df["review_stage"].astype(int) < 3)
            ]
            due_ids = due["question_id"].astype(str).tolist()[:count]
        selected_df = _find_questions_by_ids(due_ids)
        session_mode = "MISTAKE_REDRILL"
    else:
        pyq = get_pyq_bank()
        filters = {}
        if subject_id and subject_id.upper() != "ALL":
            filters["subject_id"] = subject_id
        if unit_id and unit_id.upper() != "ALL":
            filters["unit_id"] = unit_id
        cand = select_questions(pyq, attempts_df, mode="DAILY_SUBJECT_DRILL", filters=filters, n_questions=len(pyq))
        selected_df, _ = sample_session_questions(
            cand,
            min(count, len(cand)) if not cand.empty else 0,
            attempts_df=attempts_df,
            seed=fresh_session_seed(),
            recent_draws=store.load_recent_draws(),
        )
        session_mode = "TIMED_PRACTICE" if timed else "DAILY_SUBJECT_DRILL"

    rows = selected_df.to_dict("records") if not selected_df.empty else []
    rng = random.Random(fresh_session_seed())
    if shuffle_options and session_mode != "RECONSTRUCTED_MOCK":
        rows = [maybe_shuffle_options(r, rng) for r in rows]

    questions = [_serialize_question(r) for r in rows]
    if questions:
        store.record_question_draws([q["question_id"] for q in questions])

    sid = f"S_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    dur_sec = (duration_minutes * 60) if duration_minutes else (len(questions) * 72 if timed else 0)
    return {
        "session_id": sid,
        "mode": session_mode,
        "pool": pool.upper(),
        "subject_filter": subject_id or "ALL",
        "timed": bool(timed),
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
    enforce_blank = bool(payload.get("enforce_blank_penalty", mode in {"TIMED_PRACTICE", "RECONSTRUCTED_MOCK"}))
    answers: List[Dict[str, Any]] = list(payload.get("answers") or [])

    qids = [str(a["question_id"]) for a in answers if a.get("question_id")]
    q_df = _find_questions_by_ids(qids)
    q_map = {str(r["question_id"]): r for r in q_df.to_dict("records")} if not q_df.empty else {}

    attempt_rows: List[Dict[str, Any]] = []
    per_question: List[Dict[str, Any]] = []
    for item in answers:
        qid = str(item["question_id"])
        meta = q_map.get(qid, {})
        cor = str(item.get("correct_option") or meta.get("correct_option") or "").strip().upper()
        sel = str(item.get("selected_option") or "").strip().upper()
        sub_e = bool(item.get("option_e_substantive", is_substantive_option_e(meta.get("option_e"))))
        outcome, delta = score_response(
            selected_option=sel,
            correct_option=cor,
            enforce_blank_penalty=enforce_blank,
            option_e_is_substantive=sub_e,
        )
        attempt_rows.append(
            {
                "question_id": qid,
                "exam_cycle": str(meta.get("exam_cycle", "")),
                "subject_id": str(meta.get("subject_id", "")),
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

    summary = store.save_session_attempts(
        session_id=session_id,
        mode=mode,
        attempt_rows=attempt_rows,
        duration_sec=duration_sec,
        subject_filter=subject_filter,
        started_at=started_at,
    )
    store.clear_draft_session()
    return {"summary": summary, "results": per_question}


def get_performance_focus(
    pool: str = "PYQ",
    level: str = "unit",
    subject_id: Optional[str] = None,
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
        pyq = get_pyq_bank()
        bank_df = pyq[fresh_ca_mask(pyq)].reset_index(drop=True) if not pyq.empty else pd.DataFrame()
        use_historical = False
    else:
        pyq = assessment_bank(get_pyq_bank())
        bank_df = eligible_questions(pyq)
        use_historical = historical

    if subject_id and subject_id.upper() != "ALL" and not bank_df.empty:
        bank_df = bank_df[bank_df["subject_id"].astype(str) == subject_id]

    items = inventory(bank_df) if not bank_df.empty else pd.DataFrame(columns=["question_id", "subject_id", "branch_id", "unit_id", "subtopic_id"])
    records = item_evidence(attempts_df)
    ranked = rank_topics(items, records, master, level=level, historical=use_historical) if not items.empty else []
    replay = check_priorities(attempts_df, items, master, level=level, historical=use_historical) if not items.empty else {}

    # Strip large raw id lists if needed? Keep top 15 ids for instant targeted drill buttons
    topics_out = []
    for r in ranked:
        topics_out.append({
            **{k: v for k, v in r.items() if k != "ids" and k != "path"},
            "path": list(r["path"]),
            "drill_ids": list(r["ids"][:15]),
        })

    sessions_list = []
    if not sessions_df.empty:
        s_sorted = sessions_df.sort_values("completed_at", ascending=False).head(30)
        sessions_list = s_sorted.to_dict("records")

    return {
        "pool": pool_up,
        "level": level,
        "historical_applied": use_historical,
        "topics": topics_out,
        "backtest": replay,
        "sessions": sessions_list,
    }


def get_revision_vault(filter_kind: str = "due", subject_id: Optional[str] = None) -> Dict[str, Any]:
    store = get_store()
    vault_df = store.load_vault_df()
    if vault_df.empty:
        return {"items": [], "counts": {"due": 0, "bookmarked": 0, "all": 0}}

    today_iso = date.today().isoformat()
    due_mask = (vault_df["next_review_date"].astype(str) <= today_iso) & (vault_df["review_stage"].astype(int) < 3)
    bm_mask = vault_df["bookmarked"].astype(bool)

    counts = {
        "due": int(due_mask.sum()),
        "bookmarked": int(bm_mask.sum()),
        "all": int(len(vault_df)),
    }

    if filter_kind == "due":
        sub = vault_df[due_mask]
    elif filter_kind == "bookmarked":
        sub = vault_df[bm_mask]
    else:
        sub = vault_df

    qids = sub["question_id"].astype(str).tolist()
    q_df = _find_questions_by_ids(qids)
    q_map = {str(r["question_id"]): _serialize_question(r) for r in q_df.to_dict("records")} if not q_df.empty else {}

    items = []
    for row in sub.to_dict("records"):
        qid = str(row["question_id"])
        q_data = q_map.get(qid)
        if subject_id and subject_id.upper() != "ALL" and q_data and q_data["subject_id"] != subject_id:
            continue
        items.append({**row, "question": q_data})
    return {"items": items[:100], "counts": counts}


def search_qb_facts(query: str = "", subject_id: Optional[str] = None, limit: int = 40) -> List[Dict[str, Any]]:
    df = get_qb_facts()
    if df.empty:
        return []
    work = df.copy()
    if subject_id and subject_id.upper() != "ALL" and "subject_id" in work.columns:
        work = work[work["subject_id"].astype(str) == subject_id]
    if query.strip():
        q = query.strip().lower()
        text_cols = [c for c in work.columns if work[c].dtype == object or str(work[c].dtype) == "string"]
        mask = pd.Series(False, index=work.index)
        for c in text_cols:
            mask |= work[c].astype(str).str.lower().str.contains(q, regex=False, na=False)
        work = work[mask]
    return work.head(limit).fillna("").to_dict("records")


def get_syllabus_priorities(level: str = "unit", subject_id: Optional[str] = None) -> Dict[str, Any]:
    master = get_master_priorities()
    subj = None if not subject_id or subject_id.upper() == "ALL" else subject_id
    res = build_study_plan(master, level=level, subject=subj)
    return {
        "level": level,
        "subject": subject_id or "ALL",
        "cycles": master.get("cycles", []),
        "rows": res.get("rows", []),
        "summary": res.get("folds", []),
    }


def get_settings_payload() -> Dict[str, Any]:
    store = get_store()
    return {
        "backend_mode": store.backend_label,
        "save_status": store.save_status(),
        "daily_target": int(store.get_setting("daily_target", "50") or "50"),
        "exam_date": store.get_setting("exam_date", "2027-01-17") or "2027-01-17",
        "shuffle_options": store.get_setting("shuffle_options", "0") == "1",
        "default_palette_expanded": store.get_setting("default_palette_expanded", "1") == "1",
        "stem_language": store.get_setting("stem_language", "English") or "English",
    }


def update_settings_payload(updates: Dict[str, Any]) -> Dict[str, Any]:
    store = get_store()
    if "daily_target" in updates and updates["daily_target"] is not None:
        store.set_setting("daily_target", str(int(updates["daily_target"])))
    if "exam_date" in updates and updates["exam_date"]:
        store.set_setting("exam_date", str(updates["exam_date"]))
    if "shuffle_options" in updates and updates["shuffle_options"] is not None:
        store.set_setting("shuffle_options", "1" if updates["shuffle_options"] else "0")
    if "default_palette_expanded" in updates and updates["default_palette_expanded"] is not None:
        store.set_setting("default_palette_expanded", "1" if updates["default_palette_expanded"] else "0")
    if "stem_language" in updates and updates["stem_language"]:
        store.set_setting("stem_language", str(updates["stem_language"]))
    store.flush_pending(timeout=10.0)
    return get_settings_payload()
