"""Daily study plan, practice builder and cross-page drill handoffs."""

from __future__ import annotations

from datetime import date
import html
import json
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.practice.analytics import (
    compute_daily_routine_plan,
    compute_optimal_daily_target,
    activity_streak,
    compute_today_split_progress,
    select_questions,
)
from core.practice.attempt_store import AttemptStore
from ui.components.exam_runner import new_quiz_state, render_exam_runner
from ui.components.progress import activity, goal, trend
from ui.labels import cycle_label, subject_label, unit_label

# Preserved alias for sibling pages & tests
_new_quiz_state = new_quiz_state


@st.cache_resource(show_spinner=False)
def load_qb_bank_cached() -> pd.DataFrame:
    from core.practice.question_bank import load_qb_practice_bank

    return load_qb_practice_bank(Path(__file__).resolve().parent.parent)


# Back-compat alias (earlier builds imported the underscored name).
_load_qb_bank_cached = load_qb_bank_cached


def _branch_filter(pool, prefs, mode):
    from core.branches import branch_labels

    labels = branch_labels(pool)
    options = sorted(labels.unique())
    chosen = []
    if len(options) > 1 and pool.subject_id.isin(["HISTORY", "SCIENCE", "GEOGRAPHY"]).any():
        chosen = st.multiselect("Branches", options, key=f"branches_{mode}",
                                default=[x for x in prefs.get("branches", []) if x in options])
    prefs["branches"] = chosen
    return pool[labels.isin(chosen)] if chosen else pool


def _find_matches(banks, query):
    """Exact IDs first. Materialise only the 50 rows needed for the selector."""
    exact, partial = [], []
    seen = set()
    needle = query.casefold()
    for bank in banks:
        if bank.empty:
            continue
        ids = bank.question_id.astype(str).str.casefold()
        mask = ids.str.contains(needle, regex=False)
        for field in ("stem_en", "stem_hi", "option_a", "option_b", "option_c", "option_d", "option_e"):
            if field in bank:
                mask |= bank[field].astype("string").str.casefold().str.contains(needle, regex=False, na=False)
        for index in mask.to_numpy(dtype=bool).nonzero()[0]:
            uid = ids.iat[index]
            if uid not in seen:
                seen.add(uid)
                bucket = exact if uid == needle else partial
                if len(bucket) < 50:
                    bucket.append((bank, index))
    return pd.DataFrame([bank.iloc[i].to_dict() for bank, i in (exact + partial)[:50]]), len(seen)


@st.fragment
def _search_questions(bank_df, master):
    if st.session_state.pop("_search_launch", False):
        st.rerun()
    with st.expander("Find a question", key="practice_question_search", on_change="rerun") as panel:
        if not panel.open:
            return
        with st.form("practice_search_form"):
            query = st.text_input("Question ID or keywords", placeholder="68th_Q150, Article 32, or Hindi text")
            source = st.selectbox("Question bank", ["PYQs and QB", "PYQs", "QB"])
            st.form_submit_button("Search")
        query = query.strip()
        if len(query) < 2:
            return
        # Keep only the most recent result, scoped to this session and bank.
        # Selecting a match shouldn't re-scan every option of every question.
        cached = st.session_state.get("_last_question_search")
        signature = (source, query.casefold())
        if cached is None or cached[0] is not bank_df or cached[1] != signature:
            banks = [bank_df] if source != "QB" else []
            if source != "PYQs":
                banks.append(load_qb_bank_cached())
            visible, match_count = _find_matches(banks, query)
            st.session_state["_last_question_search"] = (bank_df, signature, visible, match_count)
        else:
            _, _, visible, match_count = cached
        if not match_count:
            st.info("No matching playable questions.")
            return
        st.caption(f"{match_count:,} {'match' if match_count == 1 else 'matches'} \u00b7 Showing up to 50")

        def label(index):
            item = visible.iloc[index]
            stem = " ".join(str(item.stem_en).split())
            return f"{item.question_id} · {subject_label(item.subject_id, master)} · {stem[:110]}"

        result_key = "practice_question_match"
        st.selectbox("Matching questions", range(len(visible)), format_func=label, key=result_key)

        def launch_search_question():
            index = st.session_state[result_key]
            quiz = new_quiz_state("DAILY_SUBJECT_DRILL", "QUESTION_SEARCH", visible.iloc[[index]])
            st.session_state["wp31_quiz"] = quiz
            st.session_state["active_session"] = quiz["session_id"]
            st.session_state["_search_launch"] = True

        st.button("Practise selected question", key="practice_launch_match", on_click=launch_search_question)


@st.cache_resource(show_spinner=False)
def _load_qb_facts_cached() -> pd.DataFrame:
    from core.practice.question_bank import load_qb_facts

    return load_qb_facts(Path(__file__).resolve().parent.parent)


@st.fragment
def _qb_fact_browser():
    with st.expander("Facts to Remember", key="qb_fact_panel", on_change="rerun") as panel:
        if not panel.open:
            return
        facts = _load_qb_facts_cached()
        if facts.empty:
            st.info("No facts available.")
            return
        subject = st.selectbox("Fact subject", ["All", *sorted(facts.subject.dropna().unique())],
                               key="qb_fact_subject")
        query = st.text_input("Search facts", key="qb_fact_search", placeholder="Search by keyword").strip()
        matches = facts if subject == "All" else facts[facts.subject.eq(subject)]
        if query:
            matches = matches[matches.fact.str.contains(query, case=False, regex=False, na=False)]
        if matches.empty:
            st.info("No matching facts. Try another subject or a shorter keyword.")
            return
        size = 20
        pages = (len(matches) + size - 1) // size
        page = st.selectbox("Fact page", range(pages), format_func=lambda i: f"{i+1} of {pages}",
                            key=f"fact_page_{subject}_{query}") if pages > 1 else 0
        start = page * size
        st.caption(f"Showing {start+1}–{min(start+size,len(matches))} of {len(matches):,} facts")
        items = []
        for fact in matches.iloc[start:start+size].itertuples():
            topic = html.escape(str(fact.heading or ""))
            heading = f"<strong>{topic}</strong>" if topic and topic != "FACTS TO REMEMBER" else ""
            items.append(f"<li>{heading}{html.escape(str(fact.fact))}</li>")
        st.html(f'<ol class="ef-fact-list" start="{start+1}">' + "".join(items) + "</ol>")


@st.fragment
def render_test_studio(
    bank_df: pd.DataFrame,
    store: AttemptStore,
    master: Dict[str, Any],
    mock_logs_path: Path,
    practice: bool = False,
) -> None:
    default_pal_exp = store.get_setting("default_palette_expanded", "1") == "1"
    # WP42 handoff: a targeted drill (exact question IDs) handed over from
    # Diagnostics via session_state launches straight into the exam runner.
    _handoff_ids = st.session_state.pop("wp42_drill_ids", None)
    if _handoff_ids and store.load_draft_session():
        st.warning("Finish or discard the saved session before starting another drill.")
        _handoff_ids = None
    if _handoff_ids and not st.session_state.get("wp31_quiz"):
        _handoff_label = str(st.session_state.pop("wp42_drill_label", "Targeted Drill"))
        if not bank_df.empty:
            _bank_idx = bank_df.assign(_qid=bank_df["question_id"].astype(str)).drop_duplicates(
                subset=["_qid"], keep="first"
            ).set_index("_qid")
        else:
            _bank_idx = pd.DataFrame()
        _q_rows = []
        _seen_h: set = set()
        for _qid in _handoff_ids:
            _qs = str(_qid)
            if _qs in _bank_idx.index and _qs not in _seen_h:
                _seen_h.add(_qs)
                _q_rows.append(_bank_idx.loc[_qs])
        if _q_rows:
            _q_df = pd.DataFrame(_q_rows).reset_index(drop=True)
            _qstate = new_quiz_state("DAILY_SUBJECT_DRILL", _handoff_label, _q_df, feedback=True, blank_pen=False)
            st.session_state["wp31_quiz"] = _qstate
            st.session_state["active_session"] = _qstate["session_id"]
            st.rerun()
        else:
            st.warning("Those targeted drill questions are no longer in the active bank.")

    # Exam Focus Mode: hide launchpad chrome whenever a session (active or report card) is loaded
    if st.session_state.get("wp31_quiz"):
        render_exam_runner(store, master, mock_logs_path, default_pal_exp=default_pal_exp)
        return

    st.session_state.pop("active_session", None)

    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()
    default_unseen = store.get_setting("default_unseen_first", "1") == "1"
    default_blank = store.get_setting("default_blank_penalty", "0") == "1"

    # Tolerate a cold/partial master dict (headless tests, degraded artifacts)
    # instead of crashing Today; fall back to the default exam date / no briefs.
    master = master or {}
    try:
        exam = date.fromisoformat(str((master.get("target_exam") or {}).get("exam_date") or "2027-01-17"))
    except ValueError:
        exam = date(2027, 1, 17)
    if bank_df.empty:
        st.warning("No complete questions are available.")
        return
    briefs = {
        b["unit_id"]: b
        for b in (master.get("unit_intelligence_briefs") or [])
        if isinstance(b, dict) and b.get("unit_id")
    }
    subjects = sorted(bank_df["subject_id"].dropna().unique())
    saved = [v for v in store.get_setting("today_subjects", "HISTORY,POLITY").split(",") if v in subjects]
    pair = saved[:2] if len(saved) >= 2 else subjects[:2]
    # WP43.4: modes drawn through the exposure-balanced randomizer.
    # Excluded by design: past-paper mocks (original paper order) and
    # mistake re-drills (oldest-due-first is the point there).
    _SAMPLER_MODES = {"DAILY_SUBJECT_DRILL", "DAILY_MIXED_CAPSULE", "CA_PATTERN_LAB",
                      "RECONSTRUCTED_MOCK", "DISTRACTOR_WATCHLIST", "SAME_DAY_TWO_SUBJECT"}

    def remember_preferences():
        payload = json.dumps(st.session_state["practice_preferences"], sort_keys=True)
        if payload != store.get_setting("practice_preferences", ""):
            store.set_setting("practice_preferences", payload)

    def launch(mode, count, filters=None, feedback=True, penalty=False, unseen=default_unseen):
        filters = filters or {}
        rows = None
        session_seed = None
        if mode in _SAMPLER_MODES and not filters.get("due_only"):
            from core.practice.random_sampler import sample_session_questions

            pool = select_questions(bank_df, attempts_df, vault_df, mode=mode, filters=filters,
                                    n_questions=len(bank_df), unseen_first=unseen,
                                    seed=time.time_ns() % 2**32)
            if not pool.empty:
                recent_draws = store.load_recent_draws() if hasattr(store, "load_recent_draws") else []
                strata = None
                if mode == "SAME_DAY_TWO_SUBJECT":
                    subjs = [s for s in (filters.get("subjects") or []) if s in set(pool["subject_id"].astype(str))]
                    if len(subjs) >= 2:
                        n_a = int(count) // 2
                        strata = {subjs[0]: n_a, subjs[1]: int(count) - n_a}
                sampled, session_seed = sample_session_questions(
                    pool, int(count), attempts_df=attempts_df, recent_draws=recent_draws,
                    strata_counts=strata,
                )
                if not sampled.empty:
                    rows = sampled
                    if hasattr(store, "record_question_draws"):
                        store.record_question_draws(sampled["question_id"].astype(str).tolist())
        if rows is None:
            rows = select_questions(bank_df, attempts_df, vault_df, mode=mode, filters=filters,
                                    n_questions=count, unseen_first=unseen, seed=time.time_ns() % 2**32)
        if rows.empty:
            st.warning("No eligible questions. Try a broader selection.")
            return
        # Optional safe option shuffling (Learn/Revision only, never mocks).
        if (store.get_setting("shuffle_options", "0") == "1"
                and mode in {"DAILY_SUBJECT_DRILL", "MISTAKE_REDRILL", "DISTRACTOR_WATCHLIST"}):
            import random as _random

            from core.practice.random_sampler import maybe_shuffle_options

            _rng = _random.Random(session_seed if session_seed is not None else time.time_ns() % 2**32)
            rows = pd.DataFrame([maybe_shuffle_options(r, _rng) for r in rows.to_dict("records")])
        scope = ",".join(filters.get("subjects", [])) or "ALL"
        quiz = new_quiz_state(mode, scope, rows, feedback=feedback, blank_pen=penalty)
        if practice:
            quiz["language"] = prefs["language"]
            remember_preferences()
        if session_seed is not None:
            quiz["session_seed"] = session_seed
        st.session_state["wp31_quiz"] = quiz
        st.session_state["active_session"] = quiz["session_id"]
        st.rerun()

    if not practice:
        name = store.get_setting("display_name", "").strip()
        # Display name is user input rendered as markdown — escape HTML/link syntax.
        safe_name = html.escape(name).replace("[", "\\[").replace("]", "\\]")
        st.title(f"Welcome back, {safe_name}" if name else "Today")
        days = (exam - date.today()).days
        countdown = (f'<span>Planning date {exam:%d %b %Y} &middot; {days} days left</span>'
                     if days >= 0 else "")
        st.html(f'<div class="ef-date"><strong>{date.today():%A, %d %B}</strong>'
                f' &middot; 72nd BPSC Prelims {countdown}</div>')
    else:
        st.title("Practice")
        st.caption("Choose a session or find a specific question by keyword or ID.")

    draft = store.load_draft_session()
    pending = bool(draft and not draft.get("submitted"))
    quick = st.session_state.pop("quick_view", None) if practice else None
    if not practice:
        main, side = st.columns([2.15, 1], gap="medium")
    if pending:
        ids = [q["question_id"] for q in draft["questions"]]
        draft_bank = bank_df
        if any(str(qid).startswith("QB_") for qid in ids):
            qb = load_qb_bank_cached()
            if not qb.empty:
                draft_bank = pd.concat([bank_df, qb[qb.question_id.isin(ids)]], ignore_index=True)
        valid = set(ids).issubset(set(draft_bank["question_id"]))
        host = st if practice else main
        with host.container(border=True, key="resume"):
            st.html('<div class="ef-kicker">Continue studying</div>')
            st.subheader(str(draft.get("mode", "Practice")).replace("_", " ").title().replace("Ca ", "CA "))
            saved_at = draft.get("draft_saved_ts")
            status = store.save_status() if hasattr(store, "save_status") else "Saved"
            if saved_at and status == "Saved":
                status = time.strftime("Saved %d %b %H:%M UTC", time.gmtime(saved_at))
            st.caption(f"Question {draft.get('q_idx', 0)+1} of {len(ids)} · {status}")
            answered = len(draft.get("answers", {}))
            st.progress(min(1., answered / max(1,len(ids))), text=f"{answered} of {len(ids)} responses")
            if not valid:
                st.warning("This draft contains unavailable questions. Discard it to start a new session.")
            resume, discard = st.columns(2, vertical_alignment="center")
            if resume.button("Resume session", type="primary", disabled=not valid):
                from core.practice.random_sampler import apply_option_order

                rows = draft_bank.set_index("question_id").loc[ids].reset_index().to_dict("records")
                orders = draft.get("option_orders", {})
                draft["questions"] = [apply_option_order(row, orders[row["question_id"]])
                                      if row["question_id"] in orders else row for row in rows]
                st.session_state["wp31_quiz"] = draft
                st.rerun()
            with discard.popover("Discard unfinished session", type="tertiary"):
                st.write("Discard your saved answers and start over? This cannot be undone.")
                if st.button("Discard session", key="confirm_discard"):
                    store.clear_draft_session()
                    st.rerun()
        if practice:
            return

    if not practice:
        sessions_df = store.load_sessions_df()
        raw_target = store.get_setting("daily_q_target", "")
        daily_target = int(raw_target) if raw_target.isdigit() else compute_optimal_daily_target(
            bank_df, attempts_df, vault_df
        )["recommended_daily_qs"]
        plan = compute_daily_routine_plan(exam_date=exam, optimal_daily_qs=daily_target)
        split = compute_today_split_progress(sessions_df, attempts_df)
        streak = activity_streak(attempts_df.created_at.astype(str).str[:10], date.today())
        due = select_questions(bank_df, attempts_df, vault_df, mode="MISTAKE_REDRILL",
                               filters={"due_only": True}, n_questions=len(bank_df))
        seen = set(attempts_df["question_id"])

        mixed = plan["mixed_target"]
        # Past-paper scores only headline the average; reconstructed mocks are
        # a random mixed-year sample and are reported separately (see below).
        mocks = sessions_df[sessions_df["mode"].isin(["FULL_150_MOCK", "FULL_MOCK"])]
        reconstructed = sessions_df[sessions_df["mode"].eq("RECONSTRUCTED_MOCK")]
        average = mocks.tail(5)["scaled_150_score"].mean() if len(mocks) else None
        with side, st.container(border=True, key="plan"):
            goal(split["total_done"], daily_target, streak, len(due))
        remaining = max(0, plan["same_day_target"] - split["same_day_done"])
        mix_left = max(0, mixed - split["mixed_done"])
        if not pending:
            with main:
                with st.container(border=True,key="next_session"):
                    st.html('<div class="ef-kicker">Recommended session</div>')
                    if len(due):
                        n = min(30,len(due))
                        st.subheader("Recall your previous mistakes")
                        st.write(f"{n} due questions · Oldest first · Answers hidden until you check")
                        if st.button("Start revision",type="primary"):
                            launch("MISTAKE_REDRILL",n,{"due_only":True})
                    elif remaining:
                        short_names = {"HISTORY": "History", "POLITY": "Polity", "SCIENCE": "Science"}
                        st.subheader(" + ".join(short_names.get(v, subject_label(v, master)) for v in pair))
                        st.write(f"{remaining} questions · About {max(1,round(remaining*.85))} min")
                        if st.button("Start 2-Subject Check", type="primary", icon=":material/play_arrow:"):
                            launch("SAME_DAY_TWO_SUBJECT",remaining,{"subjects":pair})
                    else:
                        st.subheader("Mixed practice" if mix_left else "Daily plan complete")
                        st.write("Timed practice across subjects · Review solutions after submission")
                    if st.button(f"Start Evening Capsule · {mix_left or mixed} questions",key="btn_launch_capsule",
                                 type="secondary" if remaining or len(due) else "primary"):
                        launch("DAILY_MIXED_CAPSULE",mix_left or mixed,feedback=False,penalty=True)
        with side, st.container(border=True, key="daily_breakdown"):
            st.subheader("Daily plan")
            for name,done,target in [("Subject practice",split["same_day_done"],plan["same_day_target"]),
                                     ("Timed practice",split["mixed_done"],mixed)]:
                if target:
                    st.progress(min(1.,done/target),text=f"{name} · {done} / {target}")
            st.caption(f"{split['ca_lab_done']} current affairs questions today · {len(seen.intersection(bank_df.question_id)):,} of {len(bank_df):,} questions seen")
            if len(mocks):
                st.metric("Last 5 past-paper mocks · /150", f"{average:.1f}")
                st.caption(f"Personal best (past papers) · {mocks.scaled_150_score.max():.1f} / 150")
            if len(reconstructed):
                st.caption(
                    f"Reconstructed mocks · best {reconstructed.scaled_150_score.max():.1f} / 150 "
                    f"over {len(reconstructed)} attempt(s) — mixed years, excluded from the past-paper average."
                )
        with main:
            with st.container(border=True, key="weekly_activity"):
                activity(attempts_df, daily_target)
            if not attempts_df.empty:
                with st.container(border=True):
                    @st.fragment
                    def _progress_chart():
                        view = st.segmented_control("Progress", ["Accuracy","Subjects"], default="Accuracy")
                        trend(attempts_df, master, "today_trend", view or "Accuracy")

                    _progress_chart()
            if not sessions_df.empty:
                st.subheader("Recent sessions")
                for row in sessions_df.sort_values("completed_at", ascending=False).head(4).itertuples():
                    label = row.mode.replace("_", " ").title().replace("Ca ", "CA ")
                    st.write(f"**{label}** · {str(row.completed_at)[:10]} · {row.correct} of {row.total_questions} correct")
        with side:
            if not pending:
                from core.practice.analytics import fresh_ca_mask
                updated = bank_df[fresh_ca_mask(bank_df)]
                if len(updated) and st.button(f"CA Pattern Lab · {min(15,len(updated))} updated questions"):
                    launch("CA_PATTERN_LAB",15,{"ca_recency":"72nd Updated"})
            misses = attempts_df[attempts_df.outcome.isin(["WRONG","BLANK_PENALTY"])]
            if not misses.empty:
                st.subheader("Where to focus")
                for uid,n in misses[misses.unit_id.isin(bank_df.unit_id)].unit_id.value_counts().head(3).items():
                    left,right = st.columns([3,1])
                    left.write(f"**{unit_label(uid, briefs)}** · {n} missed")
                    if right.button("Practise",key=f"focus_{uid}", disabled=pending):
                        launch("DAILY_SUBJECT_DRILL",10,{"units":[uid],"include_pre66":True})
        return

    if quick in ("Mock tests", "Past papers"):
        st.session_state["practice_kind"] = "Mock"
    _search_questions(bank_df, master)
    with st.container(key="session_builder", border=True):
        kind = st.segmented_control("Session", ["Learn", "Timed", "Mock", "QB Practice", "Current affairs"],
                                    key="practice_kind", default=None if "practice_kind" in st.session_state else "Learn") or "Learn"
        if "practice_preferences" not in st.session_state:
            try:
                saved_prefs = json.loads(store.get_setting("practice_preferences", "{}"))
            except (ValueError, TypeError):
                saved_prefs = {}
            st.session_state["practice_preferences"] = (
                {mode: values for mode, values in saved_prefs.items() if isinstance(values, dict)}
                if isinstance(saved_prefs, dict) else {}
            )
        prefs = st.session_state["practice_preferences"].setdefault(kind, {})
        descriptions = {
            "Learn": "Past questions with optional instant feedback.",
            "Timed": "Race the clock across subjects. Review answers at the end.",
            "Mock": "Simulate a full exam or work through a past paper.",
            "QB Practice": "Practise by topic and difficulty from the extra question bank.",
            "Current affairs": "Review recent events separately from your timed scores.",
        }
        st.caption(descriptions[kind])
        languages = ["English", "Hindi", "Both"]
        preferred = prefs.get("language", store.get_setting("stem_language", "Both"))
        language, length = st.columns(2, gap="medium") if kind in ("Learn", "Timed", "QB Practice") else (st, st)
        prefs["language"] = language.selectbox("Question language", languages,
                                         index=languages.index(preferred) if preferred in languages else 2,
                                         key=f"language_{kind}")
        if kind == "Mock":
            papers = bank_df[~bank_df.is_pre_66th.astype(bool) & ~bank_df.is_72nd_ca_counterpart.astype(bool)]
            cycles = sorted(papers.exam_cycle.unique(), reverse=True)
            if quick:
                st.session_state["paper_choice"] = "Reconstructed" if quick == "Mock tests" or not cycles else cycles[0]
            choice = st.selectbox("Paper", cycles + ["Reconstructed"],key="paper_choice",format_func=lambda v: "Reconstructed · mixed years" if v=="Reconstructed" else cycle_label(v))
            mode = "RECONSTRUCTED_MOCK" if choice=="Reconstructed" else "FULL_150_MOCK"
            filters = {"exam_cycle":choice}
            n = len(select_questions(bank_df,attempts_df,mode=mode,filters=filters))
            st.subheader(f"{n} questions · {n*48//60} min {n*48%60:02}s")
            st.caption("Mixed years, sampled without duplicate stems." if choice=="Reconstructed" else "Past paper in original order. Only available, complete questions are included.")
            st.write("Practice scoring · +1 correct · −⅓ wrong or blank · Explicit skip scores zero")
            if st.button("Start mock",type="primary",disabled=not n):
                launch(mode,n,filters,False,True)
            return
        if kind == "QB Practice":
            # EduTeria question-bank practice (non-PYQ): separate pool so PYQ
            # pacing/coverage denominators stay untouched. Drawn through the
            # WP43.4 exposure-balanced sampler like Learn/Timed.
            qb_bank = load_qb_bank_cached()
            if qb_bank.empty:
                st.warning("QB practice bank not ingested yet — run `python scripts/ingest_qb_practice_bank.py`.")
                return
            with st.container(key="qb_builder", border=True):
                st.subheader("Build a question set")
                qb_subjects = sorted(qb_bank["subject_id"].dropna().astype(str).unique())
                default_qb = [s for s in pair if s in qb_subjects] or qb_subjects[:2]
                areas, detail = st.columns(2, gap="medium")
                sel_subj = areas.multiselect("Subjects", qb_subjects,
                                          default=[s for s in prefs.get("subjects", default_qb) if s in qb_subjects],
                                          format_func=lambda v: subject_label(v, master))
                pool = qb_bank[qb_bank["subject_id"].isin(sel_subj)] if sel_subj else qb_bank
                with areas:
                    pool = _branch_filter(pool, prefs, "qb")
                unit_options = sorted(pool["unit_id"].dropna().astype(str).unique())
                sel_units = detail.multiselect("Units", unit_options,
                                           default=[u for u in prefs.get("units", []) if u in unit_options],
                                           format_func=lambda v: unit_label(v, briefs))
                if sel_units:
                    pool = pool[pool["unit_id"].isin(sel_units)]
                difficulties = ["All", "easy", "medium", "hard"]
                diff = detail.selectbox("Difficulty", difficulties, index=difficulties.index(prefs.get("difficulty", "All")),
                                    format_func=lambda v: "All difficulties" if v == "All" else v.title())
                if diff != "All" and "difficulty" in pool.columns:
                    pool = pool[pool["difficulty"].astype(str).str.lower() == diff]
                n_q = length.select_slider("Questions", [5, 10, 20, 30, 50, 100], value=prefs.get("count", 20))
                prefs.update(subjects=sel_subj, units=sel_units, difficulty=diff, count=n_q)
            take = min(int(n_q), len(pool))
            if take:
                st.caption(f"{take} questions this session · {len(pool):,} available with these filters")
            else:
                st.info("No questions match. Clear a unit or change the difficulty.")
            if st.button(f"Start QB Practice · {take} questions", type="primary", disabled=not take, key="btn_launch_qb"):
                from core.practice.random_sampler import maybe_shuffle_options, sample_session_questions

                sampled, sess_seed = sample_session_questions(
                    pool, take, attempts_df=attempts_df,
                    recent_draws=store.load_recent_draws() if hasattr(store, "load_recent_draws") else [],
                )
                if store.get_setting("shuffle_options", "0") == "1":
                    import random as _random

                    _rng = _random.Random(sess_seed)
                    sampled = pd.DataFrame([maybe_shuffle_options(r, _rng) for r in sampled.to_dict("records")])
                if hasattr(store, "record_question_draws"):
                    store.record_question_draws(sampled["question_id"].astype(str).tolist())
                quiz = new_quiz_state("QB_PRACTICE", ",".join(sel_subj) or "ALL", sampled,
                                      feedback=True, blank_pen=default_blank)
                quiz["language"] = prefs["language"]
                quiz["session_seed"] = sess_seed
                remember_preferences()
                st.session_state["wp31_quiz"] = quiz
                st.session_state["active_session"] = quiz["session_id"]
                st.rerun()
            _qb_fact_browser()
            return
        if kind == "Current affairs":
            scope = st.radio("Question source", ["72nd Updated", "Bihar CA"], horizontal=True)
            base_filters = {"ca_recency": "72nd Updated",
                            "ca_scope": "Bihar" if scope == "Bihar CA" else "All CA"}
            st.caption("Events from the past 365 days · Sources checked within 90 days")
            pool = select_questions(bank_df,attempts_df,mode="CA_PATTERN_LAB",filters=base_filters,
                                    n_questions=len(bank_df))
            pool_units = set(pool["unit_id"].astype(str)) if not pool.empty else set()
            from ui.priority_view import current_affairs
            current_affairs(master, pool)
            ordered = [u["unit_id"] for u in master.get("unit", []) if u["subject_id"] == "CURRENT_AFFAIRS"]
            avail_units = [u for u in ordered if u in pool_units] + sorted(pool_units.difference(ordered))
            if avail_units:
                units = st.multiselect("Topics",avail_units,format_func=unit_label)
            else:
                units = []
                st.caption("No questions available in this source yet.")
            filters = {**base_filters, "ca_units": units}
            n = len(select_questions(bank_df,attempts_df,mode="CA_PATTERN_LAB",filters=filters,n_questions=15))
            if n == 0 and avail_units:
                st.caption(
                    "No questions match this combination — clear Topics or choose another source. "
                    f"“{scope}” currently has {len(pool)} question(s) across "
                    f"{len(avail_units)} topic(s): " + ", ".join(unit_label(u, briefs) for u in avail_units) + "."
                )
            st.caption("Review mode · Excluded from timed performance")
            if st.button(f"Start current affairs · {n} questions",type="primary",disabled=not n):
                launch("CA_PATTERN_LAB",n,filters)
            return
        if kind == "Timed":
            n = length.select_slider("Questions",[10,20,30,50,75],value=prefs.get("count", 30))
            prefs["count"] = n
            st.write(f"Mixed subjects · {max(600,n*48)//60} minutes · −⅓ for wrong or blank · Review at the end")
            if st.button("Start timed set",type="primary"):
                launch("DAILY_MIXED_CAPSULE",n,feedback=False,penalty=True)
            return
        areas, detail = st.columns(2, gap="medium")
        selected = areas.multiselect("Subjects", subjects,
                                  default=[s for s in prefs.get("subjects", pair) if s in subjects],
                                  format_func=lambda v: subject_label(v, master))
        if len(selected)==2 and selected!=pair and st.button("Use these subjects for Today"):
            store.set_setting("today_subjects",",".join(selected))
            st.rerun()
        pool = bank_df[bank_df.subject_id.isin(selected)] if selected else bank_df
        with areas:
            pool = _branch_filter(pool, prefs, "learn")
        unit_options = sorted(pool.unit_id.dropna().unique())
        units = detail.multiselect("Units", unit_options,
                               default=[u for u in prefs.get("units", []) if u in unit_options],
                               format_func=lambda v: unit_label(v, briefs))
        cycles = ["ALL", *sorted(pool.exam_cycle.unique())]
        previous_cycle = prefs.get("cycle", "ALL")
        cycle = detail.selectbox("Exam cycle", cycles, index=cycles.index(previous_cycle) if previous_cycle in cycles else 0,
                             format_func=lambda v: "All cycles" if v == "ALL" else cycle_label(v))
        n = length.select_slider("Questions",[5,10,20,30,50,150],value=prefs.get("count", 20))
        prefs.update(subjects=selected, units=units, cycle=cycle, count=n)
        with st.expander("Custom test options"):
            watch = st.checkbox("Only common confusing options")
            unseen = st.toggle("Unseen first",value=default_unseen)
            blank = st.toggle("Deduct ⅓ for blanks",value=default_blank)
            feedback = st.toggle("Check answers during practice",value=True)
        mode = "DISTRACTOR_WATCHLIST" if watch else "DAILY_SUBJECT_DRILL"
        filters = {"subjects":selected,"branches":prefs["branches"],"units":units,"exam_cycle":cycle,"include_pre66":True}
        available = len(select_questions(bank_df,attempts_df,mode=mode,filters=filters,n_questions=n))
        if not available:
            st.info("No matches. Clear a unit or change the exam cycle to widen your selection.")
        elif available < n:
            st.caption(f"Your filters match {available} of the {n} questions requested.")
        if st.button(f"Start practice · {available} questions",type="primary",disabled=not available):
            launch(mode,n,filters,feedback,blank,unseen)
