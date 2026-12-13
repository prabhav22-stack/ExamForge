"""Action-first performance page. Only the active source is loaded and analysed."""
from html import escape

import pandas as pd
import streamlit as st

from backend.learning_focus import assessment_bank, check_priorities, drill_ids, inventory, item_evidence, rank_topics, summarize
from core.practice.analytics import eligible_questions
from ui.components.exam_runner import new_quiz_state
from ui.labels import subject_label


def _pct(value):
    return "—" if value is None else f"{value:.0%}"


def _range(row):
    return f"{_pct(row['low'])}–{_pct(row['high'])}" if row["n"] else "No answers"


def _action(row):
    if row["repeated"]:
        return "Relearn the concept", "You missed the same question more than once. Work through the solution, then try a different question."
    if row["sure"]:
        return "Check your reasoning", "You marked a wrong answer as sure. Explain why your choice failed before checking the key."
    if row["open"] > 1:
        return "Review mistakes", "Review the missed questions, then test yourself again after a day."
    if row["open"]:
        return "Check one miss", "One miss is a lead. Try fresh questions before treating this as a weak area."
    if row["guessed"]:
        return "Check a guess", "You got the answer right by guessing. Try recalling the rule without looking at the choices."
    if row["blanks"] or row["skips"]:
        return "Revisit unanswered questions", "Try these without a timer to distinguish pacing issues from gaps in recall."
    if not row["n"]:
        return "Take a baseline", "Try a few questions here. There is no evidence of weakness yet."
    return "Extend your coverage", "No outstanding errors here. Try unseen questions to check transfer."


def _headline(stats):
    metrics = [
        ("First answers", _pct(stats["accuracy"]), f"{stats['correct']} of {stats['n']} correct"),
        ("Open mistakes", stats["open"], f"{stats['sure']} marked sure"),
        ("Correct guesses", stats["guessed"], "Latest actual choice"),
        ("Cleared on retest", f"{stats['recovered']} / {stats['delayed']}", "At least 24 hours later"),
    ]
    st.html('<div class="ef-performance-stats">' + "".join(
        f'<div><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>'
        for label, value, detail in metrics) + '</div>')


def _drill(row, records, bank, store, destination, qb, limit):
    options = {name: drill_ids(row, records, name, limit)
               for name in ("Delayed retest", "Review mistakes", "Check guesses", "Unanswered", "Fresh questions")}
    options = {k: v for k, v in options.items() if v}
    if not options:
        st.caption("All questions here have been answered. Choose another topic to continue.")
        return
    kind = st.radio("Practice plan", list(options), horizontal=True, label_visibility="collapsed",
                    key="focus_drill_" + str(row["path"]))
    ids = options[kind]
    if kind == "Delayed retest":
        st.caption("These misses have rested for at least 24 hours. Answer from memory before checking the solution.")
    if store.load_draft_session():
        st.info("Resume or discard your saved session on Today before starting this drill.")
        return
    if st.button(f"Practise {len(ids)} question{'s' if len(ids) != 1 else ''}",
                 type="primary", icon=":material/play_arrow:", key="focus_start"):
        index = bank.set_index("question_id")
        import random
        from core.practice.random_sampler import maybe_shuffle_options, sample_session_questions
        if kind == "Fresh questions":
            pool = index.loc[[q for q in row["ids"] if q not in records]].reset_index()
            selected, seed = sample_session_questions(pool, len(ids), recent_draws=store.load_recent_draws())
        else:
            selected = index.loc[ids].reset_index()
            seed = random.SystemRandom().getrandbits(32)
        if store.get_setting("shuffle_options", "0") == "1":
            rng = random.Random(seed)
            selected = pd.DataFrame([maybe_shuffle_options(r, rng) for r in selected.to_dict("records")])
        store.record_question_draws(selected.question_id.tolist())
        mode = "QB_PRACTICE" if qb else "DAILY_SUBJECT_DRILL"
        if row["subject"] == "CURRENT_AFFAIRS":
            mode = "CA_PATTERN_LAB"
        elif kind in ("Review mistakes", "Delayed retest"):
            mode = "MISTAKE_REDRILL"
        quiz = new_quiz_state(mode,
                              row["subject"], selected, feedback=True, blank_pen=False)
        quiz["language"] = store.get_setting("stem_language", "Both")
        quiz["session_seed"] = seed
        st.session_state["wp31_quiz"] = quiz
        st.session_state["active_session"] = quiz["session_id"]
        if destination is not None:
            st.switch_page(destination)
        else:
            st.rerun()


def _detail(row, records, bank, store, destination, qb, limit, weighted, overall, master):
    action, tip = _action(row)
    label = subject_label(row["subject"], master)
    with st.container(border=True, key="focus_detail"):
        st.html(f'<div class="ef-kicker">{escape(label)} &nbsp; / &nbsp; {escape(action)}</div>')
        st.subheader(row["name"])
        st.write(tip)
        evidence = [f"{row['correct']} of {row['n']} first answers correct",
                    f"{row['open']} open mistakes", f"{row['repeated']} missed repeatedly"]
        if weighted:
            evidence.append(f"{row['mean']:.2f} historical questions per cycle")
        st.caption(" · ".join(evidence))
        other_n = overall["n"] - row["n"]
        if other_n and row["n"]:
            others = (overall["correct"] - row["correct"]) / other_n
            st.caption(f"First answers here {_pct(row['accuracy'])} · Elsewhere in this selection "
                       f"{others:.0%} across {other_n} choices · 95% range here {_range(row)}")
        elif row["n"]:
            st.caption(f"95% range for first answers here: {_range(row)}")
        _drill(row, records, bank, store, destination, qb, limit)
        with st.expander("See the evidence", key="focus_evidence", on_change="rerun") as panel:
            if panel.open:
                st.write(f"**First-answer accuracy**  {_pct(row['accuracy'])}  ·  95% Wilson range {_range(row)}")
                st.caption(f"{row['seen']} of {row['total']} questions seen · {row['skips']} skipped · "
                           f"{row['blanks']} left blank · {row['sure']} confident misses · "
                           f"{row['guessed']} correct guesses")
                if row["seconds"] is not None:
                    st.caption(f"Median time on first answers was {row['seconds']:.0f} seconds.")
                samples = []
                stems = bank.set_index("question_id").stem_en
                for q in row["ids"]:
                    e = records.get(q)
                    if e is None:
                        continue
                    samples.append({"Question": q, "Stem": stems.get(q, ""), "First answer": e.first.title() or "-",
                                    "Latest": e.last.title(), "Misses": e.misses,
                                    "Open mistake": e.open_error,
                                    "Error tag": e.tag.replace("_", " ").title() if e.tag != "NONE" else ""})
                if samples:
                    st.dataframe(pd.DataFrame(samples).sort_values(["Open mistake", "Misses"], ascending=False),
                                 hide_index=True, width="stretch")


def render_focus(attempts, pyq, master, store, destination):
    # Never share personal rows or recommendations across Streamlit sessions.
    a, b, c = st.columns([1, 1.25, 1.15], gap="medium")
    qb_count = attempts.question_id.str.startswith("QB_", na=False).sum()
    ca_count = attempts.question_id.str.startswith("CA72_", na=False).sum()
    sources = ["Past papers", "QB Practice", "Current affairs"]
    default = 0 if attempts.empty or len(attempts) > qb_count + ca_count else 1 if qb_count else 2
    source = a.selectbox("Question source", sources, index=default, key="focus_source")
    qb = source == "QB Practice"
    if qb:
        from ui.page_test_studio import load_qb_bank_cached
        bank = load_qb_bank_cached()
    else:
        bank = pyq
    if bank is None or bank.empty:
        st.info("No questions available in this source.")
        return
    if not qb:
        bank = assessment_bank(bank, store.get_classification_overrides())
        current = bank.question_id.str.startswith("CA72_", na=False) | bank.subject_id.eq("CURRENT_AFFAIRS")
        bank = bank[current if source == "Current affairs" else ~current]
    bank = eligible_questions(bank)
    if bank.empty:
        st.info("No eligible questions in this source today.")
        return
    items = inventory(bank)
    records = item_evidence(attempts[attempts.question_id.isin(items.question_id)])
    subjects = sorted(items.subject_id.unique())
    sid = b.selectbox("Subject", ["ALL", *subjects], key=f"focus_subject_{source}",
                      format_func=lambda s: subject_label(s, master))
    if sid != "ALL":
        items = items[items.subject_id.eq(sid)]
    levels = ["Subject", "Branch", "Subtopic"] if qb else ["Subject", "Branch", "Unit", "Subtopic"]
    level = c.selectbox("Compare by", levels, index=len(levels)-1, key=f"focus_level_{source}").lower()
    branch = "All branches"
    if sid != "ALL" and level in ("unit", "subtopic"):
        branches = sorted(set(items.branch_id) - {""})
        if len(branches) > 1:
            branch = st.selectbox("Branch", ["All branches", *branches], key=f"focus_branch_{source}_{sid}")
            if branch != "All branches":
                items = items[items.branch_id.eq(branch)]
    historical = source == "Past papers"
    stats = summarize(items.question_id, records)
    _headline(stats)
    st.caption(f"{stats['seen']:,} of {stats['total']:,} questions seen · {stats['blanks']} last left blank · "
               f"{stats['skips']} last skipped. Blanks and skips are excluded from accuracy.")
    missing = items[level + "_id"].eq("")
    unassigned = int((missing & items.question_id.isin(records)).sum())
    if missing.any():
        st.caption(f"{missing.sum()} questions ({unassigned} seen) have no reliable {level} label. They count above. "
                   "Choose Subject to include them in the ranking.")

    st.subheader("Where to focus")
    left, right = st.columns([1.6, 1], vertical_alignment="bottom") if historical else (None, st)
    method = left.radio("Rank by", ["Your mistakes", "Mistakes × past frequency"] if historical else ["Your mistakes"],
                        horizontal=True, key="focus_order") if historical else "Your mistakes"
    limit = right.selectbox("Drill length", [5, 10, 15, 20], index=1, key="focus_size",
                            format_func=lambda n: f"Up to {n} questions")
    weighted = historical and method != "Your mistakes"
    ranked = rank_topics(items, records, master, level, historical=weighted)
    if not ranked:
        st.info("No labels at this level. Try a broader grouping.")
        return
    if weighted and any(r["mean"] is None for r in ranked):
        weighted = False
        st.caption("Historical mapping is incomplete for this selection. Ranked by your mistakes only.")
    if not stats["seen"]:
        st.info("This selection has no recorded practice. Choose a baseline drill to get started.")
    elif not any(r["open"] for r in ranked):
        st.caption("No outstanding misses at this level. Check guesses and gaps in coverage.")
    view = st.segmented_control("Show topics", ["Priority order", "Open mistakes", "Unanswered", "Untested"],
                                default="Priority order", label_visibility="collapsed", key="focus_show")
    if view == "Open mistakes":
        ranked = [r for r in ranked if r["open"]]
    elif view == "Unanswered":
        ranked = [r for r in ranked if r["blanks"] or r["skips"]]
    elif view == "Untested":
        ranked = [r for r in ranked if not r["n"]]
    if not ranked:
        st.info("No matching topics. Select Priority order to see all.")
        return
    lookup = {r["path"]: r for r in ranked}
    labels = {r["path"]: f"{n}. {r['name']} · {r['open']} open · {r['n']} answered"
              for n, r in enumerate(ranked, 1)}
    picked = st.selectbox("Choose a topic", list(lookup), format_func=labels.get,
                          key=f"focus_pick_{source}_{sid}_{level}_{method}_{view}_{branch}")
    _detail(lookup[picked], records, bank, store, destination, qb, limit, weighted, stats, master)
    plural = "" if len(ranked) == 1 else "es" if level == "branch" else "s"
    st.subheader(f"Compare {len(ranked)} {level}{plural}")
    table = pd.DataFrame([{
        "Topic": r["name"], "Subject": subject_label(r["subject"], master),
        "First answer %": round(r["accuracy"]*100, 1) if r["n"] else None,
        "Answered": r["n"], "Open": r["open"], "Repeated": r["repeated"],
        "Sure but wrong": r["sure"], "Guessed right": r["guessed"],
        "Blank": r["blanks"], "Skipped": r["skips"], "95% range": _range(r),
        "Unseen": r["total"] - r["seen"], **({"Past Q/cycle": round(r["mean"], 2)} if weighted else {}),
    } for r in ranked])
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "First answer %": st.column_config.ProgressColumn("First answer", min_value=0, max_value=100, format="%.1f%%")})
    st.download_button("Download topic comparison", table.to_csv(index=False).encode("utf-8-sig"),
                       "study-focus.csv", "text/csv", on_click="ignore")
    with st.expander("Did past priorities flag harder questions for me?", key="focus_replay", on_change="rerun") as panel:
        if panel.open:
            replay = check_priorities(attempts, items, master, level, weighted)
            st.caption("This replays your history one day at a time using the source, subject and level above. "
                       "The topic list filter does not change the replay.")
            if replay["days"]:
                a, b = st.columns(2)
                for col, name, label in ((a, "focus", "Top priorities"), (b, "other", "Other tested topics")):
                    total, wrong = replay[name+"_n"], replay[name+"_wrong"]
                    col.metric(label, f"{wrong/total:.0%} missed")
                    col.caption(f"{wrong} of {total} fresh questions")
                st.write(f"Based on {replay['days']} comparable study days. A higher miss rate on priority "
                         "topics suggests this ranking could help you identify difficult areas.")
            else:
                st.info("No comparable days yet. Try new questions from both flagged and other previously tested topics.")
            st.caption("Each day uses only earlier days’ attempts to select up to three topics with open errors. "
                       "Only days with fresh answers in both groups count. The syllabus and past-paper weights "
                       "are held fixed. Your question choices and small samples can distort the comparison.")
    with st.expander("How are these priorities calculated?"):
        st.write("Each playable question ID counts once. Accuracy uses its first actual choice. "
                 "A mistake stays open until a correct answer at least 24 hours after the last miss, "
                 "without the Guess tag. This is a review rule, not a guarantee of retention.")
        st.write("Two or more distinct open mistakes come first, then one miss, guesses or unanswered items, "
                 "untested topics and finally the rest. Within each group, the lower Wilson bound "
                 "on open mistakes per answered question reduces the influence of small samples. "
                 "Repeated and confident misses break ties. Past frequency optionally multiplies the bound "
                 "by the historical mean questions per cycle for PYQs only.")
        st.caption("A wide range means limited evidence. These ranges are descriptive because you choose "
                   "what to practise and questions can overlap. Topic difficulty varies. "
                   "This is a study order, not predicted marks. Retired questions stay in History.")
