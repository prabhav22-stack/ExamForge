"""Shared historical evidence and current inventory views."""
from datetime import date
from pathlib import Path
from core.event_registry import events
import pandas as pd
import streamlit as st

from core.practice.analytics import compute_streak_and_coverage, eligible_questions


def _table(master, items, level):
    rows = []
    for r in items:
        rows.append({"Rank": r["rank"], level.title(): r[level+"_name"],
                     "Mean Q": round(r["mean"], 2), "Cycles seen": r["appearances"],
                     "PYQs": r["raw"], "Omit one cycle": f"{r['best']}–{r['worst']}",
                     "Curated rank": r["curated_rank"],
                     **dict(zip(master["cycles"], r["counts"]))})
    st.dataframe(rows, hide_index=True, width="stretch")


def _validation(master, sid, level):
    folds = pd.DataFrame([r for r in master["backtests"]
                          if r["subject_id"] == sid and r["level"] == level])
    if folds.empty:
        st.caption("More completed cycles needed for a backtest.")
        return
    k = folds.budget.iloc[0]
    st.caption(f"Top {k} {level}s · {folds.cycle.nunique()} held-out cycles · "
               "Each test uses earlier cycles only. Ties share credit at the cutoff.")
    scores = folds.groupby("method")[["covered", "total", "mae"]].mean()
    st.dataframe(scores.rename(columns={"covered":"Mean Q covered", "total":"Mean Q available",
                                        "mae":"Mean absolute count error"}).round(2), width="stretch")
    st.dataframe(folds.pivot(index="cycle", columns="method", values="covered").round(2), width="stretch")


def current_affairs(master, pool):
    with st.expander("Current affairs · recurring themes and coverage gaps"):
        st.caption("History ranks themes across all papers. Fresh counts follow your selected source. "
                   "An empty theme needs reading. Past events do not predict individual news items.")
        rows = []
        for r in master["unit"]:
            if r["subject_id"] != "CURRENT_AFFAIRS":
                continue
            fresh = pool[pool.unit_id.eq(r["unit_id"])]
            rows.append({"Rank": r["rank"], "Theme": r["unit_name"], "Mean Q": round(r["mean"], 2),
                         "Cycles seen": r["appearances"], "Fresh Q": len(fresh),
                         "Last checked": str(fresh.verified_as_of.max()) if len(fresh) else "Gap"})
        missing = [r["Theme"] for r in rows if not r["Fresh Q"]]
        if missing:
            st.write(f"**{len(missing)} themes without fresh questions** · Highest-ranked gap · {missing[0]}")
        st.dataframe(rows, hide_index=True, width="stretch")
        if len(pool):
            st.dataframe(pool[["unit_id", "ca_event_date", "verified_as_of", "ca_source_url"]].drop_duplicates(),
                         column_config={"ca_source_url": st.column_config.LinkColumn("Source")},
                         hide_index=True, width="stretch")
        st.markdown("**Current affairs reading gaps by subtopic**")
        st.caption("A source can support several questions. Count distinct links separately to spot narrow coverage.")
        details = []
        for r in master["subtopic"]:
            if r["subject_id"] != "CURRENT_AFFAIRS":
                continue
            fresh = pool[pool.subtopic_id.eq(r["subtopic_id"])]
            details.append({"Rank": r["rank"], "Reading area": r["subtopic_name"],
                            "Mean Q": round(r["mean"], 2), "Cycles seen": r["appearances"],
                            "Fresh Q": len(fresh), "Source links": fresh.ca_source_url.nunique() if len(fresh) else 0})
        st.dataframe(details, hide_index=True, width="stretch")
        _validation(master, "CURRENT_AFFAIRS", "unit")
    with st.expander("Primary sources - all current affairs"):
        st.caption("Reading only. Historical counts refer to the topic. The event date can precede publication.")
        records = list(events(Path(__file__).resolve().parents[1], master, date.today()))
        if records:
            frame = pd.DataFrame(records).sort_values("published", ascending=False)
            st.dataframe(frame[["summary", "event_date", "published", "topic", "cycles_seen", "url"]],
                         hide_index=True, width="stretch",
                         column_config={"url": st.column_config.LinkColumn("Source")})


def study_priorities(master, bank, attempts, practice_page):
    audit = master["audit"]
    bank = eligible_questions(bank)
    st.subheader("Study priorities")
    st.caption(f"{master['usable']:,} usable PYQs · {len(master['papers'])} papers · "
               f"{len(master['cycles'])} cycles. Ranks use mean questions per cycle. "
               "The 70th papers each contribute half. Counts describe past papers only.")
    with st.expander("Subject coverage and data quality"):
        _table(master, master["subject"], "subject")
        st.write(f"Excluded {audit['cancelled']} cancelled slots, {audit['deleted']} final-key deletions "
                 f"and {audit['unusable']} unreadable question(s). Used {audit['curated']} curated "
                 f"classifications and {audit['corpus_only']} corpus-only labels. "
                 f"{audit['unit_changes']} unit labels changed. {audit['missing_topic']} PYQs count "
                 f"toward parent totals only. Also excluded {audit.get('held', 0)} held, "
                 f"{audit.get('quarantined', 0)} quarantined and {audit.get('review', 0)} pending review.")
        st.caption("Omit one cycle shows the range of ranks after dropping each cycle in turn. "
                   "Curated rank uses matched PYQs only. Zero observations "
                   "leave a topic untested. Broader units can cover more material.")
    names = {s["subject_id"]: s["subject_name"] for s in master["subject"]}
    refs = {b["unit_id"]: " · ".join(r["citation"] for r in b["booklet_refs"] if r.get("citation"))
            for b in master["unit_intelligence_briefs"]}
    query = st.text_input("Search subjects, branches, units, subtopics or citations",
                          key="wp38_syl_search").strip().casefold()
    topics = master["subtopic"]
    matching = {t["unit_id"] for t in topics if query in t["subtopic_name"].casefold()}
    units = [u for u in master["unit"] if u["unit_id"] in matching or query in
             " ".join([names[u["subject_id"]], u["unit_id"], u["branch"], u["unit_name"],
                       refs[u["unit_id"]]]).casefold()]
    available = [s for s in names if any(u["subject_id"] == s for u in units)]
    if not available:
        st.info("No matching topics.")
        return
    sid = st.selectbox("Subject", available, format_func=names.get)
    progress = compute_streak_and_coverage(bank, attempts)["subject_coverage"].get(sid, {})
    answered = attempts[attempts.subject_id.eq(sid) & attempts.outcome.isin(["CORRECT", "WRONG"])]
    accuracy = f"{answered.outcome.eq('CORRECT').mean():.0%}" if len(answered) else "—"
    st.caption(f"{progress.get('pct', 0):.0f}% PYQ coverage · {accuracy} attempted accuracy")
    units = [u for u in units if u["subject_id"] == sid]
    branches = [b for b in master["branch"] if b["subject_id"] == sid]
    if len(branches) > 1:
        _table(master, branches, "branch")
        selected = st.radio("Branch", ["All"] + [b["branch_name"] for b in branches
                            if any(u["branch"] == b["branch_name"] for u in units)], horizontal=True)
        if selected != "All":
            units = [u for u in units if u["branch"] == selected]
    st.caption("Unit and subtopic ranks stay relative to the full subject under filters.")
    level = st.segmented_control("Detail", ["Units", "Subtopics"], default="Units",
                                 selection_mode="single", required=True)
    ids = {u["unit_id"]: u["unit_name"] for u in units}
    if level == "Units":
        _table(master, units, "unit")
        choices = ids
        field = "unit_id"
    else:
        filtered = [t for t in topics if t["unit_id"] in ids]
        _table(master, filtered, "subtopic")
        choices = {t["subtopic_id"]: t["subtopic_name"] for t in filtered}
        field = "subtopic_id"
    with st.expander("How well did these priorities work on later papers?"):
        _validation(master, sid, level.lower()[:-1])
    if not choices:
        return
    pick = st.selectbox("Practise a " + level.lower()[:-1], list(choices), format_func=choices.get)
    uid = pick if field == "unit_id" else next(t["unit_id"] for t in filtered if t[field] == pick)
    st.write(ids[uid])
    st.caption(refs[uid] or "No booklet citation available")
    pool = bank[bank[field].eq(pick)]
    seen = set(attempts.question_id)
    pool = pool.sort_values("question_id", key=lambda col: col.isin(seen), kind="stable")
    st.caption(f"{pool.question_id.isin(seen).sum()} / {len(pool)} playable questions seen")
    if st.button("Practise", key=f"syllabus_{pick}", disabled=pool.empty or practice_page is None):
        st.session_state["wp42_drill_ids"] = pool.question_id.head(10).tolist()
        st.session_state["wp42_drill_label"] = choices[pick]
        st.switch_page(practice_page)
