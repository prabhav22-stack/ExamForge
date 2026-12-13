"""Interactive study list with a fixed topic budget and rolling comparisons."""
import pandas as pd
import streamlit as st

from core.practice.analytics import eligible_questions
from core.study_plan import MEAN, plan


def comparisons(result):
    folds = pd.DataFrame(result["folds"])
    if folds.empty:
        st.info("More completed cycles needed.")
        return
    subset = folds[folds.method.eq(MEAN)]
    total = subset.available.sum()
    st.caption(f"{len(subset)} later cycles · Counts include classified questions in the chosen scope. "
               "Each list was rebuilt using earlier cycles only. Ties share credit.")
    methods = folds.pivot(index="cycle", columns="method", values="covered")
    summary = pd.DataFrame({"Mean Q covered": methods.mean(), "Lowest cycle": methods.min(),
                            "Highest cycle": methods.max(),
                            "Cycles beating mean": methods.gt(methods[MEAN]+1e-9, axis=0).sum()})
    summary.index.name = "Ranking method"
    st.dataframe(summary.round(2), width="stretch")
    if total:
        st.caption(f"Historical mean captured {subset.covered.sum()/total:.1%} of classified questions. "
                   f"{subset.unseen.sum()/total:.1%} came from topics with no earlier appearance.")
    st.caption("Linear recency gives successive cycles weights of 1, 2, 3 and so on. "
               "Alternative methods are comparisons only. Five or fewer tests leave substantial uncertainty.")
    with st.expander("How does coverage change with the study budget?"):
        st.line_chart(pd.DataFrame(result["curve"]), x="Topics", y_label="Mean questions covered")
        st.caption("Each point averages the same held-out cycles. Topic counts do not measure study hours.")
    with st.expander("Cycle results and effects of ties"):
        st.dataframe(methods.round(2), width="stretch")
        st.dataframe(subset[["cycle", "available", "covered", "tie_low", "tie_high", "unseen"]].rename(
            columns={"tie_low":"Worst tie choice", "tie_high":"Best tie choice",
                     "unseen":"First appearance Q"}).round(2), hide_index=True, width="stretch")
        st.caption("The tie range describes the choices available on past papers. It is not a forecast interval.")


def render_plan(master, bank, attempts, practice_page):
    st.subheader("Build a study list")
    st.caption("Choose how many topics you can cover. Broad units can take longer than narrow ones. "
               "The list uses past questions per cycle. A topic outside the list can still appear.")
    names = {s["subject_id"]: s["subject_name"] for s in master["subject"]}
    level = st.radio("Plan by", ["Unit", "Subtopic"], horizontal=True).lower()
    subject = st.selectbox("Scope", [None, *names], format_func=lambda s: names.get(s, "All subjects"))
    initial = plan(master, level, subject=subject)
    scope = f"{level}_{subject}"
    n = len(initial["rows"])
    budget = st.slider("Topics to study", 1, n, initial["default"], key=f"budget_{scope}") if n > 1 else 1
    result = initial if budget == initial["default"] else plan(master, level, budget, subject)
    rows = pd.DataFrame(result["rows"]).set_index("id")
    pool = eligible_questions(bank)
    field = level+"_id"
    rows["Playable"] = pool[field].value_counts().reindex(rows.index, fill_value=0)
    attempts = attempts[attempts.question_id.isin(pool.question_id)]
    missed = attempts[attempts.outcome.isin(["WRONG", "BLANK_PENALTY"])].question_id.unique()
    rows["Missed Q"] = pool[pool.question_id.isin(missed)][field].value_counts().reindex(rows.index, fill_value=0)
    rows["Subject"] = rows.subject.map(names)
    selected = result["fixed"].copy()
    if result["tied"]:
        needed = budget - len(selected)
        st.info(f"{len(result['tied'])} topics share the cutoff. Pick {needed} based on your gaps.")
        selected += st.multiselect("Choose tied topics", result["tied"], max_selections=needed,
                                   key=f"ties_{scope}_{budget}",
                                   format_func=lambda k: f"{rows.at[k,'name']} · {rows.at[k,'Missed Q']} missed")
    view = rows.copy()
    view.loc[selected, "status"] = "Selected"
    included = view.loc[selected]
    a, b, c = st.columns(3)
    a.metric("Selected", f"{len(selected)} / {budget}")
    b.metric("Mean past Q in selection", f"{included['mean'].sum():.1f}")
    c.metric("Without practice questions", int(included.Playable.eq(0).sum()))
    omitted = [name for key, name in names.items() if key not in set(included.subject)]
    if subject is None and omitted:
        st.warning("Subjects missing from this selection · " + ", ".join(omitted))
    view["Stable picks"] = [f"{a}–{b} / {len(master['cycles'])}" for a,b in zip(view.certain, view.possible)]
    display = view[["rank","name","Subject","status","mean","seen","latest","last_rank","Stable picks","Playable","Missed Q"]].rename(
        columns={"name":"Topic","rank":"Rank","mean":"Mean Q","seen":"Cycles seen","latest":"Last cycle Q",
                 "last_rank":"Last cycle rank", "status":"List"}).round(2)
    st.caption("Stable picks shows how often a topic stays in the list when one cycle is removed. "
               "The upper count includes cutoff ties. Missed Q counts distinct playable questions ever missed.")
    show_all = st.checkbox("Show topics outside the cutoff", key="plan_show_all")
    st.dataframe(display if show_all else display[view.status.ne("Outside")], hide_index=True, width="stretch")
    recent = view[view.status.eq("Outside") & view.last_rank.le(budget) & view.latest.gt(0)]
    if not recent.empty:
        with st.expander("What would the latest cycle add?"):
            st.caption("These topics reach the latest cycle cutoff, including ties, but fall outside "
                       "the historical list. Check them for possible changes in emphasis.")
            st.dataframe(display.loc[recent.sort_values("last_rank").index], hide_index=True, width="stretch")
    if selected:
        st.download_button("Download selection", display.loc[selected].to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"ExamForge_{scope}.csv", mime="text/csv")
        options = [k for k in selected if rows.at[k, "Playable"]]
        if options:
            pick = st.selectbox("Practise from this list", options, format_func=lambda k: rows.at[k,"name"])
            if st.button("Practise selected topic", disabled=practice_page is None):
                ids = pool.loc[pool[field].eq(pick), "question_id"]
                seen = set(attempts.question_id)
                errors = set(missed)
                ids = ids.sort_values(key=lambda col: col.map(lambda q: (q not in errors, q in seen)),
                                      kind="stable")
                st.session_state["wp42_drill_ids"] = ids.head(10).tolist()
                st.session_state["wp42_drill_label"] = rows.at[pick, "name"]
                st.switch_page(practice_page)
    st.markdown(f"#### How did a {budget}-topic budget perform?")
    st.caption("This compares ranking rules for the full budget, independently of your personal tie choices.")
    comparisons(result)
