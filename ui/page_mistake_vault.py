"""
ui/page_mistake_vault.py
WP31.4 Page 3: Spaced-Repetition Mistake Vault & Bookmark Manager.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

import pandas as pd
import streamlit as st

from core.practice.attempt_store import AttemptStore
from ui.page_test_studio import _new_quiz_state


def render_mistake_vault_page(
    bank_df: pd.DataFrame,
    store: AttemptStore,
    test_studio_page: Optional[object] = None,
) -> None:
    st.subheader("Mistake Vault & Spaced-Repetition Queue")
    vault_df = store.load_vault_df()
    att_df = store.load_attempts_df()
    today_str = date.today().isoformat()

    if vault_df.empty:
        st.info("Your Mistake Vault is empty. Wrong answers or bookmarked questions from Page 1 appear here automatically.")
        return

    due_mask = (vault_df["review_stage"].astype(int) < 3) & (vault_df["next_review_date"].fillna("").astype(str) <= today_str)
    unres_mask = vault_df["review_stage"].astype(int) < 3
    bmk_mask = vault_df["bookmarked"].astype(bool)

    m1, m2, m3, m4 = st.columns([1.0, 1.0, 1.0, 1.4])
    m1.metric("Due Today", int(due_mask.sum()))
    m2.metric("Unresolved Mistakes", int(unres_mask.sum()))
    m3.metric("Bookmarked", int(bmk_mask.sum()))
    with m4:
        st.write("")
        if st.button("Re-Drill Due Mistakes", type="primary", use_container_width=True):
            due_qids = vault_df[due_mask | bmk_mask]["question_id"].astype(str).tolist()
            q_df = bank_df[bank_df["question_id"].astype(str).isin(due_qids)].copy()
            if q_df.empty:
                st.warning("No due or bookmarked questions available to drill.")
            else:
                st.session_state["wp31_quiz"] = _new_quiz_state("MISTAKE_REDRILL", "VAULT_DUE", q_df.head(30), feedback=True, blank_pen=False)
                if test_studio_page is not None:
                    st.switch_page(test_studio_page)

    merged = vault_df.merge(bank_df, on="question_id", how="left", suffixes=("", "_bank"))
    if not att_df.empty:
        latest_att = att_df.sort_values("created_at").drop_duplicates("question_id", keep="last")[["question_id", "selected_option"]]
        merged = merged.merge(latest_att, on="question_id", how="left")
    else:
        merged["selected_option"] = ""

    f1, f2, f3, f4 = st.columns(4)
    f_subj = f1.selectbox("Subject", ["ALL"] + sorted(merged["subject_id"].dropna().astype(str).unique().tolist()))
    f_err = f2.selectbox("Error Tag", ["ALL", "FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS", "NONE"])
    f_due = f3.selectbox("Status", ["All Unresolved", "Due Today", "Bookmarked", "Mastered"])
    f_q = f4.text_input("Search Text")

    view = merged.copy()
    if f_subj != "ALL":
        view = view[view["subject_id"].astype(str) == f_subj]
    if f_err != "ALL":
        view = view[view["error_tag"].astype(str) == f_err]
    if f_due == "Due Today":
        view = view[(view["review_stage"].astype(int) < 3) & (view["next_review_date"].fillna("").astype(str) <= today_str)]
    elif f_due == "All Unresolved":
        view = view[view["review_stage"].astype(int) < 3]
    elif f_due == "Bookmarked":
        view = view[view["bookmarked"].astype(bool)]
    elif f_due == "Mastered":
        view = view[view["review_stage"].astype(int) >= 3]
    if f_q.strip():
        q_low = f_q.strip().lower()
        view = view[view["stem_en"].fillna("").astype(str).str.lower().str.contains(q_low, regex=False)]

    st.caption(f"Showing {len(view)} question(s)")
    for _, row in view.head(50).iterrows():
        qid = str(row["question_id"])
        stg = int(row.get("review_stage", 0) or 0)
        hdr = f"[{qid}] {row.get('subject_id', '')} / {row.get('unit_id', '')} | Stage {stg}/3 | Next: {row.get('next_review_date', '')} | Tag: {row.get('error_tag', 'NONE')}"
        with st.expander(hdr, expanded=False):
            st.markdown(str(row.get("stem_en", "")))
            st.caption(f"Last Pick: **{row.get('selected_option', '-') or 'BLANK'}** | Official: **{row.get('correct_option', '')}** | Booklet: `{row.get('booklet_refs', '')}`")
            if row.get("explanation_text"):
                st.caption(f"Explanation: {row['explanation_text']}")
            c_note, c_btn = st.columns([3.0, 1.0])
            new_note = c_note.text_input("Personal Flash Note", value=str(row.get("personal_note", "")), key=f"vnote_{qid}")
            if new_note != str(row.get("personal_note", "")):
                store.upsert_vault_item(qid, personal_note=new_note)
            if c_btn.button("Mark Mastered", key=f"mast_{qid}"):
                store.mark_vault_mastered(qid)
                st.rerun()
