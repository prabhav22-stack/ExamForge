"""Study priorities and booklet reference tables."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from ui.priority_view import study_priorities


@st.cache_data(show_spinner=False, max_entries=2)
def _searchable_table(path: Path, modified_ns: int):
    frame = pd.read_csv(path)
    search = frame.fillna("").astype(str).agg(" ".join, axis=1).str.casefold()
    return frame, search


@st.fragment
def render_syllabus_ref_page(
    bank_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
    master: Dict[str, Any],
    root_dir: Path,
    practice_page=None,
) -> None:
    st.title("Syllabus")
    st.caption("Explore past papers by subject and build a study list from recurring topics.")
    t_syl, t_plan, t_bs, t_dw = st.tabs(["Subjects", "Study planner", "Missing from booklets", "Common confusing options"], key="syllabus_tab", on_change="rerun")

    if t_syl.open:
        with t_syl:
            study_priorities(master, bank_df, attempts_df, practice_page)

    if t_plan.open:
        from ui.study_plan import render_plan
        with t_plan:
            render_plan(master, bank_df, attempts_df, practice_page)

    if t_bs.open:
        with t_bs:
            bs_p = root_dir / "data" / "processed" / "booklet_blind_spots.csv"
            if bs_p.exists():
                bs_df, searchable = _searchable_table(bs_p, bs_p.stat().st_mtime_ns)
                q_bs = st.text_input("Filter Blind Spots", key="bs_search")
                if q_bs.strip():
                    bs_df = bs_df[searchable.str.contains(q_bs.strip().casefold(), regex=False)]
                st.caption(f"Showing {min(len(bs_df), 100)} of {len(bs_df)} blind spots — filter above to narrow down.")
                st.dataframe(bs_df.head(100), width="stretch", hide_index=True)
            else:
                st.info("`booklet_blind_spots.csv` not found.")

    if t_dw.open:
        with t_dw:
            dw_p = root_dir / "outputs" / "72nd_distractor_watchlist.csv"
            if dw_p.exists():
                dw_df, searchable = _searchable_table(dw_p, dw_p.stat().st_mtime_ns)
                q_dw = st.text_input("Filter Common confusing options", key="dw_search")
                if q_dw.strip():
                    dw_df = dw_df[searchable.str.contains(q_dw.strip().casefold(), regex=False)]
                st.caption(f"Showing {min(len(dw_df), 150)} of {len(dw_df)} watchlist questions — filter above to narrow down.")
                st.dataframe(dw_df.head(150), width="stretch", hide_index=True)
            else:
                st.info("`72nd_distractor_watchlist.csv` not found.")
