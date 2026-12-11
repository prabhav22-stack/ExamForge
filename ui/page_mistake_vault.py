"""
ui/page_mistake_vault.py
WP38.5 Page 3: Spaced-Repetition Mistake Vault, Due-Date Pills,
Inline Notes, Trap Twins (AI Drill), & 2026-27 CA Update Hooks.
"""

from __future__ import annotations

import html
from datetime import date
from typing import List, Optional

import pandas as pd
import streamlit as st

from backend.ai_coach import DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, GeminiCoach, resolve_gemini_api_key
from core.practice.attempt_store import AttemptStore
from ui.components.exam_runner import new_quiz_state
from ui.components.solution import solution
from ui.labels import booklet_label, subject_label, unit_label


def _due_pill_html(review_stage: int, next_review_date: str, today_str: str) -> str:
    if review_stage >= 3:
        return "<span class='ef-badge ef-badge-success'>Mastered</span>"
    if not next_review_date or next_review_date <= today_str:
        return "<span class='ef-badge ef-badge-danger'>Due Today</span>"
    try:
        delta_d = (date.fromisoformat(next_review_date[:10]) - date.fromisoformat(today_str)).days
        lbl = f"+{delta_d}d ({next_review_date[:10]})"
    except Exception:
        lbl = next_review_date[:10]
    return f"<span class='ef-badge ef-badge-accent'>{html.escape(lbl)}</span>"


def _build_ca_cheat_sheet_md(ca_df: pd.DataFrame) -> str:
    lines: List[str] = ["# ExamForge — 72nd BPSC (2026-27) CA Pattern Update Sheet", ""]
    if ca_df.empty:
        lines.append("_No CA update hooks logged yet._")
        return "\n".join(lines)
    for uid, grp in ca_df.groupby(ca_df["unit_id"].fillna("CA_GENERAL").replace("", "CA_GENERAL")):
        lines.append(f"## {uid}")
        for _, r in grp.iterrows():
            lines.append(f"- **[{r['question_id']} | {r.get('exam_cycle', '')}]** {r.get('stem_en', '')}")
            if str(r.get("ca_update_note", "")).strip():
                lines.append(f"  - **2026-27 Update:** {r['ca_update_note']}")
        lines.append("")
    return "\n".join(lines)


@st.fragment
def render_mistake_vault_page(
    bank_df: pd.DataFrame,
    store: AttemptStore,
    test_studio_page: Optional[object] = None,
) -> None:
    st.title("Revision")
    quick = st.session_state.pop("quick_view", None)
    if quick in ("Bookmarked", "Personal notes"):
        st.session_state["revision_status"] = quick
        st.session_state["revision_tab"] = "Mistakes & Bookmarks"
    vault_df = store.load_vault_df()
    today_str = date.today().isoformat()

    if vault_df.empty:
        with st.container(border=True):
            st.info(
                "Your Mistake Vault is currently empty. Wrong answers, bookmarked questions, "
                "or 2026-27 CA Update Hooks from **Practice** will queue here automatically on a 1d -> 3d -> 7d spaced-repetition cadence."
            )
        return

    due_mask = (vault_df["review_stage"].astype(int) < 3) & (vault_df["next_review_date"].fillna("").astype(str) <= today_str)
    unres_mask = vault_df["review_stage"].astype(int) < 3
    bmk_mask = vault_df["bookmarked"].astype(bool)
    has_draft = bool(store.load_draft_session())
    if has_draft:
        st.info("Finish or discard the saved session in Today to start a review.")

    att_df = store.load_attempts_df()
    failures = att_df[att_df.outcome.isin(["WRONG", "BLANK_PENALTY"])]
    repeated = failures.question_id.value_counts()
    confident = set(failures.loc[failures.confidence_tag.eq("SURE"), "question_id"])
    overdue = due_mask & vault_df.next_review_date.fillna("").lt(today_str)
    st.caption(f"{overdue.sum()} overdue · {bmk_mask.sum()} bookmarked · {(~unres_mask).sum()} mastered")
    m1, m2, m3, m4 = st.columns([1.0, 1.0, 1.0, 1.4], vertical_alignment="center")
    m1.metric("Due now", int(due_mask.sum()))
    m2.metric("Unresolved Mistakes", int(unres_mask.sum()))
    m3.metric("Repeated errors", int((repeated >= 2).sum()))
    with m4:
        if st.button("Start revision", type="primary", width="stretch", disabled=has_draft or not due_mask.any()):
            due_qids = vault_df[due_mask].sort_values("next_review_date")["question_id"].astype(str).tolist()
            q_df = bank_df.set_index("question_id").reindex(due_qids).dropna(subset=["stem_en"]).reset_index()
            if q_df.empty:
                st.warning("These questions are awaiting content review.")
            else:
                qstate = new_quiz_state("MISTAKE_REDRILL", "VAULT_DUE", q_df.head(30), feedback=True, blank_pen=False)
                st.session_state["wp31_quiz"] = qstate
                st.session_state["active_session"] = qstate["session_id"]
                if test_studio_page is not None:
                    st.switch_page(test_studio_page)

    merged = vault_df.merge(bank_df, on="question_id", how="left", suffixes=("", "_bank"))
    if not att_df.empty:
        latest_att = att_df.sort_values("created_at").drop_duplicates("question_id", keep="last")[["question_id", "selected_option"]]
        merged = merged.merge(latest_att, on="question_id", how="left")
    else:
        merged["selected_option"] = ""

    tab_all, tab_ca = st.tabs(["Mistakes & Bookmarks", "2026-27 CA Update Hooks"], key="revision_tab", on_change="rerun")

    if tab_all.open:
        with tab_all:
            coach_available = bool(resolve_gemini_api_key())
            with st.container(border=True):
                f1, f2, f3, f4 = st.columns(4)
                f_subj = f1.selectbox(
                    "Subject",
                    ["ALL"] + sorted(merged["subject_id"].dropna().astype(str).unique().tolist()),
                    format_func=lambda s: "All subjects" if s == "ALL" else subject_label(s),
                )
                f_err = f2.selectbox("Error Tag", ["ALL", "FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS", "NONE"])
                f_due = f3.selectbox("Status", ["All Unresolved", "Due Today", "Overdue", "Repeated errors", "High confidence misses", "Bookmarked", "Personal notes", "Mastered"], key="revision_status")
                f_q = f4.text_input("Search Text", placeholder="Keyword in stem...")

            view = merged.copy()
            if f_subj != "ALL":
                view = view[view["subject_id"].astype(str) == f_subj]
            if f_err != "ALL":
                view = view[view["error_tag"].astype(str) == f_err]
            if f_due == "Due Today":
                view = view[(view["review_stage"].astype(int) < 3) & (view["next_review_date"].fillna("").astype(str) <= today_str)]
            elif f_due == "All Unresolved":
                view = view[view["review_stage"].astype(int) < 3]
            elif f_due == "Overdue":
                view = view[view.question_id.isin(vault_df.loc[overdue,"question_id"])]
            elif f_due == "Repeated errors":
                view = view[view.question_id.isin(repeated[repeated >= 2].index)]
            elif f_due == "High confidence misses":
                view = view[view.question_id.isin(confident)]
            elif f_due == "Personal notes":
                view = view[view.personal_note.fillna("").str.strip().ne("")]
            elif f_due == "Bookmarked":
                view = view[view["bookmarked"].astype(bool)]
            elif f_due == "Mastered":
                view = view[view["review_stage"].astype(int) >= 3]
            if f_q.strip():
                q_low = f_q.strip().lower()
                view = view[view["stem_en"].fillna("").astype(str).str.lower().str.contains(q_low, regex=False)]

            order, pages = st.columns(2)
            sort = order.selectbox("Sort by",["Due date","Recent activity","Most mistakes"])
            view = view.assign(misses=view.question_id.map(repeated).fillna(0))
            field = {"Due date":"next_review_date","Recent activity":"updated_at","Most mistakes":"misses"}[sort]
            view = view.sort_values(field,ascending=sort=="Due date")
            page = pages.selectbox("Page",range(1,max(1,(len(view)+9)//10)+1))
            st.caption(f"{len(view)} matches · 10 per page")
            if len(view) and st.button("Practise matching questions · up to 30", disabled=has_draft):
                pool = bank_df.set_index("question_id").reindex(view.question_id).dropna(subset=["stem_en"]).head(30)
                if len(pool):
                    st.session_state["wp31_quiz"] = new_quiz_state("MISTAKE_REDRILL", "FILTERED", pool.reset_index())
                    st.switch_page(test_studio_page)
                else:
                    st.warning("No complete questions available in this selection.")

            if coach_available:
                cs_subj = f_subj if f_subj != "ALL" else (
                    str(view["subject_id"].dropna().iloc[0]) if not view.empty and view["subject_id"].notna().any() else "HISTORY"
                )
                cs_c1, cs_c2 = st.columns([1.8, 1.0], vertical_alignment="center")
                if cs_c1.button(f"Synthesize Comparative Cheat Sheet ({cs_subj})", width="stretch"):
                    with st.spinner(f"Synthesizing comparative table for {cs_subj}..."):
                        try:
                            coach = GeminiCoach(
                                deep_model=store.get_setting("ai_deep_model", DEFAULT_DEEP_MODEL),
                                fast_model=store.get_setting("ai_fast_model", DEFAULT_FAST_MODEL),
                                store=store,
                            )
                            subj_items = merged[merged["subject_id"].astype(str) == cs_subj].to_dict(orient="records")
                            sheet = coach.synthesize_comparative_sheet(subj_items, cs_subj)
                            st.session_state["wp36_comp_sheet"] = sheet.model_dump()
                        except Exception as exc:
                            st.error(f"Cheat sheet error: {exc}")
                sheet_d = st.session_state.get("wp36_comp_sheet")
                if sheet_d:
                    md_lines = [f"# {sheet_d['title']}", ""]
                    cols = sheet_d.get("comparison_columns", [])
                    if cols:
                        md_lines.append("| " + " | ".join(cols) + " |")
                        md_lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
                        for rw in sheet_d.get("comparison_rows", []):
                            md_lines.append("| " + " | ".join(str(x) for x in rw) + " |")
                    md_lines += ["", "## Memory Hooks"] + [f"- {h}" for h in sheet_d.get("memory_hooks", [])]
                    md_lines += ["", "## High-Risk Traps"] + [f"- {t}" for t in sheet_d.get("high_risk_traps", [])]
                    md_str = "\n".join(md_lines)
                    cs_c2.download_button(
                        "Download Cheat Sheet (.md)",
                        data=md_str.encode("utf-8"),
                        file_name=f"cheat_sheet_{sheet_d['subject_id']}.md",
                        mime="text/markdown",
                        width="stretch",
                    )
                    with st.expander(f"Comparative Sheet: {sheet_d['title']}", expanded=True):
                        st.markdown(md_str)

            bank_ids = set(bank_df.question_id)
            if view.empty:
                st.info("No Mistake Vault items match these filters.")
            else:
                for _, row in view.iloc[(page-1)*10:page*10].iterrows():
                    qid = str(row["question_id"])
                    stg = int(row.get("review_stage", 0) or 0)
                    nxt = str(row.get("next_review_date", "") or "")
                    err_t = str(row.get("error_tag", "NONE") or "NONE")
                    with st.container(border=True):
                        top_l, top_r = st.columns([3.6, 1.0], vertical_alignment="center")
                        top_l.html(
                            "<div class='ef-badge-row'>"
                            f"<span class='ef-badge ef-mono'>{html.escape(qid)}</span>"
                            f"<span class='ef-badge'>{html.escape(subject_label(row.get('subject_id', '')))} / {html.escape(unit_label(row.get('unit_id', '')))}</span>"
                            f"{_due_pill_html(stg, nxt, today_str)}"
                            f"<span class='ef-badge'>Stage {stg}/3</span>"
                            f"<span class='ef-badge ef-badge-warn'>{html.escape(err_t)}</span>"
                            "</div>"
                        )
                        if top_r.button("Review", key=f"mast_{qid}", disabled=has_draft or qid not in bank_ids):
                            item = bank_df[bank_df.question_id.eq(qid)]
                            st.session_state["wp31_quiz"] = new_quiz_state("MISTAKE_REDRILL","REVIEW",item)
                            st.switch_page(test_studio_page)
                        if pd.isna(row.get("stem_en")):
                            st.caption("Awaiting content review")
                            continue
                        st.markdown(str(row["stem_en"]))
                        with st.expander("Reveal answer and explanation", key=f"reveal_{qid}",
                                         on_change="rerun") as reveal:
                            if reveal.open:
                                st.write(f"Last pick · {row.get('selected_option') or 'Blank'}   /   Correct · {row['correct_option']}")
                                solution(row)

                        new_note = st.text_area("Personal Flash Note", value=str(row.get("personal_note", "")), key=f"vnote_{qid}", height=60)
                        if new_note != str(row.get("personal_note", "")):
                            store.upsert_vault_item(qid, personal_note=new_note)

                        if coach_available:
                            if st.button("Practice 2 Trap Twins (AI Drill)", key=f"twin_btn_{qid}"):
                                with st.spinner("Generating 2 Trap Twin variants..."):
                                    try:
                                        coach = GeminiCoach(
                                            deep_model=store.get_setting("ai_deep_model", DEFAULT_DEEP_MODEL),
                                            fast_model=store.get_setting("ai_fast_model", DEFAULT_FAST_MODEL),
                                            store=store,
                                        )
                                        twins = coach.generate_trap_twins(row.to_dict(), str(row.get("selected_option", "")))
                                        st.session_state.setdefault("wp36_trap_twins", {})[qid] = twins.model_dump()
                                    except Exception as exc:
                                        st.error(f"Trap Twin error: {exc}")
                            twin_data = st.session_state.get("wp36_trap_twins", {}).get(qid)
                            if twin_data:
                                st.caption(f"**AI_DRILL_ONLY — Concept:** {twin_data.get('tested_concept', '')}")
                                for ti, tv in enumerate(twin_data.get("variants", [])):
                                    st.markdown(f"**Twin {ti + 1}:** {tv['stem']}")
                                    pick_t = st.radio(
                                        f"Pick Twin {ti + 1}",
                                        ["A", "B", "C", "D"],
                                        format_func=lambda k, v=tv: f"{k}. {v[f'option_{k.lower()}']}",
                                        index=None,
                                        key=f"twin_opt_{qid}_{ti}",
                                    )
                                    if pick_t:
                                        if pick_t == tv["correct_option"]:
                                            st.success(f"Correct! {tv['explanation']}")
                                        else:
                                            st.error(f"Answer: {tv['correct_option']} — {tv['explanation']}")
                                        st.caption(f"Trap Design: {tv['trap_design_note']}")

    if tab_ca.open:
        with tab_ca:
            ca_view = merged[
                merged["is_ca_update_hook"].astype(bool)
                | (merged["ca_update_note"].fillna("").astype(str).str.strip() != "")
            ].copy()
            d1, d2, _ = st.columns([1.2, 1.2, 2.0])
            d1.download_button(
                "Export CA Update Sheet (.md)",
                data=_build_ca_cheat_sheet_md(ca_view).encode("utf-8"),
                file_name="examforge_ca_2026_27_updates.md",
                mime="text/markdown",
                width="stretch",
            )
            export_cols = [c for c in ["question_id", "exam_cycle", "unit_id", "stem_en", "ca_update_note", "updated_at"] if c in ca_view.columns]
            d2.download_button(
                "Export CA Update Sheet (.csv)",
                data=ca_view[export_cols].to_csv(index=False).encode("utf-8"),
                file_name="examforge_ca_2026_27_updates.csv",
                mime="text/csv",
                width="stretch",
            )
            if ca_view.empty:
                st.info("No 2026-27 CA Update Hooks saved yet. Use the CA Pattern Lens in **Practice** to log updates.")
            else:
                for uid, grp in ca_view.groupby(ca_view["unit_id"].fillna("CA_GENERAL").replace("", "CA_GENERAL")):
                    st.markdown(f"**{uid}** ({len(grp)})")
                    for _, crow in grp.iterrows():
                        cqid = str(crow["question_id"])
                        with st.expander(f"[{cqid} | {crow.get('exam_cycle', '')}] {str(crow.get('stem_en', ''))[:90]}...", expanded=True):
                            st.markdown(str(crow.get("stem_en", "")))
                            cur_u = str(crow.get("ca_update_note", ""))
                            new_u = st.text_area("2026-27 Update Hook", value=cur_u, key=f"vca_{cqid}", height=60)
                            if new_u != cur_u:
                                store.upsert_vault_item(cqid, ca_update_note=new_u, is_ca_update_hook=True)
