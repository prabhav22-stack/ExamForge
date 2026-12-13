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
def _render_notes_anki_studio(bank_df: pd.DataFrame, store: AttemptStore) -> None:
    """WP44.4: mistake-driven notes + atomic Anki studio (Revision page)."""
    from datetime import timedelta

    with st.expander("Create notes and Anki cards", icon=":material/style:",
                     key="notes_anki_studio", on_change="rerun") as panel:
        if not panel.open:
            return
        st.caption("Turn mistakes into linked study notes or short flashcards for Anki.")
        att_df = store.load_attempts_df()
        vault_df = store.load_vault_df()
        today_str = date.today().isoformat()
        wrong = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])] if not att_df.empty else att_df
        scope = st.segmented_control(
            "Scope", ["Recent Errors", "Overdue & Repeated", "By Subject"],
            default="Recent Errors", key="wp44_scope",
        ) or "Recent Errors"
        qids: List[str] = []
        if scope == "Recent Errors":
            days = st.selectbox("Days", [7, 14], index=1, key="wp44_days")
            cutoff = (date.today() - timedelta(days=int(days))).isoformat()
            recent = wrong[wrong["created_at"].astype(str).str[:10] >= cutoff] if not wrong.empty else wrong
            ordered = recent.sort_values("created_at", ascending=False) if not recent.empty else recent
            qids = list(dict.fromkeys(ordered["question_id"].astype(str)))[:12]
        elif scope == "Overdue & Repeated":
            due_ids: List[str] = []
            if not vault_df.empty:
                due = vault_df[(vault_df["review_stage"].astype(int) < 3)
                               & (vault_df["next_review_date"].fillna("").astype(str) <= today_str)]
                due_ids = due.sort_values("next_review_date")["question_id"].astype(str).tolist()
            repeated = []
            if not wrong.empty:
                vc = wrong["question_id"].astype(str).value_counts()
                repeated = vc[vc >= 2].index.tolist()
            qids = list(dict.fromkeys(due_ids + repeated))[:12]
        else:
            subjects = sorted(bank_df["subject_id"].dropna().astype(str).unique().tolist()) if not bank_df.empty else []
            subj = st.selectbox("Subject", subjects, key="wp44_subject",
                                format_func=lambda s: s.replace("_", " ").title()) if subjects else ""
            if subj and not wrong.empty and not bank_df.empty:
                subj_map = dict(zip(bank_df["question_id"].astype(str), bank_df["subject_id"].astype(str)))
                in_subj = wrong[wrong["question_id"].astype(str).map(subj_map) == subj]
                ordered = in_subj.sort_values("created_at", ascending=False) if not in_subj.empty else in_subj
                qids = list(dict.fromkeys(ordered["question_id"].astype(str)))[:12]

        st.caption(f"{len(qids)} errored question(s) in scope")

        def _get_or_synthesize_bundle() -> None:
            """Shared cached synthesis: first click for either artifact pays
            the generation cost once; the other button then reuses the cache."""
            from backend.study_synthesizer import StudySynthesizer, artifact_cache_key
            from core.practice.concept_graph import load_or_build, query_connected_concepts

            cache_key = artifact_cache_key(qids)
            cached = store.get_study_artifact(cache_key) if hasattr(store, "get_study_artifact") else None
            if cached:
                st.session_state["wp44_bundle"] = cached
                st.session_state["wp44_bundle_from_cache"] = True
                return
            graph = load_or_build(bank_df)
            bank_by_id = {str(r["question_id"]): r for r in bank_df.to_dict("records")}
            seed_rows = [bank_by_id[q] for q in qids if q in bank_by_id]
            mastered = set()
            if not vault_df.empty and "review_stage" in vault_df.columns:
                mastered = set(vault_df.loc[vault_df["review_stage"] >= 3, "question_id"].astype(str))
            cluster = query_connected_concepts(
                graph, qids, attempts=att_df.to_dict("records") if not att_df.empty else [],
                attempted_ids=set(att_df["question_id"].astype(str)) if not att_df.empty else set(),
                mastered_ids=mastered,
            )
            error_tags = {}
            if not vault_df.empty and "question_id" in vault_df.columns:
                for _, v in vault_df.iterrows():
                    if str(v.get("error_tag") or "") not in ("", "NONE"):
                        error_tags[str(v["question_id"])] = str(v.get("error_tag"))
            bundle = StudySynthesizer().synthesize(seed_rows, cluster, bank_by_id, error_tags)
            payload = bundle.model_dump()
            payload["cache_key"] = cache_key
            if hasattr(store, "put_study_artifact"):
                store.put_study_artifact(cache_key, payload)
            st.session_state["wp44_bundle"] = payload
            st.session_state["wp44_bundle_from_cache"] = False

        gen_col_notes, gen_col_anki = st.columns(2, gap="medium")
        if gen_col_notes.button("Generate Revision Notes", type="primary",
                                key="wp44_generate_notes", disabled=not qids, width="stretch"):
            _get_or_synthesize_bundle()
            st.session_state["wp44_show_notes"] = True
        if gen_col_anki.button("Generate Anki Cards", type="primary",
                               key="wp44_generate_anki", disabled=not qids, width="stretch"):
            _get_or_synthesize_bundle()
            st.session_state["wp44_show_anki"] = True

        bundle = st.session_state.get("wp44_bundle")
        if bundle:
            from backend.anki_exporter import export_anki_apkg, export_notes_markdown
            from backend.study_schemas import AtomicAnkiCard, RevisionNotePacket

            packet = RevisionNotePacket.model_validate(bundle.get("packet") or {})
            cards = [AtomicAnkiCard.model_validate(c) for c in (bundle.get("cards") or [])]
            mode_label = bundle.get("generation_mode", "")
            if st.session_state.get("wp44_bundle_from_cache"):
                mode_label += " · cached"
            st.caption(f"Generated via **{mode_label}** · {bundle.get('generated_at', '')} · {len(cards)} card(s)")

            if st.session_state.get("wp44_show_notes"):
                st.markdown(export_notes_markdown(packet))
                st.download_button("Download Notes (.md)", data=export_notes_markdown(packet),
                                   file_name="examforge-revision-notes.md",
                                   mime="text/markdown", key="wp44_dl_notes")

            if st.session_state.get("wp44_show_anki"):
                if cards:
                    st.markdown("**Atomic Anki Cards (preview)**")
                    for card in cards:
                        st.write(f"**{card.card_type}** · {card.front}")
                        st.caption(card.back[:220])
                try:
                    apkg_bytes = export_anki_apkg(cards, deck_name="ExamForge Revision")
                    st.download_button("Download Anki Deck (.apkg)", data=apkg_bytes,
                                       file_name="examforge-revision.apkg", mime="application/octet-stream",
                                       key="wp44_dl_apkg")
                except Exception as exc:
                    st.warning(f"Anki export unavailable: {type(exc).__name__}. Notes download still works.")


@st.fragment
def render_mistake_vault_page(
    bank_df: pd.DataFrame,
    store: AttemptStore,
    test_studio_page: Optional[object] = None,
) -> None:
    st.title("Revision")
    st.caption("Review due questions, revisit bookmarks and keep your notes together.")
    saved_filters = st.session_state.setdefault("revision_filters", {})
    for name, value in saved_filters.items():
        st.session_state.setdefault(name, value)
    quick = st.session_state.pop("quick_view", None)
    if quick in ("Bookmarked", "Personal notes"):
        st.session_state["revision_status"] = quick
        st.session_state["revision_tab"] = "Mistakes & Bookmarks"
    vault_df = store.load_vault_df()
    today_str = date.today().isoformat()

    _render_notes_anki_studio(bank_df, store)

    if vault_df.empty:
        with st.container(border=True, key="empty_revision"):
            st.subheader("Your review queue is clear")
            st.write("Save a question during practice or finish a test to collect mistakes here. "
                     "Reviews are scheduled after 1, 3 and 7 days.")
            if test_studio_page is not None:
                st.page_link(test_studio_page, label="Plan today\u2019s session", icon=":material/arrow_forward:")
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
    mock_ids = set()
    if len(att_df):
        sessions = store.load_sessions_df()
        mock_ids = set(sessions.loc[sessions["mode"].str.contains("MOCK", na=False), "session_id"])
    last_attempt = att_df.drop_duplicates("question_id", keep="last").set_index("question_id").to_dict("index") if len(att_df) else {}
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
                f_subj = f1.selectbox(key="revision_subject", label="Subject",
                    options=["ALL"] + sorted(merged["subject_id"].dropna().astype(str).unique().tolist()),
                    format_func=lambda s: "All subjects" if s == "ALL" else subject_label(s),
                )
                f_err = f2.selectbox("Error Tag", ["ALL", "FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS", "NONE"], key="revision_error")
                f_due = f3.selectbox("Status", ["All Unresolved", "Due Today", "Overdue", "Repeated errors", "High confidence misses", "Bookmarked", "Personal notes", "Mastered"], key="revision_status")
                f_q = f4.text_input("Search Text", placeholder="Keyword in stem...", key="revision_query")
                saved_filters.update(revision_status=f_due, revision_subject=f_subj, revision_error=f_err, revision_query=f_q)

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

            if f_due == "Personal notes" and not view.empty:
                entries = ["# ExamForge revision notes"]
                for item in view[["question_id", "stem_en", "personal_note"]].itertuples(index=False):
                    entries.extend((f"## {item.question_id}", str(item.stem_en), str(item.personal_note)))
                st.download_button("Download these notes", "\n\n".join(entries) + "\n",
                                   file_name="examforge-revision-notes.md", mime="text/markdown",
                                   on_click="ignore")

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
                    with st.container(border=True, key=f"review_item_{qid}"):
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
                        attempt = last_attempt.get(qid, {})
                        reasons = []
                        if row.get("bookmarked"):
                            reasons.append("Saved by you")
                        if attempt.get("outcome") == "CORRECT" and attempt.get("confidence_tag") == "GUESS":
                            reasons.append("Guessed correctly")
                        if attempt.get("outcome") in {"WRONG", "BLANK_PENALTY"}:
                            reasons.append("Missed in mock" if attempt.get("session_id") in mock_ids else "Missed in practice")
                        if stg < 3 and nxt <= today_str:
                            reasons.append("Due for review")
                        top_l.caption(" · ".join(reasons) or "Revision history")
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
