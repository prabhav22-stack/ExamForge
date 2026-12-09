"""
ui/page_test_studio.py
WP38.3 Page 1: Calm CBT Launchpad (Pacing Strip, 3 Primary Hero Cards,
3 Quick-Action Chips, Custom Test Builder) + Full-Width CBT Exam Focus Shell.
"""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from core.practice.analytics import (
    CA_ARCHETYPE_UNITS,
    compute_daily_routine_plan,
    compute_optimal_daily_target,
    compute_streak_and_coverage,
    compute_today_split_progress,
    compute_unit_diagnostics,
    select_questions,
)
from core.practice.attempt_store import AttemptStore
from ui.components.exam_runner import new_quiz_state, render_exam_runner
from ui.labels import GLOSSARY, cycle_label, subject_label

MODE_LABELS = {
    "DAILY_SUBJECT_DRILL": "Subject Sprint",
    "SAME_DAY_TWO_SUBJECT": "2-Subject Check",
    "DAILY_MIXED_CAPSULE": "Mixed Capsule",
    "CA_PATTERN_LAB": "CA Pattern Lab",
    "FULL_150_MOCK": "Full 150 Mock",
    "MISTAKE_REDRILL": "Mistake Re-Drill",
    "DISTRACTOR_WATCHLIST": "Watchlist",
}
LABEL_TO_MODE = {v: k for k, v in MODE_LABELS.items()}

# Preserved alias for sibling pages & tests
_new_quiz_state = new_quiz_state


def render_test_studio(
    bank_df: pd.DataFrame,
    store: AttemptStore,
    master: Dict[str, Any],
    mock_logs_path: Path,
) -> None:
    default_pal_exp = store.get_setting("default_palette_expanded", "1") == "1"

    # WP42 handoff: a targeted drill (exact question IDs) handed over from
    # Diagnostics via session_state launches straight into the exam runner.
    _handoff_ids = st.session_state.pop("wp42_drill_ids", None)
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
            _qstate = new_quiz_state("MISTAKE_REDRILL", _handoff_label, _q_df, feedback=True, blank_pen=False)
            st.session_state["wp31_quiz"] = _qstate
            st.session_state["active_session"] = _qstate["session_id"]
            st.rerun()
        else:
            st.warning("Those targeted drill questions are no longer in the active bank.")

    # Exam Focus Mode: hide launchpad chrome whenever a session (active or report card) is loaded
    if st.session_state.get("wp31_quiz"):
        st.session_state["active_session"] = st.session_state["wp31_quiz"].get("session_id")
        render_exam_runner(store, master, mock_logs_path, default_pal_exp=default_pal_exp)
        return

    st.session_state.pop("active_session", None)

    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()
    sessions_df = store.load_sessions_df()

    opt = compute_optimal_daily_target(bank_df, attempts_df, vault_df)
    raw_target = store.get_setting("daily_q_target", "")
    daily_target = int(raw_target) if raw_target.isdigit() else opt["recommended_daily_qs"]
    default_unseen = store.get_setting("default_unseen_first", "1") == "1"
    default_blank = store.get_setting("default_blank_penalty", "0") == "1"

    plan = compute_daily_routine_plan(optimal_daily_qs=daily_target)
    split = compute_today_split_progress(sessions_df, attempts_df)
    sc = compute_streak_and_coverage(bank_df, attempts_df, daily_target=daily_target)

    # 1. Compact Greeting & Pacing Strip
    phase_cls = "ef-badge-success" if plan["phase"] == "HYBRID_60_40" else "ef-badge-warn"
    comp_sess = (
        sessions_df[
            sessions_df["completed_at"].notna()
            & (~sessions_df["exclude_from_score_pace"].fillna(False).astype(bool))
        ]
        if not sessions_df.empty
        else pd.DataFrame()
    )
    pace_str = (
        f"Pace (scaled to 150): {float(comp_sess.tail(5)['scaled_150_score'].astype(float).mean()):.1f}"
        if not comp_sess.empty
        else "Pace (scaled to 150): --"
    )

    st.html(
        "<div class='ef-pacing-strip'>"
        "<div class='ef-pacing-meta'>"
        f"<span class='ef-badge ef-badge-accent'>72nd BPSC · Jan 17, 2027 ({plan['days_remaining']}d)</span>"
        f"<span class='ef-badge {phase_cls}'>{html.escape(plan['phase_label'])}</span>"
        f"<span class='ef-badge'>Streak: {sc['streak_days']}d</span>"
        f"<span class='ef-badge'>Bank: {opt['unique_solved']:,}/{opt['total_bank']:,} ({opt['pct_cleared']}%)</span>"
        f"<span class='ef-badge'>{html.escape(pace_str)}</span>"
        "</div>"
        "<div class='ef-pacing-meta ef-mono'>"
        f"Today: {split['same_day_done']}/{plan['same_day_target']} 2-Subj · "
        f"{split['mixed_done']}/{plan['mixed_target']} Mixed · "
        f"{split['ca_lab_done']} CA Lab"
        "</div>"
        "</div>"
    )
    st.progress(
        min(1.0, split["total_done"] / max(1, daily_target)),
        text=f"Daily Target: {split['total_done']} / {daily_target} Qs ({opt['due_review_count']} due in Vault)",
    )

    if bank_df.empty:
        st.warning("Unified PYQ bank is empty. Run `python scripts/run_pipeline.py` first.")
        return

    solved_qids = set(attempts_df["question_id"].astype(str).tolist()) if not attempts_df.empty else set()
    unseen_mask = ~bank_df["question_id"].astype(str).isin(solved_qids)
    subj_list = sorted(bank_df["subject_id"].astype(str).unique().tolist())
    pill_to_subj: Dict[str, str] = {f"All subjects ({int(unseen_mask.sum())})": "ALL"}
    for sid in subj_list:
        u_cnt = int((unseen_mask & (bank_df["subject_id"].astype(str) == sid)).sum())
        pill_to_subj[f"{subject_label(sid, master)} ({u_cnt})"] = sid
    pill_opts = list(pill_to_subj.keys())

    def _launch_session(
        mode: str,
        subjects: List[str],
        units: List[str],
        n_q: int,
        cyc: str,
        unseen: bool,
        fb: bool,
        blk: bool,
        extra_flt: Optional[Dict[str, Any]] = None,
    ) -> None:
        flt: Dict[str, Any] = {"subjects": subjects, "units": units, "exam_cycle": cyc}
        if extra_flt:
            flt.update(extra_flt)
        q_df = select_questions(
            bank_df=bank_df,
            attempts_df=attempts_df,
            vault_df=vault_df,
            mode=mode,
            filters=flt,
            n_questions=n_q,
            unseen_first=unseen,
            seed=int(time.time()) % 100000,
        )
        if q_df.empty:
            st.warning("No matching questions found for these filters.")
            return
        subj_lbl = ",".join(subjects) if subjects else "ALL"
        qstate = new_quiz_state(mode, subj_lbl, q_df, feedback=fb, blank_pen=blk)
        st.session_state["wp31_quiz"] = qstate
        st.session_state["active_session"] = qstate["session_id"]
        st.rerun()

    # 1b. Resume an autosaved unfinished test (refresh/close-proof), if any.
    _draft = store.load_draft_session() if hasattr(store, "load_draft_session") else None
    if _draft and _draft.get("session_id") and not _draft.get("submitted"):
        _dn = len(_draft.get("questions") or [])
        _da = len(_draft.get("answers") or {})
        with st.container(border=True):
            st.warning(
                f"**Unfinished test found** — {_draft.get('mode', '').replace('_', ' ').title()} "
                f"({_da}/{_dn} answered). It was autosaved, so nothing is lost."
            )
            _rc1, _rc2 = st.columns(2)
            if _rc1.button("Resume unfinished test", type="primary", width="stretch", key="btn_resume_draft"):
                st.session_state["wp31_quiz"] = _draft
                st.session_state["active_session"] = _draft.get("session_id")
                st.rerun()
            if _rc2.button("Discard unfinished test", width="stretch", key="btn_discard_draft"):
                store.clear_draft_session()
                st.rerun()

    # 1c. First-run guidance + ONE recommended next session (avoids CTA soup).
    if attempts_df.empty:
        with st.container(border=True):
            st.markdown("**New here? Start in this order:**")
            st.markdown(
                "1. **Today's plan** below (about 15 minutes) — 2. **Check Answer** turns on instant feedback · "
                "3. Wrong picks land in **Mistake Vault** automatically, and Diagnostics suggests what to fix next."
            )
    else:
        _need_two = split["same_day_done"] < plan["same_day_target"]
        _rec_n = plan["same_day_target"] if _need_two else plan["mixed_target"]
        _rec_mode = "SAME_DAY_TWO_SUBJECT" if _need_two else "DAILY_MIXED_CAPSULE"
        _rec_label = "today's 2-subject check" if _need_two else "evening mixed set"
        _rec_mins = max(5, round(_rec_n * 0.85))
        with st.container(border=True):
            _rl, _rb = st.columns([1.7, 1.0], vertical_alignment="center")
            _rl.markdown(
                f"**Recommended now:** {_rec_label} — {_rec_n} questions, about {_rec_mins} minutes"
                + (f" · {opt['due_review_count']} mistakes due for review" if opt["due_review_count"] else "")
            )
            if _rb.button("▶ Start today's session", type="primary", width="stretch", key="btn_recommended_today"):
                if _need_two:
                    _saved = [s for s in store.get_setting("today_subjects", "HISTORY,POLITY").split(",") if s in subj_list]
                    _use = _saved[:2] if len(_saved) >= 2 else subj_list[:2]
                    _launch_session("SAME_DAY_TWO_SUBJECT", _use, [], _rec_n, "ALL", default_unseen, True, False)
                else:
                    _launch_session(_rec_mode, [], [], _rec_n, "ALL", default_unseen, False, True)

    # 2. Primary Daily Routine Deck (3 Equal Hero Cards)
    st.markdown("#### Daily Routine Launchpad")
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        with st.container(border=True, key="launcher_sprint"):
            sd_n = plan["same_day_target"] if plan["same_day_target"] > 0 else 20
            half_a = sd_n // 2
            st.markdown(f"**Same-Day 2-Subject Check ({sd_n} Qs)**")
            st.caption(f"Instant Feedback · {half_a} + {sd_n - half_a} split across 2 subjects")
            saved_two = [s for s in store.get_setting("today_subjects", "HISTORY,POLITY").split(",") if s in subj_list]
            if len(saved_two) < 2:
                saved_two = ["HISTORY", "POLITY"] if {"HISTORY", "POLITY"}.issubset(subj_list) else subj_list[:2]
            picked_two = st.pills(
                "Pick 2 subjects",
                subj_list,
                selection_mode="multi",
                default=saved_two[:2],
                key="wp33_two_subjs",
                format_func=lambda s: subject_label(s, master),
                help="Choose exactly 2 subjects for this check. Extra picks are ignored — tap one to deselect it.",
            )
            if len(picked_two or []) > 2:
                st.caption("Only the first 2 picked subjects will be used for this session.")
            eff_two = list(picked_two or [])[:2]
            if len(eff_two) == 2 and ",".join(eff_two) != store.get_setting("today_subjects", ""):
                store.set_setting("today_subjects", ",".join(eff_two))
            if st.button("Start 2-Subject Check", type="primary", key="btn_launch_two_subj", width="stretch"):
                use_two = eff_two if len(eff_two) == 2 else saved_two[:2]
                _launch_session("SAME_DAY_TWO_SUBJECT", use_two, [], sd_n, "ALL", default_unseen, True, False)

    with c2:
        with st.container(border=True, key="launcher_capsule"):
            mix_n = plan["mixed_target"] if plan["mixed_target"] > 0 else 30
            st.markdown(f"**Evening Mixed Capsule ({mix_n} Qs)**")
            st.caption("Timed Exam Mode (-1/3 + Option E) · 25% due Vault + 8-subject weights")
            st.write("")
            st.write("")
            if st.button("Start Evening Capsule", type="primary", key="btn_launch_capsule", width="stretch"):
                _launch_session("DAILY_MIXED_CAPSULE", [], [], mix_n, "ALL", default_unseen, False, True)

    with c3:
        with st.container(border=True, key="launcher_ca_lab"):
            st.markdown("**72nd CA Pattern Lab (15 Qs)**")
            st.caption("Updated 2026–27 counterparts & recent cycles · excluded from pace")
            ca_scope = (
                st.segmented_control(
                    "CA scope",
                    ["72nd Updated", "Bihar CA", "69th-71st"],
                    default="72nd Updated",
                    key="wp33_ca_scope",
                )
                or "72nd Updated"
            )
            ca_u_sel = st.multiselect("CA unit (optional)", CA_ARCHETYPE_UNITS, key="wp33_ca_units")
            if st.button("Launch CA Pattern Lab", type="primary", key="btn_launch_ca_lab", width="stretch"):
                rec = "All Cycles (47th-71st)" if ca_scope == "Bihar CA" else "Recent Era (69th-71st)"
                scp = "Bihar-Context CA Only" if ca_scope == "Bihar CA" else "All CA"
                _launch_session(
                    "CA_PATTERN_LAB",
                    ["CURRENT_AFFAIRS"],
                    ca_u_sel,
                    15,
                    "ALL",
                    default_unseen,
                    True,
                    False,
                    extra_flt={"ca_recency": rec, "ca_scope": scp, "ca_units": ca_u_sel},
                )

    # 3. Secondary Quick-Action Chips & Custom Test Builder
    q1, q2, q3 = st.columns(3, gap="medium")
    if q1.button("Fix Weakest Unit (20 Qs)", key="btn_launch_sniper", width="stretch"):
        udiag = compute_unit_diagnostics(attempts_df, master)
        tested = udiag[udiag["attempted"] > 0]
        target_u = [str(tested.iloc[0]["unit_id"])] if not tested.empty else [str(udiag.iloc[0]["unit_id"])] if not udiag.empty else []
        _launch_session("WEAK_UNIT_SNIPER", [], target_u, 20, "ALL", default_unseen, True, False)

    if q2.button(
        f"Re-Drill Due Mistakes ({opt['due_review_count']})",
        disabled=(opt["due_review_count"] == 0 and vault_df.empty),
        key="btn_launch_redrill",
        width="stretch",
    ):
        _launch_session("MISTAKE_REDRILL", [], [], 25, "ALL", False, True, False)

    cycles_avail = sorted(bank_df[~bank_df["is_pre_66th"].astype(bool)]["exam_cycle"].astype(str).unique().tolist())
    latest_cyc = cycles_avail[-1] if cycles_avail else "71st"
    if q3.button(f"Full 150-Q Mock ({cycle_label(latest_cyc)}, 120m)", key="btn_launch_full_mock", width="stretch"):
        _launch_session("FULL_150_MOCK", [], [], 150, latest_cyc, False, False, True)

    with st.expander("Custom Test Builder (Subject, Unit, Cycle, Rules)", expanded=False):
        sel_pills = st.pills(
            "Subject filter (live unseen counts)",
            pill_opts,
            selection_mode="multi",
            default=[pill_opts[0]],
            key="wp32_subj_pills",
        )
        eff_subjs = [pill_to_subj[p] for p in (sel_pills or []) if p in pill_to_subj and pill_to_subj[p] != "ALL"]

        c_mode, c_cnt = st.columns([1.8, 1.0])
        mode_lbl = (
            c_mode.segmented_control(
                "Mode",
                list(MODE_LABELS.values()),
                default="Subject Sprint",
                key="wp32_mode_seg",
            )
            or "Subject Sprint"
        )
        mode_val = LABEL_TO_MODE[mode_lbl]

        cnt_lbl = (
            c_cnt.segmented_control(
                "Count",
                ["10", "20", "30", "50", "150"],
                default="150" if mode_val == "FULL_150_MOCK" else ("20" if mode_val == "SAME_DAY_TWO_SUBJECT" else "30"),
                key="wp32_cnt_seg",
                disabled=(mode_val == "FULL_150_MOCK"),
            )
            or "30"
        )
        n_qs = 150 if mode_val == "FULL_150_MOCK" else int(cnt_lbl)

        u_pool = bank_df[bank_df["subject_id"].isin(eff_subjs)] if eff_subjs else bank_df
        u_opts = sorted(u_pool["unit_id"].replace("", np.nan).dropna().astype(str).unique().tolist())

        f1, f2 = st.columns(2)
        sel_units = f1.multiselect("Units (optional)", u_opts, disabled=(mode_val == "FULL_150_MOCK"))
        sel_cyc = f2.selectbox(
            "Exam cycle",
            cycles_avail if mode_val == "FULL_150_MOCK" else ["ALL"] + cycles_avail,
            index=(len(cycles_avail) - 1 if mode_val == "FULL_150_MOCK" and cycles_avail else 0),
        )
        tg1, tg2, tg3 = st.columns(3)
        unseen_only = tg1.toggle("Unseen first", value=default_unseen)
        instant_fb = tg2.toggle("Instant feedback", value=(mode_val not in {"FULL_150_MOCK", "DAILY_MIXED_CAPSULE"}))
        enforce_blank = tg3.toggle(
            "Enforce blank -1/3",
            value=(True if mode_val in {"FULL_150_MOCK", "DAILY_MIXED_CAPSULE"} else default_blank),
        )

        if st.button("Start Custom Session", type="primary"):
            _launch_session(mode_val, eff_subjs, sel_units, n_qs, sel_cyc, unseen_only, instant_fb, enforce_blank)
