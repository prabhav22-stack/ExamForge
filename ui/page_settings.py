"""
ui/page_settings.py
WP34.1 Page 5: Storage & GitHub Sync, Dynamic Daily Pacing & Test Runner Preferences.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.ai_coach import DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, resolve_gemini_api_key
from core.practice.analytics import compute_optimal_daily_target
from core.practice.attempt_store import AttemptStore, sync_to_mock_logs


def render_settings_page(
    bank_df: pd.DataFrame,
    store: AttemptStore,
    mock_logs_path: Path,
) -> None:
    st.subheader("Settings & Ledger Sync")

    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()
    sessions_df = store.load_sessions_df()
    opt = compute_optimal_daily_target(bank_df, attempts_df, vault_df)
    rec_target = opt["recommended_daily_qs"]

    # 1. Storage & Sync Card
    with st.container(border=True):
        st.markdown("**Storage & Sync**")
        if store.is_github and store.github_client is not None:
            st.success(f"Active Backend: **GitHub Private Branch** (`{store.github_client.repo}@{store.github_client.branch}`)")
        else:
            st.info(f"Active Backend: **Local JSON Fallback** (`{store.json_path}`)")

        last_ts = store.get_setting("last_sync_at", "")
        if not last_ts and not sessions_df.empty and sessions_df["completed_at"].notna().any():
            last_ts = str(sessions_df["completed_at"].dropna().iloc[-1])[:19].replace("T", " ") + " UTC"
        st.caption(f"Last Sync: `{last_ts or 'Not synced yet'}` | Sessions: `{len(sessions_df)}` | Attempts: `{len(attempts_df)}`")

        c1, c2 = st.columns(2)
        if c1.button("Force Sync Ledger Now", type="primary", width="stretch"):
            now_lbl = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            store.set_setting("last_sync_at", now_lbl)
            store.push_sync(message="Manual Force Sync from Settings")
            sync_to_mock_logs(store, mock_logs_path)
            st.success(f"Synced to `{store.backend_label}` at {now_lbl}.")
        c2.download_button(
            "Download Full Ledger Backup (.json)",
            data=store.export_full_ledger_json_bytes(),
            file_name="pyq_ledger_backup.json",
            mime="application/json",
            width="stretch",
        )

    # 2. Daily Pacing & Bank Progress Card
    with st.container(border=True):
        st.markdown("**Daily Pacing & Bank Progress**")
        st.progress(
            min(1.0, opt["unique_solved"] / max(1, opt["total_bank"])),
            text=f"PYQ Bank Cleared: {opt['unique_solved']:,} / {opt['total_bank']:,} ({opt['pct_cleared']}%)",
        )
        st.caption(
            f"Optimum Pace to 2027-01-17 ({opt['days_remaining']} days left, {opt['due_review_count']} due vault): "
            f"**{rec_target} Qs/day**"
        )

        raw_saved = store.get_setting("daily_q_target", "")
        cur_target = int(raw_saved) if raw_saved.isdigit() else rec_target
        p1, p2 = st.columns([2.0, 1.0], vertical_alignment="bottom")
        new_target = p1.number_input("Daily Target (Qs)", min_value=10, max_value=150, value=cur_target, step=5)
        if int(new_target) != cur_target:
            store.set_setting("daily_q_target", str(int(new_target)))
            st.rerun()
        if p2.button(f"Reset to Optimum ({rec_target})", disabled=(cur_target == rec_target), width="stretch"):
            store.set_setting("daily_q_target", str(rec_target))
            st.rerun()

    # 3. Test Runner Preferences Card
    with st.container(border=True):
        st.markdown("**Test Runner Preferences**")
        pref_unseen = store.get_setting("default_unseen_first", "1") == "1"
        pref_blank = store.get_setting("default_blank_penalty", "0") == "1"
        pref_pal = store.get_setting("default_palette_expanded", "1") == "1"

        t1, t2, t3 = st.columns(3)
        new_unseen = t1.toggle("Default: Unseen First", value=pref_unseen)
        new_blank = t2.toggle("Default: Enforce Blank -1/3", value=pref_blank)
        new_pal = t3.toggle("Default: Question Palette Expanded", value=pref_pal)

        if new_unseen != pref_unseen:
            store.set_setting("default_unseen_first", "1" if new_unseen else "0")
        if new_blank != pref_blank:
            store.set_setting("default_blank_penalty", "1" if new_blank else "0")
        if new_pal != pref_pal:
            store.set_setting("default_palette_expanded", "1" if new_pal else "0")

        subj_list = sorted(bank_df["subject_id"].astype(str).unique().tolist()) if not bank_df.empty else []
        if subj_list:
            saved_two = [s for s in store.get_setting("today_subjects", "HISTORY,POLITY").split(",") if s in subj_list]
            if len(saved_two) < 2:
                saved_two = ["HISTORY", "POLITY"] if {"HISTORY", "POLITY"}.issubset(subj_list) else subj_list[:2]
            picked_two = st.pills(
                "Today's 2 Study Subjects",
                subj_list,
                selection_mode="multi",
                default=saved_two[:2],
                key="wp34_settings_two_subjs",
            )
            eff_two = list(picked_two or [])[:2]
            if len(eff_two) == 2 and ",".join(eff_two) != store.get_setting("today_subjects", ""):
                store.set_setting("today_subjects", ",".join(eff_two))

    # 4. AI Coach Controls Card
    with st.container(border=True):
        st.markdown("**AI Coach Controls (Gemini)**")
        gem_key = resolve_gemini_api_key()
        if gem_key:
            st.success("Gemini API Status: **Connected**")
        else:
            st.info("Gemini API Status: **Key Not Set** — Add `GEMINI_API_KEY` in Streamlit Secrets or environment.")

        deep_opts = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
        fast_opts = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
        cur_deep = store.get_setting("ai_deep_model", DEFAULT_DEEP_MODEL)
        if cur_deep not in deep_opts:
            cur_deep = DEFAULT_DEEP_MODEL
        cur_fast = store.get_setting("ai_fast_model", DEFAULT_FAST_MODEL)
        if cur_fast not in fast_opts:
            cur_fast = DEFAULT_FAST_MODEL

        m1, m2 = st.columns(2)
        new_deep = m1.selectbox("Deep Analysis Model", deep_opts, index=deep_opts.index(cur_deep))
        new_fast = m2.selectbox("Fast Debrief Model", fast_opts, index=fast_opts.index(cur_fast))
        if new_deep != cur_deep:
            store.set_setting("ai_deep_model", new_deep)
        if new_fast != cur_fast:
            store.set_setting("ai_fast_model", new_fast)

        c_use, c_clr = st.columns([1.6, 1.4], vertical_alignment="center")
        c_use.caption(f"Today's AI Coach calls: **{store.get_ai_usage_today()}**")
        if c_clr.button("Clear AI Cache", width="stretch"):
            store.clear_ai_cache()
            st.success("Cleared cached AI Coach briefs and autopsies.")
