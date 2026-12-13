"""
ui/page_settings.py
WP38.5 Page 5: Crisp 2-Column Settings Cards for Storage & GitHub Sync,
Daily Pacing & Bank Progress, Exam Runner Defaults, Appearance Guide, and AI Coach.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.ai_coach import DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, resolve_gemini_api_key
from core.practice.analytics import compute_optimal_daily_target
from core.practice.attempt_store import AttemptStore, sync_to_mock_logs
from core.practice.question_bank import load_bank_quality_summary
from ui.labels import subject_label

_REPO_ROOT = Path(__file__).resolve().parent.parent


@st.fragment
def render_settings_page(
    bank_df: pd.DataFrame,
    store: AttemptStore,
    mock_logs_path: Path,
) -> None:
    st.title("Settings")
    st.caption("Manage study targets, reading preferences and where your progress is saved.")

    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()
    sessions_df = store.load_sessions_df()
    opt = compute_optimal_daily_target(bank_df, attempts_df, vault_df)
    rec_target = opt["recommended_daily_qs"]

    row1_l, row1_r = st.columns(2, gap="large")

    # 1. Storage & GitHub Sync
    with row1_l:
        with st.container(border=True, key="settings_storage"):
            st.markdown("##### Storage & GitHub Sync")
            if getattr(store, "is_postgres", False):
                st.success(f"Active Backend: **Postgres** (`DATABASE_URL` configured · ledger v{getattr(store, '_pg_version', '?')})")
            elif store.is_github and store.github_client is not None:
                st.success(f"Active Backend: **GitHub Private Branch** (`{store.github_client.repo}@{store.github_client.branch}`)")
            else:
                st.info("Active Backend: **Saved on this device** (local ledger file)")
            if getattr(store, "_pg_error", None):
                st.warning(
                    "Postgres was configured but unavailable — fell back as shown above. "
                    f"Details: `{store._pg_error}`. Check the DATABASE_URL secret "
                    "(session-pooler string, real password filled in), then reboot the app."
                )

            last_ts = store.get_setting("last_sync_at", "")
            if not last_ts and not sessions_df.empty and sessions_df["completed_at"].notna().any():
                last_ts = str(sessions_df["completed_at"].dropna().iloc[-1])[:19].replace("T", " ") + " UTC"
            st.caption(f"Last Sync: `{last_ts or 'Not synced yet'}` · Sessions: `{len(sessions_df)}` · Attempts: `{len(attempts_df)}`")

            c1, c2 = st.columns(2)
            if c1.button("Force Sync Ledger Now", type="primary", width="stretch"):
                try:
                    store.push_sync(message="Manual Force Sync from Settings")
                    sync_to_mock_logs(store, mock_logs_path)
                except Exception as exc:
                    st.error(f"Sync failed — your data is still saved locally / in the last good backup. Details: {exc}")
                else:
                    now_lbl = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                    store.set_setting("last_sync_at", now_lbl)
                    st.success(f"Synced to `{store.backend_label}` at {now_lbl}.")
            c2.download_button(
                "Download Full Backup (.json)",
                data=store.export_full_ledger_json_bytes,
                on_click="ignore",
                file_name="pyq_ledger_backup.json",
                mime="application/json",
                width="stretch",
            )

    # 2. Daily Pacing & Bank Progress
    with row1_r:
        with st.container(border=True, key="settings_goals"):
            st.markdown("##### Daily Pacing & Bank Progress")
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
            p1, p2 = st.columns([1.8, 1.2], vertical_alignment="bottom")
            def _save_target():
                store.set_setting("daily_q_target", str(int(st.session_state.daily_target_input)))

            def _reset_target():
                st.session_state.daily_target_input = rec_target
                _save_target()

            p1.number_input("Daily Target (Qs)", min_value=10, max_value=150, value=cur_target,
                            step=5, key="daily_target_input", on_change=_save_target)
            p2.button(f"Reset to Optimum ({rec_target})", disabled=(cur_target == rec_target),
                      width="stretch", on_click=_reset_target)

    row2_l, row2_r = st.columns(2, gap="large")

    # 3. Exam Runner Defaults
    with row2_l:
        with st.container(border=True, key="settings_defaults"):
            st.markdown("##### Exam Runner Defaults")
            pref_unseen = store.get_setting("default_unseen_first", "1") == "1"
            pref_blank = store.get_setting("default_blank_penalty", "0") == "1"
            pref_pal = store.get_setting("default_palette_expanded", "1") == "1"

            new_unseen = st.toggle("Default: Unseen Questions First", value=pref_unseen)
            new_blank = st.toggle("Default: Enforce Blank -1/3 Penalty", value=pref_blank)
            new_pal = st.toggle("Default: Question Palette Expanded", value=pref_pal)
            pref_shuffle = store.get_setting("shuffle_options", "0") == "1"
            new_shuffle = st.toggle(
                "Shuffle options in Learn/Revision (safe questions only)",
                value=pref_shuffle,
                help="Randomises A–D order for practice. Questions whose options reference "
                     "other options ('All/None of the above', match codes) are never shuffled. "
                     "Mocks always keep the original paper order.",
            )

            if new_unseen != pref_unseen:
                store.set_setting("default_unseen_first", "1" if new_unseen else "0")
            if new_blank != pref_blank:
                store.set_setting("default_blank_penalty", "1" if new_blank else "0")
            if new_shuffle != pref_shuffle:
                store.set_setting("shuffle_options", "1" if new_shuffle else "0")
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
                    format_func=lambda s: subject_label(s),
                    help="Same choice as the Test Studio launching card — kept in sync here.",
                )
                eff_two = list(picked_two or [])[:2]
                if len(eff_two) == 2 and ",".join(eff_two) != store.get_setting("today_subjects", ""):
                    store.set_setting("today_subjects", ",".join(eff_two))

    # 4. Appearance Guide & AI Coach (Gemini) Settings
    with row2_r:
        with st.container(border=True, key="settings_profile"):
            st.markdown("##### Profile & appearance")
            name = st.text_input("Display name", value=store.get_setting("display_name", ""), max_chars=36)
            if st.button("Save profile"):
                store.set_setting("display_name", name.strip())
                st.toast("Profile saved")
                st.rerun()
            st.caption("Use the top-right menu → Settings → Theme to switch between light and dark.")

        with st.container(border=True, key="settings_comfort"):
            st.markdown("##### Reading & Exam Comfort")
            _fs = store.get_setting("font_scale", "1.0")
            _fs_lbl = {"0.9": "Compact", "1.0": "Standard", "1.15": "Large"}.get(_fs, "Standard")
            _new_fs = st.segmented_control(
                "Question text size",
                ["Compact", "Standard", "Large"],
                default=_fs_lbl,
                key="set_font_scale",
                help="Applies to question stems and answer options — handy for long tablet sessions.",
            )
            _fs_map = {"Compact": "0.9", "Standard": "1.0", "Large": "1.15"}
            if _new_fs and _fs_map.get(_new_fs, "1.0") != _fs:
                store.set_setting("font_scale", _fs_map[_new_fs])
                st.rerun()
            _cur_lang = store.get_setting("stem_language", "Both")
            if _cur_lang not in {"English", "Hindi", "Both"}:
                _cur_lang = "Both"
            _new_lang = st.segmented_control(
                "Question language", ["English", "Hindi", "Both"], default=_cur_lang, key="set_stem_lang",
                help="You can still switch per question during a test.",
            )
            if _new_lang and _new_lang != _cur_lang:
                store.set_setting("stem_language", _new_lang)
            native_controls = store.get_setting("exam_controls", "interactive") == "native"
            if st.toggle("Use standard Streamlit exam controls", value=native_controls) != native_controls:
                store.set_setting("exam_controls", "interactive" if native_controls else "native")
            for setting, label, options in (
                ("reading_appearance", "Reading appearance", ["System", "Warm reading", "High contrast"]),
                ("exam_density", "Question layout", ["Comfortable", "Compact"]),
            ):
                current = store.get_setting(setting, options[0])
                chosen = st.selectbox(label, options, index=options.index(current) if current in options else 0,
                                      key=f"appearance_{setting}")
                if chosen != current:
                    store.set_setting(setting, chosen)
                    st.rerun()
            shortcuts = store.get_setting("shortcuts", "1") == "1"
            if st.toggle("Keyboard shortcuts", value=shortcuts) != shortcuts:
                store.set_setting("shortcuts", "0" if shortcuts else "1")
            pace = store.get_setting("practice_pace", "0") == "1"
            if st.toggle("Show pace guidance in timed practice", value=pace) != pace:
                store.set_setting("practice_pace", "0" if pace else "1")
            _cur_focus = store.get_setting("focus_mode", "0") == "1"
            _new_focus = st.toggle(
                "Focus mode · hide confidence controls and badges", value=_cur_focus,
                help="Declutters the exam screen so only the question and options compete for attention.",
            )
            if _new_focus != _cur_focus:
                store.set_setting("focus_mode", "1" if _new_focus else "0")

        with st.container(border=True, key="settings_coach"):
            st.markdown("##### AI Coach (Gemini) Settings")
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

    # 5. Question-bank quality checks — developer telemetry, kept out of the
    #    everyday settings path behind an expander.
    with st.expander("Advanced: question-bank quality checks (reference only)", expanded=False,
                     key="bank_quality", on_change="rerun") as quality:
        if not quality.open:
            return
        st.caption("These numbers describe how questions were sorted into the syllabus. You don't need them to study.")
        summary = load_bank_quality_summary()
        if summary is None:
            st.info("No WP40 verification report found (`outputs/wp40_verification_report.json`).")
        else:
            ml = summary.get("ml_metrics") or {}
            oof_subj_f1 = ml.get("oof_subject_f1") or summary.get("oof_subject_f1")
            oof_unit_f1 = ml.get("oof_unit_f1") or summary.get("oof_unit_f1")
            oof_acc = (
                ml.get("top2_unit_accuracy")
                or ml.get("oof_accuracy")
                or ml.get("accuracy")
                or summary.get("top2_unit_accuracy")
            )
            pred_cnt = ml.get("predicted_count")

            status_counts = summary.get("status_counts") or {}
            if status_counts:
                verified_cnt = int(status_counts.get("VERIFIED_PASS", 0)) + int(status_counts.get("UNTOUCHED_CLEAN", 0))
                fixed_cnt = int(status_counts.get("VERIFIED_FIXED", 0))
                quarantined_cnt = int(status_counts.get("QUARANTINED", 0))
            elif not bank_df.empty and "wp40_verified_status" in bank_df.columns:
                vc = bank_df["wp40_verified_status"].fillna("").astype(str).value_counts().to_dict()
                verified_cnt = int(vc.get("VERIFIED_PASS", 0)) + int(vc.get("UNTOUCHED_CLEAN", 0))
                fixed_cnt = int(vc.get("VERIFIED_FIXED", 0))
                quarantined_cnt = int(vc.get("QUARANTINED", 0))
            else:
                p0 = summary.get("pass0") or {}
                verified_cnt = int(p0.get("clean_rows", 0))
                fixed_cnt = 0
                quarantined_cnt = 0

            pending_cnt = int(summary.get("human_review_count", 0))

            c_ml1, c_ml2, c_ml3 = st.columns(3)
            c_ml1.metric(
                "Direct Clf Subject F1",
                f"{float(oof_subj_f1):.3f}" if oof_subj_f1 is not None else "N/A",
            )
            c_ml2.metric(
                "Direct Clf Unit F1",
                f"{float(oof_unit_f1):.3f}" if oof_unit_f1 is not None else "N/A",
            )
            c_ml3.metric(
                "Direct Clf Accuracy",
                f"{float(oof_acc):.1%}" if oof_acc is not None else (f"{pred_cnt:,} pred" if pred_cnt else "N/A"),
            )

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Verified", f"{verified_cnt:,}")
            s2.metric("Fixed", f"{fixed_cnt:,}")
            s3.metric("Quarantined", f"{quarantined_cnt:,}")
            s4.metric("Pending Human Review", f"{pending_cnt:,}")

        overrides = store.get_classification_overrides() if hasattr(store, "get_classification_overrides") else {}
        ov_l, ov_r = st.columns([1.8, 1.2], vertical_alignment="center")
        ov_l.caption(f"Active User Overrides: **{len(overrides)}**")
        queue_path = _REPO_ROOT / "outputs" / "wp40_human_review_queue.csv"
        if queue_path.exists():
            ov_r.download_button(
                "Download Human Review Queue (.csv)",
                data=queue_path.read_bytes(),
                file_name="wp40_human_review_queue.csv",
                mime="text/csv",
                width="stretch",
            )

        wp41_path = _REPO_ROOT / "outputs" / "wp41_reconciliation_report.json"
        if wp41_path.exists():
            try:
                wp41 = json.loads(wp41_path.read_text(encoding="utf-8"))
                st.divider()
                st.caption("**WP41 Dawid-Skene Reconciliation**")
                policy_counts = wp41.get("policy_counts") or {}
                adj_cnt = int(
                    policy_counts.get("ADJUDICATE_HUMAN", wp41.get("adjudicate_human_count", 0))
                )
                src_rel = wp41.get("source_reliability") or wp41.get("sources") or {}
                rel_parts: list[str] = []
                if isinstance(src_rel, dict):
                    for sname, sinfo in src_rel.items():
                        if isinstance(sinfo, dict) and "overall_accuracy" in sinfo:
                            rel_parts.append(f"`{sname}`: {float(sinfo['overall_accuracy']):.1%}")
                        elif isinstance(sinfo, (int, float)):
                            rel_parts.append(f"`{sname}`: {float(sinfo):.1%}")
                rel_txt = " · ".join(rel_parts) if rel_parts else "Report loaded"
                st.caption(f"Source Reliability: {rel_txt} | `ADJUDICATE_HUMAN`: **{adj_cnt:,}**")
            except Exception:
                pass
