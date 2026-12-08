"""
app.py
ExamForge — WP31 4-Page Daily PYQ Testing Studio, Private GitHub-Backed Ledger & Mistake Vault.
Zero-LLM deterministic runtime core; dual-backend persistence (GitHub `ledger-data` branch / Local JSON).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.practice.analytics import compute_optimal_daily_target
from core.practice.question_bank import load_practice_bundle
from core.reporting.portal_loaders import build_tab_payloads, load_portal_bundle  # preserved for Stage 5 parity tests
from ui.page_ledger import render_ledger_page
from ui.page_mistake_vault import render_mistake_vault_page
from ui.page_syllabus_ref import render_syllabus_ref_page
from ui.page_test_studio import render_test_studio
from ui.styles import inject_cockpit_css


def _in_streamlit_runtime() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


ROOT = Path(__file__).resolve().parent
MOCK_LOGS_PATH = ROOT / "data" / "personal" / "mock_logs.csv"


@st.cache_data
def load_artifacts():
    bundle = load_portal_bundle(ROOT)
    return bundle.get("master"), bundle.get("corpus_df"), bundle


@st.cache_data
def load_practice_bank_cached() -> pd.DataFrame:
    return load_practice_bundle(ROOT).get("bank_df", pd.DataFrame())


def build_studio_payloads(root_dir: Path = ROOT) -> Dict[str, Any]:
    """Headless helper verifying all 4 studio pages can load their required artifacts."""
    portal = load_portal_bundle(root_dir)
    practice = load_practice_bundle(root_dir)
    return {
        "ready": bool(portal.get("ready") and practice.get("ready")),
        "master": portal.get("master"),
        "bank_df": practice.get("bank_df", pd.DataFrame()),
        "store": practice.get("store"),
        "sessions_df": practice.get("sessions_df", pd.DataFrame()),
        "attempts_df": practice.get("attempts_df", pd.DataFrame()),
        "vault_df": practice.get("vault_df", pd.DataFrame()),
        "mock_logs_path": practice.get("mock_logs_path", root_dir / "data" / "personal" / "mock_logs.csv"),
    }


if _in_streamlit_runtime():
    st.set_page_config(
        page_title="ExamForge | Daily PYQ Testing Studio",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    master, corpus_df, _portal_bundle = load_artifacts()
    if master is None or corpus_df is None:
        st.error("Forecast artifacts not found. Run `python scripts/run_pipeline.py` first.")
        st.stop()

    from core.practice.attempt_store import AttemptStore

    bank_df = load_practice_bank_cached()
    if "wp31_store" not in st.session_state:
        st.session_state["wp31_store"] = AttemptStore(json_path=ROOT / "data" / "personal" / "pyq_ledger.json")
    store = st.session_state["wp31_store"]
    inject_cockpit_css()

    att_sb = store.load_attempts_df()
    vault_sb = store.load_vault_df()
    opt_sb = compute_optimal_daily_target(bank_df, att_sb, vault_sb)
    rec_target = opt_sb["recommended_daily_qs"]

    with st.sidebar:
        st.title("ExamForge Studio")
        if store.is_github:
            st.success(f"GitHub: {store.github_client.branch}")
        else:
            st.warning(f"DB: {store.backend_label}")
        st.progress(
            min(1.0, opt_sb["unique_solved"] / max(1, opt_sb["total_bank"])),
            text=f"Bank Cleared: {opt_sb['unique_solved']:,} / {opt_sb['total_bank']:,} ({opt_sb['pct_cleared']}%)",
        )
        raw_saved = store.get_setting("daily_q_target", "")
        cur_target = int(raw_saved) if raw_saved.isdigit() else rec_target
        new_target = st.number_input("Daily Target (Qs)", min_value=10, max_value=150, value=cur_target, step=5)
        if int(new_target) != cur_target:
            store.set_setting("daily_q_target", str(int(new_target)))
        if cur_target != rec_target:
            if st.button(f"Reset to Optimum ({rec_target}/day)", width="stretch"):
                store.set_setting("daily_q_target", str(rec_target))
                st.rerun()

    def _p_studio():
        render_test_studio(bank_df, store, master, MOCK_LOGS_PATH)

    def _p_ledger():
        render_ledger_page(store, master, MOCK_LOGS_PATH, bank_df=bank_df)

    def _p_vault():
        render_mistake_vault_page(bank_df, store, test_studio_page=pg_studio)

    def _p_syllabus():
        render_syllabus_ref_page(bank_df, store.load_attempts_df(), master, ROOT)

    pg_studio = st.Page(_p_studio, title="Daily Test Studio", icon=":material/target:", default=True, url_path="studio")
    pg_ledger = st.Page(_p_ledger, title="Attempt Ledger", icon=":material/analytics:", url_path="ledger")
    pg_vault = st.Page(_p_vault, title="Mistake Vault", icon=":material/bookmark:", url_path="vault")
    pg_syllabus = st.Page(_p_syllabus, title="Syllabus & Pages", icon=":material/menu_book:", url_path="syllabus")

    nav = st.navigation([pg_studio, pg_ledger, pg_vault, pg_syllabus])
    nav.run()
