"""
app.py
ExamForge — WP38 CBT-Grade 5-Page Daily PYQ Testing Studio, Diagnostics & Mistake Vault.
Zero-LLM deterministic runtime core; dual-backend persistence (GitHub `ledger-data` branch / Local JSON).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.practice.question_bank import load_practice_bundle
from core.reporting.portal_loaders import build_tab_payloads, load_portal_bundle  # preserved for Stage 5 parity tests
from ui.page_ledger import render_ledger_page
from ui.page_mistake_vault import render_mistake_vault_page
from ui.page_settings import render_settings_page
from ui.page_syllabus_ref import render_syllabus_ref_page
from ui.page_test_studio import render_test_studio
from ui.styles import inject_cockpit_css


def _in_streamlit_runtime() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def _make_page(fn, title: str, icon: str, url_path: str, help_text: str, default: bool = False):
    kwargs: Dict[str, Any] = {
        "title": title,
        "icon": icon,
        "url_path": url_path,
        "default": default,
    }
    try:
        if "help" in inspect.signature(st.Page).parameters:
            kwargs["help"] = help_text
    except Exception:
        pass
    return st.Page(fn, **kwargs)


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
    """Headless helper verifying all 5 studio pages can load their required artifacts."""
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
        page_title="ExamForge | 72nd BPSC CBT Studio",
        page_icon=":material/quiz:",
        layout="wide",
        initial_sidebar_state="collapsed",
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
    try:
        _font_scale = float(store.get_setting("font_scale", "1.0") or 1.0)
    except (TypeError, ValueError):
        _font_scale = 1.0
    inject_cockpit_css(
        font_scale=_font_scale,
        focus_mode=(store.get_setting("focus_mode", "0") == "1" and bool(st.session_state.get("wp31_quiz"))),
    )

    def _p_studio():
        render_test_studio(bank_df, store, master, MOCK_LOGS_PATH)

    def _p_ledger():
        render_ledger_page(store, master, MOCK_LOGS_PATH, bank_df=bank_df, test_studio_page=pg_studio, root_dir=ROOT)

    def _p_vault():
        render_mistake_vault_page(bank_df, store, test_studio_page=pg_studio)

    def _p_syllabus():
        render_syllabus_ref_page(bank_df, store.load_attempts_df(), master, ROOT)

    def _p_settings():
        render_settings_page(bank_df, store, MOCK_LOGS_PATH)

    # The default page must use url_path="" — with "studio" Streamlit serves
    # "Page not found" on a direct/cold load of the app root.
    pg_studio = _make_page(
        _p_studio,
        title="Test Studio",
        icon=":material/quiz:",
        url_path="",
        help_text="Today's recommended session, drills, CA Pattern Lab, and full 150-question mocks",
        default=True,
    )
    pg_ledger = _make_page(
        _p_ledger,
        title="Diagnostics & Ledger",
        icon=":material/monitoring:",
        url_path="ledger",
        help_text="What to fix next, unit & subtopic mastery, guessing quality, pacing, and AI Coach",
    )
    pg_vault = _make_page(
        _p_vault,
        title="Mistake Vault",
        icon=":material/bookmark_manager:",
        url_path="vault",
        help_text="Spaced-repetition review queue, Trap Twins, and 2026–27 CA update hooks",
    )
    pg_syllabus = _make_page(
        _p_syllabus,
        title="Syllabus & Booklet Pages",
        icon=":material/menu_book:",
        url_path="syllabus",
        help_text="Subject and unit weightage, reliability, booklet page references, and watchlists",
    )
    pg_settings = _make_page(
        _p_settings,
        title="Settings",
        icon=":material/tune:",
        url_path="settings",
        help_text="GitHub ledger sync, daily target pacing, runner defaults, and AI Coach models",
    )

    nav_kwargs: Dict[str, Any] = {}
    try:
        if "position" in inspect.signature(st.navigation).parameters:
            nav_kwargs["position"] = "top"
    except Exception:
        pass

    nav = st.navigation([pg_studio, pg_ledger, pg_vault, pg_syllabus, pg_settings], **nav_kwargs)
    nav.run()
