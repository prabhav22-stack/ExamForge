"""ExamForge study workspace. Pass --preview for an isolated local ledger."""

from __future__ import annotations

import inspect
from functools import lru_cache
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image, ImageDraw
import pandas as pd
import streamlit as st

from core.practice.analytics import playable_questions
from core.practice.question_bank import load_practice_bundle, load_question_bank
from core.reporting.portal_loaders import build_tab_payloads, load_portal_bundle  # preserved for Stage 5 parity tests

from ui.page_test_studio import render_test_studio
from ui.components.exam_runner import render_exam_runner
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


ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "config" / "bpsc_cycle_rules.yaml").exists()),
    Path(__file__).resolve().parents[2],
)
# Preview mode: --preview (see Preview-ExamForge.cmd), EXAMFORGE_PREVIEW=1, or
# EXAMFORGE_PERSONAL_DIR=<dir> (used by tests for an isolated tmp ledger).
# Uses an isolated ledger and disables GitHub sync so it can never touch the real one.
_PERSONAL_ENV = os.environ.get("EXAMFORGE_PERSONAL_DIR")
PREVIEW = "--preview" in sys.argv or os.environ.get("EXAMFORGE_PREVIEW") == "1" or bool(_PERSONAL_ENV)


def _personal_dir(root: Path = ROOT) -> Path:
    env_dir = os.environ.get("EXAMFORGE_PERSONAL_DIR")
    if env_dir:
        path = Path(env_dir).expanduser()
        return path if path.is_absolute() else (root / path)
    return root / "scratch" / "preview" if PREVIEW else root / "data" / "personal"


PERSONAL = _personal_dir()
MOCK_LOGS_PATH = PERSONAL / "mock_logs.csv"


@st.cache_data(show_spinner=False)
def _load_forecast():
    from core.priorities import build_priorities
    result = build_priorities(ROOT)
    result.pop("trace")  # Full row-level provenance is in the CLI export.
    return result


def _freeze_overrides(overrides: Optional[Dict[str, Any]]) -> str:
    """Stable, hashable cache key for classification overrides (dicts are mutable)."""
    if not overrides:
        return ""
    return json.dumps(overrides, sort_keys=True, default=str)


@st.cache_data(max_entries=4, show_spinner=False)
def load_practice_bank_cached(overrides_key: str = "") -> pd.DataFrame:
    overrides = json.loads(overrides_key) if overrides_key else None
    return playable_questions(load_question_bank(ROOT, classification_overrides=overrides))


@st.cache_data(show_spinner=False)
def load_qb_bank_cached() -> pd.DataFrame:
    """QB practice bank via the core loader (app-local, so the Revision page
    never depends on a helper name living in ui.page_test_studio)."""
    from core.practice.question_bank import load_qb_practice_bank

    return load_qb_practice_bank(ROOT)


def build_studio_payloads(root_dir: Path = ROOT) -> Dict[str, Any]:
    """Headless helper verifying all 6 studio pages can load their required artifacts."""
    from core.priorities import build_priorities

    if (root_dir / "data/processed/bpsc_classified_corpus.csv").exists():
        portal = {"ready": True, "master": build_priorities(root_dir)}
    else:
        portal = load_portal_bundle(root_dir)
    personal_dir = _personal_dir(root_dir)
    practice = load_practice_bundle(
        root_dir,
        ledger_path=personal_dir / "pyq_ledger.json",
        mock_logs_path=personal_dir / "mock_logs.csv",
        local_only=PREVIEW,
    )
    return {
        "ready": bool(portal.get("ready") and practice.get("ready")),
        "master": portal.get("master"),
        "bank_df": playable_questions(practice.get("bank_df", pd.DataFrame())),
        "store": practice.get("store"),
        "sessions_df": practice.get("sessions_df", pd.DataFrame()),
        "attempts_df": practice.get("attempts_df", pd.DataFrame()),
        "vault_df": practice.get("vault_df", pd.DataFrame()),
        "mock_logs_path": practice.get("mock_logs_path", root_dir / "data" / "personal" / "mock_logs.csv"),
    }


@lru_cache(maxsize=1)
def brand_icon():
    mark = Image.new("RGBA", (64, 64))
    draw = ImageDraw.Draw(mark)
    draw.rounded_rectangle((0, 0, 63, 63), radius=16, fill="#5855DE")
    for y, end, color in [(14, 52, "white"), (28, 44, "white"), (42, 33, "#83F1D6")]:
        draw.polygon([(17, y), (end, y), (end-5, y+8), (12, y+8)], fill=color)
    return mark


if _in_streamlit_runtime():
    st.set_page_config(
        page_title="ExamForge | 72nd BPSC CBT Studio",
        page_icon=brand_icon(),
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    master = st.session_state.get("forecast_master")
    if master is None or "backtests" not in master:
        master = _load_forecast()
        st.session_state.forecast_master = master
    from core.practice.attempt_store import AttemptStore

    if "wp31_store" not in st.session_state:
        st.session_state["wp31_store"] = AttemptStore(
            json_path=PERSONAL / "pyq_ledger.json",
            github_token="" if PREVIEW else None,
            github_repo="" if PREVIEW else None,
            database_url="" if PREVIEW else None,
        )
    store = st.session_state["wp31_store"]
    def _practice_bank():
        overrides_key = _freeze_overrides(store.get_classification_overrides())
        cached = st.session_state.get("_practice_bank")
        if cached is None or cached[0] != overrides_key:
            cached = (overrides_key, load_practice_bank_cached(overrides_key))
            st.session_state["_practice_bank"] = cached
        return cached[1]

    if PREVIEW:
        st.html('<div class="ef-preview" title="Separate practice history">Local preview</div>')
    try:
        _font_scale = float(store.get_setting("font_scale", "1.0") or 1.0)
    except (TypeError, ValueError):
        _font_scale = 1.0
    style_options = dict(
        font_scale=_font_scale,
        focus_mode=(store.get_setting("focus_mode", "0") == "1" and bool(st.session_state.get("wp31_quiz"))),
        appearance=store.get_setting("reading_appearance", "System"),
        density=store.get_setting("exam_density", "Comfortable"),
    )

    # A warm Streamlit worker may still have the previous styles module loaded.
    supported = inspect.signature(inject_cockpit_css).parameters
    inject_cockpit_css(**{k: v for k, v in style_options.items() if k in supported})

    def _p_studio():
        render_test_studio(_practice_bank(), store, master, MOCK_LOGS_PATH)

    def _p_practice():
        render_test_studio(_practice_bank(), store, master, MOCK_LOGS_PATH, practice=True)

    def _p_ledger():
        from ui.page_ledger import render_ledger_page

        render_ledger_page(store, master, MOCK_LOGS_PATH, bank_df=_practice_bank(), test_studio_page=pg_studio, root_dir=ROOT)

    def _p_vault():
        from ui.page_mistake_vault import render_mistake_vault_page

        # Revision lookup includes QB questions so QB mistakes render stems
        # and can be re-drilled (PYQ denominators elsewhere stay PYQ-only).
        bank = _practice_bank()
        # The session bank object changes whenever classification overrides change.
        cached = st.session_state.get("_revision_bank")
        if cached is None or cached[0] is not bank:
            qb = load_qb_bank_cached()
            combined = pd.concat([bank, qb], ignore_index=True) if not qb.empty else bank
            cached = (bank, combined)
            st.session_state["_revision_bank"] = cached
        render_mistake_vault_page(cached[1], store, test_studio_page=pg_studio)

    def _p_syllabus():
        from ui.page_syllabus_ref import render_syllabus_ref_page

        render_syllabus_ref_page(_practice_bank(), store.load_attempts_df(), master, ROOT, pg_studio)

    def _p_settings():
        from ui.page_settings import render_settings_page

        render_settings_page(_practice_bank(), store, MOCK_LOGS_PATH)

    # The default page must use url_path="" — with "studio" Streamlit serves
    # "Page not found" on a direct/cold load of the app root.
    pg_studio = _make_page(
        _p_studio,
        title="Today",
        icon=":material/home:",
        url_path="",
        help_text="Today's recommended session, reviews and daily progress",
        default=True,
    )
    pg_practice = _make_page(_p_practice, "Practice", ":material/edit_note:", "practice", "Build a test or take a mock")
    pg_ledger = _make_page(
        _p_ledger,
        title="Performance",
        icon=":material/monitoring:",
        url_path="ledger",
        help_text="What to fix next, unit & subtopic mastery, guessing quality, pacing, and AI Coach",
    )
    pg_vault = _make_page(
        _p_vault,
        title="Revision",
        icon=":material/bookmark_manager:",
        url_path="vault",
        help_text="Spaced-repetition review queue, Trap Twins, and 2026–27 CA update hooks",
    )
    pg_syllabus = _make_page(
        _p_syllabus,
        title="Syllabus",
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

    pages = [pg_studio, pg_practice, pg_ledger, pg_vault, pg_syllabus, pg_settings]
    nav = st.navigation(pages, position="hidden")
    quiz = st.session_state.get("wp31_quiz")
    if quiz and not quiz.get("submitted"):
        st.session_state["results_page"] = nav.url_path
        render_exam_runner(store, master, MOCK_LOGS_PATH, store.get_setting("default_palette_expanded", "1") == "1")
    else:
        from datetime import date

        @st.fragment
        def _study_navigation():
            vault = store.load_vault_df()
            due = int(((vault.review_stage < 3) &
                       vault.next_review_date.fillna("").le(date.today().isoformat())).sum()) if len(vault) else 0
            with st.container(key="study_nav"):
                with st.container(key="brand", horizontal=True, vertical_alignment="center"):
                    st.image(brand_icon(), width=34)
                    st.markdown("**ExamForge**")
                # Primary links only; Syllabus/Settings live solely under "More"
                # (no duplicated links hidden/shown via CSS column selectors).
                primary = [pg_studio, pg_practice, pg_ledger, pg_vault]
                columns = st.columns(len(primary) + 1, gap="small", wrap=False)
                for col, page in zip(columns, primary):
                    title = page.title
                    if page == pg_vault and due:
                        title += f" · {due}"
                    active = page.url_path == nav.url_path
                    with col.container(key=f"nav_{'current' if active else 'link'}_{page.title}"):
                        st.page_link(page, label=title, icon=page.icon)
                more_label = "More"
                if getattr(nav, "url_path", "") in ("syllabus", "settings"):
                    more_label = f"More · {nav.title}" if getattr(nav, "title", None) else "More"
                with columns[-1].popover(more_label, icon=":material/more_horiz:", width="stretch"):
                    for page in (pg_syllabus, pg_settings):
                        st.page_link(page, label=page.title, icon=page.icon)
                with st.container(key="shortcuts"):
                    st.caption("QUICK ACCESS")
                    for label, icon, page in [
                        ("Mock tests", "timer", pg_practice), ("Past papers", "history_edu", pg_practice),
                        ("Bookmarked", "bookmark", pg_vault), ("Personal notes", "sticky_note_2", pg_vault)
                    ]:
                        if st.button(label, icon=f":material/{icon}:", type="tertiary", key=f"jump_{icon}"):
                            st.session_state["quick_view"] = label
                            st.switch_page(page)

                    def _toggle_navigation():
                        st.session_state.compact_nav = not st.session_state.get("compact_nav", False)

                    st.button("Expand" if st.session_state.get("compact_nav") else "Collapse",
                                 icon=":material/dock_to_right:", key="fold_nav", type="tertiary", on_click=_toggle_navigation)
                    if st.session_state.get("compact_nav"):
                        st.html('<span class="ef-compact" hidden></span>')
                    else:
                        st.caption(store.get_setting("display_name", "") or "72nd BPSC Prelims")

        _study_navigation()
        if quiz and quiz.get("submitted") and nav.url_path != st.session_state.get("results_page"):
            st.session_state.pop("wp31_quiz", None)
            st.session_state.pop("active_session", None)
        with st.container(key=f"workspace_{nav.title.lower()}"):
            nav.run()
