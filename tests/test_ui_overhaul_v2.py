"""UI overhaul v2: human labels, draft autosave, accessibility/tablet CSS."""
from pathlib import Path

import pandas as pd
import pytest

from core.practice.attempt_store import AttemptStore

ROOT = Path(__file__).resolve().parent.parent


def test_human_labels():
    labels = pytest.importorskip("ui.labels", reason="Legacy Streamlit UI archived to archive/streamlit/")
    booklet_label = labels.booklet_label
    cycle_label = labels.cycle_label
    subject_label = labels.subject_label
    subtopic_label = labels.subtopic_label
    unit_label = labels.unit_label
    assert subject_label("CURRENT_AFFAIRS") == "Current Affairs"
    assert subject_label("BIHAR_SPECIAL") == "Bihar Special"
    assert unit_label("HIS_PEASANT_TRIBAL_BIHAR") == "Peasant Tribal Bihar"
    assert "Bihar" in unit_label("HIS_BIHAR_MOVEMENTS", {"HIS_BIHAR_MOVEMENTS": {"unit_name": "Bihar Movements"}})
    assert cycle_label("71st") == "71st BPSC"
    assert cycle_label("72nd_CA_2027") == "72nd BPSC (2027 CA)"
    assert booklet_label("WP22: Geography Ch.12") == "Booklet: Geography Ch.12"
    assert booklet_label("") == "External prep"
    assert subtopic_label("HIS_REF_SOCIO_RELIGIOUS") == "Socio Religious"


def test_draft_session_roundtrip(tmp_path: Path):
    store = AttemptStore(json_path=tmp_path / "draft.json", github_token="", github_repo="")
    assert store.load_draft_session() is None
    store.save_draft_session({"session_id": "SES_X", "mode": "DAILY_MIXED_CAPSULE",
                              "questions": [{"question_id": "Q1"}], "answers": {"Q1": "A"}})
    loaded = AttemptStore(json_path=tmp_path / "draft.json", github_token="", github_repo="")
    draft = loaded.load_draft_session()
    assert draft["session_id"] == "SES_X" and draft["answers"] == {"Q1": "A"}
    loaded.clear_draft_session()
    assert loaded.load_draft_session() is None


def test_accessibility_and_tablet_css():
    COCKPIT_CSS = pytest.importorskip("ui.styles", reason="Legacy Streamlit UI archived to archive/streamlit/").COCKPIT_CSS
    assert "44px" in COCKPIT_CSS
    assert ":focus-visible" in COCKPIT_CSS
    assert "prefers-reduced-motion" in COCKPIT_CSS
    assert "1024px" in COCKPIT_CSS  # tablet breakpoint
    assert "st-key-exam_actions" in COCKPIT_CSS  # sticky action bar on touch
    # Badge text uses theme text colour (AA-safe in both themes), not raw hues.
    assert ".ef-badge-success" in COCKPIT_CSS


def test_no_stacktrace_in_config():
    cfg_path = ROOT / ".streamlit" / "config.toml"
    if not cfg_path.exists():
        pytest.skip("Legacy .streamlit/config.toml moved to archive/streamlit/")
    cfg = cfg_path.read_text(encoding="utf-8")
    assert 'showErrorDetails = "none"' in cfg


def test_daily_target_is_50_every_day():
    from core.practice.analytics import (
        DAILY_MIN_QS,
        compute_daily_routine_plan,
        compute_optimal_daily_target,
    )

    assert DAILY_MIN_QS == 50
    bank = pd.DataFrame({"question_id": [str(i) for i in range(1679)]})
    # 40 days out the raw pace need is ~42/day -> floored to exactly 50.
    res = compute_optimal_daily_target(bank, pd.DataFrame(), today="2026-12-08")
    assert res["recommended_daily_qs"] == 50
    plan = compute_daily_routine_plan(today="2026-12-08", optimal_daily_qs=res["recommended_daily_qs"])
    assert plan["same_day_target"] == 20 and plan["mixed_target"] == 30
    assert plan["same_day_target"] + plan["mixed_target"] == 50
    # Behind schedule (15 days left, full bank) -> ramps above the 50 floor.
    late = compute_optimal_daily_target(bank, pd.DataFrame(), today="2027-01-02")
    assert late["recommended_daily_qs"] > 50


def test_default_page_uses_empty_url_path():
    app_path = ROOT / "app.py"
    if not app_path.exists():
        pytest.skip("Legacy Streamlit app.py archived to archive/streamlit/")
    src = app_path.read_text(encoding="utf-8")
    assert 'url_path=""' in src
    assert 'url_path="studio"' not in src
