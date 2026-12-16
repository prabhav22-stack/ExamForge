"""Regression checks for quick search and interactive study progress."""
import pandas as pd
import pytest

pytest.importorskip("ui.components.progress", reason="Legacy Streamlit UI archived to archive/streamlit/")
from ui.components.progress import daily_counts
from ui.page_test_studio import _find_matches


def test_search_prioritises_exact_id_even_beyond_display_limit():
    pyq = pd.DataFrame([dict(question_id=f"P{i}", stem_en="Contains QB_X") for i in range(60)])
    qb = pd.DataFrame([dict(question_id="QB_X", option_e="(A+B)"),
                       dict(question_id="P0", stem_hi="QB_X")])
    rows, count = _find_matches([pyq, qb], "qb_x")
    assert count == 61
    assert len(rows) == 50
    assert rows.iloc[0].question_id == "QB_X"
    assert rows.question_id.is_unique
    assert _find_matches([qb], "(a+b)")[1] == 1
    assert _find_matches([qb], "unmatched")[1] == 0


def test_activity_week_includes_today_and_inactive_days():
    df = pd.DataFrame({"created_at": ["2026-12-06", "2026-12-07", "2026-12-13", "2026-12-13"]})
    counts = daily_counts(df, today="2026-12-13")
    assert len(counts) == 84
    assert counts.tail(7).tolist() == [1, 0, 0, 0, 0, 0, 2]
