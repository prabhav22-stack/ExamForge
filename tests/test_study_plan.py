from copy import deepcopy
from pathlib import Path

import pytest

from core.priorities import build_priorities
from core.study_plan import cutoff, evaluate, plan, MEAN


@pytest.fixture(scope="module")
def master():
    return build_priorities(Path(__file__).resolve().parents[1])


def test_cutoff_credit_and_bounds():
    ranks = dict(a=5, b=3, c=3, d=1)
    actual = dict(a=3, b=6, c=0, d=4)
    assert cutoff(ranks, 2) == (["a"], ["b", "c"])
    assert evaluate(ranks, actual, 2) == dict(covered=6, tie_low=3, tie_high=9)
    assert evaluate(ranks, actual, 4) == dict(covered=13, tie_low=13, tie_high=13)
    with pytest.raises(ValueError):
        cutoff(ranks, 0)


@pytest.mark.parametrize("level,budget", [("unit",17), ("subtopic",47)])
def test_comparison_matches_subject_backtest(master, level, budget):
    result = plan(master, level)
    assert result["budget"] == budget
    for row in result["folds"]:
        assert row["tie_low"] <= row["covered"] <= row["tie_high"] <= row["available"]
        if row["method"] == "Top third per subject":
            baseline = sum(f["covered"] for f in master["backtests"] if f["level"] == level
                           and f["cycle"] == row["cycle"] and f["method"] == MEAN)
            assert row["covered"] == pytest.approx(baseline)
    for method, value in result["curve"][budget-1].items():
        if method != "Topics":
            values = [f["covered"] for f in result["folds"] if f["method"] == method]
            assert value == pytest.approx(sum(values)/len(values))
    for row in result["rows"]:
        assert 0 <= row["certain"] <= row["possible"] <= len(master["cycles"])
    assert len(result["fixed"]) <= budget <= len(result["fixed"])+len(result["tied"])


def test_changing_last_paper_cannot_change_earlier_folds(master):
    other = deepcopy(master)
    for item in other["unit"]:
        item["counts"][-1] = 123
        item["mean"] = 456
    def earlier(d):
        return [r for r in plan(d, "unit", 3, "CURRENT_AFFAIRS")["folds"]
                if r["cycle"] != d["cycles"][-1]]
    assert earlier(master) == earlier(other)


def test_planner_widgets():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("""
import pandas as pd
from pathlib import Path
from core.priorities import build_priorities
from ui.study_plan import render_plan
bank = pd.read_parquet("data/processed/practice_bank_curated.parquet")
attempts = pd.DataFrame(columns=["question_id", "outcome"])
render_plan(build_priorities(Path.cwd()), bank, attempts, None)
""", default_timeout=30).run()
    assert not at.exception
    assert at.warning and "Economy" in at.warning[0].value
    at.radio[0].set_value("Subtopic").run()
    assert not at.exception and at.slider[0].value == 47
    selected, budget = map(int, at.metric[0].value.split(" / "))
    if selected < budget:
        choices = at.multiselect[0].options[:budget-selected]
        at.multiselect[0].set_value(choices).run()
    assert not at.exception and at.metric[0].value == "47 / 47"
    at.selectbox[0].select("CURRENT_AFFAIRS").run()
    assert not at.exception
    at.slider[0].set_value(3).run()
    assert not at.exception
    assert at.slider[0].value == 3
