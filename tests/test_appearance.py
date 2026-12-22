from pathlib import Path

import numpy as np
import pytest

from core.appearance import forecast, _score
from core.unit_priority import _unit_order, rank_units
from core.priorities import build_priorities


def example(last=2):
    master = dict(cycles=["a", "b", "c"], papers={"p": "a", "q": "b", "r": "b", "s": "c"},
                  unit=[dict(unit_id="u"), dict(unit_id="v")],
                  subtopic=[dict(unit_id="u", subtopic_id="x"), dict(unit_id="v", subtopic_id="y")])
    papers = {k: {("unit", "u"): n, ("subtopic", "x"): n}
              for k, n in zip("pqrs", [1, 0, 4, last])}
    return master, forecast(master, papers)


def test_paired_presence_and_rolling_origin():
    master, report = example()
    changed, other = example(0)
    assert master["unit"][0]["hit_history"] == [1, .5, 1]
    assert master["unit"][0]["probability"] > changed["unit"][0]["probability"]
    for level in report:
        assert report[level]["folds"][0] == other[level]["folds"][0]
        assert report[level]["folds"][1]["scores"]["frequency"]["brier"] == pytest.approx(.25**2 / 2)
        assert report[level]["folds"][0]["scores"]["frequency"]["brier"] == .25


def test_tie_credit_and_split_paper_loss():
    result = _score(np.array([.5, .5]), np.array([.5, 1]), np.array([2, 3]), 1)
    assert result["brier"] == .25
    assert result["top_hits"] == .75
    assert result["top_questions"] == 2.5


def test_forecast_coherence():
    master = build_priorities(Path(__file__).resolve().parents[1])
    units = {u["unit_id"]: u["probability"] for u in master["unit"]}
    for level in ("unit", "subtopic"):
        for r in master[level]:
            assert 0 < r["probability"] <= units[r["unit_id"]] < 1
            assert 0 < r["omit_low"] <= r["omit_high"] < 1
            assert len(r["hit_history"]) == len(master["cycles"])
        report = master["appearance_validation"][level]
        assert sum(b["samples"] for b in report["calibration"]) == len(master[level]) * len(report["folds"])
        assert [f["cycle"] for f in report["folds"]] == master["cycles"][1:]
        assert report["average"]["pooled"]["brier"] < report["average"]["frequency"]["brier"]


def test_unit_priority_ties_and_no_lookahead():
    score, order = _unit_order(np.array([[0, 1, 1], [2, 2, 1]]),
                               np.array([.75, .25, .75]), ["z", "a", "b"])
    assert list(score) == [1.75] * 3
    assert order == [2, 0, 1]

    def replay(last):
        master, report = example(last)
        master["appearance_validation"] = report
        report["unit"]["budget"] = 1
        for level in ("unit", "subtopic"):
            for i, unit in enumerate(master[level]):
                unit["counts"] = [1, 2, last] if i == 0 else [0, 0, 0]
        rank_units(master)
        return report["unit"]["priority_replay"]

    original, changed = replay(2), replay(0)
    assert original[0] == changed[0]
    assert original[-1]["units"] == changed[-1]["units"] == ["u"]
    assert original[-1]["questions"] == 2 and changed[-1]["questions"] == 0
