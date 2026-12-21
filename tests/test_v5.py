import json
from pathlib import Path


import numpy as np
import pytest

from core.forecasting.v5 import forecast, marks, minimax, scenarios, score, waterfill
from scripts.validate_v5 import label_audit


class TinyTree:
    subject = np.array(["x", "x", "y", "y"])
    groups = {"unit": [np.array([0, 1]), np.array([2, 3])]}
    ids = {"subject": ["x", "y"]}

    def aggregate(self, counts):
        return {"subject": np.column_stack([counts[:, :2].sum(1), counts[:, 2:].sum(1)])}


@pytest.mark.parametrize("model", ["A", "B"])
def test_predictive_mass_and_replicates(model):
    history = np.array([[70, 4, 74, 2], [50, 0, 100, 0], [90, 6, 50, 4]])
    args = dict(model=model, size=3000, seed=9)
    pred = forecast(TinyTree(), history, [69, 70, 70], **args)
    assert pred.mean.sum() == pytest.approx(150)
    assert np.all(pred.draws.sum(1) == 150)
    assert np.all((pred.hit >= 0) & (pred.hit <= 1))
    assert np.allclose((pred.draws > 0).mean(0), pred.hit, atol=.04)
    assert np.array_equal(pred.draws, forecast(TinyTree(), history, [69, 70, 70], **args).draws)
    if model == "A":
        counts = history[0] + history[1:].mean(0)
        assert np.allclose(pred.mean, 150*(counts+.5)/302)
    diagnostics = score(pred, history[0], np.random.default_rng(0))
    assert diagnostics["wis"] >= 0
    assert all(0 <= p <= 1 for p in diagnostics["pit"])


def test_waterfill_and_minimax():
    expected = np.array([12., 4., .15])
    costs = np.array([2., 3., 20.])
    stress = scenarios(costs, expected)
    plug = waterfill(expected, costs, 8)
    assert plug[-1] == 0
    marginal = expected * np.exp(-plug / costs) / costs
    assert marginal[0] == pytest.approx(marginal[1])
    hours, regret = minimax(expected, stress, 8)
    assert hours.sum() == pytest.approx(8)
    assert min(hours) >= 0
    best = [marks(waterfill(expected, c, 8), c) @ expected for c in stress]
    assert regret == pytest.approx(max(best - marks(hours, stress) @ expected), abs=1e-7)
    assert regret <= max(best - marks(plug, stress) @ expected) + 1e-7
    with pytest.raises(ValueError):
        waterfill(expected, costs, -1)


def test_label_variance_matches_exact_enumeration():
    paper = dict(cycle=69, truth=np.array([-1]), keys=["item"], hard=np.array([-1]))
    result = label_audit([paper], np.full((1, 1, 32), 1/32), list(range(32)))
    row = result["variance"][0]
    p = (.5 + np.eye(32)[0]) / 17
    assert row["within"] == pytest.approx(np.mean(p*(1-p)/18) * 150**2)
    assert row["between"] == pytest.approx(np.var(150*p))
    assert result["review"][0]["expected_gain"] > 0


def test_frozen_research_report():
    path = Path(__file__).parents[1]/"data/processed/v5_research.json"
    report = json.loads(path.read_text())
    from backend.workspace_service import _research_comparison
    assert _research_comparison("stale") is None
    assert _research_comparison(report["inputs"])["gates"] == report["gates"]
    assert report["baseline"] == "A" and report["draws"] == 10000
    assert len(report["folds"]) == 5
    for fold in report["folds"]:
        assert max(int(p[:2]) for p in fold["train"]) < min(int(p[:2]) for p in fold["test"])
    assert len(report["labels"]["review"]) == 93
    assert not report["gates"]["joint"]
    for model in report["models"].values():
        for cells in model["forecast"].values():
            assert sum(cell["mean"] for cell in cells.values()) == pytest.approx(150)
        for budget, plan in model["plans"].items():
            assert sum(plan["hours"].values()) == pytest.approx(int(budget))
            assert 0 < plan["answer_sd"] < 10
