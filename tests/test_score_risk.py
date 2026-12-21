from itertools import combinations

import numpy as np
import pytest
from scipy.stats import betabinom

from core.portfolio_optimisation.score_risk import downside, extend, stress_test


def test_tail_against_reference_pmf():
    ns = [0, 127, 135, 135, 150]
    result = downside(ns, .9, 110)
    outcomes = []
    for n in ns:
        for k in range(n + 1):
            outcomes.append(((4*k-n)/3, betabinom.pmf(k, n, 44.1, 4.9)/len(ns)))
    assert result["mean"] == pytest.approx(np.mean(ns)*13/15)
    assert result["chance"] == pytest.approx(sum(p for s,p in outcomes if s >= 110))
    assert result["deficit"] == pytest.approx(sum(p*max(0,110-s) for s,p in outcomes))
    left, low = .1, 0
    for s,p in sorted(outcomes):
        low += min(left,p)*s
        left -= min(left,p)
    assert result["low"] == pytest.approx(10*low)


def test_perfect_and_unattainable():
    result = downside([110,110,111], 1., 110)
    assert result["chance"] == 1.
    assert result["low"] == pytest.approx(110)
    assert extend([0], np.array([[90,10]]), np.array([90,10]), .8, 110) is None
    assert extend([0], np.array([[110,10]]), np.array([110,10]), 1., 110) == []


def test_minimum_extension_matches_exhaustive_search():
    past = np.array([[85,8,16,20,5],[85,23,9,11,15]])
    volume = np.array([85,7,16,12,8])
    for target in range(85,132):
        valid = [(k, -volume[list(subset)].sum()) for k in range(5)
                 for subset in combinations(range(1,5),k)
                 if np.all(past[:,[0,*subset]].sum(1)*13/15 >= target)]
        added = extend([0], past, volume, .9, target)
        if valid:
            assert (len(added), -volume[added].sum()) == min(valid)
        else:
            assert added is None


def test_baseline_is_preserved():
    plan = {"selected":[0], "extra":[1], "target":110}
    papers = np.array([[110,12,14],[111,15,10]])
    risk = stress_test(plan, papers, papers, .9)
    assert risk["additions"] == [2]
    assert risk["floor"] < 110 <= risk["extendedFloor"]
    assert plan["extra"] == [1]
