from itertools import combinations

import numpy as np
import pytest
from scipy.stats import betabinom, binom

from core.portfolio_optimisation.score_risk import downside, extend, replay_risk, stress_test


def test_replay_cache_preserves_cycle_weights_and_isolates_callers():
    rows = [dict(cycle=c, total=10, covered=[n, n]) for c, n in [(1, 2), (1, 2), (2, 8)]]
    first = replay_risk(rows, 1, 1, None, 5)
    assert first["chance"] == pytest.approx(.5)
    first["chance"] = -1
    assert replay_risk(rows, 2, 1, None, 5)["chance"] == pytest.approx(.5)
    rows[1]["cycle"] = 3
    assert replay_risk(rows, 1, 1, None, 5)["chance"] == pytest.approx(1 / 3)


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


@pytest.mark.parametrize("rho", [0, .02])
def test_two_group_replay_matches_enumeration(rho):
    # Two sittings in A should have the same combined weight as B.
    rows = [dict(cycle="A", covered=[2], total=5), dict(cycle="A", covered=[4], total=5),
            dict(cycle="B", covered=[1], total=4)]
    result = replay_risk(rows, 1, .8, .4, 2, rho=rho)

    def probability(k, n, p):
        if not rho:
            return binom.pmf(k, n, p)
        return betabinom.pmf(k, n, 49*p, 49*(1-p))

    outcomes = []
    for weight, row in zip([.25, .25, .5], rows):
        n = row["covered"][0]
        m = row["total"] - n
        for x in range(n+1):
            for y in range(m+1):
                prob = weight * probability(x, n, .8) * probability(y, m, .4)
                outcomes.append(((4*(x+y)-n-m)/3, prob))
    assert result["chance"] == pytest.approx(sum(p for s,p in outcomes if s >= 2))
    assert result["mean"] == pytest.approx(sum(p*s for s,p in outcomes))
    assert result["deficit"] == pytest.approx(sum(p*max(0,2-s) for s,p in outcomes))
    tail, remaining = 0, .1
    for score, prob in sorted(outcomes):
        tail += score * min(prob, remaining)
        remaining -= min(prob, remaining)
    assert result["low"] == pytest.approx(tail*10)


def test_outside_skip_is_distinct_from_attempts_and_cutoff_is_inclusive():
    rows = [dict(cycle="A", covered=[110], total=150)]
    assert replay_risk(rows, 1, 1, None, 110)["chance"] == 1
    assert replay_risk(rows, 1, 1, 0, 110)["chance"] == 0
    assert replay_risk(rows, 1, 1, 1, 110)["mean"] == 150
    assert replay_risk(rows, 1, .8, None, 110) == pytest.approx(downside([110], .8, 110))
    independent = replay_risk(rows, 1, .8, .8, 110, rho=0)
    assert independent["chance"] == pytest.approx(binom.sf(119,150,.8))


@pytest.mark.parametrize("values", [[], [-1], [1.2], [151], [np.nan]])
def test_invalid_counts_rejected(values):
    with pytest.raises(ValueError):
        downside(values, .9, 110)
