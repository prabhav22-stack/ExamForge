from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from backend.workspace_service import get_master_priorities
from core.portfolio_optimisation.compact import historical_minimum, compact_plan
from core.portfolio_optimisation.target_score import readiness, Evidence


def test_fixed_list_minimum_against_every_subset():
    papers = np.array([[5, 0, 3, 1, 1], [2, 4, 1, 2, 1]])
    subjects = ["a","a","b","c","c"]
    for required in range(12):
        best = next((k for k in range(1, 6) for group in combinations(range(5), k)
                     if len({subjects[i] for i in group}) == 3
                     and papers[:, group].sum(1).min() >= required), None)
        choice = historical_minimum(papers, subjects, required)
        if best is None:
            assert choice is None
        else:
            assert len(choice) == best
            assert papers[:, choice].sum(1).min() >= required


def test_earlier_replay_ignores_future_and_personal_performance():
    training = [np.array([[5,2,1]]),np.array([[6,3,1]]),np.array([[1,7,2]])]
    counts = np.zeros((4,4))
    counts[2] = [3,1,1,1]
    fit = Evidence(counts,True,True,{})
    def run():
        return compact_plan(["a","b","c"], training, ["x"]*3, .9, 6,fit)
    before = run()
    assert before["frontier"][1]["mock"]["net"] == pytest.approx((3-2/3)/6)
    training[-1] = np.array([[0,2,8]])
    assert run()["replay"][0] == before["replay"][0]
    assert run()["replay"][1]["covered"] == [0,2,10]


def test_snapshot_and_outside_break_even():
    empty = pd.DataFrame()
    plan = readiness(get_master_priorities(), empty, empty, {})["plans"][1]["lean"]
    assert plan["minimum"] == 39 and plan["bound"] == 36
    assert [r["covered"][38] for r in plan["replay"]] == [133,141,128,144,136,136]
    assert set(plan["order"]) == set(range(43))
    for point in plan["frontier"]:
        k, outside = point["size"], point["outside"]
        assert point["mock"] is None
        def weakest(p):
            return min(r["covered"][k-1]*13/15 +
                       (r["total"]-r["covered"][k-1])*max(0,(4*p-1)/3)
                       for r in plan["replay"])
        if outside is None:
            assert weakest(1) < 110
        elif outside:
            assert weakest(outside) == pytest.approx(110)
            assert weakest(outside-.0001) < 110
        else:
            assert weakest(0) >= 110
