from itertools import combinations

import numpy as np
import pandas as pd

from backend.workspace_service import get_master_priorities
from core.portfolio_optimisation.coverage import choose, coverage_plan, subset_counts
from core.portfolio_optimisation.target_score import readiness


def test_exact_subset_distribution():
    row = (0, 1, 2, 2, 6, 0)
    dp = subset_counts(row)
    for k in range(len(row)+1):
        expected = np.bincount([sum(x) for x in combinations(row, k)], minlength=sum(row)+1)
        np.testing.assert_array_equal(dp[k], expected)


def test_size_and_yield_against_enumeration():
    past = np.array([[1, 4, 2, 1, 0], [2, 1, 4, 2, 0]])
    subjects = ["a","a","b","b","c"]
    for required in range(1, 11):
        options = []
        for k in range(1, 6):
            sets = list(combinations(range(5), k))
            totals = np.array([past[:, group].sum(1) for group in sets])
            if ((totals >= required).mean(0) < .9).any():
                continue
            for group, counts in zip(sets, totals):
                if counts.min() >= required and len({subjects[i] for i in group}) == 3:
                    options.append((k, -counts.mean()))
        chosen, feasible, _ = choose([past], subjects, required)
        assert feasible == bool(options)
        if feasible:
            assert (len(chosen), -past[:, chosen].sum(1).mean()) == min(options)
        else:
            assert len(chosen) == 5


def test_forward_rule_never_sizes_from_future():
    training = [np.array([[30,40,40,35]]), np.array([[35,35,40,40]]), np.array([[1,2,3,4]])]
    def run():
        return coverage_plan(["a","b","c"], training, ["s"]*4, .9, 110, training[0])
    before = run()
    training[-1] = np.array([[35,40,30,35]])
    after = run()
    assert before["folds"][0] == after["folds"][0]
    assert before["folds"][1]["size"] == after["folds"][1]["size"]
    assert before["compact"] is None and after["compact"] is not None


def test_current_snapshot_replay():
    master = get_master_priorities()
    empty = pd.DataFrame()
    report = readiness(master, empty, empty, {})
    result = report["plans"][1]["coverage"]
    assert result["required"] == 127
    assert len(result["selected"]) == 41 and len(result["compact"]) == 40
    assert [f["size"] for f in result["folds"]] == [39,40,40,41,41]
    assert [f["counts"] for f in result["folds"]] == [[133],[143],[130],[144,137],[140]]
    low = readiness(master, empty, empty, {}, 80)["plans"][1]["coverage"]
    assert not low["feasible"] and len(low["selected"]) == 43
