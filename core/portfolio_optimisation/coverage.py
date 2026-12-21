"""Size a study list under a stress scenario where the unit ranking loses its signal."""
from functools import lru_cache
from math import ceil

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .score_risk import downside


@lru_cache(maxsize=128)
def subset_counts(row):
    """Exact counts by (number of units, covered slots) under uniform subset selection."""
    if len(row) > 64 or any(v < 0 for v in row) or sum(row) > 150:
        raise ValueError("Invalid paper for subset calculation")
    # C(64,32) fits in int64. Copy to avoid reusing a unit, including zero-yield units.
    dp = np.zeros((len(row)+1, sum(row)+1), dtype=np.int64)
    dp[0, 0] = 1
    for v in row:
        dp[1:, v:] += dp[:-1, :dp.shape[1]-v].copy()
    dp.flags.writeable = False
    return dp


def survival(papers, required):
    rates = []
    for row in papers:
        dp = subset_counts(tuple(map(int, row)))
        rates.append(dp[:, required:].sum(1) / dp.sum(1))
    return np.min(rates, axis=0)


def choose(training, subjects, required, level=.9):
    """Respect every old sitting, weighting each cycle once for expected yield."""
    past = np.vstack(training)
    volume = np.mean([cycle.mean(0) for cycle in training], axis=0)
    n = len(volume)
    stress = survival(past, required)
    groups = np.array([[s == g for s in subjects] for g in sorted(set(subjects))])
    order = sorted(range(n), key=lambda i: (-volume[i], i))
    if stress[-1] < level:
        return order, False, 0.
    size = max(len(groups), int(np.argmax(stress >= level)))
    # Try the unconstrained maximum first. Otherwise solve the binary covering problem.
    chosen = order[:size]
    if (np.any(past[:, chosen].sum(1) < required) or
            not np.all(groups[:, chosen].any(1))):
        constraints = np.vstack([past, groups, np.ones(n)])
        lower = np.r_[np.full(len(past), required), np.ones(len(groups)), size]
        result = milp(1 - volume/(1+volume.sum()), integrality=1, bounds=Bounds(0,1),
                      constraints=LinearConstraint(constraints, lower, np.inf),
                      options={"mip_rel_gap": 0.})
        if not result.success:
            raise RuntimeError(result.message)
        chosen = [i for i in order if result.x[i] > .5]
    return chosen, True, float(stress[len(chosen)])


def yield_order(training, subjects):
    """Highest historical mean per subject first, then remaining units by yield."""
    volume = np.mean([cycle.mean(0) for cycle in training], axis=0)
    order = sorted(range(len(subjects)), key=lambda i: (-volume[i], i))
    leaders = {}
    for i in order:
        leaders.setdefault(subjects[i], i)
    return list(leaders.values()) + [i for i in order if i not in leaders.values()]


def coverage_plan(cycles, training, subjects, accuracy, target, forecast):
    rate = (4*accuracy - 1)/3
    required = ceil(target/rate - 1e-10)
    folds = []
    # Post-hoc size comparison only. Never use this size in the forward rule.
    fixed_size = 0
    for t in range(1, len(training)):
        chosen, feasible, _ = choose(training[:t], subjects, required)
        order = yield_order(training[:t], subjects)
        totals = training[t][:, order].cumsum(1)
        fixed_size = max(fixed_size, int((totals < required).sum(1).max()) + 1)
        observed = training[t][:, chosen].sum(1)
        folds.append(dict(cycle=cycles[t], size=len(chosen), feasible=feasible,
                          counts=observed.tolist(), marks=float(observed.mean()*rate),
                          met=bool(observed.mean()*rate >= target - 1e-9)))
    chosen, feasible, fraction = choose(training, subjects, required)
    counts = forecast[:, chosen].sum(1)
    compact = None
    if fixed_size <= len(subjects):
        compact = yield_order(training, subjects)[:fixed_size]
    return dict(compact=compact, selected=chosen, required=required, feasible=feasible, fraction=fraction,
                floor=int(np.vstack(training)[:,chosen].sum(1).min()), folds=folds,
                score=downside(counts, accuracy, target))
