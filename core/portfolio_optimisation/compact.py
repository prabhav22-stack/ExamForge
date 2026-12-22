"""Compare lean unit budgets without assigning free marks to uncovered questions."""
from functools import lru_cache
from math import ceil

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .coverage import yield_order
from .score_risk import RHO, replay_risk


def balanced_order(training, subjects):
    """Relative yield within subject, based only on earlier cycle means."""
    mean = np.mean([paper.mean(0) for paper in training], axis=0)
    labels = np.array(subjects)
    centers = np.array([mean[labels == s].mean() for s in subjects])
    relative = np.divide(mean, centers, out=np.zeros_like(mean), where=centers > 0)
    return yield_order([relative[None, :]], subjects)


def historical_minimum(papers, subjects, required):
    """Hindsight lower bound for a single subset spanning every subject."""
    result = _minimum(tuple(map(tuple, papers)), tuple(subjects), required)
    return list(result) if result is not None else None


@lru_cache(maxsize=128)
def _minimum(rows, subjects, required):
    papers = np.array(rows)
    if min(papers.sum(1)) < required:
        return None
    groups = np.array([[s == label for s in subjects] for label in sorted(set(subjects))])
    yield_mean = papers.mean(0)
    result = milp(np.ones(len(subjects)), integrality=1,
                  bounds=Bounds(0, 1),
                  constraints=LinearConstraint(np.vstack([papers, groups]),
                      np.r_[np.full(len(papers), required), np.ones(len(groups))], np.inf),
                  options={"mip_rel_gap": 0.})
    if not result.success:
        raise RuntimeError(result.message)
    return tuple(sorted(np.flatnonzero(result.x > .5).tolist(), key=lambda i: -yield_mean[i]))


def compact_plan(cycles, training, subjects, accuracy, target, evidence=None):
    rate = (4*accuracy - 1)/3
    required = ceil(target/rate - 1e-10)
    first = len(set(subjects))
    order = balanced_order(training, subjects)
    # Freeze every prefix before inspecting its next sitting. One row per sitting.
    replay = []
    for t in range(1, len(training)):
        ranking = balanced_order(training[:t], subjects)
        for i, row in enumerate(training[t]):
            replay.append(dict(cycle=cycles[t], sitting=i+1, total=int(row.sum()),
                               covered=row[ranking].cumsum().tolist()))
    held = np.array([row["covered"] for row in replay])
    sizes = np.flatnonzero(held.min(0) >= required) + 1
    minimum = max(first, int(sizes[0])) if len(sizes) else None
    oracle = historical_minimum(np.vstack(training[1:]), subjects, required)
    fitted = historical_minimum(np.vstack(training), subjects, required)
    frontier = []
    for k in range(first, len(subjects)+1):
        outside = 0.
        for row in replay:
            q = row["covered"][k-1]
            gap = target - q * rate
            if gap > 1e-9:
                remaining = row["total"] - q
                if remaining < gap - 1e-9:
                    outside = None
                    break
                outside = max(outside, (1 + 3*gap/remaining)/4)
        # Descriptive fresh mock performance on today's omitted units. Treat E as zero.
        mock = None
        if evidence is not None and evidence.personal:
            correct, wrong, skipped, blank = evidence.counts[order[k:]].sum(0)
            weight = correct + wrong + skipped + blank
            if weight:
                mock = dict(weight=float(weight), net=float((correct-(wrong+blank)/3)/weight))
        # Precompute the small UI grid so budget/strategy edits work instantly.
        risks = {}
        for pct in (0, *range(40, 81, 5)):
            if pct >= round(100 * accuracy):
                continue
            other = pct / 100 if pct else None
            clustered = replay_risk(replay, k, accuracy, other, target)
            independent = replay_risk(replay, k, accuracy, other, target, rho=0)
            risks[str(pct)] = dict(**clustered, independent=independent["chance"])
        frontier.append(dict(size=k, outside=outside, mock=mock, risks=risks))
    return dict(order=order, rho=RHO, minimum=minimum, frontier=frontier, replay=replay,
                bound=len(oracle) if oracle is not None else None, fitted=fitted)
