"""Conditional score risk and minimum historical coverage extension."""
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import betaln, gammaln, xlogy

# Deliberate sensitivity setting, not fitted to the candidate.
RHO = .02


@lru_cache(maxsize=512)
def _distribution(n, accuracy, rho):
    """PMF of correct answers conditional on n attempted, with a shared beta draw."""
    if not 0 <= accuracy <= 1 or not 0 <= rho < 1:
        raise ValueError("Accuracy must be in [0, 1] and correlation in [0, 1)")
    k = np.arange(n + 1)
    if accuracy in (0, 1):
        return (k == n * accuracy).astype(float)
    if rho == 0:
        log_p = (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
                 + xlogy(k, accuracy) + xlogy(n - k, 1 - accuracy))
        p = np.exp(log_p - log_p.max())
        return p / p.sum()
    scale = 1 / rho - 1
    a, b = accuracy * scale, (1 - accuracy) * scale
    log_p = (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
             + betaln(a + k, b + n - k) - betaln(a, b))
    p = np.exp(log_p)
    return p / p.sum()


def downside(counts, accuracy, target, rho=RHO):
    """Exact mixture on the integer lattice of thirds, with explicit E outside coverage."""
    counts = np.asarray(counts)
    if (counts.size == 0 or not np.all((counts >= 0) & (counts <= 150))
            or np.any(counts != np.floor(counts))):
        raise ValueError("Expected one or more whole counts from 0 to 150")
    sizes, frequencies = np.unique(counts, return_counts=True)
    mass = np.zeros(601)  # -150 to +450 thirds
    for n, freq in zip(sizes.astype(int), frequencies):
        mass[150 + 4*np.arange(n+1) - n] += freq * _distribution(n, accuracy, rho)
    return _summarize(mass, target)


def replay_risk(replay, size, accuracy, outside, target, rho=RHO):
    """Exact score mixture, weighting cycles equally and sittings equally within a cycle.

    Outside=None means explicit skips. With outside attempts, separate latent
    accuracies allow errors to cluster independently within each group.
    """
    if not replay or size < 1:
        raise ValueError("A replay and positive study budget are required")
    sittings = Counter(row["cycle"] for row in replay)
    shape = []
    for row in replay:
        covered = row["covered"][size - 1]
        if not 0 <= covered <= row["total"] <= 150:
            raise ValueError("Invalid replay question counts")
        attempted = covered if outside is None else row["total"]
        shape.append((covered, attempted, sittings[row["cycle"]]))
    return _replay_summary(tuple(shape), accuracy, outside, target, rho).copy()


@lru_cache(maxsize=4096)
def _replay_summary(shape, accuracy, outside, target, rho):
    """Reuse equal coverage profiles across budgets without caching personal records."""
    mass = np.zeros(601)
    for covered, attempted, weight_divisor in shape:
        pmf = _distribution(covered, accuracy, rho)
        if attempted > covered:
            pmf = np.convolve(pmf, _distribution(attempted - covered, outside, rho))
        # k correct and n-k wrong earn 4k-n thirds. Unmapped slots always skip.
        mass[150 - attempted : 151 + 3 * attempted : 4] += pmf / weight_divisor
    return _summarize(mass, target)


def _summarize(mass, target):
    mass /= mass.sum()
    scores = (np.arange(len(mass)) - 150) / 3
    # Include a fractional atom at the lower-decile boundary.
    tail = np.minimum(mass, np.maximum(0, .1 - (mass.cumsum() - mass)))
    return dict(chance=float(mass[scores >= target].sum().clip(0, 1)),
                low=float(tail @ scores / .1), mean=float(mass @ scores),
                deficit=float(mass @ np.maximum(0, target - scores)))


def extend(base, past, volume, accuracy, target):
    """Keep the buffered plan. Add the fewest units satisfying every cycle mean.
    Total secondary reward is below one unit, so yield only breaks size ties.
    """
    rate = (4 * accuracy - 1) / 3
    if np.any(past.sum(axis=1)*rate < target - 1e-9):
        return None
    if np.all(past[:, base].sum(axis=1)*rate >= target - 1e-9):
        return []
    lower = np.zeros(len(volume))
    lower[base] = 1
    solved = milp(1 - volume / (1 + volume.sum()), integrality=1,
                  bounds=Bounds(lower, 1),
                  constraints=LinearConstraint(past*rate, target, np.inf),
                  options={"mip_rel_gap": 0.0})
    if not solved.success:
        raise RuntimeError(solved.message)
    return sorted([int(i) for i in np.flatnonzero(solved.x > .5) if i not in base],
                  key=lambda i: -volume[i])


def stress_test(plan, counts, past, accuracy):
    base = plan["selected"] + plan["extra"]
    target = plan["target"]
    additions = extend(base, past, counts.mean(0), accuracy, target)
    chosen = base + (additions or [])
    rate = (4 * accuracy - 1) / 3
    def floor(indices):
        return float(past[:, indices].sum(1).min() * rate)
    return dict(rho=RHO, additions=additions, floor=floor(base), extendedFloor=floor(chosen),
                fullFloor=floor(list(range(counts.shape[1]))),
                buffered=downside(counts[:, base].sum(1), accuracy, target),
                extended=downside(counts[:, chosen].sum(1), accuracy, target))
