"""Conditional score risk and minimum historical coverage extension."""
from functools import lru_cache

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import betaln, gammaln

# Deliberate sensitivity setting, not fitted to the candidate.
RHO = .02


@lru_cache(maxsize=512)
def _distribution(n, accuracy, rho):
    """PMF of correct answers conditional on n attempted, with a shared beta draw."""
    k = np.arange(n + 1)
    if accuracy in (0, 1):
        return (k == n * accuracy).astype(float)
    scale = 1 / rho - 1
    a, b = accuracy * scale, (1 - accuracy) * scale
    log_p = (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
             + betaln(a + k, b + n - k) - betaln(a, b))
    p = np.exp(log_p)
    return p / p.sum()


def downside(counts, accuracy, target, rho=RHO):
    """Exact mixture on the integer lattice of thirds, with explicit E outside coverage."""
    sizes, frequencies = np.unique(counts, return_counts=True)
    mass = np.zeros(601)  # -150 to +450 thirds
    for n, freq in zip(sizes.astype(int), frequencies):
        mass[150 + 4*np.arange(n+1) - n] += freq * _distribution(n, accuracy, rho)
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
