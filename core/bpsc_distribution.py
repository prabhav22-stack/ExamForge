"""Combine separate occurrence and count forecasts without changing expected totals."""
import numpy as np
from scipy.special import softmax

from core.paper_model import SUPPORT, SLOTS
from core.bpsc_pooling import count_distribution, dispersion, reconcile


def tilt(pmf, target):
    """KL projection onto a feasible hit probability and the original mean.

    P(X>0) lies between E[X]/150 and min(1, E[X]). Within positive
    counts, an exponential tilt gives the minimum relative entropy update.
    """
    mean = pmf @ SUPPORT
    p = np.clip(target, mean / SLOTS, np.minimum(1., mean))
    k = SUPPORT[1:]
    log_positive = np.log(np.maximum(pmf[:, 1:], 1e-300))
    # Bisection in log space remains stable at both feasible endpoints.
    left, right = np.full(len(mean), -80.), np.full(len(mean), 80.)
    for _ in range(48):
        mid = (left + right)/2
        positive = softmax(log_positive + mid[:, None]*k, axis=1)
        below = p * (positive @ k) < mean
        left, right = np.where(below, mid, left), np.where(below, right, mid)
    positive[p == mean] = np.eye(1, SLOTS)[0]
    positive[p*SLOTS <= mean] = np.eye(1, SLOTS, SLOTS-1)[0]
    return np.column_stack((1-p, positive*p[:, None]))


def combine(panel, binary, parents):
    """Leave subject marginals alone. Bound child hit rates by their parent."""
    projected = {"subject": panel["subject"]}
    blend = {"subject": panel["subject"]}
    for level in ("unit", "subtopic"):
        raw = panel[level]
        goal = binary[level]["calibrated"]
        if level == "subtopic":
            goal = np.minimum(goal, 1-projected["unit"][parents, 0])
        projected[level] = tilt(raw, goal)
        blend[level] = .5*(raw + projected[level])
    return {"tilted": projected, "blend": blend}


def alternatives(panel, binary, parents, ids, edges, past):
    """Compare robust rates without feeding comparisons back into the fit."""
    result = combine(panel, binary, parents)
    history = {l: np.stack([p.mean(0) for p in papers]) for l, papers in past.items()}
    n = len(history["subject"])
    weights = .5 ** (np.arange(n)[::-1]/2)
    for name in ("sqrt", "log"):
        base = {"subject": panel["subject"] @ SUPPORT}
        for level in ("unit", "subtopic"):
            counts = history[level]
            x = np.sqrt(counts) if name == "sqrt" else np.log1p(counts)
            avg = np.average(x, axis=0, weights=weights)
            rate = avg**2 if name == "sqrt" else np.expm1(avg)
            base[level] = (n*rate + 2*counts.mean())/(n+2)
        fitted = reconcile(ids, edges, history, base)
        if name == "log":
            # Strict trend ablation: transform individual papers before averaging
            # within a cycle. No panel coefficients, hit tilt or CMP dispersion.
            trend = {"subject": history["subject"].mean(0)}
            for level in ("unit", "subtopic"):
                transformed = [np.log1p(p).mean(0) for p in past[level]]
                rate = np.expm1(np.average(transformed, axis=0, weights=weights))
                trend[level] = (n*rate + 2*history[level].mean())/(n+2)
            result["trend_only"] = {l: count_distribution(mu, 1.)
                                    for l, mu in reconcile(ids, edges, history, trend).items()}
        robust = {l: .5*(panel[l] + count_distribution(mu, dispersion(past[l])))
                  for l, mu in fitted.items()}
        result[name] = combine(robust, binary, parents)["blend"]
    return result
