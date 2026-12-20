"""Prequential calibration of binary occurrence, separate from count forecasts."""
import numpy as np
from scipy.special import expit, logit


def calibrate(raw, base, past):
    """Regress towards the level-wide chance when the spread is unreliable.

    The offset is known before the exam. Fit one regularised slope per
    syllabus level. A positive slope preserves the ranking. The prior
    centre of 1/2 splits the difference between constant and raw logits.
    """
    offset = logit(np.clip(base, 1e-6, 1-1e-6))
    x = logit(np.clip(raw, 1e-6, 1-1e-6)) - offset
    # Strictly convex one-dimensional penalised log loss. Bisect the
    # derivative for stable fits even on all-hit and all-miss folds.
    lo, hi = .01, 2.
    for _ in range(42):
        slope = (lo+hi)/2
        grad = (slope-.5)/.5**2
        for intercept, feature, outcome in past:
            z = intercept + slope*feature
            grad += ((expit(z)-outcome)*feature).sum()
        if grad < 0:
            lo = slope
        else:
            hi = slope
    return expit(offset + slope*x), (offset, x), float(slope)
