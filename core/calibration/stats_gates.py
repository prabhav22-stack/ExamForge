"""Paired cycle comparisons. Positive differences favour the candidate."""
import numpy as np
from scipy.stats import t


def paired(differences, rope=.5, overlap=None):
    d = np.asarray(differences, float)
    k = len(d)
    if k < 2 or not np.isfinite(d).all():
        raise ValueError("Need at least two finite paired differences")
    overlap = float(np.mean(1 / np.arange(1, k+1))) if overlap is None else overlap
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    multiplier = np.sqrt((k-1)/k)
    dm = mean * np.sqrt(k) / d.std() if sd else None
    hln = dm * multiplier if sd else None
    scale = sd * np.sqrt(1/k + overlap)
    if sd:
        low, high = t.cdf([-rope, rope], k-1, loc=mean, scale=scale)
        one = t.sf(hln, k-1)
    else:
        low, high = float(mean < -rope), float(mean <= rope)
        one = .5 if mean == 0 else float(mean < 0)
    return dict(mean=mean, dm=dm, hln=hln, df=k-1, one=one, two=2*min(one,1-one),
                overlap=overlap, rope=rope, below=low, inside=high-low, above=1-high)

