"""Count forecasts for short panels of BPSC papers, with cycle-balanced training."""
import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import gammaln, softmax

from core.paper_model import SLOTS, SUPPORT, LEVELS


def pooled_rates(history):
    """Integrate Gamma-Poisson posterior means over a common prior strength.

    Use one effective observation per cycle. Condition on the estimated grand
    mean, so shrinkage leaves the total across the level unchanged.
    """
    n = len(history)
    totals = history.sum(0)
    mu = history.mean()
    if not mu:
        return np.zeros_like(totals, dtype=float)
    # Uniform on log2 pseudo-exposure from 1/4 to 64 exams.
    rate = 2. ** np.arange(-2, 7)[:, None]
    shape = mu * rate
    log_ml = (gammaln(shape + totals) - gammaln(shape)
              + shape*np.log(rate) - (shape + totals)*np.log(rate+n))
    return softmax(log_ml.sum(1)) @ ((shape+totals)/(rate+n))


def reconcile(ids, edges, history, base):
    """Nonnegative weighted projection with explicit missing-label fractions.

    Leaf variables are total units allocated to each subtopic before label
    loss. A separate unknown subtopic share per unit is estimated using only
    training data, shrunk toward the overall rate.
    """
    iu = {uid: i for i, uid in enumerate(ids["unit"])}
    it = {tid: i for i, tid in enumerate(ids["subtopic"])}
    subject = np.zeros((len(ids["subject"]), len(iu)))
    unit = np.zeros((len(iu), len(it)))
    for i, sid in enumerate(ids["subject"]):
        for _, uid in edges["subject", sid]:
            subject[i, iu[uid]] = 1
    for uid, i in iu.items():
        for _, tid in edges["unit", uid]:
            unit[i, it[tid]] = 1
    totals = history["unit"].sum(0)
    mapped = unit @ history["subtopic"].sum(0)
    fraction = (mapped + 4*(mapped.sum()+.5)/(totals.sum()+1))/(totals+4)
    design = np.vstack([subject @ unit, unit, np.diag(fraction @ unit)])
    raw = np.concatenate([base[l] for l in LEVELS])
    # A count's uncertainty generally increases with its size. Use the
    # Poisson working variance with a floor for rarely observed categories.
    scale = np.sqrt(np.maximum(raw, .5))
    x, _ = nnls(design/scale[:, None], raw/scale)
    if x.sum():
        x *= base["subject"].sum()/x.sum()
    return dict(zip(LEVELS, np.split(design @ x, [len(subject), len(subject)+len(unit)])))


def dispersion(past):
    """Estimate count variance / mean, pooled over topics with local shrinkage."""
    n = len(past)
    mu = np.mean([p.mean(0) for p in past], axis=0)
    if n < 2:
        return np.ones_like(mu)
    # Average the squared residuals of separate papers, keeping the group
    # weight at one. Do not mistake averaged re-exams for low variance.
    ss = sum(((p-mu)**2).mean(0) for p in past)
    exposure = (n-1)*mu
    common = (ss.sum()+len(mu))/(exposure.sum()+len(mu))
    return np.clip((ss + 4*common*(mu+1))/(exposure+4*(mu+1)), .35, 3.)


def count_distribution(means, variance_ratio):
    """Finite-support Conway-Maxwell-Poisson with prescribed expectation.

    Reciprocal dispersion sets the shape approximately. The natural parameter
    is solved for the actual mean, including near zero. No tail mass beyond
    the size of a paper.
    """
    means = np.asarray(means)
    if not np.all(np.isfinite(means)) or (means < 0).any() or (means > SLOTS+1e-8).any():
        raise ValueError("Invalid expected paper counts")
    nu = 1 / np.broadcast_to(variance_ratio, means.shape)[:, None]
    penalty = nu * gammaln(SUPPORT + 1.)
    lo, hi = np.full_like(nu, -48.), np.full_like(nu, 48.)
    for _ in range(45):
        mid = (lo+hi)/2
        probs = softmax(mid*SUPPORT-penalty, axis=1)
        below = (probs @ SUPPORT < means)[:, None]
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    probs[means == 0] = np.eye(1, SLOTS+1)[0]
    probs[means >= SLOTS] = np.eye(1, SLOTS+1, SLOTS)[0]
    return probs


def global_rates(past, fallback):
    """One relative-rate regression per level, shared across syllabus items.

    Each training row describes a prediction made before its examination.
    No item IDs, future labels, or end-of-series ranks enter the design.
    """
    if len(past) < 3:
        return fallback
    series = np.stack([p.mean(0) for p in past])
    hits = np.stack([(p>0).mean(0) for p in past])
    def design(t):
        x = series[:t]
        features = np.column_stack((np.log1p(x.mean(0)), hits[:t].mean(0),
                                    np.log1p(x[-1]), np.log1p(x.std(0))))
        return (features-features.mean(0))/np.maximum(.25, features.std(0))
    x = np.stack([design(t) for t in range(1,len(past))])
    y = series[1:]
    def objective(beta):
        logits = x @ beta
        shares = softmax(logits, axis=1)
        error = shares*y.sum(1, keepdims=True)-y
        # Gaussian prior with log-rate sd 0.2 per standardised feature.
        loss = 12.5*(beta@beta)-(y*np.log(shares.clip(1e-100))).sum()
        return loss, 25*beta+np.einsum("tij,ti->j", x, error)
    fit = minimize(objective, np.zeros(x.shape[2]), method="L-BFGS-B", jac=True)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fallback.sum()*softmax(design(len(past)) @ fit.x)


def predict(ids, edges, past):
    """Accept complete training groups only. Never pass a held-out paper."""
    history = {l: np.stack([p.mean(0) for p in past[l]]) for l in LEVELS}
    # Subject allocations can shift across cycles. Smooth on a one-cycle
    # half-life at that level, preserving the observed usable slot budget.
    h = history["subject"]
    subject = np.average(h, axis=0, weights=.5 ** np.arange(len(h))[::-1])
    base = {"subject": subject, **{l: pooled_rates(history[l]) for l in LEVELS[1:]}}
    fitted = reconcile(ids, edges, history, base)
    global_base = {"subject":subject, **{l:global_rates(past[l],base[l]) for l in LEVELS[1:]}}
    panel = reconcile(ids, edges, history, global_base)
    ratios = {l: dispersion(past[l]) for l in LEVELS}
    return {name: {l: count_distribution(means[l], ratios[l] if name != "pooled_poisson" else 1.)
                   for l in LEVELS}
            for name, means in (("pooled_poisson", base), ("pooled_cmp", base),
                                ("reconciled", fitted), ("panel", panel))}
