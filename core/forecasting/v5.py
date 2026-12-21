"""Cycle-balanced Jeffreys and two-level hierarchical count forecasts."""
from dataclasses import dataclass
import numpy as np
from scipy.special import gammaln, softmax
from scipy.optimize import minimize


@dataclass
class Prediction:
    mean: np.ndarray
    draws: np.ndarray
    hit: np.ndarray
    bins: int


def posterior(counts, weights, center, spread):
    """Log-spaced integration with respect to log(kappa), using raw counts."""
    alpha = .5 + weights @ counts
    mean = alpha / alpha.sum()
    grid = np.geomspace(5, 500, 120)
    cells = grid[:, None] * mean
    terms = gammaln(grid) - gammaln(counts.sum(1)[:, None] + grid)
    for row, values in enumerate(counts):
        terms[row] += (gammaln(cells + values) - gammaln(cells)).sum(1)
    log_prior = -.5 * (np.log(grid / center) / spread)**2
    return alpha, grid, weights @ terms + log_prior, log_prior


def proportions(alpha, kappa, size, rng):
    means = rng.dirichlet(alpha, size)
    if kappa is None:
        return means
    gamma = rng.gamma(means * kappa[:, None])
    return gamma / gamma.sum(1, keepdims=True)


def forecast(tree, history, cycles, *, model="B", size=10000, seed=7291,
             threshold=10, decay_share=.25, half_life=4., replicate=.5):
    history = np.asarray(history, dtype=float)
    cycles = np.asarray(cycles)
    if (cycles.ndim != 1 or history.ndim != 2 or len(history) != len(cycles)
            or not len(cycles) or not np.isfinite(history).all() or np.any(history < 0)
            or not 0 <= replicate <= 1 or threshold < 0):
        raise ValueError("Invalid cycles, counts, pooling or replicate weights")
    if model not in ("A", "B") or size < 2 or not 0 <= decay_share <= 1 or half_life <= 0:
        raise ValueError("Invalid forecast configuration")
    weights = np.ones(len(cycles))
    if (cycles == 70).sum() == 2:
        weights[cycles == 70] = [replicate, 1-replicate]
    rng = np.random.default_rng(seed)
    if model == "A":
        alpha = .5 + weights @ history
        probs = rng.dirichlet(alpha, size)
        return Prediction(150*alpha/alpha.sum(), rng.multinomial(150, probs),
                          1 - ((1-probs)**150).mean(0), len(alpha))

    # Pool small leaves within their own unit. Expand with smoothed conditional
    # proportions so the exported taxonomy and scoring dimensions stay fixed.
    groups = []
    totals = weights @ history
    for unit in tree.groups["unit"]:
        groups.extend([np.array([i]) for i in unit if totals[i] >= threshold])
        small = unit[totals[unit] < threshold]
        if len(small):
            groups.append(small)
    bins = np.column_stack([history[:, group].sum(1) for group in groups])
    subjects = tree.aggregate(history)["subject"]
    children = [np.flatnonzero([tree.subject[group[0]] == key for group in groups])
                for key in tree.ids["subject"]]
    mean = np.zeros(history.shape[1])
    probabilities = []
    recent = round(size * decay_share)
    for count, w in [(size-recent, weights), (recent, weights*2**((cycles-cycles.max())/half_life))]:
        if not count:
            continue
        alpha, grid, logp, _ = posterior(subjects,w,80,.7)
        k = rng.choice(grid,count,p=softmax(logp))
        root = proportions(alpha,k,count,rng)
        child_fits = [posterior(bins[:,ix],w,40,.8) for ix in children]
        # A single shared concentration for the second level, with one prior.
        joint = child_fits[0][3] + sum(lp-prior for _,_,lp,prior in child_fits)
        shared = rng.choice(grid,count,p=softmax(joint))
        prob = np.zeros((count,history.shape[1]))
        for s, (ix, fit) in enumerate(zip(children,child_fits)):
            beta = fit[0]
            local = proportions(beta,shared,count,rng)
            for j,index in enumerate(ix):
                group = groups[index]
                split = .5 + w @ history[:,group]
                split /= split.sum()
                prob[:,group] = (root[:,s]*local[:,j])[:,None]*split
                mean[group] += (count/size)*150*(alpha[s]/alpha.sum())*(beta[j]/beta.sum())*split
        probabilities.append(prob)
    probs = np.vstack(probabilities)
    draws = rng.multinomial(150,probs)
    return Prediction(mean, draws, 1-((1-probs)**150).mean(0), len(groups))


def waterfill(yield_, costs, budget, start=.5, ceiling=.92):
    """Equalize marginal gain per hour, allowing zero-hour units."""
    if budget < 0 or np.any(costs <= 0) or not np.isfinite(costs).all() or not np.isfinite(budget):
        raise ValueError("Invalid hours or costs")
    rate = yield_ * (ceiling-start) * 4/3 / costs
    if budget == 0 or rate.max() <= 0:
        return np.zeros_like(rate)
    log_rate = np.log(np.maximum(rate, 1e-300))
    order = np.argsort(-rate)
    cumulative = costs[order].cumsum()
    level = ((costs*log_rate)[order].cumsum() - budget)/cumulative
    active = level[log_rate[order] > level]
    if not len(active):
        return np.eye(1, len(rate), order[0])[0] * budget
    price = active[-1]
    return costs*np.maximum(0., log_rate-price)


def marks(hours, costs):
    return (4*(.92-.42*np.exp(-hours/costs))-1)/3


def scenarios(costs, expected):
    high = expected >= np.median(expected)
    return costs * np.stack([np.ones_like(costs), np.full_like(costs,.7),
                             np.full_like(costs,1.3), np.where(high,.7,1.3),
                             np.where(high,1.3,.7)])


def minimax(expected, costs, budget):
    """Minimize maximum regret over five explicit scenarios, in marks."""
    best = np.array([marks(waterfill(expected,c,budget),c) @ expected for c in costs])
    h = waterfill(expected,costs[0],budget)
    def slack(x):
        return x[-1] + marks(x[:-1],costs) @ expected - best
    def jac(x):
        gain = .56*expected*np.exp(-x[:-1]/costs)/costs
        return np.column_stack([gain,np.ones(len(costs))])
    initial = np.r_[h, np.max(best - marks(h,costs) @ expected)]
    objective = np.zeros_like(initial)
    objective[-1] = 1
    result = minimize(lambda x:x[-1],initial,jac=lambda x:objective,method="SLSQP",
                      bounds=[(0,None)]*len(initial), options={"ftol":1e-10,"maxiter":500},
                      constraints=[dict(type="ineq",fun=slack,jac=jac),
                                   dict(type="eq",fun=lambda x:x[:-1].sum()-budget,
                                        jac=lambda x:1-objective)])
    if not result.success or slack(result.x).min() < -1e-6:
        raise ArithmeticError(result.message)
    return result.x[:-1], float(result.x[-1])


def score(prediction, observed, rng):
    """Joint sample scores and discrete interval diagnostics at one level."""
    x = prediction.draws.astype(float)
    y = np.asarray(observed)
    half = len(x)//2
    # Pair independent draws with random partners across both mixture components.
    pairs = rng.permutation(len(x))
    delta = x[pairs[:half]]-x[pairs[half:2*half]]
    energy = np.linalg.norm(x-y,axis=1).mean()-.5*np.linalg.norm(delta,axis=1).mean()
    wis = .5*abs(np.median(x,axis=0)-y)
    bands = {}
    for coverage in (.5,.8):
        tail = (1-coverage)/2
        lo, hi = np.quantile(x,[tail,1-tail],axis=0,method="inverted_cdf")
        wis += tail*(hi-lo)+np.maximum(0,lo-y)+np.maximum(0,y-hi)
        bands[str(round(coverage*100))] = np.mean((lo<=y)&(y<=hi))
    pit = (x<y).mean(0)+rng.random(len(y))*(x==y).mean(0)
    prob = prediction.mean/prediction.mean.sum()
    # Cross-entropy of the mean composition, distinct from a joint log score.
    return dict(energy=energy, nll=-y @ np.log(prob)/y.sum(), wis=wis.mean()/2.5,
                coverage80=bands["80"], coverage50=bands["50"], pit=pit.tolist())
