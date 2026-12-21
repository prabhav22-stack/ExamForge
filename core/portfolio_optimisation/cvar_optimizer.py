"""Continuous study allocation with fixed scenarios and lower-tail CVaR."""
from dataclasses import dataclass, replace
import numpy as np
from core.portfolio_optimisation.exam_day_simulator import execution_variance, option_marks


@dataclass
class Learning:
    cost: np.ndarray
    start: np.ndarray
    ceiling: np.ndarray
    retention: np.ndarray
    transfer: np.ndarray
    bounds: tuple = ()

    def accuracy(self,h):
        return .25+self.retention*(self.ceiling-.25-(self.ceiling-self.start)*
                                    np.exp(-(self.transfer@h)/self.cost))


def parameters(tree, config, mastery=None, transfer=True, retention=True):
    rows = []
    for leaf in tree.leaves:
        item = config["defaults"].copy()
        for level in ("subject","unit","subtopic"):
            item.update(config.get(level+"s",{}).get(leaf[level+"_id"],{}))
        if mastery:
            item["baseline"] = mastery.get(leaf["subtopic_id"],mastery.get(leaf["unit_id"],item["baseline"]))
        rows.append(item)
    def field(key):
        return np.array([r[key] for r in rows],float)
    cost, ceiling = field("cost"),field("ceiling")
    if np.any(cost<=0) or np.any((ceiling<.25)|(ceiling>.96)) or np.any(field("half_life")<=0):
        raise ValueError("Invalid cost, ceiling or half life")
    rho = 2.**(-field("days")/(field("half_life")*2.**field("revisions")))
    if not np.all((rho>0)&(rho<=1)):
        raise ValueError("Invalid retention")
    ids = tree.ids["subtopic"]
    matrix = np.eye(len(rows))
    for link in config.get("transfer",[]) if transfer else []:
        if not 0<=link["weight"]<=.35 or link["to"]==link["from"]:
            raise ValueError("Invalid transfer")
        matrix[ids.index(link["to"]),ids.index(link["from"])] = link["weight"]
    bounds = []
    for name, limits in config.get("hour_bounds", {}).items():
        if name in ids:
            group = np.array([ids.index(name)])
        elif name in tree.ids["subject"]:
            group = np.flatnonzero(tree.subject == name)
        else:
            raise ValueError(f"Unknown bounds ID {name}")
        bounds.append((group, float(limits.get("min", 0)), float(limits.get("max", np.inf))))
    return Learning(cost,np.clip(field("baseline"),.25,ceiling),ceiling,
                    rho if retention else np.ones_like(rho),matrix,tuple(bounds))


def concept_costs(params, papers):
    """Optional breadth proxy from distinct syllabus phrases in training stems."""
    seen = set().union(*(paper["concepts"] for paper in papers))
    density = np.bincount([index for index, _ in seen], minlength=len(params.cost))
    # Shrink sparse observations toward equal effort and retain the cost scale.
    breadth = np.sqrt(1 + density)
    factor = np.clip(breadth / breadth.mean(), .75, 1.25)
    return replace(params, cost=params.cost * factor)


def project(x, budget, lower=None, upper=None):
    if budget<0:
        raise ValueError("Negative budget")
    if lower is None and upper is None:
        positive = np.maximum(x,0)
        if positive.sum()<=budget or budget==0:
            return positive if budget else np.zeros_like(x)
        ordered = np.sort(x)[::-1]
        thresholds = (ordered.cumsum()-budget)/np.arange(1,len(x)+1)
        return np.maximum(x-thresholds[ordered>thresholds][-1],0)
    low = np.broadcast_to(0 if lower is None else lower,x.shape)
    high = np.broadcast_to(np.inf if upper is None else upper,x.shape)
    if np.any(low<0) or low.sum()>budget or np.any(high<low):
        raise ValueError("Infeasible box")
    if np.clip(x,low,high).sum()<=budget:
        return np.clip(x,low,high)
    left,right = 0., np.max(x-low)
    for _ in range(55):
        mid = (left+right)/2
        if np.clip(x-mid,low,high).sum()>budget:
            left = mid
        else:
            right = mid
    return np.clip(x-right,low,high)


def bounded_projection(budget, size, bounds, lower=None, upper=None):
    """Clip each disjoint subject sum under a shared budget multiplier."""
    low = np.broadcast_to(0. if lower is None else lower, size).astype(float)
    high = np.broadcast_to(np.inf if upper is None else upper, size).astype(float)
    groups = []
    for ix, lo, hi in bounds:
        if not 0 <= lo <= hi:
            raise ValueError("Invalid hour bounds")
        if len(ix) == 1:
            low[ix] = np.maximum(low[ix], lo)
            high[ix] = np.minimum(high[ix], hi)
        else:
            groups.append((ix, lo, hi))
    if np.any(low < 0) or np.any(low > high):
        raise ValueError("Infeasible leaf bounds")
    minimum = low.sum()
    for ix, lo, hi in groups:
        if low[ix].sum() > hi or high[ix].sum() < lo:
            raise ValueError("Infeasible subject bounds")
        minimum += max(0., lo-low[ix].sum())
    if minimum > budget:
        raise ValueError("Minimum hours exceed budget")

    def projection(x):
        # At a group boundary the shared multiplier cancels out.
        fixed = []
        for ix, lo, hi in groups:
            def at(total):
                return project(x[ix]+total-x[ix].min(), total, low[ix], high[ix])
            fixed.append((ix, lo, hi, at(lo), at(hi) if hi < budget else None))
        def shifted(t):
            y = np.clip(x-t, low, high)
            for ix, lo, hi, floor, cap in fixed:
                total = y[ix].sum()
                if total < lo:
                    y[ix] = floor
                elif total > hi and cap is not None:
                    y[ix] = cap
            return y
        if shifted(0).sum() <= budget:
            return shifted(0)
        left, right = 0., max(0., np.max(x-low))
        for _ in range(55):
            mid = (left+right)/2
            if shifted(mid).sum() > budget:
                left = mid
            else:
                right = mid
        return shifted(right)
    return projection


def cutoffs(nca, flags, rng, base=91., ca_effect=.15, shock_effect=1.5, sigma=1.5):
    return base-ca_effect*(nca-nca.mean())-shock_effect*flags+rng.normal(0,sigma,len(flags))


def solve(draws, cutoff, params, budget, beta=.75, alpha=.1, lower=None, upper=None,
          iterations=130, loss=1., noise=None):
    if not 0<alpha<=1 or not 0<=beta<=1:
        raise ValueError("Invalid tail or risk weight")
    n = np.asarray(draws,float)
    mean = n.mean(0)
    k = max(1,round(len(n)*alpha))
    def feasible(x):
        return project(x,budget,lower,upper)
    if params.bounds:
        feasible = bounded_projection(budget, len(mean), params.bounds, lower, upper)
    h = feasible(np.full(len(mean),budget/len(mean)))
    best = -np.inf
    offset = np.asarray(cutoff) if noise is None else cutoff-noise
    for i in range(iterations):
        p = params.accuracy(h)
        margin = n@((4*p-1)/3)-offset
        tail = np.argpartition(margin,k-1)[:k]
        value = (1-beta)*margin.mean()+beta*margin[tail].mean()
        if value > best:
            best, hours = value,h.copy()
        residual = params.retention*(params.ceiling-params.start)*np.exp(-(params.transfer@h)/params.cost)
        gradient = params.transfer.T@(((1-beta)*mean+beta*n[tail].mean(0))*4/3*residual/params.cost)
        # Linear upper bound from concavity on the unconstrained budget simplex.
        if budget*gradient.max()-h@gradient<.0001:
            break
        h = feasible(h+100*(1+np.cos(np.pi*i/iterations))*gradient)
    scores = n@option_marks(params.accuracy(hours),loss)
    if noise is not None:
        scores += noise
    z = scores-cutoff
    tail = np.partition(z,k-1)[:k]
    return hours,dict(objective=best,score=scores.mean(),margin=z.mean(),var=tail.max(),
                      cvar=tail.mean(),clear=(z>=0).mean())


def execution_plan(draws, cutoff, params, budget, rng, **options):
    standard = rng.standard_normal(len(draws))
    hours = np.zeros(draws.shape[1])
    for _ in range(2):
        noise = standard*np.sqrt(draws@execution_variance(params.accuracy(hours)))
        hours,report = solve(draws,cutoff,params,budget,noise=noise,**options)
    return hours,report


def verify(draws, cutoff, params, budget, beta=.75, alpha=.1):
    import cvxpy as cp
    from scipy.sparse import csr_matrix
    h = cp.Variable(draws.shape[1], nonneg=True)
    marks = cp.Variable(len(params.cost))
    tau = cp.Variable()
    gap = cp.multiply(params.ceiling-params.start,cp.exp(-cp.multiply(1/params.cost,params.transfer@h)))
    limit = cp.multiply(4/3*params.retention,params.ceiling-.25-gap)
    z = csr_matrix(draws)@marks-cutoff
    objective = (1-beta)*cp.sum(z)/len(draws)+beta*(tau-cp.sum(cp.pos(tau-z))/(alpha*len(draws)))
    constraints = [cp.sum(h)<=budget, marks<=limit]
    for ix, lo, hi in params.bounds:
        constraints.append(cp.sum(h[ix]) >= lo)
        if np.isfinite(hi):
            constraints.append(cp.sum(h[ix]) <= hi)
    problem = cp.Problem(cp.Maximize(objective), constraints)
    return problem.solve(solver="CLARABEL")
