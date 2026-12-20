"""Offline joint paper forecasts. All fits use a prefix of complete cycle groups."""
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.stats import nbinom, poisson

from core.appearance import _pool

SLOTS = 150
LEVELS = ("subject", "unit", "subtopic")
VARIANTS = ("all", "decay", "regime")
SUPPORT = np.arange(SLOTS + 1)


def observations(master, records):
    # Stable ID order: the live API sorts on full-history ranks, which would
    # otherwise leak future data into seeded Monte Carlo simulations.
    ids = {l: sorted(r[l + "_id"] for r in master[l]) for l in LEVELS}
    index = {l: {key: i for i, key in enumerate(ids[l])} for l in LEVELS}
    papers = list(master["papers"])
    counts = {l: np.zeros((len(papers), len(ids[l])), dtype=int) for l in LEVELS}
    for paper, _, *labels in records:
        for l, key in zip(LEVELS, labels):
            if key:
                counts[l][papers.index(paper), index[l][key]] += 1
    groups = [[i for i, paper in enumerate(papers) if master["papers"][paper] == cycle]
              for cycle in master["cycles"]]
    if not all(groups) or np.any(counts["subject"].sum(1) > SLOTS):
        raise ValueError("Invalid paper sizes or cycle registry")
    actual = {l: [arr[g] for g in groups] for l, arr in counts.items()}
    return ids, actual


def tree(master, ids):
    edges = defaultdict(list)
    for l, parent in zip(LEVELS, (None, "subject", "unit")):
        for row in sorted(master[l], key=lambda r: r[l + "_id"]):
            key = (parent, row[parent + "_id"]) if parent else None
            edges[key].append((l, row[l + "_id"]))
    for children in edges.values():
        children.sort()
    for level in ("subject", "unit"):
        if any((level, k) not in edges for k in ids[level]):
            raise ValueError("Missing child in syllabus taxonomy")
    return edges


def simulate(edges, ids, history, weights, draws, seed, *, mental_counts=None):
    """Draw posterior Dirichlet splits then conditional multinomial counts.

    Missing labels are explicit terminal children. Fractional counts give
    multiple papers from a cycle the same total weight as one ordinary paper.
    """
    rng = np.random.default_rng(seed)
    observed = {None: SLOTS * sum(weights)}
    for level, keys in ids.items():
        observed.update({(level, k): n for k, n in zip(keys, weights @ history[level])})
    sample = {None: np.full(draws, SLOTS, dtype=np.int16)}
    means = {None: float(SLOTS)}
    for parent, children in edges.items():
        if parent is None and mental_counts is not None:
            # Condition the remaining root split on a separately sampled quota.
            anchor = ("subject", "MENTAL_ABILITY")
            sample[anchor] = rng.choice(mental_counts, size=draws).astype(np.int16)
            means[anchor] = float(np.mean(mental_counts))
            sample[None] = sample[None] - sample[anchor]
            means[None] -= means[anchor]
            observed[None] -= observed[anchor]
            children = [child for child in children if child != anchor]
        values = [observed[c] for c in children]
        if parent is None or parent[0] == "unit":
            residual = observed[parent] - sum(values)
            if residual < -1e-7:
                raise ValueError("Child counts exceed parent")
            values.append(max(0., residual))
        elif not np.isclose(sum(values), observed[parent]):
            raise ValueError("Incomplete subject allocation")
        alpha = np.array(values) + .5
        # Sequential beta-binomial splits avoid constructing a dense
        # draws x topics probability matrix for each parent.
        remaining = sample[parent]
        for j, child in enumerate(children):
            means[child] = means[parent] * alpha[j] / alpha.sum()
            if j == len(alpha) - 1:
                sample[child] = remaining
            else:
                p = rng.beta(alpha[j], alpha[j+1:].sum(), draws)
                sample[child] = rng.binomial(remaining, p).astype(np.int16)
                remaining = remaining - sample[child]
    return ({l: np.column_stack([sample[l, k] for k in keys]) for l, keys in ids.items()},
            {l: np.array([means[l, k] for k in keys]) for l, keys in ids.items()})


def distributions(samples):
    return {l: np.stack([np.bincount(x, minlength=SLOTS+1) / len(x) for x in a.T])
            for l, a in samples.items()}


def regimes_for(rules, master):
    def signature(cycle):
        rows = [rules[p] for p, c in master["papers"].items() if c == cycle]
        if not rows or any(r["total_slots"] != SLOTS for r in rows):
            raise ValueError("A new paper size needs separate evaluation")
        return tuple(sorted({r["marking_regime"] for r in rows}))
    if master["target_exam"]["total_slots"] != SLOTS:
        raise ValueError("Unexpected target size")
    return [signature(c) for c in master["cycles"]] + [(master["target_exam"]["marking_regime"],)]


def variants(edges, ids, history, regimes, draws, seed):
    n = len(regimes) - 1
    weights = [np.ones(n), .5 ** (np.arange(n)[::-1] / 2),
               np.array([1. if r == regimes[-1] else .35 for r in regimes[:-1]])]
    # Common seed keeps identical hypotheses identical.
    models, means = {}, {}
    for name, w in zip(VARIANTS, weights):
        samples, means[name] = simulate(edges, ids, history, w, draws, seed)
        models[name] = distributions(samples)
    return models, means


def mixture_weights(losses):
    """Fit against prior out-of-fold CRPS only. Regularise towards equal weights."""
    equal = np.full(len(VARIANTS), 1 / len(VARIANTS))
    if len(losses) < 2:
        return equal
    gram = np.mean(losses, axis=0)
    result = minimize(lambda w: w @ gram @ w + .01 * np.sum((w - equal)**2),
                      equal, method="SLSQP", bounds=[(0., 1.)] * len(equal),
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                      options={"ftol": 1e-12})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x / result.x.sum()


def loss_matrix(models, actual):
    # Common weights across levels preserve the joint distribution.
    grams = []
    for l in ("unit", "subtopic"):
        cdfs = np.stack([models[k][l].cumsum(1) for k in VARIANTS])
        for paper in actual[l]:
            diff = (cdfs - (SUPPORT >= paper[:, None])).reshape(len(VARIANTS), -1)
            grams.append(diff @ diff.T / len(paper))
    return np.mean(grams, axis=0)


def alternatives(history, presence):
    """Marginal benchmarks only. Never simulate a paper with independent counts."""
    mean = history.mean(0)
    def capped(pmf):
        pmf[:, -1] = np.maximum(0., 1 - pmf[:, :-1].sum(1))
        return pmf / pmf.sum(1, keepdims=True)
    def pois(rate):
        return capped(poisson.pmf(SUPPORT, rate[:, None]))
    # Gamma-Poisson posterior with one pseudo-cycle at the level-wide mean.
    shape = history.sum(0) + max(.01, mean.mean())
    rate = len(history) + 1
    nb = capped(nbinom.pmf(SUPPORT, shape[:, None], rate / (rate + 1)))
    hits = presence.sum(0)
    hurdle = pois(np.maximum(0., (history.sum(0) - hits + 1) / (hits + 1)))
    p = _pool(hits, history.sum(0), len(history))
    hurdle[:, 1:] = p[:, None] * hurdle[:, :-1]
    hurdle[:, 0] = 1 - p
    hurdle = capped(hurdle)
    return {"uniform": pois(np.full_like(mean, mean.mean())), "mean": pois(mean),
            "last": pois(history[-1]), "last3": pois(history[-3:].mean(0)),
            "negative_binomial": nb, "hurdle": hurdle}
