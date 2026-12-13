"""Compare fixed-size topic lists without fitting to the held-out paper."""
from collections import Counter
from fractions import Fraction
from itertools import groupby
from statistics import median

from core.priorities import coverage, ranks

MEAN = "Historical mean"
LAST = "Previous cycle"
LINEAR = "Linear recency"
MEDIAN = "Median"
FLAT = "Equal priority"
METHODS = (MEAN, LAST, LINEAR, MEDIAN, FLAT)


def scores(history, method):
    if not history or any(not values for values in history.values()):
        raise ValueError("At least one earlier cycle is required")
    if method == MEAN:
        return {k: sum(v) / len(v) for k, v in history.items()}
    if method == LAST:
        return {k: v[-1] for k, v in history.items()}
    if method == MEDIAN:
        return {k: median(v) for k, v in history.items()}
    if method == LINEAR:
        return {k: sum(i*x for i, x in enumerate(v, 1)) / (len(v)*(len(v)+1)//2)
                for k, v in history.items()}
    if method == FLAT:
        return dict.fromkeys(history, 0)
    raise ValueError(method)


def cutoff(pred, budget):
    if not 1 <= budget <= len(pred):
        raise ValueError("Budget outside the available topics")
    order = sorted(pred, key=lambda key: (-pred[key], key))
    threshold = pred[order[budget-1]]
    locked = [key for key in order if pred[key] > threshold]
    tied = [key for key in order if pred[key] == threshold]
    if len(locked) + len(tied) == budget:
        return locked + tied, []
    return locked, tied


def evaluate(pred, actual, budget):
    fixed, tied = cutoff(pred, budget)
    guaranteed = sum(actual[k] for k in fixed)
    alternatives = sorted(actual[k] for k in tied)
    slots = budget - len(fixed)
    return dict(covered=coverage(pred, actual, budget),
                tie_low=float(guaranteed + sum(alternatives[:slots])),
                tie_high=float(guaranteed + sum(alternatives[len(tied)-slots:])))


def budget_curve(pred, actual):
    """All cutoff sizes in one pass, assigning shared credit within ties."""
    running = Fraction()
    for _, keys in groupby(sorted(pred, key=pred.get, reverse=True), key=pred.get):
        group = list(keys)
        increment = sum((actual[k] for k in group), Fraction()) / len(group)
        for _ in group:
            running += increment
            yield float(running)


def plan(master, level, budget=None, subject=None):
    """Use the complete chosen scope in each fold, including unseen registry items."""
    if level not in ("unit", "subtopic"):
        raise ValueError(level)
    items = {r[level+"_id"]: r for r in master[level]
             if subject is None or r["subject_id"] == subject}
    sizes = Counter(row["subject_id"] for row in items.values())
    default = sum((n+2)//3 for n in sizes.values())
    if budget is None:
        budget = default
    cycles = master["cycles"]
    if not items or any(len(r["counts"]) != len(cycles) for r in items.values()):
        raise ValueError("Missing history or inconsistent cycle counts")
    full = {k: tuple(map(Fraction, r["counts"])) for k, r in items.items()}
    pred = scores(full, MEAN)
    fixed, tied = cutoff(pred, budget)
    rank = ranks(pred)
    last_rank = ranks(scores(full, LAST))
    folds = []
    curves = {method: Counter() for method in METHODS}
    for t, cycle in enumerate(cycles[1:], 1):
        prior = {k: v[:t] for k, v in full.items()}
        actual = {k: v[t] for k, v in full.items()}
        common = dict(cycle=cycle, level=level, subject=subject or "All", budget=budget,
                      available=float(sum(actual.values())),
                      unseen=float(sum(actual[k] for k, v in prior.items() if not any(v))))
        for method in METHODS:
            ranking = scores(prior, method)
            folds.append(dict(**common, method=method, **evaluate(ranking, actual, budget)))
            for size, value in enumerate(budget_curve(ranking, actual), 1):
                curves[method][size] += value
        if budget == default and len(sizes) > 1:
            by_subject = []
            for sid, n in sizes.items():
                subset = {k: v for k, v in prior.items() if items[k]["subject_id"] == sid}
                by_subject.append(evaluate(scores(subset, MEAN), actual, (n+2)//3))
            folds.append(dict(**common, method="Top third per subject",
                              **{k: sum(r[k] for r in by_subject) for k in by_subject[0]}))

    # Count certain/possible inclusion when dropping a whole cycle, including cutoff ties.
    certain, possible = Counter(), Counter()
    if len(cycles) > 1:
        for t in range(len(cycles)):
            reduced = {k: v[:t]+v[t+1:] for k, v in full.items()}
            inside, boundary = cutoff(scores(reduced, MEAN), budget)
            certain.update(inside)
            possible.update(inside + boundary)
    rows = []
    for k in sorted(items, key=lambda k: (rank[k], k)):
        r = items[k]
        rows.append(dict(id=k, name=r[level+"_name"], subject=r["subject_id"], rank=rank[k], last_rank=last_rank[k],
                         status="Included" if k in fixed else "Tied" if k in tied else "Outside",
                         mean=float(pred[k]), seen=r["appearances"], latest=r["counts"][-1],
                         certain=certain[k], possible=possible[k]))
    curve = [{"Topics": size, **{m: curves[m][size] / (len(cycles)-1) for m in METHODS}}
             for size in range(1, len(items)+1)] if len(cycles)>1 else []
    return dict(rows=rows, folds=folds, fixed=fixed, tied=tied, budget=budget,
                default=default, curve=curve)
