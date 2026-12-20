"""Next-paper presence forecasts from audited, cycle-balanced PYQ counts."""
import numpy as np
from scipy.special import betaln, gammaln, softmax
from core.bpsc_occurrence import calibrate


def _pool(hits, totals, n):
    """Integrate shared hyperparameters on fixed grids with uniform grid mass."""
    # Each item has its own rate. Marginal likelihood pools across the level.
    mu, strength = np.meshgrid(np.arange(1, 20) / 20, [.25, .5, 1, 2, 4, 8, 16])
    a = (mu * strength).reshape(-1, 1)
    b = ((1 - mu) * strength).reshape(-1, 1)
    ll = betaln(a + hits, b + n - hits) - betaln(a, b)
    binary = softmax(ll.sum(axis=1)) @ ((a + hits) / (a + b + n))

    # Gamma(shape, rate) prior on Poisson intensity. Omit data-only constants.
    mean, shape = np.meshgrid(np.geomspace(.05, 20, 31), [.25, .5, 1, 2, 4, 8, 16])
    a = shape.reshape(-1, 1)
    b = (shape / mean).reshape(-1, 1)
    ll = gammaln(a + totals) - gammaln(a) + a * np.log(b) - (a + totals) * np.log(b + n)
    positive = -np.expm1(-(a + totals) * np.log1p(1 / (b + n)))
    count = softmax(ll.sum(axis=1)) @ positive
    return (binary + count) / 2


def _fit(data, train, parents):
    result = {}
    for level, (presence, counts) in data.items():
        hits = presence[train].sum(axis=0)
        total = counts[train].sum(axis=0)
        p = _pool(hits, total, len(train))
        if level == "subtopic":
            p = np.minimum(p, result["unit"]["pooled"][parents])
        result[level] = {
            "pooled": np.round(p, 12),
            "base_rate": np.full_like(hits, hits.mean() / len(train)),
            "frequency": hits / len(train),
            "jeffreys": (hits + .5) / (len(train) + 1),
            "poisson": -np.expm1(-total / len(train)),
        }
    return result


def _score(p, y, counts, budget):
    # y is the fraction of papers with a hit. Average losses over papers,
    # including the within-cycle variance when the two 70th papers disagree.
    loss = y * (1 - p)**2 + (1 - y) * p**2
    q = np.clip(p, 1e-12, 1 - 1e-12)
    boundary = np.sort(p)[-budget]
    tied = p == boundary
    weights = (p > boundary).astype(float)
    weights[tied] = (budget - weights.sum()) / tied.sum()
    return dict(brier=float(loss.mean()),
                log_loss=float(-(y * np.log(q) + (1-y) * np.log1p(-q)).mean()),
                top_hits=float(weights @ y), top_questions=float(weights @ counts))


def calibrated_path(data, train, parents):
    """Each origin can use only the forecast errors already observed."""
    past = {level: [] for level in data}
    path = []
    for t in range(1, len(train)+1):
        fit = _fit(data, train[:t], parents)
        for level, models in fit.items():
            p, features, _ = calibrate(models["pooled"], models["base_rate"], past[level])
            if level == "subtopic":
                p = np.minimum(p, fit["unit"]["calibrated"][parents])
            models["calibrated"] = p.round(12)
            if t < len(train):
                past[level].append((*features, data[level][0][train[t]]))
        path.append(fit)
    return path


def forecast(master, papers):
    """Fit all scopes jointly before subject filtering. Keep only earlier cycles per fold."""
    cycles = master["cycles"]
    groups = [[p for p, g in master["papers"].items() if g == c] for c in cycles]
    data = {}
    for level in ("unit", "subtopic"):
        keys = [(level, r[level + "_id"]) for r in master[level]]
        arrays = [np.array([[papers[p].get(k, 0) for k in keys] for p in group])
                  for group in groups]
        data[level] = (np.array([(a > 0).mean(axis=0) for a in arrays]),
                       np.array([a.mean(axis=0) for a in arrays]))
    lookup = {r["unit_id"]: i for i, r in enumerate(master["unit"])}
    parents = [lookup[r["unit_id"]] for r in master["subtopic"]]
    train = list(range(len(groups)))
    path = calibrated_path(data, train, parents)
    final = path[-1]
    reduced = [calibrated_path(data, train[:i] + train[i+1:], parents)[-1]
               for i in train if len(train) > 1]
    report = {}
    for level, (presence, counts) in data.items():
        p = final[level]["calibrated"]
        sensitivity = np.stack([f[level]["calibrated"] for f in reduced] or [p])
        for i, item in enumerate(master[level]):
            item.update(probability=float(p[i]), hit_history=presence[:, i].tolist(),
                        omit_low=float(sensitivity[:, i].min()), omit_high=float(sensitivity[:, i].max()))
        report[level] = dict(budget=min(10, len(p)), folds=[])
    held_out = {level: [] for level in data}
    for t in train[1:]:
        predictions = path[t-1]
        for level, models in predictions.items():
            y, counts = data[level]
            held_out[level].append(models["calibrated"])
            stats = report[level]
            stats["folds"].append(dict(cycle=cycles[t], scores={
                name: _score(p, y[t], counts[t], stats["budget"]) for name, p in models.items()
            }))
    for level, stats in report.items():
        folds = stats["folds"]
        stats["calibration"] = []
        if folds:
            predicted = np.stack(held_out[level])
            observed = data[level][0][1:]
            for bucket in range(5):
                mask = (predicted * 5).astype(int) == bucket
                if mask.any():
                    stats["calibration"].append(dict(
                        start=bucket * 20, samples=int(mask.sum()),
                        predicted=float(predicted[mask].mean()),
                        observed=float(observed[mask].mean())))
        stats["average"] = {
            name: {metric: sum(f["scores"][name][metric] for f in folds) / len(folds)
                   for metric in values}
            for name, values in folds[0]["scores"].items()
        } if folds else {}
    return report
