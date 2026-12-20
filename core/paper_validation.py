"""Rolling paper-level scoring and prospective forecast summaries."""
from base64 import b64encode

import numpy as np


from core.appearance import calibrated_path
from core.bpsc_pooling import predict
from core.bpsc_distribution import alternatives as calibrated_distributions
from core.paper_model import (
    LEVELS, SUPPORT, VARIANTS, alternatives, loss_matrix, mixture_weights,
    observations, regimes_for, simulate, tree, variants,
)

BUDGETS = (5, 10, 20, 30, 50)


def membership(mu, budget=10):
    mu = mu.round(9)
    k = min(len(mu), budget)
    boundary = np.sort(mu)[-k]
    weights = (mu > boundary).astype(float)
    ties = mu == boundary
    weights[ties] = (k - weights.sum()) / ties.sum()
    return weights


def diagnostics(folds, forecasts, level):
    # Paired cycle deltas avoid treating correlated topics as independent trials.
    result = {}
    for b in BUDGETS:
        if b > len(forecasts[0][0]):
            continue
        key = f"top{b}"
        delta = [f[level]["blend"][key] - f[level]["mean"][key] for f in folds]
        sets = [membership(mean, b) for mean, _, _ in forecasts]
        stability = [np.minimum(a, b).sum()/np.maximum(a, b).sum() for a, b in zip(sets, sets[1:])]
        result[key] = dict(delta=delta, wins=sum(d > 1e-8 for d in delta),
                           mean_delta=float(np.mean(delta)), worst=float(min(delta)),
                           jaccard=float(np.mean(stability)) if stability else None)
    p = np.stack([p for _, p, _ in forecasts])
    y = np.stack([y for _, _, y in forecasts])
    bins = np.minimum(4, (p*5).astype(int))
    result["ece"] = float(sum(abs((p-y)[bins == b].sum()) for b in range(5))/p.size)
    result["paired"] = {}
    for metric in ("mae", "crps", "brier", "log_loss"):
        deltas = np.array([f[level]["blend"][metric]-f[level]["panel"][metric] for f in folds])
        result["paired"][metric] = dict(delta=deltas.tolist(), wins=int((deltas < 0).sum()),
                                         mean=float(deltas.mean()), worst=float(deltas.max()))
    return result


def ranking(scores, papers):
    """Expected gain under uniform tie breaking, including at the cutoff."""
    order = np.argsort(-scores)
    _, inverse, size = np.unique(scores, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    k = min(10, len(scores))
    discount = 1 / np.log2(np.arange(k) + 2)
    rows = []
    for y in papers:
        gain = (np.bincount(inverse, weights=y) / size)[inverse][order].cumsum()
        best = np.sort(y)[::-1].cumsum()
        dcg = np.diff(gain[:k], prepend=0) @ discount
        ideal = np.diff(best[:k], prepend=0) @ discount
        row = dict(ndcg10=float(dcg / ideal if ideal else 1.),
                   regret10=float(best[k-1] - gain[k-1]),
                   recall10=float(gain[k-1] / max(1, y.sum())))
        for b in BUDGETS:
            if b <= len(y):
                row[f"top{b}"] = float(gain[b-1])
        rows.append(row)
    return average(rows)


def average(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def quantile(cdf, p):
    return (cdf < p).sum(1).clip(max=len(SUPPORT)-1)


def score(pmf, papers, exact=None):
    cdf = pmf.cumsum(1)
    mean = (pmf @ SUPPORT if exact is None else exact).round(9)
    p = 1 - pmf[:, 0]
    y = papers > 0
    q = p.clip(1e-12, 1-1e-12)
    metrics = ranking(mean, papers)
    metrics.update(mae=float(np.abs(papers - mean).mean()),
                   brier=float(((y - p)**2).mean()),
                   log_loss=float(-np.where(y, np.log(q), np.log1p(-q)).mean()),
                   crps=float(np.mean(np.sum((cdf - (SUPPORT >= papers[..., None]))**2, axis=-1))))
    for width in (50, 80, 95):
        a = (1 - width/100)/2
        lo, hi = quantile(cdf, a), quantile(cdf, 1-a)
        metrics[f"coverage{width}"] = float(((papers >= lo) & (papers <= hi)).mean())
        metrics[f"width{width}"] = float((hi-lo).mean())
    return metrics


def summary(pmf, keys, exact):
    cdf = pmf.cumsum(1)
    mu = pmf @ SUPPORT
    var = pmf @ SUPPORT**2 - mu**2
    rows = {}
    for i, key in enumerate(keys):
        rows[key] = dict(expected=float(exact[i]), variance=float(max(0, var[i])),
                         median=int(quantile(cdf[i:i+1], .5)[0]),
                         zero=float(pmf[i, 0]), three_plus=float(pmf[i, 3:].sum()),
                         intervals={str(w): [int(quantile(cdf[i:i+1], p)[0])
                                             for p in ((100-w)/200, (100+w)/200)]
                                    for w in (50, 80, 95)})
    return rows


def select_static_rank(folds):
    """Only completed origins may choose the next ranking. Prefer mean on ties."""
    if len(folds) < 2:
        return "mean"
    def capture(name):
        return sum(f["static"][name][key] for f in folds for key in ("top30", "top50"))
    return max(("mean", "trend_only", "reconciled", "log", "blend"), key=capture)


def evaluate(master, records, rules, draws=50000, seed=7291):
    ids, actual = observations(master, records)
    edges = tree(master, ids)
    regimes = regimes_for(rules, master)
    units = {row["subtopic_id"]: row["unit_id"] for row in master["subtopic"]}
    parents = [ids["unit"].index(units[k]) for k in ids["subtopic"]]
    data = {l: (np.stack([(a > 0).mean(0) for a in arr]),
                np.stack([a.mean(0) for a in arr])) for l, arr in actual.items()}
    cycles = master["cycles"]
    binary = calibrated_path({l: data[l] for l in ("unit", "subtopic")},
                             list(range(len(cycles))), parents)
    static_ids = {r["subtopic_id"] for r in master["subtopic"] if r["subject_id"] != "CURRENT_AFFAIRS"}
    static = np.array([key in static_ids for key in ids["subtopic"]])
    losses, folds = [], []
    out_of_fold = {l: [] for l in LEVELS}
    for t in range(1, len(cycles)+1):
        hist = {l: data[l][1][:t] for l in LEVELS}
        past = {l: actual[l][:t] for l in LEVELS}
        fitted = predict(ids, edges, past)
        fitted.update(calibrated_distributions(fitted["panel"], binary[t-1], parents, ids, edges, past))
        forecasts = fitted["blend"]
        models, means = variants(edges, ids, hist, regimes[:t+1], draws, seed+t)
        w = mixture_weights(losses)
        stacked = {l: sum(weight * models[k][l] for k, weight in zip(VARIANTS, w))
                   for l in LEVELS}
        weights = dict(zip(VARIANTS, w.tolist()))
        means["stack"] = {l: sum(weights[k] * means[k][l] for k in VARIANTS) for l in LEVELS}
        if t == len(cycles):
            # One vote per cycle, including two half-weight papers in the 70th.
            index = ids["subject"].index("MENTAL_ABILITY")
            copies = np.lcm.reduce([len(p) for p in past["subject"]])
            quota = np.concatenate([np.repeat(p[:, index], copies // len(p)) for p in past["subject"]])
            sampled, _ = simulate(edges, ids, hist, np.ones(t), draws, seed+t, mental_counts=quota)
            # Bytes per topic share a draw index, preserving paper-level dependence.
            scenarios = {l: {key: b64encode(col[:1024].astype("uint8")).decode("ascii")
                             for key, col in zip(ids[l], sampled[l].T)} for l in ("unit", "subtopic")}
            break
        test = {l: arr[t] for l, arr in actual.items()}
        legacy = binary[t-1]
        fold = dict(cycle=cycles[t], trained_on=cycles[:t], weights=weights)
        for l in LEVELS:
            out_of_fold[l].append((forecasts[l] @ SUPPORT, 1-forecasts[l][:, 0], (test[l] > 0).mean(0)))
            candidates = alternatives(hist[l], data[l][0][:t])
            candidates.update({k: model[l] for k, model in models.items()})
            candidates["stack"] = stacked[l]
            candidates.update({k: v[l] for k, v in fitted.items()})
            fold[l] = {k: score(pmf, test[l], means.get(k, {}).get(l)) for k, pmf in candidates.items()}
            if l in legacy:
                fold[l]["appearance"] = ranking(legacy[l]["calibrated"], test[l])
            if l == "subtopic":
                # Compare the deployable static syllabus on identical held-out papers.
                fold["static"] = {}
                for name in ("mean", "reconciled", "trend_only", "log", "blend"):
                    scores = (candidates[name] @ SUPPORT).round(9)
                    fold["static"][name] = ranking(scores[static], test["subtopic"][:, static])
        fold["static_choice"] = select_static_rank(folds)
        fold["static"]["rolling"] = fold["static"][fold["static_choice"]]
        folds.append(fold)
        losses.append(loss_matrix(models, test))
    if not folds:
        raise ValueError("At least two completed cycles required")
    metrics = {l: {k: average([f[l][k] for f in folds]) for k in folds[0][l]} for l in LEVELS}
    metrics["static"] = {k: average([f["static"][k] for f in folds]) for k in folds[0]["static"]}
    forecast = {l: summary(forecasts[l], ids[l], forecasts[l] @ SUPPORT) for l in LEVELS}
    for l in LEVELS:
        for key, previous in zip(ids[l], means["stack"][l]):
            forecast[l][key]["previous"] = float(previous)
        for key, robust in zip(ids[l], fitted["log"][l] @ SUPPORT):
            forecast[l][key]["robust"] = float(robust)
        for key, trend in zip(ids[l], fitted["trend_only"][l] @ SUPPORT):
            forecast[l][key]["trend"] = float(trend)
        for key, pooled in zip(ids[l], fitted["reconciled"][l] @ SUPPORT):
            forecast[l][key]["pooled"] = float(pooled)
    return dict(model="blend", static_choice=select_static_rank(folds),
                static_ids=sorted(static_ids), scenarios=scenarios, draws_per_variant=draws, seed=seed, weights=weights, folds=folds,
                diagnostics={l: diagnostics(folds, out_of_fold[l], l) for l in LEVELS},
                metrics=metrics, forecast=forecast)
