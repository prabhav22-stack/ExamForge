"""BPSC goal planning. Keep response evidence, study assumptions and paper mix separate."""
from __future__ import annotations

import base64
import heapq
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.special import betaincinv

SLOTS = 150
TARGETS = (100, 110)
MOCKS = {"FULL_150_MOCK", "FULL_MOCK", "RECONSTRUCTED_MOCK"}
OUTCOMES = ("CORRECT", "WRONG", "SKIPPED_E", "BLANK_PENALTY")
POINTS = np.array([1., -1/3, 0., -1/3])
PRIOR = np.full(4, .5)
POOL = 24.
HALF_LIFE = 45.
BLOCK = .5


def required_correct(target, attempts):
    """With every other row explicitly skipped, 4C - attempted >= 3T."""
    return (3*target + attempts + 3)//4


def allocate(potential, cost, hours, *, start=0., goals=()):
    """Exact discrete optimum for equal-duration blocks and diminishing independent gains."""
    potential, cost = map(lambda x: np.asarray(x, dtype=float), (potential, cost))
    if (potential.shape != cost.shape or potential.ndim != 1 or not np.isfinite(potential).all()
            or not np.isfinite(cost).all() or np.any(cost <= 0) or np.any(potential < 0)
            or not 0 <= hours <= 5000 or hours % BLOCK):
        raise ValueError("Invalid study budget, potential or costs")
    decay = np.exp(-BLOCK / cost)
    queue = [(-v, i) for i, v in enumerate(potential * (1 - decay)) if v > 0]
    heapq.heapify(queue)
    reached = {t: (0. if start >= t else None) for t in goals}
    possible = {t for t in goals if start < t < start + potential.sum()}
    amounts = np.zeros_like(cost)
    value = float(start)
    blocks = int(hours / BLOCK)
    for step in range(1, int(5000 / BLOCK) + 1):
        if not queue or (step > blocks and not possible):
            break
        neg, i = heapq.heappop(queue)
        value -= neg
        if step <= blocks:
            amounts[i] += BLOCK
        for t in list(possible):
            if value + 1e-10 >= t:
                reached[t] = step * BLOCK
                possible.remove(t)
        heapq.heappush(queue, (neg * decay[i], i))
    return amounts, reached


@dataclass
class Evidence:
    counts: np.ndarray
    personal: bool
    pooled: bool
    summary: dict

    def probabilities(self):
        if not self.personal:
            return self.counts.copy()
        common = self.counts.sum(0) + PRIOR
        common /= common.sum()
        if self.pooled:
            return np.tile(common, (len(self.counts), 1))
        probs = (self.counts + POOL * common) / (self.counts.sum(1)[:, None] + POOL)
        probs[-1] = common
        return probs


def _loss(probs, sample):
    n = sample.sum()
    ll = -(sample * np.log(probs)).sum()/n
    brier = (sample * (1 - 2*probs + (probs**2).sum(1)[:, None])).sum()/n
    return [float(ll), float(brier)]


def evidence(attempts, sessions, units, labels, correct=75, skips=0):
    """Rolling-origin comparison on fresh mock items, in submission order."""
    if min(correct, skips) < 0 or correct + skips > SLOTS:
        raise ValueError("Correct answers and skips must fit a 150-question mock.")
    counts = np.zeros((len(units)+1, 4))
    index = {u:i for i,u in enumerate(units)}
    checks, history = [], []
    last = None
    tags = {}
    repeats = 0
    if not attempts.empty and not sessions.empty:
        rows = attempts.copy()
        rows["stamp"] = pd.to_datetime(rows.created_at, errors="coerce", utc=True, format="mixed")
        rows = rows.dropna(subset=["stamp", "question_id"]).sort_values("stamp", kind="stable")
        rows["fresh"] = ~rows.question_id.duplicated()
        grouped = {k:g for k,g in rows.groupby("session_id")}
        tests = sessions[sessions["mode"].isin(MOCKS) & ~sessions.exclude_from_score_pace].copy()
        tests["stamp"] = pd.to_datetime(tests.completed_at, errors="coerce", utc=True, format="mixed")
        for test in tests.dropna(subset=["stamp"]).sort_values("stamp").itertuples():
            items = grouped.get(test.session_id)
            if (items is None or len(items) != SLOTS or items.question_id.nunique() != SLOTS
                    or not items.outcome.isin(OUTCOMES).all()):
                continue
            fresh = items[items.fresh]
            repeats += SLOTS - len(fresh)
            # Avoid treating a handful of unfamiliar items as a new full-paper measurement.
            if len(fresh) < 75:
                continue
            sample = np.zeros_like(counts)
            for r in fresh.itertuples():
                unit = index.get(labels.get(r.question_id, r.unit_id), len(units))
                outcome = OUTCOMES.index(r.outcome)
                sample[unit, outcome] += 1
                if r.confidence_tag in ("SURE", "GUESS", "FIFTY_FIFTY") and outcome < 2:
                    tags.setdefault(r.confidence_tag, [0, 0])[outcome] += 1
            if last is not None:
                counts *= 2 ** (-(test.stamp - last).total_seconds() / (86400 * HALF_LIFE))
                checks.append([_loss(Evidence(counts, True, pool, {}).probabilities(), sample)
                               for pool in (True, False)])
            counts += sample
            last = test.stamp
            history.append(dict(date=str(last.date()), fresh=len(fresh),
                                full={key: int(items.outcome.eq(key).sum()) for key in OUTCOMES},
                                score=float(sample.sum(0) @ POINTS * SLOTS / len(fresh)),
                                blanks=int(sample[:, 3].sum())))
    loss = np.mean(checks, axis=0) if checks else None
    # Pool until two forward comparisons favor local estimates on both criteria.
    use_local = len(checks) >= 2 and bool(np.all(loss[1] < loss[0]))
    # Descriptive confidence calibration. A correct answer earns 1 and an error
    # costs one third, so an attempt breaks even at p=1/4.
    calibration = []
    for tag, (right, wrong) in tags.items():
        low, high = betaincinv(right+.5, wrong+.5, [.05, .95])
        calibration.append(dict(tag=tag, right=right, wrong=wrong, low=float(low), high=float(high),
                                net=float(right-wrong/3)))
    summary = dict(mocks=len(history), fresh=sum(h["fresh"] for h in history), repeats=repeats,
                   last=history[-1] if history else None, checks=len(checks),
                   loss=loss.tolist() if checks else None, calibration=calibration)
    if not history:
        counts[:] = np.array([correct, SLOTS-correct-skips, skips, 0]) / SLOTS
    return Evidence(counts, bool(history), not use_local, summary)


def scenario_matrix(report, level, ids):
    return np.column_stack([np.frombuffer(base64.b64decode(report["scenarios"][level][key]),
                                         dtype=np.uint8) for key in ids]).astype(int)


def _simulate(papers, fit, conversion=None, seed=72110):
    """Paired predictive draws on the exact third-mark lattice, with conditional parameter draws."""
    rng = np.random.default_rng(seed)
    n = np.tile(papers, (8, 1))
    if fit.personal:
        global_draw = rng.dirichlet(fit.counts.sum(0)+PRIOR, len(n))
        p = np.broadcast_to(global_draw[:, None, :], (*n.shape, 4))
        if not fit.pooled:
            # Propagate common uncertainty and shrink unit estimates to the common draw.
            varying = np.flatnonzero(fit.counts[:-1].sum(1))
            p = p.copy()
            local = rng.gamma(fit.counts[varying] + POOL * global_draw[:, None, :])
            p[:, varying] = local / local.sum(2, keepdims=True)
        good, skip = p[:, :, 0], p[:, :, 2]
    else:
        good, skip = fit.counts[:, 0], fit.counts[:, 2]
    correct = rng.binomial(n, good)
    miss = n - correct
    conditional = np.divide(skip, 1-good, out=np.zeros_like(skip), where=good < 1)
    skipped = rng.binomial(miss, np.clip(conditional, 0, 1))
    wrong = miss - skipped
    before = (3*correct - wrong).sum(1)

    def summary(points):
        return {"central80": (np.quantile(points, [.1, .9], method="inverted_cdf")/3).tolist(),
                "chance": {str(t): float(np.mean(points >= 3*t)) for t in TARGETS},
                "draws": len(n)}
    if conversion is None:
        return summary(before)
    # Draw corrections only among misses, preserving correlation with the starting paper.
    after = before + (4*rng.binomial(wrong, conversion) + 3*rng.binomial(skipped, conversion)).sum(1)
    return summary(before), summary(after)


def _papers(report, ids):
    raw = scenario_matrix(report, "unit", ids)
    papers = np.column_stack((raw, SLOTS - raw.sum(1)))
    if np.any(papers < 0):
        raise ValueError("Forecast exceeds 150 questions")
    return papers


def minimum_units(units, counts, accuracy, target):
    """Smallest set spanning all subjects. Maximize the minimum hit probability
    at that size, then maximize expected marks under that probability floor."""
    from scipy.special import bdtrc
    volume = counts.mean(0)
    chance = [u["probability"] for u in units]
    subjects = {u["subject_id"] for u in units}
    rate = (4*accuracy-1)/3
    order = sorted(range(len(units)), key=lambda i: (-volume[i], -chance[i], units[i]["unit_id"]))

    def best(floor):
        eligible = [i for i in order if chance[i] >= floor]
        leaders = {}
        for i in eligible:
            leaders.setdefault(units[i]["subject_id"], i)
        if set(leaders) != subjects:
            return []
        return list(leaders.values()) + [i for i in eligible if i not in leaders.values()]

    ranked = best(0)
    size = next((k for k in range(len(subjects), len(units)+1)
                 if volume[ranked[:k]].sum()*rate >= target), len(units))
    selected = ranked[:size]
    for floor in sorted(set(chance), reverse=True):
        trial = best(floor)[:size]
        if len(trial) == size and volume[trial].sum()*rate >= target:
            selected = trial
            break
    chosen = sorted(selected, key=order.index)
    def stats(indices):
        n = counts[:, indices].sum(1).astype(int)
        needed = (3*target+n+3)//4
        q = float(n.mean())
        feasible = needed <= n
        hits = np.zeros(len(n))
        hits[feasible] = bdtrc(needed[feasible]-1, n[feasible], accuracy)
        return dict(questions=q, marks=rate*q, chance=float(hits.mean()))
    result = stats(chosen)
    extra = []
    for i in order:
        if result["chance"] >= .8 or i in chosen:
            continue
        extra.append(i)
        result = stats(chosen+extra)
    return dict(**stats(chosen), selected=chosen, extra=extra, buffered=result,
                floor=min(chance[i] for i in chosen), target=target)


def readiness(master, attempts, sessions, labels, accuracy=90):
    """Estimate present performance only. No hours, study costs or learning curve."""
    units = sorted(master["unit"], key=lambda r: r["unit_id"])
    ids = [r["unit_id"] for r in units]
    fit = evidence(attempts, sessions, ids, labels)
    result = dict(evidence=fit.summary, pooled=fit.pooled, estimate=None, focus=[], plans=[], units=[])
    if not master.get("paper_model"):
        return result
    papers = _papers(master["paper_model"], ids)
    names = {r["subject_id"]: r["subject_name"] for r in master["subject"]}
    result["units"] = [dict(id=u["unit_id"], name=u["unit_name"], subject=u["subject_id"],
                            group=names[u["subject_id"]], probability=u["probability"],
                            volume=float(papers[:,i].mean())) for i,u in enumerate(units)]
    result["plans"] = [minimum_units(units, papers[:, :-1], accuracy/100, t) for t in TARGETS]
    if units and all(u.get("counts") for u in units):
        from .score_risk import stress_test
        past = np.array([u["counts"] for u in units]).T
        for plan in result["plans"]:
            plan["risk"] = stress_test(plan, papers[:, :-1], past, accuracy/100)
    if master.get("unit_rolls"):
        from .coverage import coverage_plan
        from .compact import compact_plan
        training = [np.array([[master["unit_rolls"][p].get(uid, 0) for uid in ids]
                              for p, c in master["papers"].items() if c == cycle])
                    for cycle in master["cycles"]]
        for plan in result["plans"]:
            plan["lean"] = compact_plan(master["cycles"], training,
                [u["subject_id"] for u in units], accuracy/100, plan["target"], fit)
            plan["coverage"] = coverage_plan(master["cycles"], training,
                [u["subject_id"] for u in units], accuracy/100, plan["target"], papers[:, :-1])
    if not fit.personal:
        return result
    volume = papers.mean(0)
    probabilities = fit.probabilities()
    points = probabilities @ POINTS
    result["estimate"] = {**_simulate(papers, fit), "mean": float(volume @ points)}
    # These are current expected losses vs a perfect paper, never an estimate of gains.
    for i, unit in enumerate(units):
        result["focus"].append(dict(id=ids[i], name=unit["unit_name"], subject=unit["subject_id"],
                                    volume=float(volume[i]), accuracy=float(probabilities[i, 0]),
                                    loss=float(volume[i] * (1 - points[i]))))
    result["focus"].sort(key=lambda r: -r["loss"])
    result["unknown_loss"] = float(volume[-1] * (1 - points[-1]))
    return result


def study_calendar(rows, today, days):
    """Distribute each topic's fixed block count across the whole available period.

    Sort virtual midpoints, then assign balanced daily quotas. This is a spacing
    heuristic, with no additional credit in the forecast.
    """
    if not days:
        return []
    slots = []
    for rank, row in enumerate(rows):
        blocks = int(row["hours"]/BLOCK)
        slots.extend(((j+.5)/blocks, rank, j) for j in range(blocks))
    calendar = []
    for i, (_, rank, repeat) in enumerate(sorted(slots)):
        day = (i*days)//len(slots)
        stamp = (today + timedelta(days=day)).isoformat()
        if not calendar or calendar[-1]["date"] != stamp:
            calendar.append({"date": stamp, "blocks": []})
        calendar[-1]["blocks"].append(dict(id=rows[rank]["id"], review=repeat > 0))
    return calendar


def build_plan(master, config, attempts, sessions, labels, hours, *, correct=75, skips=0,
               include_mocks=True, exam_date=None, today=None):
    report = master["paper_model"]
    units = sorted(master["unit"], key=lambda r: r["unit_id"])
    leaves = sorted(master["subtopic"], key=lambda r: r["subtopic_id"])
    ids = [r["unit_id"] for r in units]
    parent = np.array([ids.index(r["unit_id"]) for r in leaves])
    papers = _papers(report, ids)
    leaf_counts = scenario_matrix(report, "subtopic", [r["subtopic_id"] for r in leaves])
    if any(np.any(leaf_counts[:, parent == u].sum(1) > papers[:, u])
                                 for u in range(len(ids))):
        raise ValueError("Invalid scenario hierarchy")
    # Only leaf-mapped questions earn modeled gains. Unit residuals keep baseline skill.
    weight = leaf_counts.mean(0)
    volume = papers.mean(0)
    actual = evidence(attempts, sessions, ids, labels, correct, skips)
    fit = actual if include_mocks else evidence(pd.DataFrame(), pd.DataFrame(), ids, {}, correct, skips)
    probabilities = fit.probabilities()
    net = probabilities @ POINTS
    start = float(volume @ net)
    costs, ceilings = [], []
    for leaf in leaves:
        assumptions = config["defaults"].copy()
        for level in ("subject", "unit", "subtopic"):
            assumptions.update(config.get(level+"s", {}).get(leaf[level+"_id"], {}))
        costs.append(assumptions["cost"])
        ceilings.append(assumptions["ceiling"])
    costs = np.array(costs)
    accuracy = probabilities[parent, 0]
    gap = np.maximum(0, np.array(ceilings)-accuracy)
    limit = np.divide(gap, 1-accuracy, out=np.zeros_like(gap), where=accuracy < 1)
    potential = weight * limit * (1-net[parent])
    assigned, reach = allocate(potential, costs, hours, start=start, goals=TARGETS)
    fraction = -np.expm1(-assigned/costs)
    gain = potential * fraction
    converted = np.bincount(parent, weights=weight*limit*fraction, minlength=len(volume))
    conversion = np.divide(converted, volume, out=np.zeros_like(converted), where=volume > 0)
    # Average the modeled leaf gains within each unit of each individual paper.
    per_paper = np.zeros_like(papers, dtype=float)
    for i, u in enumerate(parent):
        per_paper[:, u] += leaf_counts[:, i]*limit[i]*fraction[i]
    rates = np.divide(per_paper, papers, out=np.zeros_like(per_paper), where=papers > 0)
    before, after = _simulate(papers, fit, np.tile(np.clip(rates, 0, 1), (8, 1)))
    end = float(start + gain.sum())
    assert np.isclose(end, volume @ (net + (1-net)*conversion))
    today = today or date.today()
    days = max(0, (exam_date - today).days) if exam_date else None
    # Invert the same study curve for a uniform all-attempt starting profile.
    # Relative leaf priorities are independent of baseline when ceilings coincide.
    reference, _ = allocate(weight, costs, hours)
    effective = float(weight @ -np.expm1(-reference / costs))
    threshold = {}
    for target in TARGETS:
        if np.allclose(ceilings, ceilings[0]):
            need = (3*target + SLOTS - 4*effective*ceilings[0]) / (4*(SLOTS-effective))
            threshold[target] = int(np.ceil(SLOTS * need - 1e-9))
        else:
            threshold[target] = None
    order = sorted(np.flatnonzero(assigned), key=lambda i: -gain[i])
    rows = [dict(id=leaves[i]["subtopic_id"], name=leaves[i]["subtopic_name"],
                 unit=ids[parent[i]], subject=leaves[i]["subject_id"], hours=float(assigned[i]),
                 gain=float(gain[i]), volume=float(weight[i]), accuracy=float(accuracy[i]))
            for i in order]
    calendar = study_calendar(rows, today, days) if days and hours <= 24*days else []
    return dict(personal=fit.personal, pooled=fit.pooled, evidence=actual.summary,
                before={**before, "mean": start}, after={**after, "mean": end},
                slow=float(start + potential @ -np.expm1(-assigned/(1.3*costs))),
                fast=float(start + potential @ -np.expm1(-assigned/(.7*costs))),
                targets=[dict(mark=t, hours=reach[t], correct=required_correct(t, SLOTS), baseline=threshold[t],
                              gap=max(0., t-end)) for t in TARGETS],
                days=days, hours=hours, allocated=float(assigned.sum()), rows=rows,
                calendar=calendar,
                residual=float(SLOTS - weight.sum()), unknown=float(volume[-1]))
