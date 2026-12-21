"""Local V5 research benchmark. Run with python -m scripts.validate_v5."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits
from core.calibration.evaluator import origins, draw_metrics
from core.forecast_snapshot import v4_fingerprint
from core.forecasting.bp_pp_dtm import Tree
from core.forecasting.quantification import ingest
from core.forecasting.v5 import Prediction, forecast, marks, minimax, scenarios, score, waterfill
from core.paper_model import observations
from core.priorities import build_priorities, history
from core.portfolio_optimisation.cvar_optimizer import parameters


ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (170,250,350,450)
SEED = 7291
VARIANTS = {"A":dict(model="A"), "B":{}, "equal":dict(decay_share=0),
            "decay":dict(decay_share=1), "half_life_6":dict(half_life=6),
            "unpooled":dict(threshold=0), "pool5":dict(threshold=5), "pool15":dict(threshold=15),
            "main_only":dict(replicate=1.), "reexam_only":dict(replicate=0.)}


def evaluate(pred, tree, target, seed):
    rng = np.random.default_rng(seed)
    means = tree.aggregate(pred.mean)
    draws = tree.aggregate(pred.draws)
    leaf = draw_metrics(pred.draws, target["subtopic"], pred.mean)
    metrics = {key:leaf[key] for key in ("top20","top30","top50","crps","tw1")}
    for level in ("unit","subject"):
        x = draws[level]
        result = score(Prediction(means[level], x, None, pred.bins), target[level], rng)
        metrics.update({level+"_"+k:v for k,v in result.items()})
    return metrics


def decisions(pred, costs, stress, budget, robust, targets):
    if robust:
        hours, _ = minimax(pred.mean, scenarios(costs,pred.mean), budget)
    else:
        hours = waterfill(pred.mean,costs,budget)
    values = marks(hours,stress)
    effort_order = np.argsort(-pred.mean/costs,kind="stable")
    portions = np.clip((100 - costs[effort_order].cumsum()+costs[effort_order])/costs[effort_order],0,1)
    result = []
    for target in targets:
        y = target["subtopic"]
        scores = values @ y
        oracle = [marks(waterfill(y,c,budget),c) @ y for c in stress]
        result.append(dict(score=scores[0], regret=oracle[0]-scores[0],
                           worst_regret=max(oracle-scores), scenarios=scores.tolist(),
                           capture100=portions @ y[effort_order]))
    return result


def average(rows):
    return {key:float(np.mean([r[key] for r in rows])) for key in rows[0]
            if np.isscalar(rows[0][key])}


def label_audit(papers, probabilities, ids):
    """Exact variance split and value of resolving one uncertain label for A.

    Conditional on a completion, the posterior for each latent share is Beta.
    Its denominator is constant. The variance of the numerator follows from
    independent categorical labels with fixed paper weights.
    """
    weights = np.array([.5 if p["cycle"] == 70 else 1. for p in papers])
    alpha = .5 + weights @ probabilities.sum(1)
    total = alpha.sum()
    mu = alpha / total
    between = weights**2 @ (probabilities * (1 - probabilities)).sum(1) / total**2
    within = (mu * (1 - mu) - between) / (total + 1)
    diagnostics = {key: dict(within=150**2*u, between=150**2*b, label_share=b/(b+u))
                   for key, u, b in zip(ids, within, between)}

    # Utility is expected questions covered by a reselected list of 30 leaves.
    # E max(sum p) after perfect adjudication minus max(sum E p) today.
    base = np.sort(alpha)[-30:].sum()
    queue = []
    for paper, weight, probs in zip(papers, weights, probabilities):
        for i in np.flatnonzero(paper["truth"] < 0):
            row = probs[i]
            support = np.flatnonzero(row > 0)
            updated = np.tile(alpha-weight*row, (len(support), 1))
            updated[np.arange(len(support)), support] += weight
            best = np.partition(updated, -30, axis=1)[:, -30:].sum(1)
            evsi = 150 * (row[support] @ best - base) / total
            queue.append(dict(question_id=paper["keys"][i], expected_gain=max(0., evsi)))
    return dict(variance=diagnostics, review=sorted(queue, key=lambda r: -r["expected_gain"]),
                hard_abstention=np.mean([p["hard"] < 0 for p in papers]))


def benchmark():
    tree = Tree(ROOT)
    records, _, _, _, trace = history(ROOT)
    master = build_priorities(ROOT)
    ids, observed = observations(master,records)
    papers = ingest(ROOT,SEED)
    assert tree.ids == ids and list(master["papers"]) == [p["paper"] for p in papers]
    cycles = np.array([p["cycle"] for p in papers])
    # Condition on recorded labels and use the calibrated classifier only for gaps.
    data = []
    probabilities = []
    for paper in papers:
        probs = paper["g"].copy()
        known = paper["truth"] >= 0
        probs[known] = np.eye(len(tree.leaves))[paper["truth"][known]]
        partial = (~known) & (paper["q"] == 0).any(1)
        probs[partial] *= paper["q"][partial] > 0
        probs /= probs.sum(1,keepdims=True)
        probabilities.append(probs)
        data.append(probs.sum(0))
    data = np.stack(data)
    assert np.allclose(data.sum(1),150)
    config = json.loads((ROOT/"data/syllabus_effort_config.json").read_text())
    costs = parameters(tree,config).cost
    folds = []
    for t,(train,test) in enumerate(origins(cycles),1):
        print("Testing",cycles[test[0]],flush=True)
        assert max(cycles[train]) < min(cycles[test])
        targets = [{key:observed[key][t][j] for key in ids} for j in range(len(test))]
        fold = dict(train=[papers[i]["paper"] for i in train],test=[papers[i]["paper"] for i in test],
                    metrics={}, budgets={}, diagnostics={})
        for name, options in VARIANTS.items():
            pred = forecast(tree,data[train],cycles[train],seed=SEED+t,**options)
            assert (pred.draws.sum(1)==150).all()
            results = [evaluate(pred,tree,target,SEED+t) for target in targets]
            fold["metrics"][name] = average(results)
            if name not in ("A","B"):
                continue
            if name == "A":
                stress = scenarios(costs,pred.mean)
            fold["diagnostics"][name] = results
            for b in BUDGETS:
                rows = decisions(pred,costs,stress,b,name=="B",targets)
                row = average(rows)
                row["scenarios"] = np.mean([r["scenarios"] for r in rows],axis=0).tolist()
                fold["budgets"].setdefault(b,{})[name] = row
        folds.append(fold)
    metrics = {name:average([f["metrics"][name] for f in folds]) for name in VARIANTS}
    budgets = {b:{name:average([f["budgets"][b][name] for f in folds]) for name in ("A","B")}
               for b in BUDGETS}
    diffs = {key:[f["metrics"]["B"][key]-f["metrics"]["A"][key] for f in folds]
             for key in metrics["A"]}
    cost_gain = [np.mean([np.subtract(f["budgets"][b]["B"]["scenarios"],
                                      f["budgets"][b]["A"]["scenarios"]) for f in folds],axis=0)
                 for b in BUDGETS]
    gates = dict(joint=all(sum(v<0 for v in diffs[key])>=4 and np.mean(diffs[key])<0
                           for key in ("unit_energy","unit_nll")) and max(diffs["unit_nll"])<=.05,
                 effort=budgets[250]["B"]["capture100"]>=budgets[250]["A"]["capture100"]-.5,
                 calibration=np.mean(diffs["unit_wis"])<=0 and .7<=metrics["B"]["subject_coverage80"]<=.9,
                 regret=all(r["B"]["worst_regret"]<=r["A"]["worst_regret"] for r in budgets.values())
                        and np.min(cost_gain)>=-.1)
    result = dict(inputs=v4_fingerprint(ROOT, master), seed=SEED, baseline="A", draws=10000, manifest=dict(Counter(r["status"] for r in trace)),
                  metrics=metrics, budgets=budgets, differences=diffs, folds=folds, gates=gates,
                  minimum_stress_gain=np.min(cost_gain), models={})
    result["labels"] = label_audit(papers, np.stack(probabilities), ids["subtopic"])
    for name in ("A","B"):
        start = perf_counter()
        pred = forecast(tree,data,cycles,model=name,seed=SEED)
        print(name,round(perf_counter()-start,3),"seconds",flush=True)
        values = tree.aggregate(pred.mean)
        levels = tree.aggregate(pred.draws)
        report = {}
        for level, x in levels.items():
            low,high = np.quantile(x,[.1,.9],axis=0,method="inverted_cdf")
            q1,q3 = np.quantile(x,[.25,.75],axis=0,method="inverted_cdf")
            hit = pred.hit if level=="subtopic" else (x>0).mean(0)
            ranks = np.argsort(np.argsort(-x+np.random.default_rng(SEED).random(x.shape),axis=1),axis=1)
            report[level] = {key:dict(mean=values[level][i],hit=hit[i],zero=1-hit[i],
                                      central80=[low[i],high[i]],central50=[q1[i],q3[i]],
                                      top20=(ranks[:,i]<20).mean(),top30=(ranks[:,i]<30).mean())
                             for i,key in enumerate(ids[level])}
        plans = {}
        for b in BUDGETS:
            hours = (waterfill(pred.mean,costs,b) if name=="A"
                     else minimax(pred.mean,scenarios(costs,pred.mean),b)[0])
            accuracy = (3*marks(hours,costs)+1)/4
            rng = np.random.default_rng([SEED,b])
            correct = rng.binomial(pred.draws,accuracy).sum(1)
            scores = (4*correct-150)/3
            cutoff = np.random.default_rng([SEED,b,1]).normal(90,3,len(scores))
            plans[b] = dict(hours=dict(zip(ids["subtopic"],hours)),score=pred.mean@marks(hours,costs),
                            answer_sd=np.sqrt(pred.mean@(16/9*accuracy*(1-accuracy))),
                            scenario_clear=(scores>=cutoff).mean(),short_blocks=int(((hours>1e-6)&(hours<2)).sum()))
        result["models"][name] = dict(bins=pred.bins,forecast=report,plans=plans)
    return result


if __name__ == "__main__":
    with threadpool_limits(1):
        result = benchmark()
    payload = json.dumps(result, default=lambda x:x.tolist(),sort_keys=True,indent=1,allow_nan=False)
    dest = ROOT/"data/processed/v5_research.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(payload, encoding="utf8", newline="\n")
    temp.replace(dest)
    print(hashlib.sha256(payload.encode()).hexdigest(),result["gates"])
