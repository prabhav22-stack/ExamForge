"""Deterministic v4 chronological benchmark and forecast builder."""
import argparse
from dataclasses import replace
from inspect import signature
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from core.calibration.evaluator import PlainHistoricalMean, RobustTrend, draw_metrics, origins, realized
from core.calibration.stats_gates import paired
from core.forecasting.bp_pp_dtm import Tree, ensemble, simulate, weights
from core.forecasting.quantification import ingest, complete, rubin
from core.paper_model import observations, tree as edges_for, distributions, SUPPORT
from core.paper_validation import summary, average
from core.portfolio_optimisation.cvar_optimizer import concept_costs, parameters, solve, cutoffs, verify, execution_plan
from core.priorities import history, build_priorities
from core.forecast_snapshot import v4_fingerprint

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (170,250,350,450)


def imputation_stats(data):
    # Independent batch estimates of Monte Carlo variance for each scalar.
    def estimands(x):
        return dict(mean=x.mean(-2), hit=(x>0).mean(-2),
                    **{str(q):np.percentile(x,q,axis=-2,method="inverted_cdf")
                       for q in (2.5,10,25,75,90,97.5)})
    batches = data.reshape(len(data),5,-1,data.shape[-1])
    variances = estimands(batches)
    return {key:rubin(value,variances[key].var(1,ddof=1)/5)
            for key,value in estimands(data).items()}


def greedy(rate, params, budget):
    h = np.zeros(len(rate))
    gain = rate*(1-params.start)
    for _ in range(budget):
        i = gain.argmax()
        h[i] += 1
        gain[i] *= .85
    return h


def baselines(master, actual, tree, t, seed, draws):
    from core.bpsc_pooling import predict
    past = {l:a[:t] for l,a in actual.items()}
    edges = edges_for(master,tree.ids)
    counts = np.stack([p.mean(0) for p in past["subtopic"]])
    rates = dict(mean=PlainHistoricalMean.rates(counts),
                 robust=RobustTrend.rates(past,tree.ids,edges),
                 v3=predict(tree.ids,edges,past)["panel"]["subtopic"]@SUPPORT)
    return {key:(PlainHistoricalMean.draw(rate,draws,np.random.default_rng(seed)),rate)
            for key,rate in rates.items()}


def fold_average(rows):
    return average([average([{k:r[k] for k in rows[0] if k not in ("case","cycle","budget","model")}
                             for r in rows if r["cycle"]==cycle])
                    for cycle in sorted(set(r["cycle"] for r in rows))])


def flatten_metrics(tree, n, rate, target):
    levels = tree.aggregate(n)
    means = tree.aggregate(rate)
    return {l+"_"+key:value for l,x in levels.items()
            for key,value in draw_metrics(x,target[l],means[l]).items()}


def retention_checks(ablations):
    """Compare each intervention against its disabled or fixed counterpart."""
    result = {}
    for prefix, control in (("a0=", "a0=1.0"), ("c=", "c=inf"),
                            ("shock=", "shock=0.0"), ("rho_mode=", "rho_mode=fixed"),
                            ("pooling=", "pooling=global")):
        reference = ablations[control]
        for name, row in ablations.items():
            if not name.startswith(prefix) or name == control:
                continue
            gain = row["top30"] - reference["top30"]
            calibration = abs(reference["subject80"]-.8) - abs(row["subject80"]-.8)
            result[name] = dict(control=control, gain=gain, calibration=calibration,
                                eligible=calibration > 1e-12 and gain >= -.5)
    return result


def run(args):
    master = build_priorities(ROOT)
    ids,actual = observations(master,history(ROOT)[0])
    tree = Tree(ROOT)
    assert tree.ids==ids
    config = json.loads(args.config.read_text())
    params = parameters(tree,config,transfer=not args.identity,retention=not args.neutral)
    papers = ingest(ROOT,args.seed,args.gamma,shift_repeats=20)
    cycles = np.array([p["cycle"] for p in papers])
    if [p["paper"] for p in papers] != list(master["papers"]):
        raise ValueError("Paper order differs between labels and evaluation targets")
    cut = pd.read_csv(ROOT/"data/registry/official_cutoffs.csv")
    ur = dict(zip(cut.cycle,cut.ur_male))
    def dataset(mode):
        return complete(papers,np.random.default_rng(args.seed),mode,args.copies)
    datasets = dataset(args.label_mode)
    defaults = {name:parameter.default for function in (simulate, weights)
                for name,parameter in signature(function).parameters.items()}
    ablations = {"fractional":{}, "hard":{}, "multiple_imputation":{},
                 "pooling=global":{"pooling":"global"}, "pooling=depth":{"pooling":"depth"}}
    for field,grid in dict(a0=[.35,.5,.7,1.],c=[1.5,1.65,2.,np.inf],
                           shock=[0.,.10,.12,.15],rho_mode=["empirical","fixed"]).items():
        for value in grid:
            ablations[f"{field}={value}"] = {field:value}
    from core.appearance import calibrated_path
    from core.bpsc_distribution import combine
    from core.bpsc_pooling import predict
    from core.paper_validation import score
    parents = [ids["unit"].index(key) for key in tree.unit]
    binary = calibrated_path({l:(np.stack([(a>0).mean(0) for a in actual[l]]),
                                 np.stack([a.mean(0) for a in actual[l]]))
                              for l in ("unit","subtopic")},list(range(len(master["cycles"]))),parents)
    folds, audit, stress, density_scores, reproducible = [], [], [], [], True
    for t,(train,test) in enumerate(origins(cycles),1):
        print("Testing",cycles[test[0]],flush=True)
        seed = args.seed+t
        assert cycles[train].max()<cycles[test].min()
        models = baselines(master,actual,tree,t,seed,args.draws)
        repeated = baselines(master,actual,tree,t,seed,args.draws)
        reproducible &= all(np.array_equal(x,repeated[name][0]) and np.array_equal(rate,repeated[name][1])
                            for name,(x,rate) in models.items())
        n,flags,fits = ensemble(tree,datasets[:,train],cycles[train],seed,args.draws)
        models["v4"] = n,np.mean([fit["expected"] for fit in fits],axis=0)
        targets = [{l:actual[l][t][j] for l in ids} for j in range(len(test))]
        for name,settings in ablations.items():
            histories = datasets if settings else dataset(name)
            if name == args.label_mode or (settings and all(defaults[k]==v for k,v in settings.items())):
                alt, alt_fits = n, fits
            else:
                alt,_,alt_fits = ensemble(tree,histories[:,train],cycles[train],seed,args.draws,**settings)
            rate = np.mean([fit["expected"] for fit in alt_fits],axis=0)
            subject = tree.aggregate(alt)["subject"]
            for target in targets:
                row = draw_metrics(alt,target["subtopic"],rate)
                row["subject80"] = draw_metrics(subject,target["subject"])["coverage80"]
                audit.append(dict(model=name,cycle=t,**row))
        results = []
        for j,index in enumerate(test):
            paper = papers[index]["paper"]
            results.append(dict(paper=paper,cutoff=ur["70th" if cycles[index]==70 else paper],
                                metrics={},budgets={}))
        for name,(x,rate) in models.items():
            for row,target in zip(results,targets):
                row["metrics"][name] = flatten_metrics(tree,x,rate,target)
                if name in repeated:
                    reproducible &= row["metrics"][name] == flatten_metrics(tree,*repeated[name],target)
        panel = predict(ids,edges_for(master,ids),{l:x[:t] for l,x in actual.items()})["panel"]
        for l,pmf in combine(panel,binary[t-1],parents)["blend"].items():
            for row,target in zip(results,targets):
                values = score(pmf,target[l][None,:])
                errors = (pmf.cumsum(1)-(SUPPORT>=target[l][:,None]))**2
                for threshold in (1,2):
                    values[f"tw{threshold}"] = errors[:,threshold:].sum(1).mean()
                row["metrics"]["v3"].update({l+"_"+k:v for k,v in values.items()})
        plans = {}
        density = concept_costs(params, [papers[i] for i in train])
        density_plans = {}
        for name,(x,rate) in models.items():
            shock = flags if name=="v4" else np.zeros(len(x))
            cutoff = cutoffs(x[:,tree.ca].sum(1),shock,np.random.default_rng(seed),args.cutoff,
                             args.ca_effect,args.shock_effect,args.sigma)
            density_plans[name] = (greedy(rate,density,250) if name=="v3"
                                   else solve(x,cutoff,density,250,args.beta)[0])
            for b in BUDGETS:
                if name=="v3":
                    plans[name,b] = greedy(rate,params,b)
                else:
                    plans[name,b] = solve(x,cutoff,params,b,args.beta)[0]
                if name in ("mean","robust"):
                    replay = solve(repeated[name][0],cutoff,params,b,args.beta)[0]
                    reproducible &= np.array_equal(replay,plans[name,b])
        for row,target in zip(results,targets):
            y = target["subtopic"]
            density_scores.append(dict(cycle=t, **{
                name:float(y @ ((4*density.accuracy(hours)-1)/3))
                for name,hours in density_plans.items()}))
            for b in BUDGETS:
                oracle = solve(y[None],np.array([row["cutoff"]]),params,b,beta=0,iterations=500)[0]
                scores = {key:realized(plans[key,b],oracle,y,params,row["cutoff"]) for key in models}
                for item in scores.values():
                    for key in ("mean","v3"):
                        item["gain_"+key] = item["score"]-scores[key]["score"]
                row["budgets"][str(b)] = scores
                random = np.random.default_rng([seed,b])
                for label,factor in (("low",.75),("high",1.25),("random",random.uniform(.75,1.25,len(y)))):
                    changed = replace(params,cost=params.cost*factor)
                    values = {k:realized(plans[k,b],oracle,y,changed,row["cutoff"])["score"] for k in models}
                    stress.append(dict(cycle=t,budget=b,case=label,mean=values["v4"]-values["mean"],
                                       v3=values["v4"]-values["v3"]))
        folds.append(dict(train=[papers[i]["paper"] for i in train], test=results))
    def aggregate(key):
        return {m:average([average([key(r,m) for r in f["test"]]) for f in folds]) for m in models}
    metrics = aggregate(lambda r,m:r["metrics"][m])
    decisions = {b:aggregate(lambda r,m:r["budgets"][str(b)][m]) for b in BUDGETS}
    def rollup(key):
        return {m:average([key(row,m) for f in folds for row in f["test"]]) for m in models}
    paper_rollup = dict(metrics=rollup(lambda r,m:r["metrics"][m]),
                        decisions={b:rollup(lambda r,m:r["budgets"][str(b)][m]) for b in BUDGETS})
    def diff(key):
        return [np.mean([r["metrics"]["v4"][key]-r["metrics"]["mean"][key] for r in f["test"]]) for f in folds]
    gains = [np.mean([r["budgets"][str(b)]["v4"]["gain_v3"] for r in f["test"] for b in BUDGETS]) for f in folds]
    comparisons = dict(top30=paired(diff("subtopic_top30"),.75),tw1=paired(-np.array(diff("subtopic_tw1")),0),
                       marks=paired(gains))
    stress_report = {case:{b:fold_average([r for r in stress if r["case"]==case and r["budget"]==b]
                                         ) for b in BUDGETS} for case in ("low","high","random")}
    audit_report = {name:fold_average([{k:v for k,v in r.items() if k!="model"} for r in audit if r["model"]==name])
                    for name in ablations}
    replicates = []
    for index in range(20):
        trial = fold_average([dict(cycle=p["cycle"], **p["shifts"][index])
                              for p in papers if p["cycle"]>66])
        replicates.append(trial)
    shift = average(replicates)
    shift["improvement"] = 1-shift["soft_l1"]/shift["hard_l1"]
    shift["replicates"] = replicates
    print("Final forecast",flush=True)
    start = perf_counter()
    n,flags,fits = ensemble(tree,datasets,cycles,args.seed,args.draws)
    elapsed = perf_counter()-start
    levels = tree.aggregate(n)
    exact = tree.aggregate(np.mean([fit["expected"] for fit in fits],axis=0))
    forecast = {}
    for l,pmf in distributions(levels).items():
        forecast[l] = summary(pmf,ids[l],exact[l])
        for item in forecast[l].values():
            item.update(mean=item["expected"],std=np.sqrt(item["variance"]),var=item["variance"],
                        p_hit=1-item["zero"],p_zero=item["zero"],p_3plus=item["three_plus"])
    mi = imputation_stats(n.reshape(len(datasets),-1,n.shape[1]))
    cutoff = cutoffs(n[:,tree.ca].sum(1),flags,np.random.default_rng(args.seed+100),
                     args.cutoff,args.ca_effect,args.shock_effect,args.sigma)
    start = perf_counter()
    h,stats = solve(n,cutoff,params,250,args.beta)
    runtime = perf_counter()-start
    ix = np.argsort(cutoff)[np.linspace(0,len(n)-1,3000,dtype=int)]
    print("Solver",elapsed,runtime,flush=True)
    gap = None
    try:
        gap = abs(verify(n[ix],cutoff[ix],params,250,args.beta)-solve(n[ix],cutoff[ix],params,250,args.beta)[1]["objective"])
    except ImportError:
        print("Clarabel verification unavailable",flush=True)
    print("Objective gap",gap,flush=True)
    plans = {}
    for b in BUDGETS:
        for beta in sorted({0.,.5,.75,1.,args.beta}):
            hours,diag = solve(n,cutoff,params,b,beta)
            plans[f"{b}/{beta}"] = dict(**diag,hours={l:dict(zip(ids[l],v)) for l,v in tree.aggregate(hours).items()})
    sensitivity = {}
    for c in (86,88,91,94,96,98):
        for loss in (1.,1.5,2.):
            sensitivity[f"{c}/{loss}"] = solve(n,cutoff+c-args.cutoff,params,250,args.beta,loss=loss)[1]
    if args.execution:
        sensitivity["execution"] = execution_plan(n,cutoff,params,250,np.random.default_rng(args.seed+101),beta=args.beta)[1]
    residual = float(np.abs(datasets.sum(2)-150).max()/150)
    v = metrics["v4"]
    gates = [reproducible, residual<1e-12 and shift["improvement"]>=.2,
             all(comparisons[k]["mean"]>0 and comparisons[k]["below"]<=.15 for k in ("top30","tw1"))
             and v["subtopic_top20"]>31.5 and v["subtopic_top30"]>45 and diff("subtopic_top30")[2]>=-2,
             args.draws==50000 and .75<=v["subject_coverage80"]<=.85 and elapsed<2,
             args.draws==50000 and gap is not None and gap<.05 and runtime<5 and sum(g>0 for g in gains)>=4 and comparisons["marks"]["above"]>=.8,
             all(r[k]>0 for cases in stress_report.values() for r in cases.values() for k in ("mean","v3"))]
    print("Phase | Gate")
    for i,value in enumerate(gates):
        print(i,"PASS" if value else "FAIL")
    return dict(inputs=v4_fingerprint(ROOT,master),seed=args.seed,draws=len(n),settings={k:v for k,v in vars(args).items() if not isinstance(v,Path)},
                effort_config=config,
                metrics=metrics,decisions=decisions,paper_rollup=paper_rollup,folds=folds,comparisons=comparisons,shift=shift,
                residual=residual,hard_residual=np.mean([np.mean(p["hard"]<0) for p in papers]),
                calibration=[dict(paper=p["paper"],temperature=p["temperature"],gold=int(sum(p["locked"]>=0)),
                                  observed=int(sum(p["truth"]>=0))) for p in papers],
                retention_checks=retention_checks(audit_report), concept_cost_scores=fold_average(density_scores),
                ablations=audit_report,stress=stress_report,imputation=mi,forecast=forecast,fits=fits,
                shock_count=flags.sum(),plans=plans,sensitivity=sensitivity,gap=gap,
                simulation_seconds=elapsed,solver_seconds=runtime,gates=gates)


def main(argv=None):
    parser = argparse.ArgumentParser()
    for key,value in dict(seed=7291,draws=50000,copies=20,gamma=15.,cutoff=91.,ca_effect=.15,
                          shock_effect=1.5,sigma=1.5,beta=.75).items():
        parser.add_argument("--"+key.replace("_","-"),type=type(value),default=value)
    parser.add_argument("--config",type=Path,default=ROOT/"data/syllabus_effort_config.json")
    parser.add_argument("--label-mode",choices=["fractional","multiple_imputation"],default="multiple_imputation")
    for flag in ("identity","neutral","execution"):
        parser.add_argument("--"+flag,action="store_true")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/v4_validation.json")
    args = parser.parse_args(argv)
    if args.copies<=0 or args.draws<3000 or args.draws%(5*args.copies):
        parser.error("Draws must be at least 3000 and divisible by five times copies")
    with threadpool_limits(1):
        result = run(args)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,default=lambda x:x.tolist(),allow_nan=False,indent=1))
    tmp.replace(args.output)


if __name__=="__main__":
    main()
