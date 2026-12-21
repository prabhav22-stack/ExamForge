"""Replay study allocations on held-out BPSC papers without using personal data."""
import json
from pathlib import Path

import numpy as np

from core.forecasting.bp_pp_dtm import Tree
from core.paper_model import observations, simulate, tree as make_tree
from core.portfolio_optimisation.cvar_optimizer import parameters
from core.portfolio_optimisation.target_score import allocate
from core.portfolio_optimisation.score_risk import stress_test
from core.portfolio_optimisation.coverage import choose
from core.appearance import calibrated_path
from core.portfolio_optimisation.target_score import minimum_units
from core.priorities import build_priorities, history

ROOT = Path(__file__).resolve().parents[1]


def replay(hours=250):
    master = build_priorities(ROOT)
    ids, truth = observations(master, history(ROOT)[0])
    tree = Tree(ROOT)
    assert ids == tree.ids
    config = json.loads((ROOT/"data/syllabus_effort_config.json").read_bytes())
    learning = parameters(tree, config)
    cost = learning.cost
    cycles = master["cycles"]
    actual = truth["subtopic"]
    units = sorted(master["unit"], key=lambda r:r["unit_id"])
    parents = [ids["unit"].index(u["unit_id"]) for u in sorted(master["subtopic"], key=lambda r:r["subtopic_id"])]
    path = calibrated_path({l:(np.stack([(a>0).mean(0) for a in truth[l]]),
                                np.stack([a.mean(0) for a in truth[l]])) for l in ("unit","subtopic")},
                           list(range(len(cycles))), parents)
    folds = []
    edges = make_tree(master, ids)
    for t in range(1, len(cycles)):
        # Average within cycle so each 70th paper carries half a vote.
        past = np.stack([a.mean(0) for a in actual[:t]])
        y = actual[t].mean(0)
        train = past.mean(0)
        # Replay the same joint simulator, draw size, prefix seed and mental-ability quota
        # used for the live snapshot. This uses no held-out labels.
        history_by_level = {k: np.stack([a.mean(0) for a in v[:t]]) for k, v in truth.items()}
        prior = truth["subject"][:t]
        multiple = np.lcm.reduce([len(p) for p in prior])
        index = ids["subject"].index("MENTAL_ABILITY")
        quota = np.concatenate([np.repeat(p[:, index], multiple // len(p)) for p in prior])
        samples, _ = simulate(edges, ids, history_by_level, np.ones(t), 50000, 7291+t, mental_counts=quota)
        forecast = samples["subtopic"][:1024].mean(0)
        unit_check = []
        diagnostics = []
        fold_units = [dict(u, probability=float(p)) for u,p in zip(units,path[t-1]["unit"]["calibrated"])]
        for target in (100,110):
            plan = minimum_units(fold_units, samples["unit"][:1024], .9, target)
            selected = plan["selected"]
            held = truth["unit"][t]
            def conditional(indices):
                return round(float(held[:,indices].sum(1).mean())*13/15,2)
            risk = stress_test(plan, samples["unit"][:1024], history_by_level["unit"], .9)
            added = risk["additions"]
            base = selected + plan["extra"]
            by_yield = np.argsort(-samples["unit"][:1024].mean(0), kind="stable")
            same_size = base + [int(i) for i in by_yield if i not in base][:len(added or [])]
            required = int(np.ceil(target * 15/13))
            safe, feasible, fraction = choose(truth["unit"][:t], [u["subject_id"] for u in units], required)
            ranking = sorted(range(len(units)), key=lambda i: (-history_by_level["unit"][:,i].mean(), i))
            old_rank = base + [int(i) for i in by_yield if i not in base]
            omitted = sorted(((ids["unit"][i],float(held[:,i].mean())) for i in range(len(units))
                              if i not in base), key=lambda item:-item[1])
            diagnostics.append(dict(target=target, mapped=held.sum(1).tolist(),
                old_size=len(base), old_slots=held[:,base].sum(1).tolist(), missed=omitted,
                old_forecast=plan["buffered"]["questions"], new_size=len(safe),
                new_slots=held[:,safe].sum(1).tolist(), new_marks=conditional(safe),
                old_at_new_size=conditional(old_rank[:len(safe)]),
                yield_at_old_size=conditional(ranking[:len(base)]),
                frontier={k:conditional(ranking[:k]) for k in range(1,len(units)+1)}))
            unit_check.append([target,len(selected),conditional(selected),len(plan["extra"]),
                               conditional(selected + plan["extra"]),
                               len(added) if added is not None else None,
                               conditional(base + (added or [])), conditional(same_size)])
        competitors = {
            "score_plan": allocate(forecast, cost, hours)[0],
            "equal_hours": np.full(len(train), hours/len(train)),
            "proportional": hours*train/train.sum(),
            "last_paper": allocate(past[-1], cost, hours)[0],
            "jeffreys": allocate(past.sum(0)+.5, cost, hours)[0],
            "historical": allocate(train, cost, hours)[0],
            "oracle": allocate(y, cost, hours)[0],
        }
        # The oracle sees the test paper. It is a diagnostic ceiling only.
        coverage = {key: float(y @ -np.expm1(-h/cost)) for key, h in competitors.items()}
        folds.append(dict(units=unit_check,diagnostics=diagnostics,train=cycles[:t], test=cycles[t], mapped=float(y.sum()), coverage=coverage))
    mean = {key: float(np.mean([fold["coverage"][key] for fold in folds]))
            for key in folds[0]["coverage"]}
    assert all(f["coverage"]["oracle"] + 1e-8 >= max(f["coverage"].values()) for f in folds)
    assert np.allclose(learning.ceiling, .92)
    # Baseline on all 150 slots, no assumed study benefit for unmapped outcomes.
    scenarios = {str(right): {key: (4*right-150)/3 + value*(.92-right/150)*4/3
                               for key,value in mean.items()} for right in (75, 100, 110, 115, 120)}
    return dict(hours=hours, folds=folds, mean_effective_questions=mean, all_attempted=scenarios)


if __name__ == "__main__":
    for budget in (100, 250, 450):
        result = replay(budget)
        if budget == 100:
            for fold in result["folds"]:
                print(fold["test"], json.dumps(fold["diagnostics"][1]))
            print("Unit check", [(f["test"],f["units"]) for f in result["folds"]])
        print(budget, json.dumps(result["all_attempted"], indent=1))
        print("held-out gains over proportional", [
            round(.56*(f["coverage"]["score_plan"]-f["coverage"]["proportional"]), 3)
            for f in result["folds"]])
