import json
from pathlib import Path
import numpy as np
import pytest
from scipy.special import digamma
from core.calibration.evaluator import origins
from core.calibration.stats_gates import paired
from core.forecasting.bp_pp_dtm import Tree, concentration, shrink, simulate
from core.forecasting.quantification import emq, rubin
from core.portfolio_optimisation.cvar_optimizer import project, parameters, solve, verify
from core.portfolio_optimisation.exam_day_simulator import option_marks, execution_variance

ROOT = Path(__file__).resolve().parents[1]


def test_stats():
    cycles = np.array([66,67,68,69,70,70,71])
    splits = list(origins(cycles))
    assert len(splits)==5 and list(splits[3][1])==[4,5]
    for train,test in splits:
        assert max(cycles[train])<min(cycles[test])
    stats = paired([1,2,3,4,5])
    assert stats["hln"]/stats["dm"] == pytest.approx(np.sqrt(.8))
    assert stats["above"]+stats["inside"]+stats["below"] == pytest.approx(1)


def test_quantification():
    p = emq(np.full((150,3),1/3),np.array([1.,2,3]),np.array([2]+[-1]*149))
    np.testing.assert_allclose(p.sum(1),1)
    assert p[0,2]==1 and p.sum()==pytest.approx(150)
    assert rubin([1,3],[1,1])["total"]==4


def test_projection():
    np.testing.assert_allclose(project(np.array([-1,2,4]),3),[0,.5,2.5])
    np.testing.assert_allclose(project(np.array([-1,2,4]),3,0,1.5),[0,1.5,1.5])
    np.testing.assert_allclose(option_marks([.25,.5,1]),[0,1/3,1])
    assert option_marks(.39,2)==0
    assert execution_variance(.5)==pytest.approx(4/9)


def test_minka():
    for counts in ([0,0],[1,0],[2,2]):
        np.testing.assert_allclose(shrink(np.array(counts)),[.5,.5])
    y = np.array([[2,8],[3,1],[0,0]])
    w = np.array([.5,.8,1.])
    mu = shrink(w@y)
    k = concentration([(y,mu)],w)
    slope = w@((digamma(y+k*mu)-digamma(k*mu))@mu-digamma(y.sum(1)+k)+digamma(k))+1/k-.05
    assert abs(slope)<1e-5


def test_draws_and_cones():
    tree = Tree(ROOT)
    rng = np.random.default_rng(7291)
    history = rng.multinomial(150,np.ones(134)/134,7)
    n, flags, _ = simulate(tree,history,[66,67,68,69,70,70,71],rng,50000)
    for values in tree.aggregate(n).values():
        assert np.all(values.sum(1)==150)
    assert np.all((n[:,tree.ma].sum(1)>=8)&(n[:,tree.ma].sum(1)<=12))
    pytest.importorskip("cvxpy")
    params = parameters(tree,json.loads((ROOT/"data/syllabus_effort_config.json").read_text()))
    sample = n[np.argsort(flags,kind="stable")[np.linspace(0,len(n)-1,3000,dtype=int)]]
    cutoff = rng.normal(91,1.5,len(sample))
    _, stats = solve(sample,cutoff,params,250)
    assert abs(verify(sample,cutoff,params,250)-stats["objective"])<.05


def test_nested_hour_limits():
    from core.portfolio_optimisation.cvar_optimizer import bounded_projection
    bounds = [(np.array([0, 1]), 3., 5.), (np.array([0]), 0., 2.)]
    projection = bounded_projection(9., 3, bounds)
    np.testing.assert_allclose(projection(np.array([12., 8., 5.])), [2., 3., 4.])
    np.testing.assert_allclose(projection(np.array([-5., -5., 20.])), [1.5, 1.5, 6.])
    with pytest.raises(ValueError):
        bounded_projection(2., 3, bounds)
    with pytest.raises(ValueError):
        bounded_projection(9., 3, bounds, upper=[1., 1., 10.])


def test_imputation_replay_and_gold():
    from core.forecasting.quantification import complete
    q = np.array([[1., 0.]] * 80 + [[.2, .8]] * 70)
    papers = [dict(q=q)]
    first = complete(papers, np.random.default_rng(7291))
    assert first.shape == (20, 1, 2)
    np.testing.assert_array_equal(first, complete(papers, np.random.default_rng(7291)))
    assert (first.sum(-1) == 150).all() and (first[:, 0, 0] >= 80).all()
    np.testing.assert_allclose(complete(papers, None, 'fractional'), [[[94., 56.]]])


def test_replicate_weights_and_cold_start():
    from core.forecasting.bp_pp_dtm import weights
    data = np.array([[15., 30.], [30., 15.], [21., 22.], [25., 18.]])
    w, rho, _ = weights(data[:2], np.array([67, 68]))
    np.testing.assert_allclose(w, [.5, .85])
    assert rho is None
    w, rho, _ = weights(data, np.array([67, 68, 70, 70]), c=np.inf)
    assert .25 <= rho <= .75
    np.testing.assert_allclose(w[2:], 1/(1+rho))


def test_shock_requires_historical_69_and_means_are_seed_independent():
    tree = Tree(ROOT)
    rng = np.random.default_rng(7291)
    data = rng.multinomial(150, np.ones(134)/134, 4)
    _, flags, cold = simulate(tree, data[:3], [66, 67, 68], rng, 100, shock=1)
    assert not flags.any() and cold["anchor"] is None
    n, flags, fit = simulate(tree, data, [66, 67, 68, 69], rng, 10000, shock=1)
    assert flags.all() and fit["anchor"] == 69
    _, _, replay = simulate(tree, data, [66, 67, 68, 69], rng, 40, shock=1)
    assert fit["expected"] == replay["expected"]
    assert sum(fit["expected"]) == pytest.approx(150)
    np.testing.assert_allclose(n.mean(0), fit["expected"], atol=.15)


def test_adjudication_is_idempotent_and_rejects_conflicting_labels():
    import pandas as pd
    from scripts.audit_low_margin_pyqs import merge_reviews
    rows = pd.DataFrame([dict(question_id="q", reviewed_id="A")])
    assert merge_reviews({"q":"A"}, rows, {"q"}, ["A"]) == {"q":"A"}
    with pytest.raises(ValueError):
        merge_reviews({"q":"B"}, rows, {"q"}, ["A","B"])
    with pytest.raises(ValueError):
        merge_reviews({}, rows, set(), ["A"])


def test_ablation_must_improve_coverage_and_preserve_capture():
    from scripts.run_v4_validation import retention_checks
    rows = {key:dict(subject80=.70, top30=44)
            for key in ("a0=1.0","c=inf","shock=0.0","rho_mode=fixed","pooling=global")}
    rows["shock=0.1"] = dict(subject80=.8, top30=43.5)
    rows["shock=0.12"] = dict(subject80=.8, top30=43.49)
    rows["shock=0.15"] = dict(subject80=.9, top30=45)
    checks = retention_checks(rows)
    assert [name for name, row in checks.items() if row["eligible"]] == ["shock=0.1"]


def test_observed_labels_and_blind_shift_replay():
    from core.forecasting.quantification import ingest
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        papers = ingest(ROOT, shift_repeats=2)
    for paper in papers:
        mask = paper["truth"] >= 0
        assert np.all(paper["q"][mask, paper["truth"][mask]] == 1)
        np.testing.assert_allclose(paper["q"].sum(1), 1)
        assert paper["shifts"][0]["soft_l1"] > 0
        assert paper["shifts"][0] != paper["shifts"][1]
    assert papers[4]["temperature"] == papers[5]["temperature"]


def test_concept_costs_count_unique_terms_and_respect_limits():
    from core.portfolio_optimisation.cvar_optimizer import concept_costs
    tree = Tree(ROOT)
    params = parameters(tree, json.loads((ROOT/"data/syllabus_effort_config.json").read_text()))
    paper = dict(concepts={(0, "river"), (0, "delta")})
    cost = concept_costs(params, [paper]).cost
    np.testing.assert_allclose(cost, concept_costs(params, [paper, paper]).cost)
    assert cost[0] == pytest.approx(params.cost[0]*1.25)
    assert np.all(cost >= .75*params.cost)


def test_global_pooling_shares_one_concentration_across_depths():
    tree = Tree(ROOT)
    rng = np.random.default_rng(7291)
    data = rng.multinomial(150, np.ones(134)/134, 4)
    draws, _, fit = simulate(tree, data, [66, 67, 68, 69], rng, 100, pooling="global")
    assert len(set(fit["kappa"])) == 1
    assert (draws.sum(1) == 150).all()
