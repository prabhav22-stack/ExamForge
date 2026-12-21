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
