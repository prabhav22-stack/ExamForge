from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from core.forecast_snapshot import load_snapshot
from core.bpsc_pooling import count_distribution, pooled_rates, predict
from core.paper_model import SUPPORT
from core.paper_model import SLOTS, alternatives, observations, simulate, tree
from core.paper_validation import evaluate, ranking, score
from core.bpsc_distribution import tilt
from core.priorities import history, build_priorities
from scripts.paper_forecast import event_audit
from scripts.paper_replay import reviewed_paper, score_frozen

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data():
    master = build_priorities(ROOT)
    records = history(ROOT)[0]
    rules = yaml.safe_load((ROOT/"config/bpsc_cycle_rules.yaml").read_text("utf8"))["cycles"]
    return master, records, rules


def test_joint_paper_conservation(data):
    master, records, _ = data
    ids, actual = observations(master, records)
    hist = {l: np.stack([p.mean(0) for p in a]) for l, a in actual.items()}
    edges = tree(master, ids)
    samples, means = simulate(edges, ids, hist, np.ones(6), 1000, 42)
    assert np.all(samples["subject"].sum(1) <= SLOTS)
    for level, child in [("subject", "unit"), ("unit", "subtopic")]:
        for i, k in enumerate(ids[level]):
            idx = [ids[child].index(cid) for _, cid in edges[level, k]]
            diff = samples[level][:, i] - samples[child][:, idx].sum(1)
            assert np.all(diff == 0) if level == "subject" else np.all(diff >= 0)
    for l in ids:
        assert np.max(abs(samples[l].mean(0)-means[l])) < .65


def test_cmp_mean_dispersion_and_limits():
    mu = np.array([0, .02, 1., 4., 4., 4., 120., 150.])
    models = count_distribution(mu, [.5, 1, 2, .5, 1, 2, .4, 3])
    np.testing.assert_allclose(models.sum(1), 1)
    assert np.min(models) >= 0
    np.testing.assert_allclose(models @ SUPPORT, mu, atol=1e-8)
    variance = models @ SUPPORT**2 - mu**2
    assert variance[3] < variance[4] < variance[5]
    with pytest.raises(ValueError):
        count_distribution(np.array([-1]), 1.)
    pooled = pooled_rates(np.array([[0, 1, 9], [0, 2, 8]]))
    assert pooled.sum() == pytest.approx(10) and pooled.min() > 0 and pooled.max() < 8.5


def test_replay_before_reclassification(data):
    master, _, _ = data
    edits = json.loads((ROOT/"data/registry/syllabus_changes_v3.json").read_bytes())
    original = {e["question_id"]:e["before"] for e in edits}
    records = []
    for r in master["trace"]:
        if r["status"] not in ("curated","corpus_only"):
            continue
        qid = r["question_id"]
        labels = original.get(qid, [r[k] for k in ("subject_id","unit_id","subtopic_id")])
        records.append((qid.rsplit("_Q",1)[0],r["status"]=="curated",*labels))
    ids, actual = observations(master,records)
    panel = predict(ids,tree(master,ids),actual)["panel"]
    old = json.loads((ROOT/"data/registry/forecast_72nd_2026-12-20_v2.json").read_bytes())
    for l in ids:
        np.testing.assert_allclose(panel[l] @ SUPPORT, [old["forecast"][l][k]["expected"] for k in ids[l]], atol=1e-5)
    fixed = json.loads((ROOT/"data/registry/forecast_v3_fixed_labels.json").read_bytes())
    assert fixed["metrics"]["subtopic"]["appearance"]["top10"] == pytest.approx(16.3)
    assert fixed["metrics"]["subtopic"]["mean"]["top10"] == pytest.approx(16.26190476)


def test_distribution_projection():
    mu = np.array([0., .25, 1., 2., 8., 100., 150.])
    raw = count_distribution(mu, np.ones_like(mu))
    p = np.array([.1, .8, .6, .7, .8, .4, .9])
    adjusted = tilt(raw,p)
    assert np.all(adjusted >= 0)
    np.testing.assert_allclose(adjusted.sum(1), 1.)
    np.testing.assert_allclose(adjusted @ SUPPORT, mu, atol=1e-7)
    np.testing.assert_allclose(1-adjusted[:,0], np.clip(p,mu/SLOTS,np.minimum(1.,mu)), atol=1e-8)


def test_panel_respects_syllabus_and_reproduces_freeze(data):
    master, records, _ = data
    ids, actual = observations(master, records)
    edges = tree(master, ids)
    fitted = predict(ids, edges, actual)["panel"]
    frozen = json.loads((ROOT/"data/registry/forecast_72nd_2026-12-20_v3.json").read_bytes())
    expected = {l: dict(zip(ids[l], pmf @ SUPPORT)) for l, pmf in fitted.items()}
    assert sum(expected["subject"].values()) <= SLOTS
    for level in ids:
        for key, value in expected[level].items():
            assert frozen["forecast"][level][key]["expected"] == pytest.approx(value, abs=1e-5)
            if level == "subtopic":
                continue
            child_sum = sum(expected[l][i] for l, i in edges[level, key])
            assert child_sum <= value + 1e-7
            if level == "subject":
                assert child_sum == pytest.approx(value)


def test_fit_has_no_future_rank_or_cycle_dependence(data):
    master, records, _ = data
    ids, actual = observations(master, records)
    shuffled = {**master, **{l: list(reversed(master[l])) for l in ids}}
    assert list(tree(master,ids).items()) == list(tree(shuffled,ids).items())
    edges = tree(master, ids)
    report = load_snapshot(ROOT, master)
    for t, fold in enumerate(report["folds"], 1):
        estimates = predict(ids, edges, {l: a[:t] for l, a in actual.items()})["panel"]
        for level, pmf in estimates.items():
            metrics = score(pmf, actual[level][t])
            assert metrics["crps"] == pytest.approx(fold[level]["panel"]["crps"], abs=1e-6)


def test_prefix_invariance(data):
    master, records, rules = data
    r1 = evaluate(master, records, rules, draws=200)
    r2 = evaluate(master, [r for r in records if r[0] != "71st"], rules, draws=200)
    assert r1["folds"][:-1] == r2["folds"][:-1]
    assert r1["folds"][-1]["weights"] == r2["folds"][-1]["weights"]
    assert r1["forecast"] != r2["forecast"]
    for fold in r1["folds"]:
        assert fold["cycle"] not in fold["trained_on"]
        assert sum(fold["weights"].values()) == pytest.approx(1)
        assert min(fold["weights"].values()) >= 0


def test_metrics_and_ties():
    y = np.array([[0, 2], [1, 0]])
    pmf = np.zeros((2, SLOTS+1))
    pmf[:, 0] = 1
    metrics = score(pmf, y)
    assert metrics["mae"] == metrics["crps"] == .75
    assert metrics["brier"] == metrics["coverage80"] == .5
    assert ranking(np.zeros(20), np.arange(20)[None,:])["top10"] == 95
    for p in alternatives(y, y > 0).values():
        assert np.allclose(p.sum(1), 1) and p.min() >= 0


def test_snapshot_matches_data_and_scores(data):
    master, records, rules = data
    report = load_snapshot(ROOT, master)
    assert report
    assert report["metrics"]["subtopic"]["appearance"]["top10"] == pytest.approx(16.6)
    assert report["metrics"]["subtopic"]["mean"]["top10"] == pytest.approx(16.46190476)
    for l in ("unit","subtopic"):
        for key in ("top5","top10","top20","top30","mae"):
            assert report["metrics"][l]["blend"][key] == pytest.approx(report["metrics"][l]["panel"][key])
    assert sum(t["expected"] for t in report["forecast"]["unit"].values()) <= SLOTS
    assert load_snapshot(ROOT, dict(master, cycles=["different"])) is None
    with pytest.raises(ValueError, match="mismatch"):
        score_frozen(report, "71st", records)
    for level in ("unit", "subtopic"):
        for row in report["forecast"][level].values():
            assert 0 <= row["zero"] + row["three_plus"] <= 1 + 1e-10
            lo, hi = row["intervals"]["80"]
            assert 0 <= lo <= row["median"] <= hi <= SLOTS


def test_events_historical_cutoff(data):
    from datetime import date
    master, _, rules = data
    audit = event_audit(ROOT, master, rules, date(2026, 1, 24))
    assert audit["72nd"]["sources"] == 1
    assert audit["70th"]["cutoff"] == "2024-12-12"
    assert audit["71st"]["sources"] == 1


def test_review_gate_and_prospective_scoring(data, tmp_path):
    master, _, rules = data
    topic = master["subtopic"][0]
    fields = ",".join(topic[l+"_id"] for l in ("subject", "unit", "subtopic"))
    labels = ["q_num,series,status,subject_id,unit_id,subtopic_id,evidence"]
    labels.extend(f"{i},A,reviewed,{fields},checked" for i in range(1,151))
    for name in ("paper.pdf", "final_key.pdf"):
        (tmp_path/name).write_bytes(b"fixture")

    def prepare(rows):
        (tmp_path/"labels.csv").write_text("\n".join(rows), encoding="utf8")
        hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()
                  if p.name != "manifest.json"}
        meta = dict(paper="72nd", series="A", reviewer="test", sha256=hashes,
                    paper_url="https://bpsc.bihar.gov.in/test", key_url="https://bpsc.bihar.gov.in/test2")
        (tmp_path/"manifest.json").write_text(json.dumps(meta), encoding="utf8")

    prepare(labels)
    paper, records = reviewed_paper(tmp_path, master, rules)
    frozen = json.loads((ROOT/"data/registry/forecast_72nd_2026-12-20.json").read_bytes())
    assert score_frozen(frozen, paper, records)["unit"]["mae"] > 0
    (tmp_path/"labels.csv").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="Source changed"):
        reviewed_paper(tmp_path, master, rules)
    prepare(labels[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        reviewed_paper(tmp_path, master, rules)
    prepare(labels[:-1]+[labels[1]])
    with pytest.raises(ValueError, match="Duplicate"):
        reviewed_paper(tmp_path, master, rules)


def test_planner_preserves_joint_draws_and_prefix_selection(data):
    from base64 import b64decode
    from core.paper_validation import select_static_rank

    master, _, _ = data
    report = load_snapshot(ROOT, master)
    for i, fold in enumerate(report["folds"]):
        assert fold["static_choice"] == select_static_rank(report["folds"][:i])
        assert fold["static"]["rolling"] == fold["static"][fold["static_choice"]]
    assert report["static_choice"] == select_static_rank(report["folds"])
    assert report["metrics"]["subtopic"]["mean"]["top50"] == pytest.approx(67.1236, abs=.0001)
    counts = {level: {k: np.frombuffer(b64decode(v), dtype=np.uint8).astype(int)
                      for k, v in columns.items()} for level, columns in report["scenarios"].items()}
    assert np.all(sum(counts["unit"].values()) <= 150)
    mental = sum(counts["unit"][r["unit_id"]] for r in master["unit"] if r["subject_id"] == "MENTAL_ABILITY")
    assert set(mental) == {9, 10}
    for uid, column in counts["unit"].items():
        children = [r["subtopic_id"] for r in master["subtopic"] if r["unit_id"] == uid]
        assert np.all(sum(counts["subtopic"][key] for key in children) <= column)


def test_scenario_misses_include_skips_and_prefer_mocks(data):
    import pandas as pd
    from backend.workspace_service import _forecast_view

    master, _, _ = data
    row = master["subtopic"][0]
    question = dict(question_id="example", unit_id=row["unit_id"], subtopic_id=row["subtopic_id"])
    attempts = pd.DataFrame([dict(**question, created_at="2026-12-20", time_spent_sec=10, error_tag="NONE",
                                  session_id=session, outcome=outcome)
                             for session, outcome in [("mock","SKIPPED_E"), ("mock","BLANK_PENALTY"),
                                                      ("practice","WRONG")]])
    sessions = pd.DataFrame([dict(session_id="mock", mode="FULL_150_MOCK")])
    result = _forecast_view(dict(master, paper_model=load_snapshot(ROOT, master)),
                            attempts, pd.DataFrame([question]), sessions)
    for level in ("unit", "subtopic"):
        stats = result["mastery"][level][row[level+"_id"]]
        assert stats["attempts"] == 3
        assert stats["mock"] and stats["observations"] == 2
        assert stats["penalized_rate"] == .5
