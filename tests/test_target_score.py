from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import workspace_service as ws
from backend.api import app
from backend.study_guide import respond, GuideRequest
from core.portfolio_optimisation.target_score import (
    allocate, evidence, required_correct, _simulate, study_calendar,
)
from core.practice.attempt_store import AttemptStore


@pytest.mark.parametrize("target", [100, 110])
def test_score_lattice_and_tutor(target):
    for attempted in range(target, 151):
        threshold = required_correct(target, attempted)
        assert 4*(threshold-1) - attempted < 3*target <= 4*threshold - attempted
    reply = respond(GuideRequest(question=f"How do I score {target}+ marks in BPSC?"),
                    SimpleNamespace(store=object(), is_configured=False))
    assert str(required_correct(target, 150)) in reply["answer"]
    assert str(required_correct(target, 130)) in reply["answer"]


def test_allocation_is_discrete_optimum_and_goal_inversion():
    gains = np.array([4., 3., 5.])
    costs = np.array([1., 2., 6.])
    value = lambda h: gains @ (1 - np.exp(-h/costs))
    hours, reached = allocate(gains, costs, 3, start=95, goals=(95, 100, 110))
    oracle = max(value(np.array(p)*.5) for p in product(range(7), repeat=3) if sum(p) == 6)
    assert value(hours) == pytest.approx(oracle)
    assert sum(hours) == 3
    assert reached[95] == 0 and reached[110] is None
    at, _ = allocate(gains, costs, reached[100])
    before, _ = allocate(gains, costs, reached[100]-.5)
    assert value(before) < 5 <= value(at)
    with pytest.raises(ValueError):
        allocate(gains, costs, 1.1)


def sample(mocks=3, repeated=False):
    rows, papers = [], []
    for m in range(mocks):
        stamp = f"2026-12-{m+1:02d}T11:00:00+00:00"
        papers.append(dict(session_id=str(m), mode="RECONSTRUCTED_MOCK",
                           completed_at=stamp, exclude_from_score_pace=False))
        for i in range(150):
            rows.append(dict(session_id=str(m), created_at=stamp, question_id=f"{0 if repeated else m}_{i}",
                             confidence_tag="SURE" if i < 75 else "GUESS",
                             unit_id="A" if i < 75 else "B",
                             outcome="CORRECT" if i < 75 else "WRONG" if i < 149 else "BLANK_PENALTY"))
    return pd.DataFrame(rows), pd.DataFrame(papers)


def test_spacing_preserves_hours_and_interleaves_topics():
    from datetime import date
    from collections import Counter
    rows = [dict(id="a", hours=4), dict(id="b", hours=2), dict(id="c", hours=.5)]
    agenda = study_calendar(rows, date(2026, 12, 30), 5)
    assert len(agenda) == 5 and agenda[-1]["date"] == "2027-01-03"
    blocks = [b for day in agenda for b in day["blocks"]]
    assert Counter(b["id"] for b in blocks) == {"a": 8, "b": 4, "c": 1}
    assert sum(not b["review"] for b in blocks) == 3
    assert all(2 <= len(d["blocks"]) <= 3 for d in agenda)
    assert study_calendar(rows, date.today(), 0) == []


def test_only_unseen_mock_answers_and_forward_scoring():
    fit = evidence(*sample(repeated=True), ["A","B"], {})
    assert fit.pooled and fit.summary["mocks"] == 1 and fit.summary["repeats"] == 300
    assert fit.summary["last"]["blanks"] == 1
    assert evidence(*sample(2), ["A","B"], {}).pooled
    fit = evidence(*sample(), ["A","B"], {})
    assert fit.personal and not fit.pooled
    assert fit.summary["checks"] == 2
    assert fit.probabilities()[0, 0] > fit.probabilities()[1, 0]
    assert fit.summary["calibration"][1]["high"] < .25
    papers = np.tile([75,75,0], (30,1))
    before, after = _simulate(papers, fit, np.full(3, .5))
    assert after["central80"][0] > before["central80"][1]
    rows, exams = sample(1)
    exams["mode"] = "LEARN"
    assert not evidence(rows, exams, ["A","B"], {}).personal
    rows, exams = sample(1)
    exams["exclude_from_score_pace"] = True
    assert not evidence(rows, exams, ["A","B"], {}).personal
    rows, exams = sample(1)
    assert not evidence(rows.iloc[:130], exams, ["A","B"], {}).personal
    previous = rows.iloc[:76].assign(session_id="practice", created_at="2026-11-01")
    assert not evidence(pd.concat([previous, rows]), exams, ["A","B"], {}).personal


@pytest.fixture
def client(tmp_path, monkeypatch):
    store = AttemptStore(json_path=tmp_path/"ledger.json", database_url="", github_token="", github_repo="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    monkeypatch.setattr(store, "maybe_recover_postgres", lambda: None)
    return TestClient(app), store


def test_scenarios_and_boundaries(client):
    api, _ = client
    route = "/api/v1/syllabus/score-plan"
    for args in ["hours=-1", "hours=1.2", "hours=5001", "correct=130&skips=21", "correct=151"]:
        assert api.get(route+"?"+args).status_code == 422
    for right, skipped, marks in [(150,0,150), (0,150,0), (0,0,-50)]:
        plan = api.get(route+f"?hours=0&correct={right}&skips={skipped}").json()
        assert plan["before"] == plan["after"]
        assert plan["before"]["mean"] == pytest.approx(marks)
        assert plan["before"]["central80"] == [marks, marks]
        assert not plan["personal"]
    plan = api.get(route+"?hours=250&correct=110").json()
    assert plan["before"]["mean"] == pytest.approx(290/3)
    assert 100 < plan["after"]["mean"] < 110
    assert sum(r["hours"] for r in plan["rows"]) == 250
    assert sum(r["gain"] for r in plan["rows"]) == pytest.approx(plan["after"]["mean"]-290/3)
    assert plan["slow"] < plan["after"]["mean"] < plan["fast"]
    assert plan["residual"] > plan["unknown"] > 0
    assert plan["after"]["chance"]["100"] >= plan["after"]["chance"]["110"]
    for target in plan["targets"]:
        for shift in [0,-1]:
            alt = api.get(route+f"?hours=250&correct={target['baseline']+shift}").json()
            assert (alt["after"]["mean"] >= target["mark"]) == (shift == 0)


def test_reconstructed_mocks_refresh_and_feed_the_estimator(client):
    api, _ = client
    def new_mock():
        response = api.post("/api/v1/practice/session/start",
                            json={"pool":"MOCK", "mode":"MOCK", "exam_cycle":"Reconstructed"})
        assert response.status_code == 200
        return response.json()
    first = new_mock()
    assert len(first["questions"]) == 150 and first["duration_limit_sec"] == 7200
    assert first["enforce_blank_penalty"] and first["timed"] and not first["instant_feedback"]
    answers = [{"question_id": q["question_id"], "selected_option":"A" if i else "",
                "confidence_tag":"GUESS"} for i,q in enumerate(first["questions"])]
    ws.submit_practice_session({"session_id":first["session_id"], "mode":first["mode"],
        "started_at":first["started_at"], "answers":answers, "duration_sec":6500})
    second = new_mock()
    known = {q["question_id"] for q in first["questions"]}
    assert sum(q["question_id"] not in known for q in second["questions"]) >= 75
    plan = api.get("/api/v1/syllabus/score-plan").json()
    assert plan["personal"] and plan["evidence"]["fresh"] == 150
    assert plan["evidence"]["last"]["blanks"] == 1
    manual = api.get("/api/v1/syllabus/score-plan?include_mocks=false&correct=120").json()
    assert not manual["personal"] and manual["before"]["mean"] == pytest.approx(110)


def test_minimum_set_against_all_combinations():
    from itertools import combinations
    from core.portfolio_optimisation.target_score import minimum_units
    units = [dict(subject_id=i%2, unit_id=i, probability=p)
             for i,p in enumerate([.97,.98,.76,.88,.81])]
    counts = np.array([[2,3,7,8,4],[3,4,8,5,4]])
    for target in range(1,21):
        plan = minimum_units(units, counts, .9, target)
        options = []
        for k in range(2,6):
            for group in combinations(range(5), k):
                if len({i%2 for i in group}) < 2:
                    continue
                marks = counts[:,group].sum(1).mean()*2.6/3
                if marks >= target:
                    options.append((-k,min(units[i]["probability"] for i in group),marks))
        assert (-len(plan["selected"]),plan["floor"],plan["marks"]) == pytest.approx(max(options))


def test_notes_structured_online_and_offline():
    from backend.study_synthesizer import synthesize_tutor_notes
    def generate(prompt, schema, model):
        assert "PYQ evidence" in prompt
        return schema(answer="Notes: 1. First. 2. Second.", traps=["Check dates."], recall=["Which year?"]), []
    query = "Give me exam oriented notes on Bihar Modern History"
    coach = SimpleNamespace(is_configured=True, fast_model="stub", _call_structured=generate)
    answer, *_, fallback = synthesize_tutor_notes(query, [], coach)
    assert not fallback and "\n- Second." in answer and "### Exam traps" in answer
    def fail(*args, **kwargs):
        raise TimeoutError()
    coach._call_structured = fail
    for mode in ["Notes", "Research"]:
        ans = respond(GuideRequest(question=query, mode=mode), coach)["answer"]
        assert "### PYQ evidence" in ans and "Jagdishpur" in ans and "### Recall" in ans
        assert "state animal" not in ans
