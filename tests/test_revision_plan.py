from fastapi.testclient import TestClient
from backend import routine, workspace_service as ws
from backend.api import app
from core.practice.attempt_store import AttemptStore


def test_all_days():
    assert [r["day"] for r in routine.DAYS] == list(range(1, 25))
    themes = routine.tracker()
    assert len(themes) == 105
    assert themes["105"]["dates"] == [2, 11, 15, 16, 22, 24]
    for cycle in (1, 2, 3):
        assert {n for d in routine.DAYS if routine.cycle(d["day"]) == cycle
                for _, t in d["slots"] for n in routine.theme_numbers(t)} == set(routine.THEMES)
    store = AttemptStore.__new__(AttemptStore)
    store._doc = {}
    for entry in routine.DAYS:
        expected = set()
        for i, (name, _) in enumerate(entry["slots"]):
            sid = routine.subject(name)
            assert sid not in expected
            expected.add(sid)
            draw = routine.draw(entry["day"], i, 25, ws.get_pyq_bank(), ws.get_qb_bank(),
                                store.load_attempts_df(), store.load_sessions_df())
            assert len(set(draw["ids"])) == 25
            assert set(ws._find_questions_by_ids(draw["ids"]).subject_id) == {sid}


def test_recall_ledger(tmp_path, monkeypatch):
    store = AttemptStore(json_path=tmp_path / "ledger.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    client = TestClient(app)
    path = "/api/v1/practice/"
    assert all(d["slots"][2][0] == "Current Affairs" for d in routine.DAYS)
    assert [s[0] for s in routine.DAYS[0]["slots"]] == ["History", "General Science", "Current Affairs", "Bihar Special"]
    assert client.post(path+"plan/1/study", json={"done": ["ECONOMY"]}).status_code == 422
    assert client.post(path+"plan/1/study", json={"done": ["HISTORY"]}).is_success
    snapshot = client.get(path+"plan").json()
    assert snapshot["study"]["1"] == ["HISTORY"] and not snapshot["study"]["2"]
    assert not snapshot["records"]
    for slot in [0, 2]:
        first = client.post(path+"session/start", json=dict(plan_day=1, plan_slot=slot, shuffle_options=True)).json()
        answers = [dict(question_id=q["question_id"], selected_option="A" if q["correct_option"] != "A" else "B",
                        option_order=q["option_order"]) for q in first["questions"]]
        assert client.post(path+"session/submit", json=dict(**first, answers=answers)).is_success
        ledger = client.get(path+"plan").json()["records"][0]
        assert ledger["day"] == 1 and ledger["wrong"] == 25
        errors = client.get(path+"ledger/"+first["session_id"]).json()
        assert len(errors) == 25
        for error in errors:
            q = next(q for q in first["questions"] if q["question_id"] == error["id"])
            assert error["correct"].endswith(q["options"][q["correct_option"]])
        second = client.post(path+"session/start", json=dict(plan_day=14, plan_slot=slot)).json()
        assert second["plan_repeats"] >= 12
        assert not second["timed"]


def test_no_correct_repeats_across_all_three_passes():
    import pandas as pd
    from backend.plan_pool import eligible_rows, identity, scope
    pyq, qb = ws.get_pyq_bank(), ws.get_qb_bank()
    taken = set()
    stems = set()
    for entry in routine.DAYS:
        for i, (name, themes) in enumerate(entry["slots"]):
            sid = routine.subject(name)
            day = entry["day"]
            attempts = pd.DataFrame({"question_id": sorted(taken), "outcome": "CORRECT"})
            draw = routine.draw(day, i, 30, pyq, qb, attempts, pd.DataFrame())
            tags = scope(day, sid, routine.theme_numbers(themes))
            allowed = {qid: (tag, identity(stem)) for qid, tag, stem in eligible_rows(pyq,qb,sid,tags)}
            assert set(tags) == {tag for tag, _ in allowed.values()}, (day, name, tags)
            assert len(draw["ids"]) == 30, (day, name)
            assert not taken.intersection(draw["ids"])
            for qid in draw["ids"]:
                tag, key = allowed[qid]
                assert key not in stems
                stems.add(key)
                taken.add(qid)
            if sid == "CURRENT_AFFAIRS" and day in (12,13,19,20,24):
                assert set(tags) <= {"people", "aug", "nov"}
            if day == 16 and sid == "MENTAL_ABILITY":
                assert sum(allowed[q][0] == "pyq16" for q in draw["ids"]) == 10
    assert len(taken) == 2940


def test_outcomes_and_exhaustion():
    import pandas as pd
    import pytest
    from backend.plan_pool import select, eligible_rows
    empty = pd.DataFrame()
    rows = list(eligible_rows(empty,empty,"CURRENT_AFFAIRS",["3"]))
    ids = [r[0] for r in rows]
    def draw(records):
        return select(empty,empty,"CURRENT_AFFAIRS",["3"],25,
                      pd.DataFrame(records,columns=["question_id","outcome"]),[],15)
    blocked = list(zip(ids[:4],["CORRECT","SKIPPED_E","BLANK_PENALTY","WRONG"]))
    selected, repeats = draw(blocked)
    assert not set(ids[:3]).intersection(selected)
    assert ids[3] in selected and repeats == 1
    assert ids[3] not in draw(blocked+[(ids[3],"CORRECT")])[0]
    with pytest.raises(ValueError, match="At least 20"):
        draw([(i,"CORRECT") for i in ids])
    with pytest.raises(ValueError, match="At least 20"):
        select(empty,empty,"CURRENT_AFFAIRS",["3"],25,empty,ids,15)
