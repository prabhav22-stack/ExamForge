from fastapi.testclient import TestClient
from backend import routine, workspace_service as ws
from backend.api import app
from core.practice.attempt_store import AttemptStore


def test_all_days():
    assert [r["day"] for r in routine.DAYS] == list(range(1, 25))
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
    for slot in [0, 1]:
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
