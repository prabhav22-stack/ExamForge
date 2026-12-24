import json
from fastapi.testclient import TestClient
from backend import workspace_service as ws
from backend.api import app
from core.practice.attempt_store import AttemptStore
from core.practice.github_store import merge_ledger_docs


def test_saved_tests(tmp_path, monkeypatch):
    def reopen():
        return AttemptStore(json_path=tmp_path/"saved.json", database_url="", github_token="", github_repo="")
    store = reopen()
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    client = TestClient(app)
    route = "/api/v1/practice/session/"
    ids = list(ws.get_qb_bank().question_id[:3])
    drafts = {}
    for i in range(4):
        sid = "test-" + str(i)
        draft = dict(session_id=sid, question_ids=ids, current_index=i%3,
                     answers={ids[0]: "ABCD"[i]}, q_times={ids[0]: 12+i},
                     marked=[ids[1]], option_orders={ids[0]: "DCBA"},
                     rough_work={ids[1]: sid}, elapsed_sec=12+i, timed=True,
                     duration_limit_sec=900, instant_feedback=False)
        drafts[sid] = draft
        assert client.post(route+"draft", json=draft).is_success
    store = reopen()
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    summaries = client.get("/api/v1/practice/plan").json()["drafts"]
    assert [d["id"] for d in summaries] == list(reversed(drafts))
    for sid, draft in drafts.items():
        restored = client.get(route+"resume", params={"session_id":sid}).json()
        assert [q["question_id"] for q in restored["questions"]] == ids
        for key, value in draft.items():
            assert restored["resume"][key] == value
    assert client.delete(route+"draft?session_id=test-1").is_success
    assert client.post(route+"draft", json=drafts["test-1"]).status_code == 409
    assert client.get(route+"resume?session_id=test-1").status_code == 409
    assert len(reopen().draft_sessions()) == 3
    draft = drafts["test-0"]
    answers = [dict(question_id=q, selected_option="A", time_spent_sec=3,
                    option_order=draft["option_orders"].get(q, "ABCD")) for q in ids]
    assert client.post(route+"submit", json=dict(session_id="test-0", answers=answers)).is_success
    assert "_test_draft:test-0" not in reopen()._doc["user_settings"]
    assert client.post(route+"draft", json=draft).status_code == 409
    assert {d["session_id"] for d in reopen().draft_sessions()} == {"test-2","test-3"}


def test_legacy_drafts_and_conflicting_devices(tmp_path):
    store = AttemptStore(json_path=tmp_path/"legacy.json", database_url="", github_token="", github_repo="")
    def draft(i):
        return dict(session_id=str(i), questions=[{"question_id":"QB_ET-0001"}], draft_saved_ts=i)
    store._doc["user_settings"].update(_draft_session_json=json.dumps(draft(2)),
                                       _parked_session_json=json.dumps(draft(1)))
    assert len(store.draft_sessions()) == 2
    store.save_draft_session(draft(3))
    remote = json.loads(json.dumps(store._doc))
    store.clear_draft_session("2")
    remote["user_settings"]["_test_draft:4"] = json.dumps(draft(4))
    store._doc = merge_ledger_docs(store._doc, remote)
    assert [d["session_id"] for d in store.draft_sessions()] == ["4","3","1"]
