import json
from pathlib import Path

from backend import workspace_service as ws
from core.practice.question_bank import qb_master
from core.practice.random_sampler import apply_option_order


def test_bihar_explanations_in_review():
    edits = json.loads(Path("core/practice/bihar_qb.json").read_text(encoding="utf8"))
    assert len(edits) == 92
    bank = ws.get_qb_bank()
    active = bank[bank.subject_id == "BIHAR_SPECIAL"].set_index("question_id")
    assert set(active.index) == set(edits) - {
        "QB_ET-0314", "QB_ET-2942", "QB_ET-4946"
    }
    for qid, row in active.iterrows():
        record = dict(row, question_id=qid)
        question = ws._serialize_question(apply_option_order(record, "DCBA"))
        assert question["explanation_source"] == "qb_master"
        assert question["explanation_text"] == qb_master()["rows"][qid]["explanation_text"]
        assert "Update:" not in question["explanation_text"]
        assert question["options"][question["correct_option"]] == row["option_" + row.correct_option.lower()]
    assert active.loc["QB_ET-4038", "correct_option"] == "B"
    assert active.loc["QB_ET-0496", "option_a"] == "411 meters"
    row = active.loc["QB_ET-5423"]
    assert row["option_" + row.correct_option.lower()] == "Shri Krishna Sinha"
