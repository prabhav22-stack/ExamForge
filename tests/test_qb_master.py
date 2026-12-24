import random
from pathlib import Path

import pandas as pd

from backend import workspace_service as ws
from core.practice.question_bank import apply_qb_master, qb_master
from core.practice.random_sampler import maybe_shuffle_options


def test_option_references_stay_in_place():
    for answer in ("Both (A) and (B)", "B + C", "(A) + (C) Both", "A and B", "Both B + C"):
        row = dict(option_a="First", option_b="Second", option_c="Third",
                   option_d=answer, correct_option="D")
        assert maybe_shuffle_options(row, random.Random(0)) == row
    row["option_d"] = "Fourth"
    assert maybe_shuffle_options(row, random.Random(0))["option_order"] == "CABD"


def test_complete_master_overlay():
    raw = pd.read_parquet(Path("data/processed/qb_practice_bank.parquet"))
    edited = apply_qb_master(raw.copy())
    assert len(edited) == edited.question_id.nunique() == 7099
    assert set(edited.question_id) == set(qb_master()["rows"])
    assert edited.explanation_text.str.strip().ne("").all()
    assert not edited.explanation_text.str.contains("ExamForge Complete Explained").any()
    assert edited.explanation_structured_json.eq("").all()
    assert edited.subject_id.equals(raw.subject_id)
    assert edited.unit_id.equals(raw.unit_id)
    assert edited.is_active_practice.equals(raw.is_active_practice)
    rng = random.Random(42)
    for row in edited.to_dict("records"):
        opts = [row["option_"+letter] for letter in "abcd"]
        assert len(set(opts)) == 4 and all(opts)
        shuffled = maybe_shuffle_options(row, rng)
        assert shuffled["option_"+shuffled["correct_option"].lower()] == row["option_"+row["correct_option"].lower()]
    active = ws.get_qb_bank().set_index("question_id")
    assert not set(active.index).intersection(qb_master()["held"])
    assert active.loc["QB_ET-5028", "option_" + active.loc["QB_ET-5028","correct_option"].lower()] == "Upper mantle"
    import gzip
    import json
    with gzip.open("core/practice/qb_master.json.gz", "rt", encoding="utf8") as f:
        original = json.load(f)
    sources = qb_master()["sources"]
    from core.practice.release_holds import held_question_ids
    audited = json.loads(Path("core/practice/qb_audited.json").read_text(encoding="utf8"))
    assert len(audited) >= 256
    assert set(original["held"]) == (set(sources) - set(audited)) | set(qb_master()["held"])
    assert set(sources) - set(active.index) == set(audited) & held_question_ids()
    for qid, url in sources.items():
        if qid not in active.index:
            continue
        question = ws._serialize_question(dict(active.loc[qid], question_id=qid))
        assert question["ca_source_url"] == url
        assert question["explanation_text"] == qb_master()["rows"][qid]["explanation_text"]
    assert active.loc["QB_ET-5017","correct_option"] == "D"
    assert active.loc["QB_ET-5508","option_b"] == "3 4 1 2"
    assert "Zambia" in active.loc["QB_ET-1411","stem_en"]
    assert "Chaitya Bhumi" in active.loc["QB_ET-7211","stem_en"]
