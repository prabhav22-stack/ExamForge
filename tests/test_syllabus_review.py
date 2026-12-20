"""Check label provenance, future-paper isolation and selective classification."""
import json
from pathlib import Path

import numpy as np

from core.classification.syllabus_review import choose, suggest
from core.classification.taxonomy_classifier import ZeroLLMTaxonomyClassifier
from core.priorities import history
from core.pyq_labels import read_decisions
from scripts.review_syllabus import rows, evaluate
from scripts.export_bpsc_dashboard import export

ROOT = Path(__file__).resolve().parents[1]


def test_stop_at_first_ambiguous_parent():
    registry = [[{"subject_id": "A"}, {"subject_id": "B"}],
                [{"subject_id": "A", "unit_id": "U"}, {"subject_id": "A", "unit_id": "V"}],
                [{"unit_id": "U", "subtopic_id":"X"},{"unit_id":"V", "subtopic_id":"Y"}]]
    result = choose([np.array(x) for x in [[.9,.1],[.55,.54],[.99,.01]]],registry)
    assert result["suggested_subject_id"] == "A"
    assert result["suggested_unit_id"] == result["suggested_subtopic_id"] == ""
    assert result["best_subtopic_id"] == "X"


def test_registry_classifier_does_not_invent_a_leaf():
    clf = object.__new__(ZeroLLMTaxonomyClassifier)
    clf.abstention_margin = .08
    for scores in [[], [("a",0)], [("a",.9),("b",.9)], [("a",.30),("b",.27)]]:
        clf._score_subtopics = lambda *args: scores
        assert clf._pick_subtopic("u","text","text") == ""
    clf._score_subtopics = lambda *args: [("a",.9), ("b",.1)]
    assert clf._pick_subtopic("u","text","text") == "a"


def test_duplicate_text_and_target_labels_never_drive_suggestions():
    data, _ = rows(ROOT)
    q = data[0]
    blank = dict(q, subject_id="FAKE", unit_id="FAKE", subtopic_id="FAKE")
    original = suggest(ROOT,data[1:6],[q])
    assert original == suggest(ROOT,[blank]+data[1:6],[blank])
    assert original[0]["neighbor"] != q["question_id"]


def test_reviewed_paths_and_study_concepts():
    changes = json.loads((ROOT/"data/registry/syllabus_changes_v3.json").read_bytes())
    reviewed = read_decisions(ROOT)
    for change in changes:
        d = reviewed[change["question_id"]]
        assert d["source_hash"] == change["source_hash"]
        assert [d[k] for k in ("subject_id","unit_id","subtopic_id")] == change["after"]
    _, _, audit, _, trace = history(ROOT)
    assert audit["missing_topic"] == audit["study_concepts"] == 49
    active = {r["question_id"]:r for r in trace if r["status"] in ("curated","corpus_only")}
    assert len(active) == 1006
    assert active["70th_Q38"]["subtopic_id"] == "POL_EXEC_UNION_STATE"
    assert active["68th_Q137"]["subject_id"] == "SCIENCE"
    assert active["71st_Q98"]["subtopic_id"] == "HIS_COL_CONQUEST_ACTS"
    for row in active.values():
        assert bool(row.get("study_concept")) != bool(row["subtopic_id"])


def test_classifier_benchmark_and_offline_dashboard():
    frame, metrics = evaluate(ROOT)
    assert frame.question_id.is_unique
    assert set(frame.cycle) == {"67th","68th","69th","70th","71st"}
    assert not any(frame[frame.cycle=="70th"].neighbor.str.startswith("70th"))
    assert not any(frame[frame.cycle!="71st"].neighbor.str.startswith("71st"))
    snapshot = json.loads((ROOT/"data/processed/paper_forecast.json").read_bytes())
    assert snapshot["classification"] == metrics
    for stats in metrics["all"].values():
        assert 0 < stats["accepted"] < stats["scored"]
        assert stats["model_hits"] > stats["profile_hits"]
    html = export(ROOT)
    assert "@@" not in html and "Pulsars and neutron stars" in html
    assert html.count('data-level="subtopic"') == 134 and html.count('data-level="unit"') == 43
    assert "Robust trend" in html and "Classification audit" in html
