from pathlib import Path

import pandas as pd
import pytest

from core.branches import branch_labels
from core.priorities import build_priorities, coverage, cycle_counts, walk_forward
from core.practice.analytics import select_questions

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evidence():
    return build_priorities(ROOT)


def test_coherence_and_exclusions(evidence):
    statuses = {row["question_id"]: row["status"] for row in evidence["trace"]}
    assert len(statuses) == 1200
    assert statuses["68th_Q22"] == statuses["69th_Q60"] == "deleted"
    assert statuses["71st_Q131"] == "unusable"
    assert statuses["69th_Q2"] == "corpus_only"
    assert next(r for r in evidence["trace"] if r["question_id"] == "69th_Q2")["unit_id"] == "CA_SCI_SPACE_DEFENCE"
    assert statuses["67th_reexam_Q15"] == "quarantined"
    assert all(v == "cancelled" for k, v in statuses.items() if "cancelled" in k)
    assert evidence["usable"] == sum(v in ("curated", "corpus_only") for v in statuses.values())
    assert len(evidence["cycles"]) == 6
    for s in evidence["subject"]:
        for level in ("branch", "unit"):
            children = [r for r in evidence[level] if r["subject_id"] == s["subject_id"]]
            assert sum(r["raw"] for r in children) == s["raw"]
            assert sum(r["mean"] for r in children) == pytest.approx(s["mean"])
    assert sum(r["raw"] for r in evidence["subtopic"]) + evidence["audit"]["missing_topic"] == evidence["usable"]
    assert all(r["mean"] == 0 for r in evidence["subtopic"] if not r["raw"])


def test_paired_cycle_ties_and_no_future_leakage():
    papers = {"a": {"x": 10}, "b": {"x": 8}, "b2": {"y": 12}, "c": {"z": 150}}
    groups = {"a": "1", "b": "2", "b2": "2", "c": "3"}
    cycles = cycle_counts(papers, groups)
    assert cycles["2"] == {"x": 4, "y": 6}
    assert coverage({"x": 5, "y": 5}, cycles["2"], 1) == 5
    folds = walk_forward(cycles, ["x", "y", "z"])
    assert folds[0]["covered"] == 4
    assert folds[3]["covered"] == 0
    assert folds[:3] == walk_forward(dict(list(cycles.items())[:2]), ["x", "y", "z"])
    assert not walk_forward({"1": cycles["1"]}, ["x"])


@pytest.mark.parametrize("bank", ["practice_bank_curated", "qb_practice_bank"])
def test_branch_coverage(bank):
    df = pd.read_parquet(ROOT / f"data/processed/{bank}.parquet")
    labels = branch_labels(df)
    assert {"Modern History", "Medieval History", "Ancient History", "Physics", "Chemistry", "Biology"} <= set(labels)
    if bank == "practice_bank_curated":
        selected = select_questions(df, pd.DataFrame(), mode="DAILY_SUBJECT_DRILL",
                                    filters={"branches": ["Biology"], "include_pre66": True},
                                    n_questions=150)
        assert set(branch_labels(selected)) == {"Biology"}
    else:
        assert {"Environment & Ecology", "Art & Culture"} <= set(labels)


def test_syllabus_and_ca_views(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "archive" / "streamlit"))
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("""
import streamlit as st
import pandas as pd
from pathlib import Path
from core.priorities import build_priorities
from ui.page_syllabus_ref import render_syllabus_ref_page
from ui.priority_view import current_affairs
from core.practice.analytics import eligible_questions
root = Path.cwd()
data = build_priorities(root)
bank = pd.read_parquet(root/'data/processed/practice_bank_curated.parquet')
attempts = pd.DataFrame(columns=['subject_id','outcome','question_id'])
render_syllabus_ref_page(bank, attempts, data, root)
current_affairs(data, eligible_questions(bank[bank.subject_id.eq('CURRENT_AFFAIRS')], '2026-12-13'))
""", default_timeout=30).run()
    assert not at.exception
    at.selectbox[0].select("SCIENCE").run()
    assert not at.exception
    at.radio[0].set_value("Physics").run()
    at.segmented_control[0].set_value("Subtopics").run()
    assert not at.exception
    assert at.selectbox[-1].value.startswith("SCI_PHY_")
    assert any("Fresh Q" in table.value.columns for table in at.dataframe)



def test_diagnostics_consume_empirical_counts(evidence):
    from backend.diagnostics import rank_unit_focus, rank_subtopic_focus
    empty = pd.DataFrame()
    units = rank_unit_focus(empty, empty, evidence)
    topics = rank_subtopic_focus(empty, empty, empty, units, evidence)
    assert len(units) == 43 and len(topics) == 134
    assert {u.unit_id: u.expected_72nd_q for u in units} == {
        u["unit_id"]: round(u["mean"], 2) for u in evidence["unit"]}
    assert all(u.recoverable_marks == 0 for u in units)
