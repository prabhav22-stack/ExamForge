from pathlib import Path

import pandas as pd
import pytest

from core.pyq_labels import read_decisions, check_source
from core.practice.question_bank import load_question_bank
from scripts.audit_pyq_labels import audit

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report():
    return audit(ROOT)


def test_static_ca_boundary(report):
    for qid in ["69th_Q6", "69th_Q113", "70th_Q106", "70th_Q123", "71st_Q12"]:
        row = report.loc[qid]
        assert row.is_current_affairs and not row.runtime
        assert row.forecast in {"curated", "corpus_only"}
    # Biology concepts remain static despite a topical hook.
    assert report.loc["69th_Q25"].subject_id == "SCIENCE"
    assert report.loc["68th_Q19"].subject_id == "ECONOMY"
    assert report.loc["70th_Q49"].subject_id == "BIHAR_SPECIAL"
    assert report.loc["69th_Q44"].forecast == "outside_taxonomy"
    assert report.loc["71st_Q14"].subject_id == "BIHAR_SPECIAL"


def test_recovered_paper_slots_and_held_practice(report):
    assert report.loc["67th_reexam_Q115"].subtopic_id == "GEO_PHYS_CLIMATOLOGY"
    assert report.loc["70th_reexam_Q85"].unit_id == "HIS_REFORMS_PRESS_EDUCATION"
    assert report.loc["70th_reexam_Q86"].forecast == "quarantined"
    assert not report.loc[report.practice_hold.ne(""), "runtime"].any()
    assert not report.loc[report.forecast.eq("deleted"), "runtime"].any()
    assert report.loc["EDU_EDU_ANCIENT_HISTORY_56-59th_Q080"].unit_id == "BHR_HISTORY_CULTURE"


def test_source_change_invalidates_label():
    d = read_decisions(ROOT)["69th_Q6"]
    row = pd.read_parquet(ROOT / "data/processed/practice_bank_curated.parquet").fillna("")
    item = row.set_index("question_id", drop=False).loc["69th_Q6"].to_dict()
    check_source(item, d)
    with pytest.raises(ValueError, match="Source changed"):
        check_source(dict(item, option_a="Changed"), d)


def test_rebuild_and_archive_agree_with_runtime(report):
    bank = load_question_bank(ROOT, include_obsolete_ca=True).set_index("question_id")
    assert bank.loc["69th_Q6"].subject_id == "CURRENT_AFFAIRS"
    assert not bank.loc["69th_Q6"].is_active_practice
    assert "70th_Q130" not in bank.index
    for field in ("subject_id", "unit_id", "subtopic_id"):
        active = report[report.runtime]
        assert bank.loc[active.index, field].fillna("").tolist() == active[field].tolist()
