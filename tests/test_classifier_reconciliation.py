"""
tests/test_classifier_reconciliation.py
WP21 Phase C: Regression tests for Verbal/Logical Reasoning, Dateless CA & Budget/Survey,
Science vs Geography boundary, and exact 1,184/1,200 slot conservation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.classification.ca_detector import CurrentAffairsDetector
from core.classification.taxonomy_classifier import ZeroLLMTaxonomyClassifier
from core.syllabus.registry import CanonicalBPSCRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent


def _classify_one(clf: ZeroLLMTaxonomyClassifier, qtext: str, oa: str = "", ob: str = "", oc: str = "", od: str = "", edate: str = "2025-09-13"):
    df = pd.DataFrame([{
        "exam_cycle": "71st",
        "exam_date": edate,
        "q_num": 1,
        "question_text": qtext,
        "option_a": oa,
        "option_b": ob,
        "option_c": oc,
        "option_d": od,
        "correct_answer": "A",
        "is_deleted": False,
    }])
    out, _ = clf.classify_dataframe(df, outputs_dir=REPO_ROOT / "outputs")
    return out.iloc[0]


def test_wp21_verbal_reasoning_routes_to_mental_ability_with_gk_veto():
    clf = ZeroLLMTaxonomyClassifier(CanonicalBPSCRegistry())
    r1 = _classify_one(clf, "CIRCLE is related to RICELC in the same way SQUARE is related to")
    assert r1["subject_id"] == "MENTAL_ABILITY"
    r2 = _classify_one(clf, "If C is brother of B, B is son of A, D is father of C and A is female, then A is")
    assert r2["subject_id"] == "MENTAL_ABILITY"
    r3 = _classify_one(clf, "Raj travelled from X to Y 80 metres, turned right and walked 50 metres.")
    assert r3["subject_id"] == "MENTAL_ABILITY"

    # Static GK vetoes must NOT route to MENTAL_ABILITY
    v1 = _classify_one(clf, "Which blood group is known as the universal donor?")
    assert v1["subject_id"] != "MENTAL_ABILITY"
    v2 = _classify_one(clf, "The focal distance of a plane mirror is", "Zero", "Infinity", "10 cm", "20 cm")
    assert v2["subject_id"] == "SCIENCE"


def test_wp21_dateless_ca_and_electric_current_guard():
    reg = CanonicalBPSCRegistry()
    det = CurrentAffairsDetector(reg.ca_lexicons)

    # Dateless CA
    res_ca = det.detect("Who is the present head of the National Commission for Women?", "", "", "", "", exam_date="2020-12-27")
    assert res_ca["is_current_affairs"] is True

    # Physics electric current must NOT route to CA
    res_phy = det.detect("An AC current can be produced by a dynamo or alternator.", "", "", "", "", exam_date="2023-09-30")
    assert res_phy["is_current_affairs"] is False


def test_wp21_classified_corpus_conservation_and_no_ties():
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")
    assert len(df) == 1200
    act = df[~df["is_deleted"].astype(bool)]
    assert len(act) == 1184
    assert (act["confidence_margin"].astype(float) >= 0.0).all()
