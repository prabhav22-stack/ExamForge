"""Revision evidence is optional, label-independent and auditable."""
from pathlib import Path

import numpy as np
import pytest

from core.classification.booklet_support import RevisionEvidence
from core.classification.syllabus_review import FIELDS, suggest, taxonomy
from scripts.review_syllabus import evaluate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evidence():
    return RevisionEvidence(ROOT)


def test_passage_evidence_ignores_answers_and_labels(evidence):
    q = {"stem_en": "Fundamental Rights and Directive Principles of State Policy"}
    scores, links = evidence.match([q, dict(q, subject_id="SCIENCE", answer="B"),
                                    {"stem_en":"xyzzyunknownword"}])
    assert len(evidence.sources) == 8 and evidence.skipped > 0
    assert np.array_equal(scores[0], scores[1])
    assert links[0] == links[1] and links[0]["booklet"] == "POLITY_UDAAN"
    assert 1 <= links[0]["pdf_start"] <= links[0]["pdf_end"]
    assert not scores[2].any() and not links[2]


def test_uncovered_subject_keeps_original_prediction(evidence):
    q = {"question_id":"calendar", "stem_en":"Monday in 2024, what day of the week?"}
    prediction = suggest(ROOT, [], [q], evidence)[0]
    assert prediction["best_subject_id"] == "MENTAL_ABILITY"
    assert not prediction["booklet_used"]


def test_paired_booklet_replay(evidence):
    frame, report = evaluate(ROOT, evidence)
    registry = taxonomy(ROOT)
    for i, field in enumerate(FIELDS):
        stats = report["all"]
        delta = stats["changes"][field]
        assert stats["assisted"][field]["model_hits"] - stats["original"][field]["model_hits"] == delta["fixed"] - delta["lost"]
        if i:
            parent = FIELDS[i-1]
            mapping = {r[field]: r[parent] for r in registry[i]}
            assert frame["best_"+field].map(mapping).eq(frame["best_"+parent]).all()
    assert frame.loc[frame.booklet_used, "pdf"].notna().all()
    assert not frame.loc[~frame.booklet_used, "best_unit_id"].ne(
        frame.loc[~frame.booklet_used, "original_best_unit_id"]).any()
