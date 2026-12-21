import json
from types import SimpleNamespace

import pytest

from backend.bpsc_help import HOME, MARKING, exam_help
from backend.study_guide import GuideRequest, respond


def ask(text, **kwargs):
    coach = SimpleNamespace(is_configured=False, store=object())
    return respond(GuideRequest(question=text, language="en", **kwargs), coach)


def test_general_questions_do_not_launch_tests():
    assert "48 seconds" in ask("How many questions are there in BPSC Prelims?")["answer"]
    assert "Bihar" in ask("Walk me through the BPSC prelims syllabus")["answer"]
    assert "written answer" in ask("How should I prepare for BPSC Mains?")["answer"]
    assert "district profile" in ask("BPSC interview preparation")["answer"]
    assert "five historical" in ask("Explain the V5 paper forecast")["answer"]
    assert exam_help(GuideRequest(question="Give me a test on the BPSC syllabus")) is None
    assert exam_help(GuideRequest(question="Explain Option E", question_id="x")) is None
    assert exam_help(GuideRequest(question="Explain negative marking", mode="Teach back")) is None


def test_marks_and_hindi():
    result = ask("100 correct, 30 wrong, 15 skipped, 5 blank")
    assert "88.33" in result["answer"]
    assert result["sources"][0]["url"] == MARKING
    assert "exceed" in ask("130 right and 21 wrong")["answer"]
    hindi = GuideRequest(question="बीपीएससी में कितने प्रश्न हैं?", language="hi")
    assert "150 प्रश्न" in exam_help(hindi)[0]["answer"]


def test_category_followup_and_missing_data():
    context = json.dumps([dict(role="user", content="71st cutoff")])
    assert "82.33" in ask("What about EWS?", context=context)["answer"]
    assert "NA / NA" in ask("SC cutoff for 71st BPSC")["answer"]
    assert "outside" in ask("72nd BPSC cutoff")["answer"]
    assert "can’t verify" in ask("latest BPSC cutoff")["answer"]


@pytest.mark.parametrize("host,verified", [("bpsc.bihar.gov.in", True), ("bpsc.bihar.gov.in.example.org", False)])
def test_notice_requires_grounding(host, verified):
    def search(prompt, schema, model, use_search):
        assert use_search
        return schema(answer="Example official notice"), [{"url": "https://" + host + "/notice.pdf"}]
    coach = SimpleNamespace(is_configured=True, store=object(), fast_model="test", _call_structured=search)
    result = respond(GuideRequest(question="72nd BPSC exam date?", language="en"), coach)
    if verified:
        assert result["kind"] == "research"
    else:
        assert result["sources"][0]["url"] == HOME
        assert "Example" not in result["answer"]
