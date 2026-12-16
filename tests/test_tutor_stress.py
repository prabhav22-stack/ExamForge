"""Offline tutor stress and regression cases. Never writes to the learner ledger."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from backend import study_guide as g
from backend.workspace_service import AttemptStore


def ask(question, mode="Auto", coach=None):
    return g.respond(g.GuideRequest(question=question, mode=mode),
                     coach or SimpleNamespace(is_configured=False))


@pytest.mark.parametrize("prefix", ["Give me", "Build", "Generate", "Start", "Prepare"])
@pytest.mark.parametrize("count", [1, 5, 10, 30, 50, 100])
def test_size(prefix, count):
    r = ask(f"{prefix} a {count}-question test on Indian national movement 1929-1942 and assess my performance")
    assert r["limit"] == min(150, count)
    assert r["start_now"] == (count <= len(r["items"]))
    assert len({i["id"] for i in r["items"]}) == len(r["items"])


@pytest.mark.parametrize("prompt", ["Give me 0 questions on Gandhi", "Give me 9999 questions on Gandhi",
    "Give me -5 questions on Gandhi", "Give me a test on national movement 1942-1929",
    "   ", "Don't start a test on Gandhi, assess my performance", "Do not give me a test on Gandhi"])
def test_invalid_or_negated(prompt):
    result = ask(prompt)
    assert not result["items"] and not result.get("start_now")


@pytest.mark.parametrize("prompt", ["Retry confident errors", "Pace drill", "Quiz me on guessed answers",
                                    "Retry mistakes", "Practice bookmarks", "Delayed retest", "Retry due questions"])
def test_empty_history(prompt, tmp_path):
    store = AttemptStore(json_path=tmp_path/"empty.json", database_url="", github_token="")
    r = ask(prompt, coach=SimpleNamespace(is_configured=False, store=store))
    assert r["kind"] == "test" and not r["items"] and "No" in r["answer"]


def test_parallel_reads():
    g.index("QB")
    def run(n):
        r = ask(f"Give me {n} questions on Indian national movement 1929-1942 and assess me")
        return r["limit"], len(r["items"][:n])
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(run, list(range(1, 31))*2)) == [(n,n) for n in range(1,31)]*2


def test_bad_sources_and_empty_deck():
    coach = SimpleNamespace(is_configured=True, fast_model="stub",
        _call_structured=lambda *a, **kw: (g.Research(answer="sample"), [None, {}, {"url":None}, {"url":"https://"}]))
    assert ask("Latest Bihar news", coach=coach)["kind"] == "answer"
    coach._call_structured = lambda *a: (g.Deck(cards=[]), [])
    assert ask("Flashcards on Gandhi", coach=coach)["kind"] == "answer"


def test_malformed_model_output():
    def broken(*args):
        raise ValueError("invalid JSON")
    coach = SimpleNamespace(is_configured=True, fast_model="stub", _call_structured=broken)
    assert ask("Give me 5 questions on Gandhi", coach=coach)["items"]


@pytest.mark.parametrize("mode", ["Notes", "Auto", "Teach back", "Flashcards", "Research"])
def test_modes(mode):
    def model(prompt, schema, *args, **kwargs):
        if schema == g.Deck:
            card = g.Card(front="Question", back="Answer")
            return g.Deck(cards=[card, card, g.Card(front=" ", back="blank")]), []
        if schema == g.Research:
            return g.Research(answer="Result"), [{"url":"https://example.org"}]*2
        return g.GuidePlan(action="notes" if mode=="Notes" else "answer", text="Explanation",
                           topic="", phrases=[], count=0), []
    coach = SimpleNamespace(is_configured=True, fast_model="stub", _call_structured=model,
                            _call_text=lambda *args: "Hint")
    result = ask("Gandhi", mode, coach)
    assert result["answer"] and not result["items"]
    if mode == "Flashcards":
        assert len(result["cards"]) == 1
    if mode == "Research":
        assert result["sources"] == [{"url":"https://example.org", "title":"example.org"}]
