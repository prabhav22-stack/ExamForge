import pytest

from scripts.content_audit import calculate, final_keys, read_bank, reconcile, approved
from scripts.review_content import draft, packet, sign
from scripts.monthly_ca import parse


def test_series_and_deletions():
    table = final_keys()
    assert len(table) == 28
    assert [table["68th", s][n-1] for s, n in zip("ABCD", [150, 33, 85, 122])] == list("CABC")
    assert table["68th", "A"][21] == "-"
    for row in read_bank().to_dict("records"):
        assert reconcile(row, table) in {"matched", "unmapped", "deleted"}
        if reconcile(row, table) == "deleted":
            assert not row["is_active_practice"]


def test_calculations_ignore_stored_keys():
    rows = read_bank().set_index("question_id")
    for uid, value in {"66th_Q148":"3 and 2", "66th_Q150":"194481",
                       "67th_cancelled_Q141":"6","67th_cancelled_Q143":"628, 372",
                       "68th_Q150":"428"}.items():
        assert calculate(rows.loc[uid].stem_en) == value
    assert calculate("Ambiguous arithmetic") == ""


def test_review_requires_distinct_reviewer_and_exact_version():
    row = read_bank().query("question_id == 'QB_ET-2557'").iloc[0].to_dict()
    item = packet(row)
    assert "correct_option" not in item
    item.update(answer="Solar mass", source="https://science.nasa.gov/exoplanets/what-is-a-light-year/",
                locator="First paragraph", author="editor", rationale=row["explanation_text"])
    with pytest.raises(ValueError):
        draft(row, item)
    item.update(answer="Light Year")
    item = draft(row, item)
    item.update(reviewer="editor", verdict="approved")
    with pytest.raises(ValueError):
        sign(row, item)
    item.update(reviewer="second")
    assert approved(row, sign(row, item))
    assert not approved(dict(row, option_a="Changed"), item)


def test_feed_domains_and_titles():
    rss = """<rss><channel><item><title>Monetary policy update</title>
    <link>https://rbi.org.in/news/1</link></item></channel></rss>"""
    assert list(parse("RBI", rss))[0]["source"] == "https://rbi.org.in/news/1"
    assert not list(parse("RBI", rss.replace("rbi.org.in","rbi.org.in.example.com")))
    html = '<a href="/launch.html">New mission announcement for launch</a>'
    assert list(parse("ISRO", html))[0]["source"] == "https://www.isro.gov.in/launch.html"

    bihar = '<a href="/file_2/26-Nov-2026/doc.pdf"></a>'
    assert list(parse("Bihar", bihar))[0]["published"] == "26-Nov-2026"
    assert not list(parse("Bihar", '<a href="/CSD">Cabinet Secretariat</a>'))
    assert not list(parse("RBI", rss.replace("Monetary policy", "????")))


def test_draft_rejects_invented_evidence(monkeypatch):
    from scripts import source_drafts
    import json

    record = {"source_index": 0, "answer": "Farad", "supported": True,
              "quote": "unsupported citation", "rationale": "Capacitance is charge per volt."}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": json.dumps(record)}

    monkeypatch.setattr(source_drafts.requests, "post", lambda *args, **kwargs: Response())
    inputs = ("author", {"question": "Unit of capacitance?", "options": ["Farad", "Joule"]},
              [{"source": "https://www.nist.gov/example", "locator": "Table",
                "text": "The unit of capacitance is the farad."}])
    assert source_drafts.propose(*inputs) is None
    record["quote"] = "unit of capacitance is the farad"
    assert source_drafts.propose(*inputs)["answer"] == "Farad"


def test_review_decisions_are_bound_to_content():
    from scripts.content_audit import REG, classification_hash
    import pandas as pd
    decisions = pd.read_csv(REG / "classification_review.csv", keep_default_na=False)
    assert len(decisions) >= 444 and decisions.question_id.is_unique
    bank = read_bank().set_index("question_id")
    for item in decisions.itertuples():
        row = bank.loc[item.question_id]
        assert item.reason and item.subject == row.subject_id
        assert item.classification_hash == classification_hash(row)
        assert item.classification_hash != classification_hash(dict(row, stem_en="Modified"))


def test_release_deltas_ignore_default_flags_but_require_review_when_a_hold_is_removed():
    import pandas as pd

    from scripts.content_audit import changed_release_rows, fingerprint, release_fingerprint

    legacy = {"question_id": "QB_TEST", "is_active_practice": "", "stem_en": "Original"}
    current = dict(legacy, is_active_practice=True)
    report = pd.DataFrame({"release_sha256": [release_fingerprint(current)]}, index=["QB_TEST"])
    previous = pd.DataFrame([legacy])
    assert fingerprint(current) != fingerprint(legacy)
    assert changed_release_rows(report, previous, set()).empty
    assert list(changed_release_rows(report, previous, {"QB_TEST"}).index) == ["QB_TEST"]
    assert list(changed_release_rows(report, previous.assign(is_active_practice=False), set()).index) == ["QB_TEST"]
    assert list(changed_release_rows(report, previous.assign(stem_en="Different"), set()).index) == ["QB_TEST"]


def test_release_holds_exclude_questions_from_runtime_banks():
    from pathlib import Path

    from core.practice.analytics import playable_questions
    from core.practice.question_bank import load_qb_practice_bank, load_question_bank
    from core.practice.release_holds import held_question_ids

    root = Path(__file__).resolve().parents[1]
    held = held_question_ids()
    assert held <= set(read_bank().question_id)
    assert held.isdisjoint(playable_questions(load_question_bank(root)).question_id)
    assert held.isdisjoint(load_qb_practice_bank(root).question_id)
