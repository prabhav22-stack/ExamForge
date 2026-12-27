import csv
import json
import subprocess

import pytest

from tools import qb_review as q

URL = "https://www.imf.org/test"
TEXT = "The International Monetary Fund was conceived at Bretton Woods in 1944."


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    conn = q.connect()
    q.BANK.parent.mkdir(parents=True)
    q.BANK.write_text("{}")
    for path in (q.LEDGER, q.BASE / "full-audit.csv"):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "subject", "status", "flags", *q.FIELDS,
                                                    "decision", "review_url", "evidence", "revised_answer"])
            writer.writeheader()
            for n in range(4):
                writer.writerow(dict(id=str(n), subject="ECONOMY", status="active",
                                     question="Where was the International Monetary Fund conceived?",
                                     A="Bretton Woods", B="Rome", C="Tokyo", D="Berlin",
                                     key="A", explanation=TEXT, decision="Pending" if n < 3 else "Supported"))
    monkeypatch.setattr(q, "download", lambda url: ("abc", [TEXT]))
    with conn:
        q.prepare(conn, 2)
    q.cache(conn, [URL])
    yield conn
    conn.close()


def form(db):
    with db:
        f = q.claim(db, "first")[0]
    f.update(decision="Revised", changes={"question": "At which conference was the IMF conceived?"},
             evidence="The IMF describes its origin at the Bretton Woods conference.",
             citations=[dict(url=URL, hash="abc", page=1, excerpt=TEXT)])
    f["checks"] = {k: "reviewed against source" for k in f["checks"]}
    return f


def test_queue_resume_and_exclusion(db):
    with db:
        q.prepare(db, 2)
    with db:
        first = q.claim(db, "first")
    with db:
        assert first == q.claim(db, "first")
    with db:
        rest = q.claim(db, "second")
    assert len(first) == 2 and len(rest) == 1
    assert {r["id"] for r in first + rest} == {"0", "1", "2"}
    assert first[0]["similar"]
    assert first[0]["candidates"][0]["text"] == TEXT


@pytest.mark.parametrize("fault", ["hash", "excerpt", "page", "assignment", "duplicate", "missing_check"])
def test_reject(db, fault):
    f = form(db)
    if fault == "assignment":
        f["reviewer"] = "other"
    elif fault == "duplicate":
        f["changes"]["B"] = "Tokyo"
    elif fault == "missing_check":
        del f["checks"]["C"]
    else:
        f["citations"][0][fault] = "wrong"
    with pytest.raises(ValueError), db:
        q.submit(db, [f])
    assert not db.execute("SELECT id FROM jobs WHERE decision IS NOT NULL").fetchall()


def test_approval_and_rollback(db, monkeypatch):
    f = form(db)
    with db:
        q.submit(db, [f])
    assert q.plan(db, q.read_csv(q.LEDGER), {}) == {}
    with pytest.raises(ValueError), db:
        q.signoff(db, f["id"], "FIRST", "confirmed")
    with db:
        q.signoff(db, f["id"], "second", "Confirmed conference")
    with db:
        q.apply(db, False)
    assert f["id"] in json.loads((q.ROOT / "preview.json").read_text())
    before = q.LEDGER.read_bytes()

    def fail(args, **kwargs):
        if kwargs:
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError), db:
        q.apply(db, True)
    assert q.LEDGER.read_bytes() == before and q.BANK.read_text() == "{}"


def test_non_decisions_and_supported(db):
    f = form(db)
    f.update(decision="Supported", changes={})
    with db:
        q.submit(db, [f])
    ledger = q.read_csv(q.LEDGER)
    bank = {}
    q.plan(db, ledger, bank)
    assert ledger[f["id"]]["decision"] == "Supported" and not bank
    with db:
        other = q.claim(db, "first")[0]
    other.update(decision="Unverifiable", evidence="No authoritative record found")
    with db:
        q.submit(db, [other])
    q.plan(db, ledger, bank)
    assert ledger[other["id"]]["decision"] == "Unresolved" and not bank


def test_cache(db, monkeypatch):
    monkeypatch.setattr(q, "download", lambda url: pytest.fail("refetched"))
    q.cache(db, [URL + "#page=1"])
    for url in ["http://www.imf.org", "https://imf.org.example.com", "https://localhost/",
                "https://imf.org@unknown.com/", "https://imf.org:9000/"]:
        with pytest.raises(ValueError):
            q.trusted(url)



def test_existing_workspace_is_protected(db):
    with pytest.raises(ValueError):
        q.bootstrap()


def test_fresh_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    q.BASE.mkdir(parents=True)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    (q.BASE / "full-audit.csv").write_text("id,source\n1,https://www.imf.org\n2,\n")
    q.bootstrap()
    assert list(q.read_csv(q.LEDGER)) == ["2"]


def test_valid_commit(db, monkeypatch):
    f = form(db)
    with db:
        q.submit(db, [f])
    with db:
        q.signoff(db, f["id"], "second", "Confirmed conference")
    audit = q.BASE / "full-audit.csv"

    def run(args, **kwargs):
        if "tools.audit_remaining_qb" in args:
            rows = q.read_csv(audit)
            rows[f["id"]].update(f["changes"])
            with audit.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows["0"]))
                writer.writeheader()
                writer.writerows(rows.values())

    monkeypatch.setattr(subprocess, "run", run)
    with db:
        q.apply(db, True)
    assert q.read_csv(q.LEDGER)[f["id"]]["decision"] == "Revised"
    assert json.loads(q.BANK.read_text())[f["id"]]["stem_en"] == f["changes"]["question"]
    assert q.plan(db, q.read_csv(q.LEDGER), json.loads(q.BANK.read_text())) == {}


def test_stage3_checkpoint(db, tmp_path, monkeypatch):
    from tools import qb_stage3_judge as judge
    f = form(db)
    with db:
        db.execute("UPDATE jobs SET owner=NULL")
    path = tmp_path / "stage3.jsonl"
    judge.append_jsonl(path, [f])
    with monkeypatch.context() as m:
        def crash(*args):
            raise RuntimeError("failed write")
        m.setattr(q, "submit_locked", crash)
        with pytest.raises(RuntimeError, match="failed write"):
            judge.submit_results(db, path, "first")
    assert not db.execute("SELECT id FROM jobs WHERE owner IS NOT NULL").fetchall()
    with db:
        db.execute("UPDATE jobs SET owner='other'")
    judge.submit_results(db, path, "first")
    assert not db.execute("SELECT id FROM jobs WHERE decision IS NOT NULL").fetchall()
    with db:
        db.execute("UPDATE jobs SET owner=NULL")
    judge.submit_results(db, path, "first")
    judge.submit_results(db, path, "first")
    assert db.execute("SELECT owner FROM jobs WHERE decision IS NOT NULL").fetchall() == [("first",)]


def test_local_pipeline(db, monkeypatch, tmp_path):
    from tools import qb_stage3_judge as judge, qb_precache, qb_triage
    import sys
    urls = tmp_path / "sources.txt"
    urls.write_text(URL + "/second")
    monkeypatch.setattr(sys, "argv", ["precache", "--urls-file", str(urls)])
    assert qb_precache.main() == 0
    monkeypatch.setattr(sys, "argv", ["triage"])
    assert qb_triage.main() == 0
    rows = [r for b in "ABC" for r in judge.load_jsonl(judge.TRIAGE_DIR / f"bucket_{b}.jsonl")]
    assert {r["id"] for r in rows} == {"0", "1", "2"}
    rec = rows[0]
    raw = dict(id=rec["id"], decision="Supported", evidence="Conference confirmed",
               checks={k: "reviewed" for k in [*q.FIELDS, "unique_answer", "topic_fit"]},
               citation_index=0, excerpt=TEXT)
    assert judge.normalize_result(db, rec, dict(raw, excerpt="invented"), "test")["decision"] == "Unverifiable"
    monkeypatch.setattr(judge, "call_gemini", lambda *args: [raw])
    monkeypatch.setattr(judge, "resolve_api_key", lambda: "mock")
    args = ["stage3", "--bucket", rec["bucket"]]
    monkeypatch.setattr(sys, "argv", args)
    assert judge.main() == 0
    monkeypatch.setattr(sys, "argv", args + ["--submit"])
    assert judge.main() == 0
    with db:
        q.apply(db, False)
    assert json.loads((q.ROOT / "preview.json").read_text())[rec["id"]]["review"]["decision"] == "Supported"
