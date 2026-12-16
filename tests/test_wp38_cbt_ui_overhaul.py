"""
tests/test_wp38_cbt_ui_overhaul.py
WP38 Verification: 5-state palette state machine, stem & option formatting,
keyboard shortcut input-focus guard, report card helpers, and headless 5-page smoke tests.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("ui", reason="Legacy Streamlit UI archived to archive/streamlit/")
import app
from core.practice.analytics import playable_questions, select_questions, update_spaced_review
from core.practice.attempt_store import AttemptStore, score_response
from core.practice.question_bank import load_practice_bundle
from ui.components.exam_runner import (
    build_submit_summary_counts,
    compute_timer_status,
    format_question_stem_html,
    inject_keyboard_shortcuts,
    new_quiz_state,
    palette_state_counts,
    resolve_palette_state,
)
from ui.components.report_card import build_subject_breakdown_df, filter_solution_indices
from ui.components.solution import preview_explanation as solution_preview_explanation
from ui.components.exam_runner import preview_explanation as runner_preview_explanation

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_questions_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "question_id": "71st_Q1",
            "exam_cycle": "71st",
            "is_pre_66th": False,
            "subject_id": "HISTORY",
            "unit_id": "HIS_REFORMS_PRESS_EDUCATION",
            "subtopic_id": "HIS_REF_SOCIO_RELIGIOUS",
            "stem_en": "Consider the following statements: 1. Raja Ram Mohan Roy founded Brahmo Samaj. 2. It opposed idol worship. Select the correct answer:",
            "stem_hi": "",
            "option_a": "1 only",
            "option_b": "2 only",
            "option_c": "Both 1 and 2",
            "option_d": "Neither 1 nor 2",
            "option_e": "Skip / Unattempted (0 marks)",
            "correct_option": "C",
            "explanation_text": "Founded in 1828.",
            "booklet_refs": "MODERN_UDAAN p.14",
        },
        {
            "question_id": "66th_Q2",
            "exam_cycle": "66th",
            "is_pre_66th": False,
            "subject_id": "POLITY",
            "unit_id": "POL_CONSTITUTION_RIGHTS",
            "subtopic_id": "POL_CON_FUNDAMENTAL_RIGHTS",
            "stem_en": "Match List-I with List-II: List-I A. Art 14 B. Art 19 List-II 1. Equality 2. Freedom",
            "stem_hi": "",
            "option_a": "A-1, B-2",
            "option_b": "A-2, B-1",
            "option_c": "Both",
            "option_d": "None",
            "option_e": "None of the above / More than one of the above",
            "correct_option": "A",
            "explanation_text": "Article 14 covers equality.",
            "booklet_refs": "POLITY_UDAAN p.22",
        },
        {
            "question_id": "70th_Q3",
            "exam_cycle": "70th",
            "is_pre_66th": False,
            "subject_id": "ECONOMY",
            "unit_id": "ECO_FISCAL_PLANNING",
            "subtopic_id": "ECO_FIS_TAXATION_GST",
            "stem_en": "Which tax was subsumed into GST?",
            "stem_hi": "",
            "option_a": "VAT",
            "option_b": "Income Tax",
            "option_c": "Customs Duty",
            "option_d": "Stamp Duty",
            "option_e": "Skip / Unattempted (0 marks)",
            "correct_option": "A",
            "explanation_text": "State VAT was subsumed.",
            "booklet_refs": "ECONOMY_QRB p.18",
        },
    ])


def test_practice_eligibility_and_mock_duration():
    bank = _sample_questions_df()
    bank.loc[0, "option_c"] = ""
    bank.loc[2, "garble_quarantined"] = True
    eligible = playable_questions(bank)
    assert eligible.question_id.tolist() == ["66th_Q2"]
    quiz = new_quiz_state("FULL_150_MOCK", "ALL", eligible, feedback=False)
    assert compute_timer_status(quiz, quiz["start_ts"])["display"] == "00:48 left"
    quiz["answers"]["66th_Q2"] = "E"
    assert resolve_palette_state("66th_Q2", quiz) == "ANSWERED"


def test_legacy_current_affairs_source_uses_fresh_pool():
    bank = _sample_questions_df()
    bank["subject_id"] = "CURRENT_AFFAIRS"
    bank["q_num"] = [1, 2, 3]
    bank["is_72nd_ca_counterpart"] = [False, True, False]
    bank.loc[1, "exam_cycle"] = "72nd_CA_2027"
    bank["ca_event_date"] = "2026-11-15"
    bank["verified_as_of"] = "2026-12-01"
    bank["ca_source_url"] = "https://asean.org/example"
    for source, expected in [("72nd Updated", [2]), ("69th-71st", [2])]:
        rows = select_questions(bank, pd.DataFrame(), mode="CA_PATTERN_LAB",
                                filters={"ca_recency": source}, today="2026-12-12")
        assert rows.q_num.tolist() == expected


def test_recall_requires_correct_answers_to_advance():
    prior = {"review_stage": 2}
    assert update_spaced_review(prior, "WRONG", "2026-12-10", "Easy") == (0, "2026-12-11")
    assert update_spaced_review(prior, "CORRECT", "2026-12-10", "Hard") == (2, "2026-12-12")
    assert update_spaced_review(prior, "CORRECT", "2026-12-10", "Good") == (3, "9999-12-31")


def test_preview_explanation_single_source_no_circular_import():
    # preview_explanation now lives in ui.components.solution; exam_runner
    # re-exports the identical function for existing callers/tests.
    assert solution_preview_explanation is runner_preview_explanation
    prev, trunc = solution_preview_explanation("One. Two. " * 200, limit=50)
    assert trunc and prev.endswith("…")


def test_overrides_cache_key_is_frozen_and_stable():
    a = {"Q1": {"unit_id": "U1", "subtopic_id": "S1"}, "Q2": {"unit_id": "U2"}}
    b = {"Q2": {"unit_id": "U2"}, "Q1": {"subtopic_id": "S1", "unit_id": "U1"}}
    assert app._freeze_overrides(a) == app._freeze_overrides(b)
    assert app._freeze_overrides(None) == app._freeze_overrides({})
    assert app._freeze_overrides(a) != app._freeze_overrides({"Q1": {"unit_id": "U9"}})


def test_build_studio_payloads_respects_preview_ledger_path(monkeypatch, tmp_path):
    # In preview mode the headless payload must point at scratch/preview,
    # never at the real data/personal ledger.
    monkeypatch.setattr(app, "PREVIEW", True)
    captured = {}

    def fake_bundle(root_dir, ledger_path=None, mock_logs_path=None, local_only=False):
        captured.update(ledger_path=ledger_path, mock_logs_path=mock_logs_path, local_only=local_only)
        return {"ready": True, "bank_df": _sample_questions_df(), "store": None,
                "sessions_df": pd.DataFrame(), "attempts_df": pd.DataFrame(), "vault_df": pd.DataFrame()}

    monkeypatch.setattr(app, "load_practice_bundle", fake_bundle)
    monkeypatch.setattr(app, "load_portal_bundle", lambda root: {"ready": True, "master": {}})
    payload = app.build_studio_payloads(tmp_path)
    assert payload["ready"] is True
    assert captured["ledger_path"] == tmp_path / "scratch" / "preview" / "pyq_ledger.json"
    assert captured["mock_logs_path"] == tmp_path / "scratch" / "preview" / "mock_logs.csv"
    assert captured["local_only"] is True


def test_progress_daily_counts_tolerates_missing_column():
    from ui.components.progress import PAST_PAPER_MOCKS, RECONSTRUCTED_MOCKS, daily_counts

    assert "RECONSTRUCTED_MOCK" not in PAST_PAPER_MOCKS
    assert RECONSTRUCTED_MOCKS == ["RECONSTRUCTED_MOCK"]
    counts = daily_counts(pd.DataFrame({"x": [1, 2]}))
    assert len(counts) == 84 and int(counts.sum()) == 0


def test_question_palette_expanded_by_default():
    # Restored behaviour: numbered question palette starts expanded unless the
    # user explicitly stored default_palette_expanded="0" in Settings.
    for rel in ("app.py", "ui/page_test_studio.py", "ui/page_settings.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert 'get_setting("default_palette_expanded", "1")' in src, rel
    runner_src = (REPO_ROOT / "ui/components/exam_runner.py").read_text(encoding="utf-8")
    assert "expanded=default_pal_exp" in runner_src
    assert "to visit" in runner_src  # live per-state counts in the palette header


def test_palette_tiles_number_only_and_modern_styles():
    runner_src = (REPO_ROOT / "ui/components/exam_runner.py").read_text(encoding="utf-8")
    # Tiles carry the question number only; state is colour/border/ring.
    assert 'st.button(f"{qi+1}"' in runner_src
    assert "{qi+1}{symbol}" not in runner_src
    assert 'key="pal_grid", border=False' in runner_src
    styles = (REPO_ROOT / "ui/styles.py").read_text(encoding="utf-8")
    assert "linear-gradient(135deg, #10b981" in styles  # answered gradient
    assert "st-key-pal_skip_\"] button::before" not in styles  # no stray prefix glyphs
    assert "scrollbar-width:thin" in styles


def test_draft_autosave_slim_and_throttled(tmp_path: Path):
    # Drafts store question IDs only (resume rehydrates from the bank), so a
    # GitHub-backed autosave commit stays small instead of embedding every
    # full question record in the ledger on each click.
    import json as _json

    store = AttemptStore(json_path=tmp_path / "draft_slim.json", github_token="", github_repo="")
    full_q = {"question_id": "71st_Q1", "stem_en": "FULL STEM TEXT SHOULD NOT PERSIST " * 20,
              "correct_option": "A", "explanation_text": "long explanation " * 50}
    store.save_draft_session({"session_id": "SES_S", "mode": "DAILY_MIXED_CAPSULE",
                              "questions": [full_q], "answers": {"71st_Q1": "A"}, "q_idx": 0})
    raw = (tmp_path / "draft_slim.json").read_text(encoding="utf-8")
    assert "FULL STEM TEXT SHOULD NOT PERSIST" not in raw
    loaded = store.load_draft_session()
    assert loaded["questions"] == [{"question_id": "71st_Q1"}]
    assert loaded["answers"] == {"71st_Q1": "A"}
    _ = _json  # silence linters; json round-trip is exercised via the store

    runner_src = (REPO_ROOT / "ui/components/exam_runner.py").read_text(encoding="utf-8")
    # Autosave commits are rate-limited; navigation forces an immediate save.
    assert "_DRAFT_SYNC_INTERVAL_SEC = 15.0" in runner_src
    assert runner_src.count("_force_draft_save()") >= 5
    # Submit is always reachable (header + palette rail), not only on Q-last.
    assert runner_src.count('"Review & submit"') >= 2
    assert 'key=f"submit_pal_{sid_sess}"' in runner_src
    assert '"Review & Submit" if idx >= n_tot - 1' in runner_src


def test_github_backed_writes_are_deferred_and_coalesced(tmp_path: Path, monkeypatch):
    # On the GitHub backend, bursty writes (settings/vault/draft) must not
    # block the click on API latency: they flush coalesced in a background
    # thread. Submit/push_sync stay synchronous.
    import time as _time

    import core.practice.attempt_store as _store_mod

    class _SlowFakeClient:
        calls: list = []

        def __init__(self, repo=None, token=None, branch=None, **kw):
            pass

        def load_ledger(self):
            from core.practice.github_store import empty_ledger_doc

            return empty_ledger_doc(), "sha0"

        def save_ledger(self, ledger, sha=None, message=""):
            _time.sleep(0.25)  # simulate GitHub API latency
            _SlowFakeClient.calls.append(dict(ledger.get("user_settings", {})))
            return f"sha{len(_SlowFakeClient.calls)}"

    monkeypatch.setattr(_store_mod, "GitHubLedgerClient", _SlowFakeClient)
    store = AttemptStore(json_path=tmp_path / "gh.json", github_token="tok", github_repo="o/r")
    assert store.is_github

    t0 = _time.time()
    for i in range(5):
        store.set_setting(f"k{i}", str(i))
    elapsed = _time.time() - t0
    assert elapsed < 0.2, f"set_setting blocked on GitHub commit ({elapsed:.2f}s)"

    store.flush_pending()
    assert 1 <= len(_SlowFakeClient.calls) <= 3  # coalesced, not one PUT per write
    final_settings = _SlowFakeClient.calls[-1]
    assert all(final_settings.get(f"k{i}") == str(i) for i in range(5))

    store.set_setting("k_final", "1")
    store.push_sync()  # synchronous: durable before returning
    assert _SlowFakeClient.calls[-1].get("k_final") == "1"


def test_postgres_backend_roundtrip_and_seed(tmp_path: Path, monkeypatch):
    # Fake psycopg transport: in-memory single-row JSONB table honouring the
    # exact SQL shapes AttemptStore emits (schema, insert-if-absent, select,
    # version-checked update).
    import json as _json

    import core.practice.attempt_store as _store_mod

    storage: dict = {}

    class _Cur:
        rowcount = 0

        def __init__(self, conn):
            self.conn = conn
            self._row = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            # psycopg adapts Jsonb to a document before a SELECT returns it.
            # Emulate that conversion when the optional driver is installed.
            if params:
                params = (getattr(params[0], "obj", params[0]), *params[1:])
            self.rowcount = 0
            self._row = None
            if s.startswith("CREATE TABLE"):
                return
            if s.startswith("INSERT INTO examforge_ledger"):
                if 1 not in storage:
                    doc = params[0]
                    storage[1] = {"doc": _json.loads(doc) if isinstance(doc, str) else doc, "version": 1}
                    self.rowcount = 1
                return
            if s.startswith("SELECT doc, version FROM examforge_ledger"):
                r = storage.get(1)
                self._row = (r["doc"], r["version"]) if r else None
                return
            if s.startswith("UPDATE examforge_ledger"):
                r = storage.get(1)
                doc_param = params[0]
                expected = params[1] if len(params) > 1 else (r["version"] if r else None)
                if r and r["version"] == expected:
                    r["doc"] = _json.loads(doc_param) if isinstance(doc_param, str) else doc_param
                    r["version"] += 1
                    self.rowcount = 1
                    self._row = (r["version"],)
                return
            raise AssertionError(f"unexpected SQL: {s[:60]}")

        def fetchone(self):
            return self._row

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def cursor(self):
            return _Cur(self)

    monkeypatch.setattr(_store_mod, "_pg_connect", lambda url: _Conn())

    local = tmp_path / "seed.json"
    local.write_text(_json.dumps({
        "sessions": [{"session_id": "OLD1"}], "attempts": [], "mistake_vault": [],
        "user_settings": {}, "ai_coach_cache": {}, "user_classification_overrides": {},
    }), encoding="utf-8")

    store = AttemptStore(json_path=local, github_token="", github_repo="", database_url="postgresql://fake/db")
    assert store.is_postgres and store.backend_label.startswith("Postgres")
    # Fresh DB auto-seeded from the local ledger file.
    assert list(store.load_sessions_df()["session_id"]) == ["OLD1"]

    store.set_setting("display_name", "Tester")
    assert storage[1]["doc"]["user_settings"]["display_name"] == "Tester"
    assert storage[1]["version"] == 3  # seed insert(1) -> seed update(2) -> setting(3)

    store2 = AttemptStore(json_path=tmp_path / "other.json", github_token="", github_repo="",
                          database_url="postgresql://fake/db")
    assert store2.get_setting("display_name") == "Tester"
    assert store2._pg_version == 3

    # Local-only construction must never touch Postgres.
    local_store = AttemptStore(json_path=tmp_path / "loc.json", github_token="", github_repo="")
    assert not local_store.is_postgres


def test_postgres_failure_falls_back_with_sanitised_reason(tmp_path: Path, monkeypatch):
    import core.practice.attempt_store as _store_mod

    class _FakeGH:
        def __init__(self, repo=None, token=None, branch=None, **kw):
            self.repo, self.branch = repo, branch

        def load_ledger(self):
            from core.practice.github_store import empty_ledger_doc

            return empty_ledger_doc(), "sha0"

        def save_ledger(self, ledger, sha=None, message=""):
            return "shaX"

    def _boom(url):
        raise RuntimeError("could not connect postgresql://user:secretpw@pooler.example/db")

    monkeypatch.setattr(_store_mod, "GitHubLedgerClient", _FakeGH)
    monkeypatch.setattr(_store_mod, "_pg_connect", _boom)
    store = AttemptStore(json_path=tmp_path / "fb.json", github_token="tok", github_repo="o/r",
                         database_url="postgresql://user:secretpw@pooler.example/db")
    assert store.is_postgres is False
    assert store.is_github is True  # fell back, app still works
    assert store._pg_error and "RuntimeError" in store._pg_error
    assert "secretpw" not in store._pg_error  # password sanitised


def test_ca_topics_only_offer_units_present_in_source(tmp_path: Path, monkeypatch):
    # Regression: Practice -> Current affairs -> "72nd Updated" + a topic
    # with no matching questions produced a dead "0 questions" Start button
    # with no explanation. Topics must be limited to units in the source pool.
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path / "personal"))
    from streamlit.testing.v1 import AppTest

    # AppTest cannot switch to callable st.Page pages by url_path, so render
    # the Practice page directly in a minimal harness script.
    harness = tmp_path / "practice_harness.py"
    harness.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from pathlib import Path\n"
        "import app as _app\n"
        "from core.practice.attempt_store import AttemptStore\n"
        "from ui.page_test_studio import render_test_studio\n"
        "_payload = _app.build_studio_payloads(_app.ROOT)\n"
        "_store = _payload['store'] or AttemptStore(json_path=Path('harness_ledger.json'), github_token='', github_repo='', database_url='')\n"
        "render_test_studio(_payload['bank_df'], _store, _payload['master'], Path('mock_logs.csv'), practice=True)\n",
        encoding="utf-8",
    )
    at = AppTest.from_file(str(harness), default_timeout=90).run()
    assert len(at.exception) == 0, f"practice harness raised: {at.exception}"
    seg = [s for s in at.segmented_control if "Current affairs" in (s.options or [])]
    assert seg, "Current affairs session option not found"
    seg[0].set_value("Current affairs").run()
    assert len(at.exception) == 0, f"CA practice raised: {at.exception}"

    from core.practice.analytics import fresh_ca_mask
    bank = pd.read_parquet(REPO_ROOT / "data/processed/practice_bank_curated.parquet")
    pool = bank[fresh_ca_mask(bank)]
    topics = [m for m in at.multiselect if m.label == "Topics"]
    assert sum(len(m.options) for m in topics) == pool.unit_id.nunique()
    start = [b for b in at.button if "Start current affairs" in (b.label or "")]
    assert start and start[0].disabled == pool.empty


def test_qb_practice_segment_between_mock_and_current_affairs(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path / "personal"))
    from streamlit.testing.v1 import AppTest

    harness = tmp_path / "qb_harness.py"
    harness.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from pathlib import Path\n"
        "import app as _app\n"
        "from core.practice.attempt_store import AttemptStore\n"
        "from ui.page_test_studio import render_test_studio\n"
        "_payload = _app.build_studio_payloads(_app.ROOT)\n"
        "_store = _payload['store'] or AttemptStore(json_path=Path('harness_ledger.json'), github_token='', github_repo='', database_url='')\n"
        "render_test_studio(_payload['bank_df'], _store, _payload['master'], Path('mock_logs.csv'), practice=True)\n",
        encoding="utf-8",
    )
    at = AppTest.from_file(str(harness), default_timeout=90).run()
    assert len(at.exception) == 0, f"qb harness raised: {at.exception}"
    seg = [s for s in at.segmented_control if "QB Practice" in (s.options or [])]
    assert seg, "QB Practice segment not found"
    opts = list(seg[0].options)
    assert opts.index("Mock") < opts.index("QB Practice") < opts.index("Current affairs")
    seg[0].set_value("QB Practice").run()
    assert len(at.exception) == 0, f"qb practice raised: {at.exception}"
    start = [b for b in at.button if "Start QB Practice" in (b.label or "")]
    assert start and not start[0].disabled
    start[0].click().run()
    assert len(at.exception) == 0, f"qb launch raised: {at.exception}"
    quiz = at.session_state["wp31_quiz"]
    assert quiz["mode"] == "QB_PRACTICE"
    assert quiz["questions"] and all(str(q["question_id"]).startswith("QB_") for q in quiz["questions"])
    assert quiz.get("session_seed")


def test_vault_qb_loader_is_app_local_and_aliased():
    # Regression (deployed ImportError): _p_vault imported load_qb_bank_cached
    # from ui.page_test_studio, which broke when the deployed module only had
    # the underscored name during a mixed rollout. The loader now lives in
    # app.py itself, and page_test_studio exposes both names.
    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "from ui.page_test_studio import load_qb_bank_cached" not in app_src
    assert "def load_qb_bank_cached" in app_src
    studio_src = (REPO_ROOT / "ui" / "page_test_studio.py").read_text(encoding="utf-8")
    assert "def load_qb_bank_cached" in studio_src
    assert "_load_qb_bank_cached = load_qb_bank_cached" in studio_src
    qb = app.load_qb_bank_cached()
    assert not qb.empty and str(qb.iloc[0]["question_id"]).startswith("QB_")


def test_wp38_five_state_palette_transitions():
    qdf = _sample_questions_df()
    qs = new_quiz_state("DAILY_MIXED_CAPSULE", "ALL", qdf, feedback=False, blank_pen=True)

    # Initial state: Q1 visited & blank -> UNANSWERED; Q2 & Q3 -> NOT_VISITED
    assert resolve_palette_state("71st_Q1", qs) == "UNANSWERED"
    assert resolve_palette_state("66th_Q2", qs) == "NOT_VISITED"
    assert resolve_palette_state("70th_Q3", qs) == "NOT_VISITED"

    # Answer Q1 -> ANSWERED; mark Q1 -> ANSWERED_MARKED
    qs["answers"]["71st_Q1"] = "C"
    assert resolve_palette_state("71st_Q1", qs) == "ANSWERED"
    qs["marked"].append("71st_Q1")
    assert resolve_palette_state("71st_Q1", qs) == "ANSWERED_MARKED"

    # Clear response on Q1 -> MARKED; unmark Q1 -> UNANSWERED
    qs["answers"].pop("71st_Q1", None)
    assert resolve_palette_state("71st_Q1", qs) == "MARKED"
    qs["marked"].remove("71st_Q1")
    assert resolve_palette_state("71st_Q1", qs) == "UNANSWERED"

    # Visit Q2 (5-option) and skip via SKIP -> SKIPPED in palette, counted as skipped_0 in submit summary
    qs["visited"].append("66th_Q2")
    qs["answers"]["66th_Q2"] = "SKIP"
    assert resolve_palette_state("66th_Q2", qs) == "SKIPPED"

    # Visit Q3 (4-option) and skip via Option E -> SKIPPED in palette, skipped_0 in submit summary
    qs["visited"].append("70th_Q3")
    qs["answers"]["70th_Q3"] = "E"
    assert resolve_palette_state("70th_Q3", qs) == "SKIPPED"

    counts = palette_state_counts(qs["questions"], qs)
    assert counts == {"SKIPPED": 2, "ANSWERED": 0, "UNANSWERED": 1, "MARKED": 0, "ANSWERED_MARKED": 0, "NOT_VISITED": 0}

    sub_counts = build_submit_summary_counts(qs)
    assert sub_counts == {"total": 3, "answered": 0, "skipped_0": 2, "marked_for_review": 0, "unanswered_blank": 1}


def test_wp38_stem_formatter_timer_and_keyboard_guard():
    qdf = _sample_questions_df()
    orig_stem_1 = str(qdf.iloc[0]["stem_en"])
    orig_stem_2 = str(qdf.iloc[1]["stem_en"])

    html_1 = format_question_stem_html(orig_stem_1)
    assert "ef-stem-sub" in html_1
    assert "1. Raja Ram Mohan Roy" in html_1
    assert "2. It opposed idol worship." in html_1

    html_2 = format_question_stem_html(orig_stem_2)
    assert "ef-stem-sub" in html_2
    assert "List-I" in html_2 and "List-II" in html_2

    # Ensure XSS escaping works and underlying stem / answer key stay untouched
    xss_html = format_question_stem_html("<script>alert(1)</script>")
    assert "<script>" not in xss_html and "&lt;script&gt;" in xss_html
    assert str(qdf.iloc[0]["stem_en"]) == orig_stem_1
    assert str(qdf.iloc[0]["correct_option"]) == "C"

    # Verify keyboard shortcut JS guards against input/textarea/select focus
    src = inspect.getsource(inject_keyboard_shortcuts)
    assert "tag === 'input' || tag === 'textarea' || tag === 'select'" in src
    assert "isContentEditable" in src

    # Timer status check (warn/crit thresholds for timed capsule)
    qs = new_quiz_state("DAILY_MIXED_CAPSULE", "ALL", qdf, feedback=False, blank_pen=True)
    # Budget for 3 Qs = max(600, 3*48) = 600s
    t0 = qs["start_ts"]
    assert compute_timer_status(qs, now_ts=t0 + 60)["tier"] == "normal"
    assert compute_timer_status(qs, now_ts=t0 + 500)["tier"] == "warn"
    assert compute_timer_status(qs, now_ts=t0 + 580)["tier"] == "crit"


def test_wp38_report_card_filters_and_subject_breakdown():
    qdf = _sample_questions_df()
    qs = new_quiz_state("DAILY_SUBJECT_DRILL", "ALL", qdf, feedback=True, blank_pen=False)
    qs["answers"]["71st_Q1"] = "C"  # Correct
    qs["answers"]["66th_Q2"] = "B"  # Wrong (substantive E paper)
    qs["answers"]["70th_Q3"] = "E"  # Skipped (4-opt paper)
    qs["marked"].append("66th_Q2")

    assert filter_solution_indices(qs["questions"], qs, "All") == [0, 1, 2]
    assert filter_solution_indices(qs["questions"], qs, "Correct") == [0]
    assert filter_solution_indices(qs["questions"], qs, "Wrong") == [1]
    assert filter_solution_indices(qs["questions"], qs, "Skipped") == [2]
    assert filter_solution_indices(qs["questions"], qs, "Marked") == [1]

    bdf = build_subject_breakdown_df(qs["questions"], qs)
    assert set(bdf["Subject"]) == {"HISTORY", "POLITY", "ECONOMY"}
    hist_row = bdf[bdf["Subject"] == "HISTORY"].iloc[0]
    assert hist_row["Correct"] == 1 and hist_row["Net"] == 1.0


def test_wp38_headless_5page_imports_and_smoke(tmp_path: Path, monkeypatch):
    # AppTest boots app.py against an isolated tmp ledger so launching a
    # session can never pollute the real data/personal ledger, and repeated
    # runs are idempotent (a leftover draft would hide the Evening Capsule
    # button behind the resume card).
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path / "personal"))
    from streamlit.testing.v1 import AppTest
    import ui.components.exam_runner
    import ui.components.report_card
    import ui.page_ledger
    import ui.page_mistake_vault
    import ui.page_settings
    import ui.page_syllabus_ref
    import ui.page_test_studio
    import ui.styles

    # Cold-start + populated AttemptStore smoke checks
    cold_store = AttemptStore(json_path=tmp_path / "cold.json", github_token="", github_repo="")
    assert cold_store.load_attempts_df().empty
    assert cold_store.load_vault_df().empty

    pb = load_practice_bundle(REPO_ROOT)
    assert pb["ready"] is True
    qdf = pb["bank_df"].head(3).copy()
    pop_store = AttemptStore(json_path=tmp_path / "pop.json", github_token="", github_repo="")
    rows = []
    for i, (_, q) in enumerate(qdf.iterrows()):
        cor = str(q["correct_option"])
        sel = cor if i == 0 else ("B" if cor != "B" else "A")
        out_l, _ = score_response(sel, cor, enforce_blank_penalty=False)
        rows.append({
            "attempt_id": f"POP_{i:03d}",
            "question_id": q["question_id"],
            "exam_cycle": q["exam_cycle"],
            "subject_id": q["subject_id"],
            "unit_id": q["unit_id"],
            "subtopic_id": q["subtopic_id"],
            "selected_option": sel,
            "correct_option": cor,
            "outcome": out_l,
        })
    pop_store.save_session_attempts("POP_1", "DAILY_SUBJECT_DRILL", rows)
    assert len(pop_store.load_attempts_df()) == 3
    assert len(pop_store.load_vault_df()) == 2

    payload = app.build_studio_payloads(REPO_ROOT)
    assert payload["ready"] is True

    # AppTest cold-start boot + launch Evening Capsule + enter Exam Focus Mode
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert len(at.exception) == 0, f"WP38 AppTest boot raised: {at.exception}"
    assert len(at.sidebar.number_input) == 0

    cap_btns = [b for b in at.button if "Evening Capsule" in (b.label or "")]
    assert len(cap_btns) == 1
    cap_btns[0].click().run()
    assert len(at.exception) == 0, f"WP38 Evening Capsule runner raised: {at.exception}"
    assert "wp31_quiz" in at.session_state
    assert "active_session" in at.session_state

def test_review_separates_blank_skip_and_marked():
    state = new_quiz_state("DAILY_SUBJECT_DRILL", "ALL", _sample_questions_df())
    questions = state["questions"]
    state["answers"] = {"66th_Q2": "B", "70th_Q3": "E"}
    state["marked"] = ["71st_Q1", "70th_Q3"]
    assert filter_solution_indices(questions, state, "Left blank") == [0]
    assert filter_solution_indices(questions, state, "Explicitly skipped") == [2]
    assert filter_solution_indices(questions, state, "Lost marks") == [1]
    state["enforce_blank"] = True
    assert filter_solution_indices(questions, state, "Lost marks") == [0, 1]
    assert filter_solution_indices(questions, state, "Marked") == [0, 2]


def test_series_a_150_survives_reordering_and_draft(tmp_path):
    from core.practice.random_sampler import apply_option_order

    bank = pd.read_parquet(REPO_ROOT / "data/processed/practice_bank_curated.parquet")
    row = bank.set_index("question_id", drop=False).loc["68th_Q150"].to_dict()
    assert row["option_d"] == "More than one of the above"
    assert row["option_e"] == "None of the above"
    assert row["option_c"] == "428" and row["correct_option"] == "C"
    assert "B Q33 · A" in row["booklet_keys"]
    reordered = apply_option_order(row, "CABD")
    state = new_quiz_state("DAILY_SUBJECT_DRILL", "ALL", pd.DataFrame([reordered]))
    state["answers"]["68th_Q150"] = "A"
    state["marked"].append("68th_Q150")
    store = AttemptStore(json_path=tmp_path / "store.json", github_token="")
    store.save_draft_session(state)
    draft = store.load_draft_session()
    restored = apply_option_order(row, draft["option_orders"]["68th_Q150"])
    assert restored["option_a"] == "428"
    assert filter_solution_indices([restored], draft, "Correct") == [0]
    assert filter_solution_indices([restored], draft, "Marked") == [0]
