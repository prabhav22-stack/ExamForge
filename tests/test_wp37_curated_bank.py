"""
tests/test_wp37_curated_bank.py
WP37: Unit tests for Pass 0 sanitizer, mocked Groq micro-batching, header-aware
pacing, SQLite checkpoint resume, strict factuality gate, and curated bank invariants.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from core.practice.analytics import select_ca_pattern_questions
from core.practice.question_bank import load_question_bank
from scripts.wp37_audit_and_upgrade_bank import (
    CheckpointStore,
    RateLimitPacer,
    load_taxonomy_lookup,
    parse_duration_seconds,
    run_pass0_deterministic_audit,
    run_pass1,
    run_pass2,
    run_pass3_materialize,
    validate_counterpart_item,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_taxonomy():
    return {
        "valid_subjects": {"HISTORY", "CURRENT_AFFAIRS"},
        "valid_units": {"HIS_MEDIEVAL", "CA_BUDGET_SURVEY"},
        "valid_subtopics": {"HIS_MED_MUGHAL_SHER", "CA_BUD_UNION"},
        "unit_to_subject": {"HIS_MEDIEVAL": "HISTORY", "CA_BUDGET_SURVEY": "CURRENT_AFFAIRS"},
        "subtopic_to_unit": {"HIS_MED_MUGHAL_SHER": "HIS_MEDIEVAL", "CA_BUD_UNION": "CA_BUDGET_SURVEY"},
        "compact_lookup_text": "HIS_MEDIEVAL(HISTORY): HIS_MED_MUGHAL_SHER\nCA_BUDGET_SURVEY(CURRENT_AFFAIRS): CA_BUD_UNION",
    }


def test_pass0_sanitizer_catches_mojibake_dup_prefix_leak_and_invalid_keys():
    df = pd.DataFrame([
        {
            "question_id": "71st_Q1",
            "exam_cycle": "71st",
            "is_pre_66th": False,
            "subject_id": "HISTORY",
            "unit_id": "HIS_MEDIEVAL",
            "subtopic_id": "HIS_MED_MUGHAL_SHER",
            "stem_en": "In which language was â€™Tuzuk-i-Babriâ€™<br>written? Persian",
            "option_a": "A. Persian",
            "option_b": "B) Arabic",
            "option_c": "Turkish",
            "option_d": "Urdu",
            "option_e": "Skip / Unattempted (0 marks)",
            "correct_option": "E",
        },
        {
            "question_id": "70th_Q2",
            "exam_cycle": "70th",
            "is_pre_66th": False,
            "subject_id": "CURRENT_AFFAIRS",
            "unit_id": "CA_BUDGET_SURVEY",
            "subtopic_id": "CA_BUD_UNION",
            "stem_en": "Union Budget 2024 fiscal deficit target was?",
            "option_a": "4.9%",
            "option_b": "5.1%",
            "option_c": "5.8%",
            "option_d": "6.4%",
            "option_e": "Skip / Unattempted (0 marks)",
            "correct_option": "Z",
        },
    ])
    res = run_pass0_deterministic_audit(df, _sample_taxonomy(), out_path=None)
    assert res["total_audited"] == 2
    assert res["auto_fixed_count"] >= 1
    r1 = res["records"][0]
    assert "Tuzuk-i-Babri" in r1["clean_stem"]
    assert not r1["clean_stem"].endswith("Persian")
    assert r1["clean_options"]["A"] == "Persian"
    assert r1["clean_options"]["B"] == "Arabic"
    assert "POST67_ANSWER_E" in r1["flags"]

    r2 = res["records"][1]
    assert "INVALID_ANSWER" in r2["flags"]
    assert r2["is_ca_candidate"] is True


def test_rate_limit_pacer_and_duration_parser():
    assert parse_duration_seconds("12.5s") == pytest.approx(12.5)
    assert parse_duration_seconds("1m5s") == pytest.approx(65.0)
    assert parse_duration_seconds("250ms") == pytest.approx(0.25)

    slept = []
    pacer = RateLimitPacer(sleep_fn=lambda s: slept.append(s))
    pacer.update_from_headers(
        "openai/gpt-oss-20b",
        {"x-ratelimit-remaining-tokens": "500", "x-ratelimit-reset-tokens": "2.0s"},
        total_tokens=1200,
    )
    waited = pacer.wait_if_needed("openai/gpt-oss-20b", est_tokens=1000)
    assert waited > 0
    assert len(slept) == 1
    assert pacer.tokens_used["openai/gpt-oss-20b"] == 1200


def _make_mock_groq_client(calls_log: list):
    class _RawResp:
        def __init__(self, payload_dict: dict):
            self.headers = {"x-ratelimit-remaining-tokens": "7000", "x-ratelimit-reset-tokens": "1s"}
            self._payload = payload_dict

        def parse(self):
            msg = SimpleNamespace(content=json.dumps(self._payload))
            choice = SimpleNamespace(message=msg)
            usage = SimpleNamespace(
                prompt_tokens=300,
                completion_tokens=60,
                prompt_tokens_details=SimpleNamespace(cached_tokens=200),
            )
            return SimpleNamespace(choices=[choice], usage=usage)

    class _WithRaw:
        def create(self, **kwargs):
            calls_log.append(kwargs)
            sys_txt = kwargs["messages"][0]["content"]
            user_txt = kwargs["messages"][1]["content"]
            first_qid = user_txt.splitlines()[0].split("|")[0]
            if "DELTA-ONLY JSON RULE" in sys_txt:
                return _RawResp({"issues": [{"question_id": first_qid, "issue_types": ["KEY_MISMATCH"], "proposed_fix": {"verified_answer": "C"}, "confidence": 0.95, "reason": "Turkish is correct"}]})
            if "Lead BPSC PYQ Adjudicator" in sys_txt:
                return _RawResp({"adjudications": [{"question_id": first_qid, "action": "PATCH", "verified_answer": "C", "verified_subject_id": "HISTORY", "verified_unit_id": "HIS_MEDIEVAL", "verified_subtopic_id": "HIS_MED_MUGHAL_SHER", "reason": "Confirmed"}]})
            if "Triage Editor" in sys_txt:
                return _RawResp({"triages": [{"question_id": first_qid, "disposition": "UPDATE_COUNTERPART", "archetype_query": "Union Budget 2026-27 fiscal deficit", "reason": "Recurring budget Q"}]})
            return _RawResp({"counterparts": [{"original_question_id": first_qid, "status": "VERIFIED", "counterpart_id": f"CA72_{first_qid}", "stem": "What is the fiscal deficit target in Union Budget 2026-27?", "option_a": "4.3%", "option_b": "4.5%", "option_c": "4.9%", "option_d": "5.1%", "official_answer": "A", "explanation_text": "Verified 2026-27 budget.", "source_url": "https://pib.gov.in/budget2026", "verified_as_of": "2026-12"}]})

    class _Completions:
        with_raw_response = _WithRaw()

    return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))


def test_micro_batch_delta_json_checkpoint_resume_and_factuality_gate(tmp_path: Path):
    tax = _sample_taxonomy()
    rows = []
    for i in range(16):
        rows.append({
            "question_id": f"70th_Q{i+1}",
            "exam_cycle": "70th",
            "q_num": i + 1,
            "is_pre_66th": False,
            "subject_id": "CURRENT_AFFAIRS" if i == 0 else "HISTORY",
            "unit_id": "CA_BUDGET_SURVEY" if i == 0 else "HIS_MEDIEVAL",
            "subtopic_id": "CA_BUD_UNION" if i == 0 else "HIS_MED_MUGHAL_SHER",
            "eduteria_section": "",
            "is_bihar_context": False,
            "stem_en": f"Question stem number {i+1} about Union Budget 2024 or Mughal history?",
            "stem_hi": "",
            "option_a": "Opt 1",
            "option_b": "Opt 2",
            "option_c": "Opt 3",
            "option_d": "Opt 4",
            "option_e": "Skip / Unattempted (0 marks)",
            "correct_option": "A",
            "explanation_text": "Sample explanation.",
            "booklet_refs": "P1",
            "is_distractor_watchlist": False,
        })
    bank_df = pd.DataFrame(rows)
    pass0 = run_pass0_deterministic_audit(bank_df, tax, out_path=None)

    calls = []
    client = _make_mock_groq_client(calls)
    ckpt = CheckpointStore(tmp_path / "ckpt.sqlite")
    pacer = RateLimitPacer(sleep_fn=lambda _: None)

    issues, adjs = run_pass1(pass0, bank_df, tax, client, ckpt, pacer, resume=True)
    assert len(issues) == 2  # 16 Qs -> 2 batches of 15 and 1
    assert len(adjs) == 1
    calls_after_first = len(calls)

    # Re-running with resume=True must skip all completed batches (0 new calls)
    issues2, adjs2 = run_pass1(pass0, bank_df, tax, client, ckpt, pacer, resume=True)
    assert len(calls) == calls_after_first
    assert len(issues2) == len(issues)

    # Strict factuality gate: missing source_url downgrades to ELIMINATE_OBSOLETE
    bad_cp = validate_counterpart_item({
        "original_question_id": "70th_Q1",
        "status": "VERIFIED",
        "stem": "What is the 2026-27 target?",
        "option_a": "A1",
        "option_b": "B1",
        "option_c": "C1",
        "option_d": "D1",
        "official_answer": "A",
        "source_url": "",
    })
    assert bad_cp["status"] == "ELIMINATE_OBSOLETE"

    # Pass 2 & Pass 3 materialization
    triages, cps = run_pass2(pass0, adjs, client, ckpt, pacer, resume=True)
    assert len(cps) >= 1
    pq = tmp_path / "curated.parquet"
    sc_md = tmp_path / "spotcheck.md"
    rep = run_pass3_materialize(
        bank_df,
        pass0,
        adjs,
        triages,
        cps,
        tax,
        ckpt=ckpt,
        parquet_path=pq,
        report_json_path=tmp_path / "rep.json",
        summary_md_path=tmp_path / "sum.md",
        spotcheck_md_path=sc_md,
    )
    assert pq.exists()
    assert sc_md.exists()
    assert "72nd BPSC CA Counterparts" in sc_md.read_text(encoding="utf-8")
    assert rep["metrics"]["ca_updated_counterparts"] >= 1


def test_stage1b_high_impact_filter_and_gemini_overflow(monkeypatch):
    from scripts import wp37_audit_and_upgrade_bank as mod

    rec = {"question_id": "Q1", "subject_id": "HISTORY", "unit_id": "HIS_MEDIEVAL", "subtopic_id": "HIS_MED_MUGHAL_SHER"}
    assert mod.is_high_impact_stage1a_issue({"issue_types": ["KEY_MISMATCH"], "confidence": 0.5}, rec) is True
    assert mod.is_high_impact_stage1a_issue({"issue_types": ["FORMAT_ERROR"], "confidence": 0.4}, rec) is True
    assert mod.is_high_impact_stage1a_issue(
        {"issue_types": ["CLASSIFICATION_ERROR"], "confidence": 0.55, "proposed_fix": {"subtopic_id": "OTHER"}},
        rec,
    ) is False
    assert mod.is_high_impact_stage1a_issue(
        {"issue_types": ["CLASSIFICATION_ERROR"], "confidence": 0.55, "proposed_fix": {"unit_id": "HIS_ANCIENT"}},
        rec,
    ) is True
    assert mod.is_high_impact_stage1a_issue({"issue_types": ["CLASSIFICATION_ERROR"], "confidence": 0.85}, rec) is True

    class _Always429:
        def create(self, **kwargs):
            raise RuntimeError("Error code: 429 - tokens per day (TPD) exceeded")

    fake_groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=_Always429())))
    called = {}

    def _fake_gemini(gemini_key, model, system_prompt, user_prompt, use_search=False):
        called["model"] = model
        return {"issues": [{"question_id": "Q1"}]}, model, 100, 20, 0

    monkeypatch.setattr(mod, "_call_gemini_overflow", _fake_gemini)
    pacer = RateLimitPacer(sleep_fn=lambda _: None)
    payload, used_m, pt, ct, _ = mod._call_groq_chat(
        fake_groq,
        pacer,
        mod.PASS1_PRIMARY_MODEL,
        "sys",
        "usr",
        fallback_model=mod.PASS1_FALLBACK_MODEL,
        gemini_key="fake-gemini-key",
        gemini_model=mod.GEMINI_STAGE1A_MODEL,
    )
    assert used_m == mod.GEMINI_STAGE1A_MODEL
    assert called["model"] == mod.GEMINI_STAGE1A_MODEL
    assert payload["issues"][0]["question_id"] == "Q1"


def test_github_store_409_conflict_merge_retry(monkeypatch):
    import base64
    import io
    import urllib.error
    from core.practice.github_store import GitHubLedgerClient

    remote_doc = {
        "sessions": [{"session_id": "s_phone", "mode": "DAILY_MIXED_CAPSULE"}],
        "attempts": [{"attempt_id": "s_phone_001", "question_id": "Q_PHONE"}],
        "mistake_vault": [{"question_id": "Q_V1", "updated_at": "2026-12-08T10:00:00Z", "note": "phone"}],
        "user_settings": {"daily_q_target": "50"},
        "ai_coach_cache": {"k_phone": {"v": 1}},
    }
    local_doc = {
        "sessions": [{"session_id": "s_laptop", "mode": "SAME_DAY_TWO_SUBJECT"}],
        "attempts": [{"attempt_id": "s_laptop_001", "question_id": "Q_LAPTOP"}],
        "mistake_vault": [{"question_id": "Q_V1", "updated_at": "2026-12-08T12:00:00Z", "note": "laptop"}],
        "user_settings": {"today_subjects": "HISTORY,POLITY"},
        "ai_coach_cache": {"k_laptop": {"v": 2}},
    }

    cli = GitHubLedgerClient(repo="owner/repo", token="tok")
    put_payloads = []
    calls = {"put": 0}

    def _fake_req(method, endpoint, payload=None):
        if method == "GET" and "/git/ref/" in endpoint:
            return {"ref": "refs/heads/ledger-data"}
        if method == "GET" and "/contents/" in endpoint:
            b64 = base64.b64encode(json.dumps(remote_doc).encode("utf-8")).decode("ascii")
            return {"sha": "sha_remote_2", "content": b64}
        if method == "PUT":
            calls["put"] += 1
            put_payloads.append(payload)
            if calls["put"] == 1:
                raise urllib.error.HTTPError(endpoint, 409, "Conflict", {}, io.BytesIO(b""))
            return {"content": {"sha": "sha_merged_3"}}
        return {}

    monkeypatch.setattr(cli, "_request", _fake_req)
    new_sha = cli.save_ledger(local_doc, sha="sha_stale_1")
    assert new_sha == "sha_merged_3"
    assert calls["put"] == 2
    merged_sent = json.loads(base64.b64decode(put_payloads[1]["content"]).decode("utf-8"))
    assert {s["session_id"] for s in merged_sent["sessions"]} == {"s_phone", "s_laptop"}
    assert {a["attempt_id"] for a in merged_sent["attempts"]} == {"s_phone_001", "s_laptop_001"}
    assert merged_sent["mistake_vault"][0]["note"] == "laptop"
    assert set(merged_sent["ai_coach_cache"].keys()) == {"k_phone", "k_laptop"}


def test_curated_bank_invariants_and_ca_lab_priority():
    curated_p = REPO_ROOT / "data" / "processed" / "practice_bank_curated.parquet"
    if not curated_p.exists():
        pytest.skip("practice_bank_curated.parquet not yet materialized")

    tax = load_taxonomy_lookup(REPO_ROOT)
    df = load_question_bank(REPO_ROOT, include_pre66=True, include_obsolete_ca=False)
    assert not df.empty
    assert df["is_active_practice"].astype(bool).all()
    assert not df["qa_disposition"].isin(["CA_ELIMINATED_OBSOLETE", "QUARANTINE"]).any()
    assert (df["stem_en"].astype(str).str.strip().str.len() > 0).all()
    assert df["correct_option"].isin(["A", "B", "C", "D", "E"]).all()

    post = df[~df["is_pre_66th"].astype(bool)]
    assert post["subject_id"].isin(tax["valid_subjects"]).all()
    assert post["unit_id"].isin(tax["valid_units"]).all()

    cp = df[df["is_72nd_ca_counterpart"].astype(bool)]
    if not cp.empty:
        assert cp["ca_source_url"].astype(str).str.startswith("http").all()
        picked = select_ca_pattern_questions(df, pd.DataFrame(), n_questions=5, today=cp.verified_as_of.max())
        assert bool(picked.iloc[0]["is_72nd_ca_counterpart"]) is True
