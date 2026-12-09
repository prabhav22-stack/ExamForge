"""
tests/test_wp39_verification_audit.py
WP39: Unit & mocked Gemini verification tests for scripts/wp39_verify_curated_bank.py.
Zero real network calls; uses temporary SQLite checkpoints, reports, and parquet copies.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pandas as pd
import pytest

from scripts import wp39_verify_curated_bank as mod
from scripts.wp39_verify_curated_bank import (
    BlindClassificationBatch,
    BlindClassificationItem,
    CounterpartAuditBatch,
    CounterpartAuditItem,
    KeyOverrideAuditBatch,
    KeyOverrideAuditItem,
    WP39CheckpointStore,
    adjudicate_key_override,
    apply_wp39_fixes_to_df,
    build_human_adjudication_queue,
    call_gemini_structured,
    classify_three_way_consensus,
    compute_track1b_metrics,
    detect_answer_explanation_contradiction,
    detect_duplicate_options,
    detect_stale_ca_leak,
    estimate_dry_run_plan,
    format_blind_pass1_batch,
    is_valid_http_url,
    run_pass0_audit,
    run_pass1_blind_classification,
    run_pass2_ca_fact_check,
    run_pass3_key_override_audit,
    run_pass4_reports_and_apply,
    select_stratified_active_sample,
    validate_pass2_audit_item,
    validate_row_taxonomy,
    wilson_ci,
)


def _sample_taxonomy() -> Dict[str, Any]:
    return {
        "valid_subjects": {
            "HISTORY",
            "GEOGRAPHY",
            "POLITY",
            "ECONOMY",
            "SCIENCE",
            "BIHAR_SPECIAL",
            "CURRENT_AFFAIRS",
            "MATHEMATICS_REASONING",
        },
        "valid_units": {
            "HIS_ANCIENT",
            "HIS_MEDIEVAL",
            "GEO_INDIA",
            "POL_CONSTITUTION",
            "ECO_MACRO",
            "SCI_PHYSICS",
            "BIH_HISTORY",
            "CA_BUDGET_SURVEY",
            "CA_AWARDS_SPORTS",
            "MATH_ARITHMETIC",
        },
        "valid_subtopics": {
            "HIS_ANC_INDUS",
            "HIS_MED_MUGHAL",
            "GEO_IND_RIVERS",
            "POL_CON_FUND_RIGHTS",
            "ECO_MAC_INFLATION",
            "SCI_PHY_OPTICS",
            "BIH_HIS_1857",
            "CA_BUD_UNION",
            "CA_AWD_PADMA",
            "MATH_ARI_PERCENT",
        },
        "unit_to_subject": {
            "HIS_ANCIENT": "HISTORY",
            "HIS_MEDIEVAL": "HISTORY",
            "GEO_INDIA": "GEOGRAPHY",
            "POL_CONSTITUTION": "POLITY",
            "ECO_MACRO": "ECONOMY",
            "SCI_PHYSICS": "SCIENCE",
            "BIH_HISTORY": "BIHAR_SPECIAL",
            "CA_BUDGET_SURVEY": "CURRENT_AFFAIRS",
            "CA_AWARDS_SPORTS": "CURRENT_AFFAIRS",
            "MATH_ARITHMETIC": "MATHEMATICS_REASONING",
        },
        "subtopic_to_unit": {
            "HIS_ANC_INDUS": "HIS_ANCIENT",
            "HIS_MED_MUGHAL": "HIS_MEDIEVAL",
            "GEO_IND_RIVERS": "GEO_INDIA",
            "POL_CON_FUND_RIGHTS": "POL_CONSTITUTION",
            "ECO_MAC_INFLATION": "ECO_MACRO",
            "SCI_PHY_OPTICS": "SCI_PHYSICS",
            "BIH_HIS_1857": "BIH_HISTORY",
            "CA_BUD_UNION": "CA_BUDGET_SURVEY",
            "CA_AWD_PADMA": "CA_AWARDS_SPORTS",
            "MATH_ARI_PERCENT": "MATH_ARITHMETIC",
        },
        "subtopic_to_subject": {
            "HIS_ANC_INDUS": "HISTORY",
            "HIS_MED_MUGHAL": "HISTORY",
            "GEO_IND_RIVERS": "GEOGRAPHY",
            "POL_CON_FUND_RIGHTS": "POLITY",
            "ECO_MAC_INFLATION": "ECONOMY",
            "SCI_PHY_OPTICS": "SCIENCE",
            "BIH_HIS_1857": "BIHAR_SPECIAL",
            "CA_BUD_UNION": "CURRENT_AFFAIRS",
            "CA_AWD_PADMA": "CURRENT_AFFAIRS",
            "MATH_ARI_PERCENT": "MATHEMATICS_REASONING",
        },
        "compact_lookup_text": (
            "HIS_ANCIENT(HISTORY): HIS_ANC_INDUS\n"
            "HIS_MEDIEVAL(HISTORY): HIS_MED_MUGHAL\n"
            "GEO_INDIA(GEOGRAPHY): GEO_IND_RIVERS\n"
            "POL_CONSTITUTION(POLITY): POL_CON_FUND_RIGHTS\n"
            "ECO_MACRO(ECONOMY): ECO_MAC_INFLATION\n"
            "SCI_PHYSICS(SCIENCE): SCI_PHY_OPTICS\n"
            "BIH_HISTORY(BIHAR_SPECIAL): BIH_HIS_1857\n"
            "CA_BUDGET_SURVEY(CURRENT_AFFAIRS): CA_BUD_UNION\n"
            "CA_AWARDS_SPORTS(CURRENT_AFFAIRS): CA_AWD_PADMA\n"
            "MATH_ARITHMETIC(MATHEMATICS_REASONING): MATH_ARI_PERCENT"
        ),
    }


def _base_row(qid: str, **overrides: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "question_id": qid,
        "exam_cycle": "70th",
        "is_pre_66th": False,
        "subject_id": "HISTORY",
        "unit_id": "HIS_MEDIEVAL",
        "subtopic_id": "HIS_MED_MUGHAL",
        "stem_en": f"Sample BPSC question stem for {qid} with sufficient length?",
        "option_a": "First distinct option",
        "option_b": "Second distinct option",
        "option_c": "Third distinct option",
        "option_d": "Fourth distinct option",
        "option_e": "Skip / Unattempted (0 marks)",
        "correct_option": "A",
        "explanation_text": "Option A is supported by historical records.",
        "qa_disposition": "CLEAN",
        "qa_patched": False,
        "is_active_practice": True,
        "is_72nd_ca_counterpart": False,
        "ca_source_url": "",
        "verified_as_of": "",
        "replaced_question_id": "",
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------------------
# 1. Pass 0 Deterministic Integrity, Taxonomy, Regex, Duplicates & Stale CA
# ---------------------------------------------------------------------------


def test_pass0_taxonomy_validator_catches_parent_child_mismatches():
    tax = _sample_taxonomy()

    # Clean post-66th row
    v_ok, fix_ok = validate_row_taxonomy(
        {"is_pre_66th": False, "subject_id": "HISTORY", "unit_id": "HIS_MEDIEVAL", "subtopic_id": "HIS_MED_MUGHAL"},
        tax,
    )
    assert v_ok == []
    assert fix_ok is None

    # Mismatched subtopic_id -> unit_id
    v_sub, fix_sub = validate_row_taxonomy(
        {"is_pre_66th": False, "subject_id": "HISTORY", "unit_id": "HIS_ANCIENT", "subtopic_id": "HIS_MED_MUGHAL"},
        tax,
    )
    assert "SUBTOPIC_UNIT_MISMATCH" in v_sub
    assert fix_sub == {"subject_id": "HISTORY", "unit_id": "HIS_MEDIEVAL", "subtopic_id": "HIS_MED_MUGHAL"}

    # Mismatched unit_id -> subject_id (plus cascading subtopic mismatch)
    v_unit, fix_unit = validate_row_taxonomy(
        {"is_pre_66th": False, "subject_id": "POLITY", "unit_id": "HIS_MEDIEVAL", "subtopic_id": "HIS_MED_MUGHAL"},
        tax,
    )
    assert "UNIT_SUBJECT_MISMATCH" in v_unit
    assert fix_unit == {"subject_id": "HISTORY", "unit_id": "HIS_MEDIEVAL", "subtopic_id": "HIS_MED_MUGHAL"}

    # Unknown IDs
    v_unk, _ = validate_row_taxonomy(
        {"is_pre_66th": False, "subject_id": "UNKNOWN_SUBJ", "unit_id": "UNKNOWN_UNIT", "subtopic_id": "UNKNOWN_ST"},
        tax,
    )
    assert set(v_unk) == {"INVALID_SUBJECT", "INVALID_UNIT", "INVALID_SUBTOPIC"}

    # Pre-66th rows intentionally allow empty unit/subtopic and GENERAL subject
    v_pre_ok, _ = validate_row_taxonomy(
        {"is_pre_66th": True, "subject_id": "GENERAL", "unit_id": "", "subtopic_id": ""},
        tax,
    )
    assert v_pre_ok == []

    v_pre_bad, _ = validate_row_taxonomy(
        {"is_pre_66th": True, "subject_id": "BOGUS_SUBJ", "unit_id": "", "subtopic_id": ""},
        tax,
    )
    assert v_pre_bad == ["INVALID_PRE66_SUBJECT"]


def test_pass0_answer_contradiction_duplicates_and_stale_ca_detectors():
    # Answer vs explanation contradiction regex
    c1 = detect_answer_explanation_contradiction("A", "According to NCERT, Correct Answer: (B).")
    assert c1 is not None and c1["stated_option"] == "B"

    c2 = detect_answer_explanation_contradiction("D", "Therefore Option C is the correct choice.")
    assert c2 is not None and c2["stated_option"] == "C"

    c3 = detect_answer_explanation_contradiction("B", "Ans. (b) Sher Shah Suri defeated Humayun.")
    assert c3 is None  # matches B

    c4 = detect_answer_explanation_contradiction("A", "Ans: (d) is explicitly proven below.")
    assert c4 is not None and c4["stated_option"] == "D"

    # Duplicate options detector (exact, punctuation-only, near-duplicate, and numeric false-positive guard)
    dups_exact = detect_duplicate_options({"A": "Patna", "B": "Gaya", "C": "patna.", "D": "Nalanda"})
    assert dups_exact == ["A~C"]

    dups_near = detect_duplicate_options({
        "A": "Reserve Bank of India Governor",
        "B": "Reserve Bank of India Governer",
        "C": "Ministry of Finance",
        "D": "NITI Aayog",
    })
    assert dups_near == ["A~B"]

    dups_numeric_diff = detect_duplicate_options({
        "A": "Union Budget fiscal deficit 4.3%",
        "B": "Union Budget fiscal deficit 4.5%",
        "C": "Union Budget fiscal deficit 4.9%",
        "D": "Union Budget fiscal deficit 5.1%",
    })
    assert dups_numeric_diff == []

    # Stale CA detector
    leaks = detect_stale_ca_leak("Who won Padma Awards 2022 after Union Budget 2023 and 2019 summit?")
    assert any("2019" in t for t in leaks)
    assert any("2022" in t for t in leaks)
    assert any("2023" in t for t in leaks)
    assert detect_stale_ca_leak("Union Budget 2026-27 fiscal deficit target in 2026?") == []

    # URL syntax check
    assert is_valid_http_url("https://pib.gov.in/PressReleasePage.aspx?PRID=123")
    assert not is_valid_http_url("not-a-url")
    assert not is_valid_http_url("ftp://example.com/file")


def test_run_pass0_audit_inventory_and_flags():
    tax = _sample_taxonomy()
    base_df = pd.DataFrame([
        _base_row("Q_RECLASS", subject_id="GEOGRAPHY", unit_id="GEO_INDIA", subtopic_id="GEO_IND_RIVERS"),
        _base_row("Q_KEY", correct_option="B"),
        _base_row("Q_CONTRA", correct_option="A", explanation_text="Correct Answer: (C) because..."),
        _base_row("Q_STALE_CA", subject_id="CURRENT_AFFAIRS", unit_id="CA_BUDGET_SURVEY", subtopic_id="CA_BUD_UNION",
                  stem_en="Economic Survey 2023 growth projection was?"),
        _base_row("Q_QUAR", qa_disposition="QUARANTINE", is_active_practice=False),
        _base_row("Q_OBS", qa_disposition="CA_ELIMINATED_OBSOLETE", is_active_practice=False),
        _base_row("Q_REMOVED"),
    ])
    cur_df = pd.DataFrame([
        # Reclassified + hierarchy mismatch (unit=HIS_ANCIENT, subtopic=HIS_MED_MUGHAL)
        _base_row("Q_RECLASS", subject_id="HISTORY", unit_id="HIS_ANCIENT", subtopic_id="HIS_MED_MUGHAL"),
        # Key override
        _base_row("Q_KEY", correct_option="C"),
        # Answer contradiction + duplicate options + empty check skipped since non-empty
        _base_row("Q_CONTRA", correct_option="A", explanation_text="Correct Answer: (C) because...",
                  option_b="Same duplicate option.", option_c="Same duplicate option"),
        # Stale active CA leak
        _base_row("Q_STALE_CA", subject_id="CURRENT_AFFAIRS", unit_id="CA_BUDGET_SURVEY", subtopic_id="CA_BUD_UNION",
                  stem_en="Economic Survey 2023 growth projection was?"),
        # Inactive rows should not raise active-only flags
        _base_row("Q_QUAR", qa_disposition="QUARANTINE", is_active_practice=False, explanation_text=""),
        _base_row("Q_OBS", qa_disposition="CA_ELIMINATED_OBSOLETE", is_active_practice=False, explanation_text=""),
        # Added CA counterpart with malformed URL
        _base_row("CA72_NEW1", subject_id="CURRENT_AFFAIRS", unit_id="CA_AWARDS_SPORTS", subtopic_id="CA_AWD_PADMA",
                  is_72nd_ca_counterpart=True, ca_source_url="bad-url", explanation_text=""),
    ])

    res = run_pass0_audit(cur_df, base_df, tax)
    assert res["curated_total"] == 7
    assert res["baseline_total"] == 7
    assert res["active_count"] == 5
    assert res["inactive_count"] == 2
    assert res["added_ids"] == ["CA72_NEW1"]
    assert res["removed_ids"] == ["Q_REMOVED"]
    assert res["ai_reclassified_ids"] == ["Q_RECLASS"]
    assert res["ai_key_override_ids"] == ["Q_KEY"]
    assert res["ca_counterpart_ids"] == ["CA72_NEW1"]
    assert res["quarantine_ids"] == ["Q_QUAR"]
    assert res["ca_eliminated_obsolete_ids"] == ["Q_OBS"]
    assert len(res["hierarchy_mismatches"]) == 1
    assert res["hierarchy_mismatches"][0]["question_id"] == "Q_RECLASS"
    assert [x["question_id"] for x in res["answer_contradictions"]] == ["Q_CONTRA"]
    assert [x["question_id"] for x in res["duplicate_options"]] == ["Q_CONTRA"]
    assert [x["question_id"] for x in res["stale_ca_leaks"]] == ["Q_STALE_CA"]
    assert res["empty_explanations"] == ["CA72_NEW1"]
    assert [x["question_id"] for x in res["malformed_counterpart_urls"]] == ["CA72_NEW1"]


# ---------------------------------------------------------------------------
# 2. Mocked Gemini Client: Consensus Routing, Wilson CI & Fallback Mechanics
# ---------------------------------------------------------------------------


def test_three_way_consensus_and_wilson_ci_math():
    orig = ("GEOGRAPHY", "GEO_INDIA", "GEO_IND_RIVERS")
    wp37 = ("HISTORY", "HIS_MEDIEVAL", "HIS_MED_MUGHAL")

    assert classify_three_way_consensus(orig, wp37, wp37) == "CONFIRMED_WP37"
    assert classify_three_way_consensus(orig, wp37, orig) == "REVERT_TO_ORIGINAL"
    assert classify_three_way_consensus(orig, wp37, ("POLITY", "POL_CONSTITUTION", "POL_CON_FUND_RIGHTS")) == "THREE_WAY_DISPUTE"

    assert wilson_ci(0, 0) == (0.0, 0.0, 0.0)
    p0, lo0, hi0 = wilson_ci(0, 100)
    assert p0 == 0.0 and lo0 == pytest.approx(0.0, abs=1e-12)
    z = 1.959963984540054
    expected_hi0 = (z * z / 100.0) / (1.0 + z * z / 100.0)
    assert hi0 == pytest.approx(expected_hi0, rel=1e-6)

    p10, lo10, hi10 = wilson_ci(10, 100)
    assert p10 == pytest.approx(0.10)
    assert 0.05 < lo10 < 0.10 < hi10 < 0.18

    p100, lo100, hi100 = wilson_ci(100, 100)
    assert p100 == 1.0 and hi100 == 1.0 and lo100 > 0.95


def test_call_gemini_structured_two_step_search_and_model_fallback():
    calls: List[Dict[str, Any]] = []

    class _MockModels:
        def generate_content(self, *, model: str, contents: str, config: Any):
            calls.append({"model": model, "contents": contents, "config": config})
            # Fail primary model completely
            if model == "m-primary":
                raise RuntimeError("429 quota exceeded")
            # On fallback model with search: single-step search+schema fails, 2-step succeeds
            if getattr(config, "tools", None) and getattr(config, "response_schema", None):
                raise RuntimeError("Tool use with response_schema unsupported")
            if getattr(config, "tools", None):
                src = SimpleNamespace(web=SimpleNamespace(uri="https://pib.gov.in/2026", title="PIB 2026"))
                cand = SimpleNamespace(grounding_metadata=SimpleNamespace(grounding_chunks=[src]))
                return SimpleNamespace(
                    text="Q1 is verified true with source PIB 2026.",
                    candidates=[cand],
                    usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=20, cached_content_token_count=0),
                )
            # Step 2 JSON parse
            return SimpleNamespace(
                parsed=KeyOverrideAuditBatch(
                    audits=[KeyOverrideAuditItem(question_id="Q1", gemini_answer="B", confidence=0.95, proof_summary="Proven", source_url="")]
                ),
                usage_metadata=SimpleNamespace(prompt_token_count=30, candidates_token_count=15, cached_content_token_count=5),
            )

    client = SimpleNamespace(models=_MockModels())
    parsed, used_model, pt, ct, cached, sources = call_gemini_structured(
        client=client,
        prompt="Verify Q1",
        schema=KeyOverrideAuditBatch,
        models=["m-primary", "m-fallback"],
        use_search=True,
        max_retries=0,
        sleep_fn=lambda _: None,
    )
    assert used_model == "m-fallback"
    assert isinstance(parsed, KeyOverrideAuditBatch)
    assert parsed.audits[0].gemini_answer == "B"
    assert pt == 70 and ct == 35 and cached == 5
    assert sources == [{"title": "PIB 2026", "url": "https://pib.gov.in/2026"}]


def test_pass1_blind_classification_consensus_stratification_and_hiding_labels(tmp_path: Path):
    tax = _sample_taxonomy()
    # 3 reclassified rows + 16 untouched active rows across all 8 subjects (2 per subject)
    subjects = sorted(tax["valid_subjects"])
    subj_to_unit = {
        "HISTORY": ("HIS_MEDIEVAL", "HIS_MED_MUGHAL"),
        "GEOGRAPHY": ("GEO_INDIA", "GEO_IND_RIVERS"),
        "POLITY": ("POL_CONSTITUTION", "POL_CON_FUND_RIGHTS"),
        "ECONOMY": ("ECO_MACRO", "ECO_MAC_INFLATION"),
        "SCIENCE": ("SCI_PHYSICS", "SCI_PHY_OPTICS"),
        "BIHAR_SPECIAL": ("BIH_HISTORY", "BIH_HIS_1857"),
        "CURRENT_AFFAIRS": ("CA_AWARDS_SPORTS", "CA_AWD_PADMA"),
        "MATHEMATICS_REASONING": ("MATH_ARITHMETIC", "MATH_ARI_PERCENT"),
    }

    base_rows = [
        _base_row("R_CONF", subject_id="GEOGRAPHY", unit_id="GEO_INDIA", subtopic_id="GEO_IND_RIVERS"),
        _base_row("R_REV", subject_id="GEOGRAPHY", unit_id="GEO_INDIA", subtopic_id="GEO_IND_RIVERS"),
        _base_row("R_DISP", subject_id="GEOGRAPHY", unit_id="GEO_INDIA", subtopic_id="GEO_IND_RIVERS"),
    ]
    cur_rows = [
        _base_row("R_CONF", subject_id="HISTORY", unit_id="HIS_MEDIEVAL", subtopic_id="HIS_MED_MUGHAL"),
        _base_row("R_REV", subject_id="HISTORY", unit_id="HIS_MEDIEVAL", subtopic_id="HIS_MED_MUGHAL"),
        _base_row("R_DISP", subject_id="HISTORY", unit_id="HIS_MEDIEVAL", subtopic_id="HIS_MED_MUGHAL"),
    ]
    for sid in subjects:
        uid, stid = subj_to_unit[sid]
        for k in range(2):
            r = _base_row(f"U_{sid}_{k}", subject_id=sid, unit_id=uid, subtopic_id=stid)
            base_rows.append(r)
            cur_rows.append(dict(r))

    base_df = pd.DataFrame(base_rows)
    cur_df = pd.DataFrame(cur_rows)
    pass0 = run_pass0_audit(cur_df, base_df, tax)

    # Verify blind prompt formatter strictly hides original & WP37 taxonomy labels
    blind_json = format_blind_pass1_batch([cur_rows[0]])
    assert "subject_id" not in blind_json
    assert "unit_id" not in blind_json
    assert "subtopic_id" not in blind_json
    assert "HIS_MEDIEVAL" not in blind_json

    captured_prompts: List[str] = []

    class _MockModels:
        def generate_content(self, *, model: str, contents: str, config: Any):
            captured_prompts.append(contents)
            batch_items = json.loads(contents)
            out: List[BlindClassificationItem] = []
            for item in batch_items:
                qid = item["question_id"]
                if qid == "R_CONF":
                    out.append(BlindClassificationItem(question_id=qid, subject_id="HISTORY", unit_id="HIS_MEDIEVAL", subtopic_id="HIS_MED_MUGHAL", confidence=0.92))
                elif qid == "R_REV":
                    out.append(BlindClassificationItem(question_id=qid, subject_id="GEOGRAPHY", unit_id="GEO_INDIA", subtopic_id="GEO_IND_RIVERS", confidence=0.91))
                elif qid == "R_DISP":
                    out.append(BlindClassificationItem(question_id=qid, subject_id="POLITY", unit_id="POL_CONSTITUTION", subtopic_id="POL_CON_FUND_RIGHTS", confidence=0.75, rationale="Polity angle"))
                elif qid == "U_HISTORY_0":
                    # Inject 1 deliberate discrepancy in Track 1B
                    out.append(BlindClassificationItem(question_id=qid, subject_id="BIHAR_SPECIAL", unit_id="BIH_HISTORY", subtopic_id="BIH_HIS_1857", confidence=0.80, rationale="Bihar 1857"))
                else:
                    sid = qid.split("_", 1)[1].rsplit("_", 1)[0]
                    uid, stid = subj_to_unit[sid]
                    out.append(BlindClassificationItem(question_id=qid, subject_id=sid, unit_id=uid, subtopic_id=stid, confidence=0.95))
            return SimpleNamespace(
                parsed=BlindClassificationBatch(classifications=out),
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=40, cached_content_token_count=80),
            )

    client = SimpleNamespace(models=_MockModels())
    ckpt = WP39CheckpointStore(tmp_path / "wp39_verify_checkpoint.sqlite")

    res = run_pass1_blind_classification(cur_df, base_df, pass0, tax, client, ckpt, resume=True)
    assert res["track_1a"]["counts"] == {"CONFIRMED_WP37": 1, "REVERT_TO_ORIGINAL": 1, "THREE_WAY_DISPUTE": 1}
    assert res["track_1b"]["sample_size"] == 16
    assert res["track_1b"]["overall_subject_errors"] == 1
    assert res["track_1b"]["overall_unit_errors"] == 1
    assert res["track_1b"]["overall_subject_error_rate"] == pytest.approx(1 / 16, abs=1e-4)
    assert len(res["track_1b"]["discrepancies"]) == 1
    assert res["track_1b"]["discrepancies"][0]["question_id"] == "U_HISTORY_0"
    assert len(res["track_1b_clean_ids"]) == 15

    # Ensure stratified sample excluded reclassified IDs
    t1b_prompt_ids = {x["question_id"] for x in json.loads(captured_prompts[1])}
    assert t1b_prompt_ids.isdisjoint({"R_CONF", "R_REV", "R_DISP"})

    # Resume check: re-running with same checkpoint must make 0 Gemini calls
    calls_before = len(captured_prompts)
    res_resumed = run_pass1_blind_classification(cur_df, base_df, pass0, tax, client, ckpt, resume=True)
    assert len(captured_prompts) == calls_before
    assert res_resumed["track_1a"]["counts"] == res["track_1a"]["counts"]


# ---------------------------------------------------------------------------
# 3. Conservative Pass 3 Key-Override Audit
# ---------------------------------------------------------------------------


def test_pass3_conservative_adjudication_and_mocked_audit(tmp_path: Path):
    # Direct unit tests for adjudicate_key_override
    kept = adjudicate_key_override("B", "C", "C", 0.90, "Mathematically equals 12%", "https://ncert.nic.in/math")
    assert kept["disposition"] == "KEPT_WP37" and kept["final_answer"] == "C"

    low_conf = adjudicate_key_override("B", "C", "C", 0.89, "Likely C", "https://example.com")
    assert low_conf["disposition"] == "HUMAN_REVIEW" and low_conf["final_answer"] == "C"

    empty_proof = adjudicate_key_override("B", "C", "C", 0.99, "   ", "https://example.com")
    assert empty_proof["disposition"] == "HUMAN_REVIEW"

    reverted = adjudicate_key_override("B", "C", "B", 0.72, "Official BPSC final key is B")
    assert reverted["disposition"] == "REVERTED" and reverted["final_answer"] == "B"

    dispute = adjudicate_key_override("B", "C", "UNCLEAR", 0.40, "OCR corrupted option D")
    assert dispute["disposition"] == "HUMAN_REVIEW"

    # End-to-end mocked Pass 3 + SQLite resume
    tax = _sample_taxonomy()
    base_df = pd.DataFrame([
        _base_row("K_KEEP", correct_option="B"),
        _base_row("K_REVERT", correct_option="A"),
        _base_row("K_LOWCONF", correct_option="A"),
    ])
    cur_df = pd.DataFrame([
        _base_row("K_KEEP", correct_option="C"),
        _base_row("K_REVERT", correct_option="D"),
        _base_row("K_LOWCONF", correct_option="D"),
    ])
    pass0 = run_pass0_audit(cur_df, base_df, tax)

    calls: List[str] = []

    class _MockModels:
        def generate_content(self, *, model: str, contents: str, config: Any):
            calls.append(contents)
            assert getattr(config, "tools", None)  # Google Search grounding tool attached
            if "K_KEEP" in contents:
                item = KeyOverrideAuditItem(question_id="K_KEEP", gemini_answer="C", confidence=0.95, proof_summary="Verified C", source_url="")
            elif "K_REVERT" in contents:
                item = KeyOverrideAuditItem(question_id="K_REVERT", gemini_answer="A", confidence=0.88, proof_summary="Original A is right", source_url="https://bpsc.bih.nic.in")
            else:
                item = KeyOverrideAuditItem(question_id="K_LOWCONF", gemini_answer="D", confidence=0.82, proof_summary="Uncertain OCR", source_url="")

            src = SimpleNamespace(web=SimpleNamespace(uri="https://pib.gov.in/ref", title="PIB Ref"))
            cand = SimpleNamespace(grounding_metadata=SimpleNamespace(grounding_chunks=[src]))
            return SimpleNamespace(
                parsed=KeyOverrideAuditBatch(audits=[item]),
                candidates=[cand],
                usage_metadata=SimpleNamespace(prompt_token_count=50, candidates_token_count=20, cached_content_token_count=0),
            )

    client = SimpleNamespace(models=_MockModels())
    ckpt = WP39CheckpointStore(tmp_path / "wp39_verify_checkpoint.sqlite")

    p3 = run_pass3_key_override_audit(cur_df, base_df, pass0, client, ckpt, resume=True)
    assert len(calls) == 3
    assert p3["counts"] == {"KEPT_WP37": 1, "REVERTED": 1, "HUMAN_REVIEW": 1}
    keep_item = next(it for it in p3["items"] if it["question_id"] == "K_KEEP")
    assert keep_item["source_url"] == "https://pib.gov.in/ref"  # fell back to grounding source

    # Resume must skip all 3 already-verified items
    p3_again = run_pass3_key_override_audit(cur_df, base_df, pass0, client, ckpt, resume=True)
    assert len(calls) == 3
    assert p3_again["counts"] == p3["counts"]


# ---------------------------------------------------------------------------
# 4. Pass 2 CA Counterpart Grounded Audit: Quarantine & Patching
# ---------------------------------------------------------------------------


def test_pass2_ca_fact_check_quarantine_multi_correct_and_patching(tmp_path: Path):
    orig_row = _base_row(
        "CA72_Q1",
        subject_id="CURRENT_AFFAIRS",
        unit_id="CA_AWARDS_SPORTS",
        subtopic_id="CA_AWD_PADMA",
        is_72nd_ca_counterpart=True,
        ca_source_url="https://pib.gov.in/old",
    )

    # Multi-correct distractor (single_correct_verified=False) forces QUARANTINE_UNVERIFIED even if Gemini said VERIFIED_PASS
    multi_correct = validate_pass2_audit_item(
        CounterpartAuditItem(
            question_id="CA72_Q1",
            disposition="VERIFIED_PASS",
            answer_verified=True,
            single_correct_verified=False,
            recency_2025_2026_verified=True,
            explanation_url_aligned=True,
            verified_source_url="https://pib.gov.in/new",
        ),
        orig_row,
    )
    assert multi_correct["disposition"] == "QUARANTINE_UNVERIFIED"

    # FIXED_ANSWER_OR_TEXT with invalid URL also downgrades to QUARANTINE_UNVERIFIED
    bad_url_fix = validate_pass2_audit_item(
        CounterpartAuditItem(
            question_id="CA72_Q1",
            disposition="FIXED_ANSWER_OR_TEXT",
            single_correct_verified=True,
            patched_correct_option="B",
            verified_source_url="not_a_url",
        ),
        {**orig_row, "ca_source_url": ""},
    )
    assert bad_url_fix["disposition"] == "QUARANTINE_UNVERIFIED"

    # End-to-end Pass 2 with 3 counterparts: VERIFIED_PASS, FIXED_ANSWER_OR_TEXT, QUARANTINE_UNVERIFIED
    cur_df = pd.DataFrame([
        _base_row("CA72_PASS", subject_id="CURRENT_AFFAIRS", unit_id="CA_AWARDS_SPORTS", subtopic_id="CA_AWD_PADMA",
                  is_72nd_ca_counterpart=True, ca_source_url="https://pib.gov.in/pass"),
        _base_row("CA72_FIX", subject_id="CURRENT_AFFAIRS", unit_id="CA_BUDGET_SURVEY", subtopic_id="CA_BUD_UNION",
                  is_72nd_ca_counterpart=True, ca_source_url="https://indiabudget.gov.in/old", correct_option="A"),
        _base_row("CA72_QUAR", subject_id="CURRENT_AFFAIRS", unit_id="CA_AWARDS_SPORTS", subtopic_id="CA_AWD_PADMA",
                  is_72nd_ca_counterpart=True, ca_source_url="https://pib.gov.in/quar"),
    ])

    calls: List[str] = []

    class _MockModels:
        def generate_content(self, *, model: str, contents: str, config: Any):
            calls.append(contents)
            assert getattr(config, "tools", None)
            payload = json.loads(contents.split(":\n", 1)[1])
            audits: List[CounterpartAuditItem] = []
            for row in payload:
                qid = row["question_id"]
                if qid == "CA72_PASS":
                    audits.append(CounterpartAuditItem(
                        question_id=qid,
                        disposition="VERIFIED_PASS",
                        verified_source_url="https://pib.gov.in/pass",
                        audit_notes="All 4 checks passed.",
                    ))
                elif qid == "CA72_FIX":
                    audits.append(CounterpartAuditItem(
                        question_id=qid,
                        disposition="FIXED_ANSWER_OR_TEXT",
                        patched_stem_en="Updated 2026-27 Union Budget fiscal deficit target is?",
                        patched_option_a="4.1%",
                        patched_option_b="4.3%",
                        patched_option_c="4.8%",
                        patched_option_d="5.2%",
                        patched_correct_option="B",
                        patched_explanation_text="Union Budget 2026-27 set fiscal deficit at 4.3% of GDP.",
                        verified_source_url="https://indiabudget.gov.in/2026",
                        audit_notes="Corrected option B & source URL.",
                    ))
                else:
                    audits.append(CounterpartAuditItem(
                        question_id=qid,
                        disposition="VERIFIED_PASS",  # gate must downgrade due to single_correct_verified=False
                        single_correct_verified=False,
                        verified_source_url="https://pib.gov.in/quar",
                        audit_notes="Two options both won in 2026.",
                    ))
            return SimpleNamespace(
                parsed=CounterpartAuditBatch(audits=audits),
                usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=45, cached_content_token_count=0),
            )

    client = SimpleNamespace(models=_MockModels())
    ckpt = WP39CheckpointStore(tmp_path / "wp39_verify_checkpoint.sqlite")

    p2 = run_pass2_ca_fact_check(cur_df, client, ckpt, resume=True)
    assert len(calls) == 2  # 3 items with PASS2_BATCH_SIZE=2 -> 2 calls
    assert p2["counts"] == {"VERIFIED_PASS": 1, "FIXED_ANSWER_OR_TEXT": 1, "QUARANTINE_UNVERIFIED": 1}

    # Partial resume check: adding a new counterpart row only calls Gemini for the new row
    cur_df_plus = pd.concat(
        [
            cur_df,
            pd.DataFrame([
                _base_row("CA72_NEW_ONLY", subject_id="CURRENT_AFFAIRS", unit_id="CA_AWARDS_SPORTS", subtopic_id="CA_AWD_PADMA",
                          is_72nd_ca_counterpart=True, ca_source_url="https://pib.gov.in/new_only"),
            ]),
        ],
        ignore_index=True,
    )
    p2_resumed = run_pass2_ca_fact_check(cur_df_plus, client, ckpt, resume=True)
    assert len(calls) == 3  # only 1 additional call for CA72_NEW_ONLY
    assert p2_resumed["total"] == 4
    # Re-running again skips all 4 (0 new calls)
    run_pass2_ca_fact_check(cur_df_plus, client, ckpt, resume=True)
    assert len(calls) == 3


# ---------------------------------------------------------------------------
# 5. Pass 4 Reports, Human Queue CSV & --apply-fixes Parquet Update + Resume
# ---------------------------------------------------------------------------


def test_pass4_reports_human_queue_and_apply_fixes_on_temp_copy(tmp_path: Path):
    tax = _sample_taxonomy()
    base_df = pd.DataFrame([
        _base_row("Q_HM", subject_id="HISTORY", unit_id="HIS_MEDIEVAL", subtopic_id="HIS_MED_MUGHAL"),
        _base_row("Q_REV", subject_id="GEOGRAPHY", unit_id="GEO_INDIA", subtopic_id="GEO_IND_RIVERS"),
        _base_row("Q_DISP", subject_id="GEOGRAPHY", unit_id="GEO_INDIA", subtopic_id="GEO_IND_RIVERS"),
        _base_row("Q_KEY_REV", correct_option="B"),
        _base_row("Q_KEY_HR", correct_option="A"),
        _base_row("Q_CLEAN"),
    ])
    cur_df = pd.DataFrame([
        # Pass 0 hierarchy mismatch: unit says HIS_ANCIENT, subtopic says HIS_MED_MUGHAL
        _base_row("Q_HM", subject_id="HISTORY", unit_id="HIS_ANCIENT", subtopic_id="HIS_MED_MUGHAL"),
        # Reclassified rows
        _base_row("Q_REV", subject_id="HISTORY", unit_id="HIS_MEDIEVAL", subtopic_id="HIS_MED_MUGHAL"),
        _base_row("Q_DISP", subject_id="HISTORY", unit_id="HIS_MEDIEVAL", subtopic_id="HIS_MED_MUGHAL"),
        # Key overrides
        _base_row("Q_KEY_REV", correct_option="C"),
        _base_row("Q_KEY_HR", correct_option="D"),
        # Untouched clean row (also answer contradiction for human queue test)
        _base_row("Q_CLEAN", correct_option="A", explanation_text="Correct Answer: (B) per source."),
        # CA counterparts
        _base_row("CA72_FIXED", subject_id="CURRENT_AFFAIRS", unit_id="CA_BUDGET_SURVEY", subtopic_id="CA_BUD_UNION",
                  is_72nd_ca_counterpart=True, ca_source_url="https://indiabudget.gov.in/old", correct_option="A"),
        _base_row("CA72_QUAR", subject_id="CURRENT_AFFAIRS", unit_id="CA_AWARDS_SPORTS", subtopic_id="CA_AWD_PADMA",
                  is_72nd_ca_counterpart=True, ca_source_url="https://pib.gov.in/quar"),
    ])

    pass0 = run_pass0_audit(cur_df, base_df, tax)
    pass1 = {
        "track_1a": {
            "total": 2,
            "counts": {"CONFIRMED_WP37": 0, "REVERT_TO_ORIGINAL": 1, "THREE_WAY_DISPUTE": 1},
            "items": [
                {
                    "question_id": "Q_REV",
                    "original_label": ("GEOGRAPHY", "GEO_INDIA", "GEO_IND_RIVERS"),
                    "wp37_label": ("HISTORY", "HIS_MEDIEVAL", "HIS_MED_MUGHAL"),
                    "gemini_label": ("GEOGRAPHY", "GEO_INDIA", "GEO_IND_RIVERS"),
                    "verdict": "REVERT_TO_ORIGINAL",
                    "confidence": 0.93,
                    "rationale": "Clearly river geography",
                },
                {
                    "question_id": "Q_DISP",
                    "original_label": ("GEOGRAPHY", "GEO_INDIA", "GEO_IND_RIVERS"),
                    "wp37_label": ("HISTORY", "HIS_MEDIEVAL", "HIS_MED_MUGHAL"),
                    "gemini_label": ("POLITY", "POL_CONSTITUTION", "POL_CON_FUND_RIGHTS"),
                    "verdict": "THREE_WAY_DISPUTE",
                    "confidence": 0.70,
                    "rationale": "Ambiguous constitutional river act",
                },
            ],
        },
        "track_1b": {
            "sample_size": 1,
            "overall_subject_errors": 0,
            "overall_subject_error_rate": 0.0,
            "overall_subject_wilson_95_ci": [0.0, 0.7935],
            "overall_unit_errors": 0,
            "overall_unit_error_rate": 0.0,
            "overall_unit_wilson_95_ci": [0.0, 0.7935],
            "by_subject": {
                "HISTORY": {
                    "n": 1,
                    "subject_errors": 0,
                    "subject_error_rate": 0.0,
                    "subject_wilson_95_ci": [0.0, 0.7935],
                    "unit_errors": 0,
                    "unit_error_rate": 0.0,
                    "unit_wilson_95_ci": [0.0, 0.7935],
                }
            },
            "by_unit": {},
            "discrepancies": [],
        },
        "track_1b_clean_ids": ["Q_CLEAN"],
    }
    pass2 = {
        "total": 2,
        "counts": {"VERIFIED_PASS": 0, "FIXED_ANSWER_OR_TEXT": 1, "QUARANTINE_UNVERIFIED": 1},
        "items": [
            {
                "question_id": "CA72_FIXED",
                "disposition": "FIXED_ANSWER_OR_TEXT",
                "answer_verified": False,
                "single_correct_verified": True,
                "recency_2025_2026_verified": True,
                "explanation_url_aligned": True,
                "original_stem_en": "Old stem",
                "original_correct_option": "A",
                "original_source_url": "https://indiabudget.gov.in/old",
                "patched_stem_en": "Updated 2026-27 fiscal deficit stem?",
                "patched_option_a": "4.1%",
                "patched_option_b": "4.3%",
                "patched_option_c": "4.7%",
                "patched_option_d": "5.0%",
                "patched_correct_option": "B",
                "patched_explanation_text": "Patched explanation.",
                "verified_source_url": "https://indiabudget.gov.in/2026",
                "audit_notes": "Updated to 4.3%.",
            },
            {
                "question_id": "CA72_QUAR",
                "disposition": "QUARANTINE_UNVERIFIED",
                "answer_verified": False,
                "single_correct_verified": False,
                "recency_2025_2026_verified": True,
                "explanation_url_aligned": False,
                "original_stem_en": "Multi-correct stem",
                "original_correct_option": "A",
                "original_source_url": "https://pib.gov.in/quar",
                "patched_stem_en": "Multi-correct stem",
                "patched_option_a": "Opt1",
                "patched_option_b": "Opt2",
                "patched_option_c": "Opt3",
                "patched_option_d": "Opt4",
                "patched_correct_option": "A",
                "patched_explanation_text": "Expl",
                "verified_source_url": "https://pib.gov.in/quar",
                "audit_notes": "Multi-correct distractor.",
            },
        ],
    }
    pass3 = {
        "total": 2,
        "counts": {"KEPT_WP37": 0, "REVERTED": 1, "HUMAN_REVIEW": 1},
        "items": [
            {
                "question_id": "Q_KEY_REV",
                "original_answer": "B",
                "wp37_answer": "C",
                "gemini_answer": "B",
                "confidence": 0.94,
                "disposition": "REVERTED",
                "final_answer": "B",
                "proof_summary": "Official BPSC key is B",
                "source_url": "https://bpsc.bih.nic.in",
            },
            {
                "question_id": "Q_KEY_HR",
                "original_answer": "A",
                "wp37_answer": "D",
                "gemini_answer": "D",
                "confidence": 0.78,
                "disposition": "HUMAN_REVIEW",
                "final_answer": "D",
                "proof_summary": "Confidence below 0.90",
                "source_url": "",
            },
        ],
    }

    ckpt = WP39CheckpointStore(tmp_path / "wp39_verify_checkpoint.sqlite")
    ckpt.record_batch_usage("pass1a", "b_0000_Q_REV", "gemini-3.8-flash", 120, 30, 80)

    pq_out = tmp_path / "practice_bank_curated.parquet"
    rep_json = tmp_path / "wp39_verification_report.json"
    sum_md = tmp_path / "wp39_verification_summary.md"
    hq_csv = tmp_path / "wp39_human_adjudication_queue.csv"

    report = run_pass4_reports_and_apply(
        curated_df=cur_df,
        baseline_df=base_df,
        pass0=pass0,
        pass1=pass1,
        pass2=pass2,
        pass3=pass3,
        ckpt=ckpt,
        apply_fixes=True,
        parquet_path=pq_out,
        report_json_path=rep_json,
        summary_md_path=sum_md,
        human_queue_csv_path=hq_csv,
    )

    assert pq_out.exists()
    assert rep_json.exists()
    assert sum_md.exists()
    assert hq_csv.exists()

    # Check human queue CSV only contains unresolved disputes with blank human_decision
    qdf = pd.read_csv(hq_csv, dtype=str).fillna("")
    assert set(qdf["question_id"]) == {"Q_DISP", "Q_KEY_HR", "Q_CLEAN"}
    assert (qdf["human_decision"] == "").all()

    # Check updated parquet
    out_df = pd.read_parquet(pq_out).set_index("question_id")
    assert out_df.loc["Q_HM", "unit_id"] == "HIS_MEDIEVAL"
    assert out_df.loc["Q_HM", "wp39_verified_status"] == "VERIFIED_FIXED"

    assert out_df.loc["Q_REV", "subject_id"] == "GEOGRAPHY"
    assert out_df.loc["Q_REV", "unit_id"] == "GEO_INDIA"
    assert out_df.loc["Q_REV", "wp39_verified_status"] == "VERIFIED_FIXED"

    assert out_df.loc["Q_KEY_REV", "correct_option"] == "B"
    assert out_df.loc["Q_KEY_REV", "wp39_verified_status"] == "VERIFIED_FIXED"

    assert out_df.loc["CA72_FIXED", "correct_option"] == "B"
    assert out_df.loc["CA72_FIXED", "ca_source_url"] == "https://indiabudget.gov.in/2026"
    assert out_df.loc["CA72_FIXED", "verified_as_of"] == "2026-12"
    assert out_df.loc["CA72_FIXED", "wp39_verified_status"] == "VERIFIED_FIXED"

    assert bool(out_df.loc["CA72_QUAR", "is_active_practice"]) is False
    assert out_df.loc["CA72_QUAR", "qa_disposition"] == "QUARANTINE"
    assert out_df.loc["CA72_QUAR", "wp39_verified_status"] == "VERIFIED_FIXED"

    assert out_df.loc["Q_CLEAN", "wp39_verified_status"] == "VERIFIED_PASS"
    assert out_df.loc["Q_DISP", "wp39_verified_status"] == "UNTOUCHED_CLEAN"

    assert report["apply_counts"] == {
        "hierarchy_fixed": 1,
        "reclassified_reverted": 1,
        "key_overrides_reverted": 1,
        "ca_counterparts_fixed": 1,
        "ca_counterparts_quarantined": 1,
    }
    md_text = sum_md.read_text(encoding="utf-8")
    assert "Pass 0: Deterministic Integrity & Diff Audit" in md_text
    assert "Pass 1B: Stratified Untouched Active Sample & 95% Wilson CI" in md_text
    assert "Pass 2 Side-by-Side Diffs" in md_text
    assert "Pass 3: Key Override Grounded Audit" in md_text


def test_dry_run_estimator_and_checkpoint_skip_counts(tmp_path: Path):
    tax = _sample_taxonomy()
    base_df = pd.DataFrame([_base_row("Q1"), _base_row("Q2", correct_option="A")])
    cur_df = pd.DataFrame([
        _base_row("Q1", subject_id="GEOGRAPHY", unit_id="GEO_INDIA", subtopic_id="GEO_IND_RIVERS"),
        _base_row("Q2", correct_option="B"),
        _base_row("CA72_1", subject_id="CURRENT_AFFAIRS", unit_id="CA_BUDGET_SURVEY", subtopic_id="CA_BUD_UNION",
                  is_72nd_ca_counterpart=True, ca_source_url="https://pib.gov.in/1"),
        _base_row("Q_CLEAN1"),
    ])
    pass0 = run_pass0_audit(cur_df, base_df, tax)
    ckpt = WP39CheckpointStore(tmp_path / "ckpt.sqlite")
    plan1 = estimate_dry_run_plan(cur_df, pass0, ckpt=ckpt)
    assert plan1["track1a_items"] == 1 and plan1["track1a_est_calls"] == 1
    assert plan1["pass2_items"] == 1 and plan1["pass2_est_calls"] == 1
    assert plan1["pass3_items"] == 1 and plan1["pass3_est_calls"] == 1
    assert plan1["track1b_items"] == 1 and plan1["track1b_est_calls"] == 1
    assert plan1["total_estimated_gemini_calls"] == 4

    # Checkpoint Q1 and CA72_1 -> remaining estimates drop to 0 for those stages
    ckpt.save_item("pass1a", "Q1", "gemini-3.8-flash", {"question_id": "Q1"})
    ckpt.save_item("pass2", "CA72_1", "gemini-3.8-flash", {"question_id": "CA72_1", "disposition": "VERIFIED_PASS"})
    plan2 = estimate_dry_run_plan(cur_df, pass0, ckpt=ckpt)
    assert plan2["track1a_remaining"] == 0 and plan2["track1a_est_calls"] == 0
    assert plan2["pass2_remaining"] == 0 and plan2["pass2_est_calls"] == 0
    assert plan2["total_estimated_gemini_calls"] == 2


def test_resolve_gemini_api_key_and_cli_apply_fixes(tmp_path: Path, monkeypatch, capsys):
    # Secrets resolution: secrets.toml fallback then env var precedence
    sec_dir = tmp_path / ".streamlit"
    sec_dir.mkdir(parents=True, exist_ok=True)
    (sec_dir / "secrets.toml").write_text('GEMINI_API_KEY = "from-toml"\n', encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert mod.resolve_gemini_api_key(tmp_path) == "from-toml"
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert mod.resolve_gemini_api_key(tmp_path) == "from-env"

    # CLI --dry-run and --pass all --apply-fixes on temporary copies
    tax = _sample_taxonomy()
    base_df = pd.DataFrame([_base_row("Q_A", correct_option="A"), _base_row("Q_B")])
    cur_df = pd.DataFrame([
        _base_row("Q_A", correct_option="B"),
        _base_row("Q_B"),
        _base_row("CA72_X", subject_id="CURRENT_AFFAIRS", unit_id="CA_AWARDS_SPORTS", subtopic_id="CA_AWD_PADMA",
                  is_72nd_ca_counterpart=True, ca_source_url="https://pib.gov.in/x"),
    ])
    pq_path = tmp_path / "curated.parquet"
    cur_df.to_parquet(pq_path, index=False)

    monkeypatch.setattr(mod, "DEFAULT_CURATED_PARQUET", pq_path)
    monkeypatch.setattr(mod, "DEFAULT_CHECKPOINT_DB", tmp_path / "ckpt.sqlite")
    monkeypatch.setattr(mod, "DEFAULT_REPORT_JSON", tmp_path / "rep.json")
    monkeypatch.setattr(mod, "DEFAULT_SUMMARY_MD", tmp_path / "sum.md")
    monkeypatch.setattr(mod, "DEFAULT_HUMAN_QUEUE_CSV", tmp_path / "hq.csv")
    monkeypatch.setattr(mod, "load_baseline_bank", lambda _root: base_df)
    monkeypatch.setattr(mod, "load_taxonomy_lookup", lambda _root: tax)

    rc_dry = mod.main(["--dry-run"])
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["curated_total"] == 3
    assert dry_out["pass2_items"] == 1
    assert dry_out["pass3_items"] == 1

    class _MockModels:
        def generate_content(self, *, model: str, contents: str, config: Any):
            if getattr(config, "response_schema", None) is BlindClassificationBatch:
                items = json.loads(contents)
                return SimpleNamespace(
                    parsed=BlindClassificationBatch(classifications=[
                        BlindClassificationItem(question_id=it["question_id"], subject_id="HISTORY", unit_id="HIS_MEDIEVAL", subtopic_id="HIS_MED_MUGHAL", confidence=0.95)
                        for it in items
                    ]),
                    usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10, cached_content_token_count=0),
                )
            if getattr(config, "response_schema", None) is CounterpartAuditBatch:
                return SimpleNamespace(
                    parsed=CounterpartAuditBatch(audits=[
                        CounterpartAuditItem(question_id="CA72_X", disposition="VERIFIED_PASS", verified_source_url="https://pib.gov.in/x")
                    ]),
                    usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10, cached_content_token_count=0),
                )
            return SimpleNamespace(
                parsed=KeyOverrideAuditBatch(audits=[
                    KeyOverrideAuditItem(question_id="Q_A", gemini_answer="A", confidence=0.91, proof_summary="Original A is verified", source_url="https://bpsc.bih.nic.in")
                ]),
                usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10, cached_content_token_count=0),
            )

    monkeypatch.setattr(mod, "create_genai_client", lambda _key: SimpleNamespace(models=_MockModels()))
    rc_all = mod.main(["--pass", "all", "--apply-fixes"])
    assert rc_all == 0
    raw_out = capsys.readouterr().out
    cli_summary = json.loads(raw_out[raw_out.index("{"):])
    assert cli_summary["apply_fixes"] is True
    assert cli_summary["apply_counts"]["key_overrides_reverted"] == 1
    updated_pq = pd.read_parquet(pq_path).set_index("question_id")
    assert updated_pq.loc["Q_A", "correct_option"] == "A"
    assert updated_pq.loc["Q_A", "wp39_verified_status"] == "VERIFIED_FIXED"
    assert updated_pq.loc["Q_B", "wp39_verified_status"] == "VERIFIED_PASS"
    assert updated_pq.loc["CA72_X", "wp39_verified_status"] == "VERIFIED_PASS"

