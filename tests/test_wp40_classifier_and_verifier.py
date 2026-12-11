"""
tests/test_wp40_classifier_and_verifier.py
WP40 Verification: TaxonomyOntology, HierarchicalDirectClassifier, QuestionEnricher,
WP40 Hybrid Verifier (mocked google.genai.Client + SQLite checkpoint resume),
AttemptStore/QuestionBank overrides round-trip, and headless UI audit hooks.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from core.practice.attempt_store import AttemptStore
from core.practice.direct_classifier import (
    ClassificationPrediction,
    HierarchicalDirectClassifier,
    evaluate_oof,
)
from core.practice.github_store import empty_ledger_doc, merge_ledger_docs, normalize_ledger_doc
from core.practice.question_bank import (
    load_bank_quality_summary,
    load_unified_question_bank,
)
from core.practice.question_enricher import (
    compute_repeat_clusters,
    detect_question_format,
    enrich_questions,
)
from core.practice.taxonomy_ontology import (
    TaxonomyOntology,
    get_ontology,
    get_valid_subtopics,
    get_valid_units,
    normalize_bpsc_text,
    validate_triple,
)
from tools.wp40_verifier import load_taxonomy_lookup
from tools.wp40_verifier.blind_judge import (
    BlindClassificationBatch,
    BlindClassificationItem,
    compute_three_way_consensus,
    run_pass1_blind_judge,
    select_stratified_high_conf_sample,
    wilson_ci,
)
from tools.wp40_verifier.ca_fact_checker import (
    CounterpartAuditBatch,
    CounterpartAuditItem,
    KeyOverrideAuditBatch,
    KeyOverrideAuditItem,
    adjudicate_key_override,
    run_pass2_ca_and_key_audit,
)
from tools.wp40_verifier.run_wp40_pipeline import (
    WP40CheckpointStore,
    build_verification_records,
    write_outputs,
)
from tools.wp40_verifier.structural_checks import check_row_structural, run_pass0_structural_checks

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. TaxonomyOntology & Disambiguation
# ---------------------------------------------------------------------------


def test_taxonomy_ontology_registry_validation_and_disambiguation():
    ont = get_ontology()
    assert len(ont.all_subjects()) == 8
    assert len(ont.all_units()) == 43
    assert len(ont.all_subtopics()) == 134

    # 100% of registry subtopics form valid (subject, unit, subtopic) triples
    for stid, st_info in ont.subtopics.items():
        assert validate_triple(st_info.subject_id, st_info.unit_id, stid) is True
        assert st_info.unit_id in get_valid_units(st_info.subject_id)
        assert stid in get_valid_subtopics(st_info.unit_id)

    # Cross-wired & invalid triples rejected
    assert validate_triple("HISTORY", "POL_CONSTITUTION_RIGHTS", "HIS_ANC_MAURYA_GUPTA") is False
    assert validate_triple("POLITY", "POL_CONSTITUTION_RIGHTS", "HIS_ANC_MAURYA_GUPTA") is False
    assert validate_triple("FAKE_SUBJ", "FAKE_UNIT", "FAKE_SUB") is False

    # Hindi-English transliteration normalization
    norm = normalize_bpsc_text("Art. 73 Panchayati Raj under Mauryan Patliputra and Kuer Singh")
    assert "article 73" in norm
    assert "panchayat" in norm
    assert "maurya" in norm
    assert "pataliputra" in norm
    assert "kunwar" in norm

    # Bihar vs Indian History/Geography disambiguation
    hist_conflicts = ont.detect_ontology_conflicts(
        "HISTORY",
        "HIS_GANDHIAN_MASS_MOVEMENTS",
        "HIS_GAN_CDM_DANDI_SALT",
        "Who led the 1857 rebellion in Jagdishpur and Bihar Kisan Sabha?",
    )
    assert "BIHAR_HISTORY_IN_INDIAN_HISTORY" in hist_conflicts

    geo_conflicts = ont.detect_ontology_conflicts(
        "GEOGRAPHY",
        "GEO_INDIAN",
        "GEO_IND_DRAINAGE",
        "Which district does the Kosi and Burhi Gandak river enter in Bihar?",
    )
    assert "BIHAR_GEO_IN_INDIAN_WORLD_GEO" in geo_conflicts

    gaz_hit, hits = ont.has_bihar_gazetteer_hit("Darbhanga and Nalanda mahavihara heritage")
    assert gaz_hit is True and len(hits) >= 1


# ---------------------------------------------------------------------------
# 2. HierarchicalDirectClassifier: Valid Triples, Routing & 5-Fold OOF
# ---------------------------------------------------------------------------


def _synthetic_labeled_df() -> pd.DataFrame:
    ont = get_ontology()
    # Pick 4 distinct subjects & 2 units where available (10 rows per unit -> 5-fold safe)
    specs = [
        ("HISTORY", "HIS_ANCIENT", "HIS_ANC_IVC", [
            "Indus Valley Civilization Harappan site",
            "Mohenjodaro Great Bath bronze dancing girl",
            "Lothal dockyard Harappan bead making",
            "Rigveda Samaveda Vedic age sabha samiti",
            "Kalibangan ploughed field Harappan script",
        ]),
        ("HISTORY", "HIS_GANDHIAN_MASS_MOVEMENTS", "HIS_GAN_CDM_DANDI_SALT", [
            "Dandi March Salt Satyagraha Sabarmati",
            "Civil Disobedience Movement Gandhi Irwin Pact",
            "Quit India Movement Do or Die 1942",
            "Non Cooperation Movement Khilafat Chauri Chaura",
            "Champaran Satyagraha Kheda Ahmedabad Mill",
        ]),
        ("POLITY", "POL_CONSTITUTION_RIGHTS", "POL_CON_FUNDAMENTAL_RIGHTS", [
            "Article 14 Right to Equality Fundamental Rights",
            "Habeas Corpus Mandamus Writ Supreme Court Article 32",
            "Directive Principles of State Policy DPSP Article 40",
            "Right to Constitutional Remedies Fundamental Duties",
            "Article 21 Right to Life Personal Liberty Constitution",
        ]),
        ("BIHAR_SPECIAL", "BHR_HISTORY_CULTURE", "BHR_HC_PERSONALITIES_INST", [
            "Veer Kunwar Singh Jagdishpur 1857 Revolt Bihar",
            "Bihar Kisan Sabha Swami Sahajanand Saraswati Patna",
            "Bihar Socialist Party Jayaprakash Narayan Hazaribagh",
            "Patna Kalam painting Golghar Khudabaksh Library",
            "Sri Krishna Sinha Rajendra Prasad Bihar Vidyapith",
        ]),
        ("MENTAL_ABILITY", "MA_ARITHMETIC_WORD_PROBLEMS", "MA_ARITH_PERCENT_PROFIT", [
            "Find selling price profit and loss percentage 12 + 8",
            "Compound interest simple interest rate per annum 10 * 5",
            "Ratio and proportion average of five numbers 25 / 5",
            "Time and work pipes and cisterns train crosses bridge",
            "Cost price markup discount percentage solve for x",
        ]),
    ]
    rows: List[Dict[str, Any]] = []
    for s_idx, (sid, uid, stid, stems) in enumerate(specs):
        assert ont.validate_triple(sid, uid, stid)
        for k in range(10):
            base_txt = stems[k % len(stems)]
            rows.append({
                "question_id": f"SYN_{s_idx}_{k}",
                "exam_cycle": f"9{k % 5}th",
                "q_num": 9000 + s_idx * 20 + k + 1,
                "subject_id": sid,
                "unit_id": uid,
                "subtopic_id": stid,
                "stem_en": f"{base_txt} question variant {k}",
                "option_a": f"Option alpha {k}",
                "option_b": f"Option beta {k}",
                "option_c": f"Option gamma {k}",
                "option_d": f"Option delta {k}",
                "option_e": "",
                "correct_option": "A",
            })
    return pd.DataFrame(rows)


def test_direct_classifier_valid_predictions_routing_and_oof(tmp_path: Path):
    df = _synthetic_labeled_df()
    clf = HierarchicalDirectClassifier(seed=42).fit(df, apply_overrides=False)
    preds = clf.predict_batch_with_routing(df)
    assert len(preds) == len(df)

    ont = get_ontology()
    for p in preds:
        assert isinstance(p, ClassificationPrediction)
        assert ont.validate_triple(p.subject_id, p.unit_id, p.subtopic_id)
        assert p.routing_bucket in {"HIGH_CONF_DIRECT", "BORDERLINE_VERIFY", "DISPUTED_VERIFY"}
        assert 0.0 <= p.unit_prob <= 1.0

    # Save & reload round-trip
    model_path = tmp_path / "direct_clf.joblib"
    clf.save(model_path)
    loaded = HierarchicalDirectClassifier.load(model_path)
    p_single = loaded.predict_with_routing(
        question_id="TEST_1",
        stem_text="Who led the 1857 revolt in Jagdishpur Bihar?",
        existing_subject_id="POLITY",
        existing_unit_id="POL_CONSTITUTION_RIGHTS",
    )
    assert ont.validate_triple(p_single.subject_id, p_single.unit_id, p_single.subtopic_id)
    assert p_single.routing_bucket == "DISPUTED_VERIFY"  # disagrees with existing POLITY

    # Routing separation check on _predict_row_from_probs: HIGH_CONF_DIRECT vs BORDERLINE_VERIFY vs DISPUTED_VERIFY
    s_classes = list(clf.subject_clf.classes_)
    u_classes = list(clf.unit_clf.classes_)
    st_classes = list(clf.subtopic_clf.classes_)
    s_probs = np.zeros(len(s_classes))
    s_probs[s_classes.index("HISTORY")] = 0.95
    u_probs = np.zeros(len(u_classes))
    u_probs[u_classes.index("HIS_ANCIENT")] = 0.90
    u_probs[u_classes.index("HIS_GANDHIAN_MASS_MOVEMENTS")] = 0.05
    st_probs = np.zeros(len(st_classes))
    st_probs[st_classes.index("HIS_ANC_IVC")] = 0.90

    high_conf = clf._predict_row_from_probs(
        "R_HIGH",
        "Harappan Mohenjodaro civilization site",
        "",
        s_probs,
        u_probs,
        st_probs,
        existing_subject_id="HISTORY",
        existing_unit_id="HIS_ANCIENT",
    )
    assert high_conf.routing_bucket == "HIGH_CONF_DIRECT"

    u_probs_border = np.zeros(len(u_classes))
    u_probs_border[u_classes.index("HIS_ANCIENT")] = 0.55
    u_probs_border[u_classes.index("HIS_GANDHIAN_MASS_MOVEMENTS")] = 0.45
    borderline = clf._predict_row_from_probs(
        "R_BORD",
        "Harappan Mohenjodaro civilization site",
        "",
        s_probs,
        u_probs_border,
        st_probs,
        existing_subject_id="HISTORY",
        existing_unit_id="HIS_ANCIENT",
    )
    assert borderline.routing_bucket == "BORDERLINE_VERIFY"

    # 5-fold OOF metrics check
    oof = evaluate_oof(df, n_splits=5, seed=42)
    assert oof["n_evaluated"] == len(df)
    assert oof["oof_subject_f1"] >= 0.85
    assert oof["oof_unit_f1"] >= 0.85
    assert oof["top2_unit_accuracy"] >= 0.90
    assert isinstance(oof["top10_confusion_pairs"], list)


# ---------------------------------------------------------------------------
# 3. QuestionEnricher: Format, Repeat Clusters & WP22 Booklet Refs
# ---------------------------------------------------------------------------


def test_question_enricher_formats_repeat_clusters_and_booklet_refs():
    assert detect_question_format("Which of the following is NOT correctly matched?") == "NEGATIVE_STEM"
    assert detect_question_format("Match List-I with List-II and select the code:") == "MATCH_LIST"
    assert detect_question_format("Arrange the following events in chronological order:") == "CHRONOLOGY"
    assert detect_question_format("Consider the following statements: 1. A 2. B") == "STATEMENT_EVAL"
    assert detect_question_format("Assertion (A): X. Reason (R): Y.") == "ASSERTION_REASON"
    assert detect_question_format("Find the missing number in the series 2, 6, 12, 20", subject_id="MENTAL_ABILITY") == "NUMERICAL_ABILITY"
    assert detect_question_format("Who founded Nalanda Mahavihara?") == "SINGLE_FACT"

    df = pd.DataFrame([
        {
            "question_id": "Q_66",
            "exam_cycle": "66th",
            "subject_id": "HISTORY",
            "unit_id": "HIS_ANCIENT",
            "subtopic_id": "HIS_ANC_MAURYA_GUPTA",
            "stem_en": "Which one of the following is NOT associated with Champaran Satyagraha in Bihar?",
            "option_a": "Rajkumar Shukla",
            "option_b": "Mahatma Gandhi",
            "option_c": "Tinkathia system",
            "option_d": "Bardoli",
            "booklet_refs": "",
        },
        {
            "question_id": "Q_70",
            "exam_cycle": "70th",
            "subject_id": "HISTORY",
            "unit_id": "HIS_ANCIENT",
            "subtopic_id": "HIS_ANC_MAURYA_GUPTA",
            "stem_en": "Which one of the following is not associated with Champaran Satyagraha?",
            "option_a": "Rajkumar Shukla",
            "option_b": "Mahatma Gandhi",
            "option_c": "Tinkathia",
            "option_d": "Dandi",
            "booklet_refs": "",
        },
        {
            "question_id": "Q_CHRON",
            "exam_cycle": "71st",
            "subject_id": "HISTORY",
            "unit_id": "HIS_ANCIENT",
            "subtopic_id": "HIS_ANC_MAURYA_GUPTA",
            "stem_en": "Arrange the following Mauryan rulers in chronological order.",
            "option_a": "1,2,3",
            "option_b": "2,1,3",
            "option_c": "3,2,1",
            "option_d": "1,3,2",
            "booklet_refs": "EXISTING_REF p.1",
        },
    ])

    enriched = enrich_questions(df)
    assert enriched.loc[0, "question_format"] == "NEGATIVE_STEM"
    assert enriched.loc[2, "question_format"] == "CHRONOLOGY"
    assert bool(enriched.loc[0, "is_bihar_context"]) is True  # Champaran + Bihar gazetteer hit
    assert enriched.loc[0, "repeat_cluster_id"] != ""
    assert enriched.loc[0, "repeat_cluster_id"] == enriched.loc[1, "repeat_cluster_id"]
    assert int(enriched.loc[0, "repeat_cycle_count"]) == 2
    assert "66th" in enriched.loc[0, "repeat_cycles"] and "70th" in enriched.loc[0, "repeat_cycles"]
    assert enriched.loc[0, "booklet_refs"] != ""  # backfilled from 72ND_BPSC_FORECAST_MASTER.json
    assert enriched.loc[2, "booklet_refs"] == "EXISTING_REF p.1"  # preserved existing


# ---------------------------------------------------------------------------
# 4. WP40 Verifier: Pass 0, Mocked Blind Judge, Search CA/Key Audit & Resume
# ---------------------------------------------------------------------------


def test_wp40_structural_checks_and_mocked_pipeline_passes(tmp_path: Path):
    tax = load_taxonomy_lookup(REPO_ROOT)

    # Pass 0 structural flags check
    bad_rows = pd.DataFrame([
        {
            "question_id": "S_CROSS",
            "exam_cycle": "70th",
            "is_pre_66th": False,
            "subject_id": "POLITY",
            "unit_id": "HIS_ANCIENT",
            "subtopic_id": "HIS_ANC_IVC",
            "stem_en": "Match List-I with objects below (a) Harappa (b) Lothal",
            "option_a": "Patna",
            "option_b": "patna.",
            "option_c": "Gaya",
            "option_d": "Nalanda",
            "option_e": "",
            "correct_option": "E",
            "explanation_text": "Correct Answer: (B) is right.",
            "is_active_practice": True,
            "is_72nd_ca_counterpart": False,
        },
        {
            "question_id": "S_STALE_CA",
            "exam_cycle": "71st",
            "is_pre_66th": False,
            "subject_id": "CURRENT_AFFAIRS",
            "unit_id": "CA_NATIONAL_SCHEMES",
            "subtopic_id": "CA_NAT_WELFARE_SCHEMES",
            "stem_en": "Union Budget 2023 fiscal deficit target was?",
            "option_a": "5.9%",
            "option_b": "6.4%",
            "option_c": "4.9%",
            "option_d": "5.1%",
            "option_e": "Skip",
            "correct_option": "A",
            "explanation_text": "Budget 2023 target.",
            "is_active_practice": True,
            "is_72nd_ca_counterpart": True,
            "ca_source_url": "bad-url",
        },
    ])
    p0 = run_pass0_structural_checks(bad_rows, tax)
    assert p0["flagged_rows"] == 2
    f0 = p0["per_question"]["S_CROSS"]["flags"]
    assert "UNIT_SUBJECT_MISMATCH" in f0
    assert "BROKEN_LIST_MATCH" in f0
    assert "OPTION_A_STEM_LEAK" in f0
    assert any(x.startswith("DUPLICATE_OPTIONS") for x in f0)
    assert "INVALID_POST67_4OPT_ANSWER" in f0
    assert any(x.startswith("ANSWER_EXPL_CONTRADICTION") for x in f0)
    f1 = p0["per_question"]["S_STALE_CA"]["flags"]
    assert any(x.startswith("STALE_CA_LEAK") for x in f1)
    assert "MALFORMED_CA_SOURCE_URL" in f1

    # Pass 1 Blind Judge: 3-way consensus + stratified high-conf sample + Wilson CI + resume
    t_unanimous = ("HISTORY", "HIS_ANCIENT", "HIS_ANC_IVC")
    t_alt = ("BIHAR_SPECIAL", "BHR_HISTORY_CULTURE", "BHR_HC_ART_ARCH")
    t_third = ("POLITY", "POL_CONSTITUTION_RIGHTS", "POL_CON_FUNDAMENTAL_RIGHTS")

    c_unan = compute_three_way_consensus(t_unanimous, t_unanimous, 0.90, t_unanimous, 0.92, tax)
    assert c_unan["consensus_status"] == "VERIFIED_UNANIMOUS" and not c_unan["needs_human_review"]

    c_cons = compute_three_way_consensus(t_unanimous, t_alt, 0.70, t_alt, 0.85, tax)
    assert c_cons["consensus_status"] == "VERIFIED_CONSENSUS" and c_cons["final_triple"] == t_alt

    c_low = compute_three_way_consensus(t_unanimous, t_alt, 0.60, t_third, 0.65, tax)
    assert c_low["consensus_status"] == "HUMAN_REVIEW_QUEUE" and c_low["needs_human_review"]

    assert wilson_ci(0, 100)[0] == 0.0 and wilson_ci(0, 100)[2] < 0.04

    p1_df = pd.DataFrame([
        {
            "question_id": "P1_BORDER",
            "is_active_practice": True,
            "is_pre_66th": False,
            "qa_disposition": "CLEAN",
            "subject_id": "HISTORY",
            "unit_id": "HIS_ANCIENT",
            "subtopic_id": "HIS_ANC_IVC",
            "stem_en": "Indus Valley Civilization site",
            "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D",
        },
        {
            "question_id": "P1_HIGH",
            "is_active_practice": True,
            "is_pre_66th": False,
            "qa_disposition": "CLEAN",
            "subject_id": "HISTORY",
            "unit_id": "HIS_ANCIENT",
            "subtopic_id": "HIS_ANC_IVC",
            "stem_en": "Harappan dockyard Lothal",
            "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D",
        },
    ])
    ml_preds = {
        "P1_BORDER": ClassificationPrediction(
            question_id="P1_BORDER",
            subject_id="BIHAR_SPECIAL", unit_id="BHR_HISTORY_CULTURE", subtopic_id="BHR_HC_ART_ARCH",
            subject_prob=0.6, unit_prob=0.55, unit_margin=0.1, subtopic_prob=0.6,
            routing_bucket="BORDERLINE_VERIFY", agrees_with_existing=False,
        ),
        "P1_HIGH": ClassificationPrediction(
            question_id="P1_HIGH",
            subject_id="HISTORY", unit_id="HIS_ANCIENT", subtopic_id="HIS_ANC_IVC",
            subject_prob=0.95, unit_prob=0.92, unit_margin=0.80, subtopic_prob=0.9,
            routing_bucket="HIGH_CONF_DIRECT", agrees_with_existing=True,
        ),
    }

    blind_calls: List[str] = []

    class _MockGeminiModels:
        def generate_content(self, *, model: str, contents: str, config: Any):
            blind_calls.append(model)
            schema = getattr(config, "response_schema", None)
            if schema is BlindClassificationBatch:
                return SimpleNamespace(
                    parsed=BlindClassificationBatch(classifications=[
                        BlindClassificationItem(
                            question_id="P1_BORDER",
                            subject_id="BIHAR_SPECIAL",
                            unit_id="BHR_HISTORY_CULTURE",
                            subtopic_id="BHR_HC_ART_ARCH",
                            confidence=0.88,
                        ),
                        BlindClassificationItem(
                            question_id="P1_HIGH",
                            subject_id="HISTORY",
                            unit_id="HIS_ANCIENT",
                            subtopic_id="HIS_ANC_IVC",
                            confidence=0.95,
                        ),
                    ]),
                    usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=20, cached_content_token_count=0),
                )
            if schema is CounterpartAuditBatch:
                return SimpleNamespace(
                    parsed=CounterpartAuditBatch(audits=[
                        CounterpartAuditItem(question_id="CA_PASS", disposition="VERIFIED_PASS", verified_source_url="https://pib.gov.in/1"),
                        CounterpartAuditItem(
                            question_id="CA_FIX",
                            disposition="VERIFIED_FIXED",
                            patched_correct_option="B",
                            verified_source_url="https://indiabudget.gov.in/2026",
                            audit_notes="Updated deficit figure.",
                        ),
                        CounterpartAuditItem(
                            question_id="CA_QUAR",
                            disposition="QUARANTINE_UNVERIFIED",
                            single_correct_verified=False,
                            audit_notes="Multi-correct ambiguity.",
                        ),
                    ]),
                    usage_metadata=SimpleNamespace(prompt_token_count=50, candidates_token_count=30, cached_content_token_count=0),
                )
            return SimpleNamespace(
                parsed=KeyOverrideAuditBatch(audits=[
                    KeyOverrideAuditItem(question_id="KEY_KEEP", gemini_answer="C", confidence=0.94, proof_summary="Verified C", source_url="https://ncert.nic.in"),
                    KeyOverrideAuditItem(question_id="KEY_REV", gemini_answer="A", confidence=0.82, proof_summary="Original A is right", source_url=""),
                ]),
                usage_metadata=SimpleNamespace(prompt_token_count=30, candidates_token_count=15, cached_content_token_count=0),
            )

    mock_client = SimpleNamespace(models=_MockGeminiModels())
    ckpt = WP40CheckpointStore(tmp_path / "wp40_ckpt.sqlite")

    p1_res = run_pass1_blind_judge(p1_df, ml_preds, taxonomy=tax, client=mock_client, checkpoint_store=ckpt)
    assert p1_res["consensus_results"]["P1_HIGH"]["consensus_status"] == "VERIFIED_UNANIMOUS"
    assert p1_res["consensus_results"]["P1_BORDER"]["consensus_status"] == "VERIFIED_CONSENSUS"
    assert p1_res["high_conf_wilson_ci"]["errors"] == 0
    calls_after_p1 = len(blind_calls)

    # Re-run Pass 1 with checkpoint -> 0 new Gemini calls
    p1_res_cached = run_pass1_blind_judge(p1_df, ml_preds, taxonomy=tax, client=mock_client, checkpoint_store=ckpt)
    assert len(blind_calls) == calls_after_p1
    assert p1_res_cached["consensus_results"] == p1_res["consensus_results"]

    # Pass 2 CA Counterparts & Key Overrides
    ca_rows = [
        {"question_id": "CA_PASS", "stem_en": "CA pass stem", "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D", "correct_option": "A", "explanation_text": "Exp", "ca_source_url": "https://pib.gov.in/1"},
        {"question_id": "CA_FIX", "stem_en": "CA fix stem", "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D", "correct_option": "A", "explanation_text": "Exp", "ca_source_url": "https://indiabudget.gov.in/old"},
        {"question_id": "CA_QUAR", "stem_en": "CA quar stem", "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D", "correct_option": "A", "explanation_text": "Exp", "ca_source_url": ""},
    ]
    key_rows = [
        {"question_id": "KEY_KEEP", "stem_en": "K1", "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D", "correct_option": "C", "explanation_text": "Exp"},
        {"question_id": "KEY_REV", "stem_en": "K2", "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D", "correct_option": "D", "explanation_text": "Exp"},
    ]
    p2_res = run_pass2_ca_and_key_audit(ca_rows, key_rows, client=mock_client, checkpoint_store=ckpt)
    assert p2_res["ca_results"]["CA_PASS"]["disposition"] == "VERIFIED_PASS"
    assert p2_res["ca_results"]["CA_FIX"]["disposition"] == "VERIFIED_FIXED"
    assert p2_res["ca_results"]["CA_QUAR"]["disposition"] == "QUARANTINE_UNVERIFIED"
    assert p2_res["ca_results"]["CA_QUAR"]["is_active_practice"] is False
    assert p2_res["key_results"]["KEY_KEEP"]["keep_override"] is True
    assert p2_res["key_results"]["KEY_REV"]["keep_override"] is False
    assert p2_res["key_results"]["KEY_REV"]["needs_human_review"] is True

    calls_after_p2 = len(blind_calls)
    # Resume Pass 2 -> 0 new Gemini calls
    run_pass2_ca_and_key_audit(ca_rows, key_rows, client=mock_client, checkpoint_store=ckpt)
    assert len(blind_calls) == calls_after_p2

    # write_outputs with apply_fixes=True on temp parquet copy
    out_pq = tmp_path / "curated.parquet"
    combined_df = pd.concat([
        p1_df,
        pd.DataFrame([
            {"question_id": "CA_QUAR", "is_active_practice": True, "is_pre_66th": False, "subject_id": "CURRENT_AFFAIRS", "unit_id": "CA_NATIONAL_SCHEMES", "subtopic_id": "CA_NAT_WELFARE_SCHEMES", "stem_en": "CA quar stem", "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D"}
        ]),
    ], ignore_index=True)
    records = build_verification_records(combined_df, {"per_question": {}}, ml_preds, p1_res, p2_res)
    write_outputs(
        enriched_df=combined_df,
        records=records,
        report={"pass0": {}, "pass1": p1_res, "pass2": p2_res, "human_review_count": 0},
        report_json_path=tmp_path / "rep.json",
        summary_md_path=tmp_path / "sum.md",
        human_queue_csv_path=tmp_path / "hq.csv",
        parquet_path=out_pq,
        apply_fixes=True,
    )
    pq_df = pd.read_parquet(out_pq).set_index("question_id")
    assert pq_df.loc["P1_HIGH", "wp40_verified_status"] == "VERIFIED_UNANIMOUS"
    assert bool(pq_df.loc["CA_QUAR", "is_active_practice"]) is False
    assert pq_df.loc["CA_QUAR", "wp40_verified_status"] == "QUARANTINED"


# ---------------------------------------------------------------------------
# 5. AttemptStore, GitHub Merge & QuestionBank Live Override Round-Trip
# ---------------------------------------------------------------------------


def test_classification_overrides_round_trip_and_bank_quality_summary(tmp_path: Path):
    ledger_p = tmp_path / "pyq_ledger.json"
    store = AttemptStore(json_path=ledger_p, github_token="", github_repo="")
    saved = store.save_classification_override(
        question_id="66th_Q1",
        subject_id="BIHAR_SPECIAL",
        unit_id="BHR_HISTORY_CULTURE",
        subtopic_id="BHR_HC_PERSONALITIES_INST",
        note="Kunwar Singh belongs in Bihar History",
    )
    assert saved["subject_id"] == "BIHAR_SPECIAL"
    got = store.get_classification_overrides()
    assert got["66th_Q1"]["unit_id"] == "BHR_HISTORY_CULTURE"

    # Reload from disk
    store2 = AttemptStore(json_path=ledger_p, github_token="", github_repo="")
    assert store2.get_classification_overrides()["66th_Q1"]["subtopic_id"] == "BHR_HC_PERSONALITIES_INST"

    # GitHub 409 merge keeps newest updated_at per question_id
    rem = normalize_ledger_doc({
        "user_classification_overrides": {
            "Q1": {"subject_id": "HISTORY", "unit_id": "HIS_ANCIENT", "subtopic_id": "HIS_ANC_IVC", "updated_at": "2026-12-09T01:00:00Z"},
            "Q2": {"subject_id": "POLITY", "unit_id": "POL_CONSTITUTION_RIGHTS", "subtopic_id": "POL_CON_FUNDAMENTAL_RIGHTS", "updated_at": "2026-12-09T01:00:00Z"},
        }
    })
    loc = normalize_ledger_doc({
        "user_classification_overrides": {
            "Q1": {"subject_id": "BIHAR_SPECIAL", "unit_id": "BHR_HISTORY_CULTURE", "subtopic_id": "BHR_HC_ART_ARCH", "updated_at": "2026-12-09T02:00:00Z"},
        }
    })
    merged = merge_ledger_docs(rem, loc)
    assert merged["user_classification_overrides"]["Q1"]["subject_id"] == "BIHAR_SPECIAL"
    assert merged["user_classification_overrides"]["Q2"]["subject_id"] == "POLITY"
    assert "user_classification_overrides" in empty_ledger_doc()

    # Live override in load_unified_question_bank + booklet_refs auto-update
    cur_pq = tmp_path / "practice_bank_curated.parquet"
    pd.DataFrame([
        {
            "question_id": "Q_OV",
            "exam_cycle": "70th",
            "q_num": 1,
            "is_pre_66th": False,
            "subject_id": "HISTORY",
            "unit_id": "HIS_ANCIENT",
            "subtopic_id": "HIS_ANC_IVC",
            "stem_en": "Test question",
            "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D", "option_e": "Skip",
            "correct_option": "A",
            "explanation_text": "Exp",
            "booklet_refs": "OLD_REF",
            "is_active_practice": True,
        }
    ]).to_parquet(cur_pq, index=False)

    bank_df = load_unified_question_bank(
        corpus_csv_path=REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv",
        eduteria_parquet_path=REPO_ROOT / "data" / "processed" / "eduteria_pyq_reference.parquet",
        master_json_path=REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json",
        curated_parquet_path=cur_pq,
        classification_overrides={
            "Q_OV": {
                "subject_id": "BIHAR_SPECIAL",
                "unit_id": "BHR_HISTORY_CULTURE",
                "subtopic_id": "BHR_HC_PERSONALITIES_INST",
            },
            "Q_BAD": {
                "subject_id": "BIHAR_SPECIAL",
                "unit_id": "HIS_ANCIENT",  # invalid cross-wire -> must be ignored
                "subtopic_id": "BHR_HC_PERSONALITIES_INST",
            },
        },
    )
    assert bank_df.loc[0, "subject_id"] == "BIHAR_SPECIAL"
    assert bank_df.loc[0, "unit_id"] == "BHR_HISTORY_CULTURE"
    assert bank_df.loc[0, "booklet_refs"] != "OLD_REF"
    assert "question_format" in bank_df.columns
    assert "ml_unit_prob" in bank_df.columns

    # load_bank_quality_summary handles absent and present JSON
    assert load_bank_quality_summary(tmp_path) is None
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "outputs" / "wp40_verification_report.json").write_text('{"human_review_count": 3}', encoding="utf-8")
    loaded_sum = load_bank_quality_summary(tmp_path)
    assert loaded_sum is not None and loaded_sum["human_review_count"] == 3


# ---------------------------------------------------------------------------
# 6. Headless UI Audit Hooks Smoke (exam_runner, report_card, page_settings)
# ---------------------------------------------------------------------------


def test_wp40_ui_badges_popover_and_page_settings_headless(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import ui.components.exam_runner as exam_runner
    import ui.components.report_card as rc
    import ui.page_settings as page_settings

    # Metadata badges contract
    assert rc.build_wp40_metadata_badges({"question_format": "SINGLE_FACT", "repeat_cycle_count": 1}) == []
    badges = rc.build_wp40_metadata_badges({
        "question_format": "NEGATIVE_STEM",
        "repeat_cycle_count": 3,
        "repeat_cycles": "66th, 69th, 71st",
        "is_72nd_ca_counterpart": True,
        "wp40_verified_status": "VERIFIED_PASS",
    })
    joined = "".join(badges)
    assert "Negative Stem" in joined
    assert "Repeat Concept (3x)" in joined
    assert "Tested 3x: 66th, 69th, 71st" in joined
    assert "72nd Verified" in joined

    # Exam runner & report card imports + popover helper execution via AppTest
    assert callable(exam_runner.render_exam_runner)
    ledger_p = tmp_path / "ui_ledger.json"

    # Run AppTest for page_settings WITHOUT wp40/wp41 reports
    monkeypatch.setattr(page_settings, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(page_settings, "load_bank_quality_summary", lambda _root=None: None)

    cold_src = (
        "import pandas as pd\n"
        "from pathlib import Path\n"
        "from core.practice.attempt_store import AttemptStore\n"
        "import ui.page_settings as ps\n"
        f"lp = Path(r'{ledger_p}')\n"
        f"ml = Path(r'{tmp_path / 'mock_logs.csv'}')\n"
        "store = AttemptStore(json_path=lp, github_token='', github_repo='')\n"
        "ps.render_settings_page(pd.DataFrame(), store, ml)\n"
    )
    at_cold = AppTest.from_string(cold_src, default_timeout=20)
    at_cold.session_state["bank_quality"] = True
    at_cold.run()
    assert len(at_cold.exception) == 0, f"page_settings cold raised: {at_cold.exception}"
    assert any("No WP40 verification report found" in i.value for i in at_cold.info)

    # Run AppTest for page_settings WITH wp40_verification_report.json & wp41_reconciliation_report.json
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "outputs" / "wp40_human_review_queue.csv").write_text("question_id\nQ1\n", encoding="utf-8")
    (tmp_path / "outputs" / "wp41_reconciliation_report.json").write_text(
        json.dumps({
            "policy_counts": {"ADJUDICATE_HUMAN": 12},
            "source_reliability": {"non_llm_global_oof": {"overall_accuracy": 0.87}},
        }),
        encoding="utf-8",
    )
    wp40_mock = {
        "ml_metrics": {"oof_subject_f1": 0.76, "oof_unit_f1": 0.44, "top2_unit_accuracy": 0.62},
        "status_counts": {"VERIFIED_PASS": 100, "UNTOUCHED_CLEAN": 1500, "VERIFIED_FIXED": 20, "QUARANTINED": 5},
        "human_review_count": 14,
    }
    monkeypatch.setattr(page_settings, "load_bank_quality_summary", lambda _root=None: wp40_mock)
    at_pop = AppTest.from_string(cold_src, default_timeout=20)
    at_pop.session_state["bank_quality"] = True
    at_pop.run()
    assert len(at_pop.exception) == 0, f"page_settings populated raised: {at_pop.exception}"
    assert any("WP41 Dawid-Skene Reconciliation" in c.value for c in at_pop.caption)

    # Verify popover renders & Save Override button persists to AttemptStore
    pop_src = (
        "from pathlib import Path\n"
        "from core.practice.attempt_store import AttemptStore\n"
        "from ui.components.report_card import render_fix_classification_popover\n"
        f"lp = Path(r'{ledger_p}')\n"
        "store = AttemptStore(json_path=lp, github_token='', github_repo='')\n"
        "cur = {'question_id': 'UI_Q1', 'subject_id': 'HISTORY', 'unit_id': 'HIS_ANCIENT', 'subtopic_id': 'HIS_ANC_IVC', 'stem_en': 'Harappan site', 'option_a': 'A', 'option_b': 'B', 'option_c': 'C', 'option_d': 'D'}\n"
        "qstate = {'classification_overrides': {}}\n"
        "render_fix_classification_popover(cur, qstate, store, key_prefix='tpop', rerun_fragment=False)\n"
    )
    at_p = AppTest.from_string(pop_src, default_timeout=20).run()
    assert len(at_p.exception) == 0, f"popover render raised: {at_p.exception}"
    save_btns = [b for b in at_p.button if b.label == "Save Override"]
    assert len(save_btns) == 1
    save_btns[0].click().run()
    assert len(at_p.exception) == 0, f"popover save raised: {at_p.exception}"
    check_store = AttemptStore(json_path=ledger_p, github_token="", github_repo="")
    assert "UI_Q1" in check_store.get_classification_overrides()
