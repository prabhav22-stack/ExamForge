"""
tests/test_wp36_gemini_ai_coach.py
WP36 Verification: Mocked Gemini Coach contract tests (zero real network calls),
429 model fallback, ai_coach_cache fingerprint hits/invalidation,
graceful offline degradation, and struck_options persistence.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from fastapi.testclient import TestClient

from backend.ai_coach import GeminiCoach
from backend.ai_schemas import (
    CAMirrorUpdate,
    CognitiveErrorCluster,
    ComparativeCheatSheet,
    EliminationForensics,
    ExecutivePrescriptionBrief,
    MistakeAutopsyReport,
    SessionMicroDebrief,
    StopDoingHabit,
    StrengthItem,
    TomorrowPairPlan,
    TrapTwinQuestion,
    TrapTwinSet,
    WeaknessItem,
)
from backend.api import app as fastapi_app
from backend.service import DiagnosticService
from core.practice.attempt_store import AttemptStore
from core.practice.question_bank import load_practice_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fake_brief() -> ExecutivePrescriptionBrief:
    return ExecutivePrescriptionBrief(
        readiness_headline="On track with 2 priority leaks.",
        strengths_to_protect=[StrengthItem(unit_or_theme="POLITY", evidence_metric="80%", retention_cadence="Weekly 10Q")],
        priority_weaknesses=[
            WeaknessItem(
                unit_id="HIS_MOD_FREEDOM",
                subtopic_focus="Gandhian Era",
                root_cause="Chronology mixup",
                exact_booklet_pages="Ch 4 p.12-18",
                expected_mark_recovery="+2.4",
                concrete_48h_action="Drill 15 PYQs",
            )
        ],
        stop_doing_habit=StopDoingHabit(habit="Blind guesses", measured_bleed="-1.33", replacement_rule="Use Option E"),
        tomorrow_study_pair=TomorrowPairPlan(subject_a="HISTORY", subject_b="SCIENCE", rationale="High weight", recommended_split="10+10"),
    )


def _fake_autopsy() -> MistakeAutopsyReport:
    return MistakeAutopsyReport(
        clusters=[
            CognitiveErrorCluster(
                cluster_name="Chronology Trap",
                pattern_type="CHRONOLOGY_MIXUP",
                frequency=3,
                question_ids=["71st_Q1"],
                why_it_happens="Confusing 1930 vs 1932 events",
                fix_rule="Anchor dates before picking",
            )
        ],
        elimination_forensics=EliminationForensics(
            premature_correct_eliminations="1 case",
            fifty_fifty_diagnosis="40% on 50-50",
            option_e_advice="Skip when <25%",
            recurring_distractor_patterns=["None of the above"],
        ),
    )


def _fake_sheet() -> ComparativeCheatSheet:
    return ComparativeCheatSheet(
        title="Modern History Acts",
        subject_id="HISTORY",
        comparison_columns=["Act", "Year", "Key Feature"],
        comparison_rows=[["Rowlatt Act", "1919", "No appeal"]],
        memory_hooks=["1919 = Rowlatt + Jallianwala"],
        high_risk_traps=["Confusing 1909 vs 1919"],
        source_question_ids=["71st_Q1"],
    )


def _fake_ca() -> CAMirrorUpdate:
    return CAMirrorUpdate(
        archetype_label="Bihar Budget Fiscal Deficit",
        what_bpsc_actually_tests="GSDP % share",
        updated_2026_27_fact="3.0% GSDP target in 2026-27",
        confidence_note="NEEDS_MANUAL_CHECK",
        sources=[],
    )


def _fake_twins() -> TrapTwinSet:
    return TrapTwinSet(
        source_question_id="71st_Q1",
        tested_concept="Gandhian movements",
        variants=[
            TrapTwinQuestion(
                stem="Which came first?",
                option_a="Champaran",
                option_b="Kheda",
                option_c="Dandi",
                option_d="Quit India",
                correct_option="A",
                explanation="1917",
                trap_design_note="Chronology",
            )
        ],
    )


def _fake_debrief() -> SessionMicroDebrief:
    return SessionMicroDebrief(
        headline_verdict="Solid 60% accuracy",
        biggest_leak="2 silly mistakes",
        pacing_and_guessing_note="Option E saved 0.67",
        next_15min_action="Review Vault",
    )


def test_wp36_mocked_coach_fallback_and_cache(tmp_path: Path, monkeypatch):
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]
    proc = REPO_ROOT / "data" / "processed"
    master = json.loads((proc / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    audit = json.loads((proc / "round3_audit_report.json").read_text(encoding="utf-8"))

    store = AttemptStore(json_path=tmp_path / "ledger.json", github_token="", github_repo="")
    q0 = bank.iloc[0]
    store.save_session_attempts(
        "SES_1",
        "DAILY_SUBJECT_DRILL",
        [{
            "attempt_id": "A_1",
            "question_id": q0["question_id"],
            "exam_cycle": q0["exam_cycle"],
            "subject_id": q0["subject_id"],
            "unit_id": q0["unit_id"],
            "subtopic_id": q0["subtopic_id"],
            "selected_option": "B",
            "correct_option": q0["correct_option"],
            "outcome": "WRONG",
            "confidence_tag": "GUESS",
            "error_tag": "FACT_GAP",
            "time_spent_sec": 20.0,
            "struck_options": ["A", "C"],
        }],
    )
    att_df = store.load_attempts_df()
    assert att_df.iloc[0]["struck_options"] == ["A", "C"]

    call_log = []

    class FakeModels:
        def generate_content(self, model, contents, config=None):
            call_log.append(model)
            # Simulate 429 on first gemini-4-hydrogen call to test fallback
            if len(call_log) == 1 and model == "gemini-4-hydrogen":
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            schema = getattr(config, "response_schema", None)
            if schema is ExecutivePrescriptionBrief:
                return SimpleNamespace(parsed=_fake_brief(), text="{}")
            if schema is MistakeAutopsyReport:
                return SimpleNamespace(parsed=_fake_autopsy(), text="{}")
            if schema is ComparativeCheatSheet:
                return SimpleNamespace(parsed=_fake_sheet(), text="{}")
            if schema is CAMirrorUpdate:
                gm = SimpleNamespace(grounding_chunks=[SimpleNamespace(web=SimpleNamespace(title="PRS Bihar", uri="https://prsindia.org/bihar"))])
                return SimpleNamespace(parsed=_fake_ca(), text="{}", candidates=[SimpleNamespace(grounding_metadata=gm)])
            if schema is TrapTwinSet:
                return SimpleNamespace(parsed=_fake_twins(), text="{}")
            if schema is SessionMicroDebrief:
                return SimpleNamespace(parsed=_fake_debrief(), text="{}")
            return SimpleNamespace(text="Grounded answer citing 0/1.")

    monkeypatch.setattr("backend.ai_coach.genai.Client", lambda api_key: SimpleNamespace(models=FakeModels()))

    coach = GeminiCoach(api_key="fake_key", store=store)
    svc = DiagnosticService(bank, att_df, store.load_sessions_df(), store.load_vault_df(), master, audit)

    # 1. Executive brief triggers 429 fallback to gemini-3.8-flash & caches result
    brief = coach.generate_executive_brief(svc.get_full_report(), svc.get_action_plan(), days_remaining=40)
    assert brief.tomorrow_study_pair.subject_a == "HISTORY"
    assert call_log[:2] == ["gemini-4-hydrogen", "gemini-3.8-flash"]

    # Second call hits cache -> zero extra API calls
    calls_before = len(call_log)
    brief2 = coach.generate_executive_brief(svc.get_full_report(), svc.get_action_plan(), days_remaining=40)
    assert len(call_log) == calls_before and brief2.readiness_headline == brief.readiness_headline

    # New attempt invalidates fingerprint -> fresh call
    store.save_session_attempts("SES_2", "DAILY_SUBJECT_DRILL", [{
        "attempt_id": "A_2",
        "question_id": bank.iloc[1]["question_id"],
        "correct_option": bank.iloc[1]["correct_option"],
        "outcome": "CORRECT",
    }])
    coach.generate_executive_brief(svc.get_full_report(), svc.get_action_plan(), days_remaining=40)
    assert len(call_log) > calls_before

    # 2. Other 5 methods + ask_ledger
    aut = coach.run_mistake_autopsy(att_df.to_dict(orient="records"), {str(q0["question_id"]): q0.to_dict()})
    assert aut.clusters[0].pattern_type == "CHRONOLOGY_MIXUP"

    sheet = coach.synthesize_comparative_sheet([q0.to_dict()], "HISTORY")
    assert sheet.subject_id == "HISTORY"

    ca = coach.fetch_ca_2026_27_update(q0.to_dict())
    assert ca.confidence_note == "VERIFIED_SEARCH"
    assert ca.sources[0]["url"] == "https://prsindia.org/bihar"

    twins = coach.generate_trap_twins(q0.to_dict(), "B")
    assert len(twins.variants) == 1

    deb = coach.debrief_session({"net_score": -0.33}, att_df.to_dict(orient="records"), {str(q0["question_id"]): q0.to_dict()})
    assert deb.headline_verdict

    ans = coach.ask_ledger("Which 2 subjects?", [], svc.get_full_report(), svc.get_action_plan(), [])
    assert "Grounded" in ans


def test_wp36_graceful_offline_and_api_503(tmp_path, monkeypatch):
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path / "personal"))
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("backend.ai_coach.resolve_gemini_api_key", lambda: None)

    client = TestClient(fastapi_app)
    r = client.post("/v1/ai/executive-brief")
    assert r.status_code == 200
    assert "offline mode" in r.json()["readiness_headline"].lower()

    at = AppTest.from_file(str(REPO_ROOT / "archive" / "streamlit" / "app.py"), default_timeout=30).run()
    assert len(at.exception) == 0, f"Offline app raised: {at.exception}"
