"""Phase 2 QA tests for Custom Test & Multi-Subject Mix Builder (1-150 Qs),
composable filters, /v1/ai/test-blueprint/rebuild, CA72_<->static linking,
hybrid bilingual retrieval, and the Zero-Fabricated-MCQ invariant.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import workspace_service as ws
from backend.api import app
from backend.study_guide import GuideRequest, respond
from backend.study_schemas import BlueprintSubjectSlice
from backend.study_schemas import TestBlueprint as BlueprintModel
from core.practice.attempt_store import AttemptStore


def _all_valid_bank_stems() -> dict[str, str]:
    qb = ws.get_qb_bank()
    pyq = ws.get_pyq_bank()
    return {
        **dict(zip(qb["question_id"].astype(str), qb["stem_en"].astype(str))),
        **dict(zip(pyq["question_id"].astype(str), pyq["stem_en"].astype(str))),
    }


def _assert_zero_fabricated_mcqs(ids: list[str], items: list[dict] | None = None) -> None:
    stems = _all_valid_bank_stems()
    assert len(ids) == len(set(ids)), "Duplicate question IDs returned"
    for qid in ids:
        assert qid in stems, f"Fabricated or unknown question_id: {qid}"
    if items is not None:
        for item in items:
            qid = str(item["id"])
            assert qid in stems, f"Fabricated item id: {qid}"
            assert item["stem"] == stems[qid]
            assert "correct_option" not in item


def test_multi_subject_mix_builder_60_questions_and_150_cap(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("backend.ai_coach.resolve_gemini_api_key", lambda: "")
    store = AttemptStore(json_path=tmp_path / "mix.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)

    coach = SimpleNamespace(is_configured=False, store=store)
    res60 = respond(
        GuideRequest(
            question="Start a 60-question test: 30 Modern History + 20 Bihar Special + 10 Polity",
            mode="Test",
            source="Both",
        ),
        coach,
    )
    assert res60["kind"] == "test"
    bp60 = BlueprintModel.model_validate(res60["blueprint"])
    assert bp60.total_count == 60
    assert len(bp60.candidate_ids) == 60
    assert len(bp60.slices) >= 3
    _assert_zero_fabricated_mcqs(bp60.candidate_ids, res60["items"])

    res150 = respond(
        GuideRequest(
            question="Build a 150-question full mock across History, Polity, Science, and Bihar Special",
            mode="Test",
            source="Both",
        ),
        coach,
    )
    bp150 = BlueprintModel.model_validate(res150["blueprint"])
    assert bp150.requested_count == 150
    assert 1 <= bp150.total_count <= 150
    assert len(bp150.candidate_ids) == bp150.total_count
    _assert_zero_fabricated_mcqs(bp150.candidate_ids, res150["items"])


@pytest.mark.parametrize("bad_prompt", [
    "Give me 0 questions on Polity",
    "Give me -5 questions on History",
    "Give me 151 questions on History",
    "Build a 250-question test on Science",
])
def test_custom_builder_rejects_out_of_range_counts(bad_prompt: str, tmp_path: Path):
    store = AttemptStore(json_path=tmp_path / "bounds.json", github_token="", github_repo="", database_url="")
    res = respond(GuideRequest(question=bad_prompt, mode="Test", source="Both"), SimpleNamespace(is_configured=False, store=store))
    assert not res["items"]
    assert res.get("blueprint") is None


def test_composable_filters_unseen_qb_untimed_and_exam_cycles(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("backend.ai_coach.resolve_gemini_api_key", lambda: "")
    store = AttemptStore(json_path=tmp_path / "filters.json", github_token="", github_repo="", database_url="")
    qb = ws.get_qb_bank()
    econ_qb = qb[qb["subject_id"].astype(str) == "ECONOMY"].head(5)
    seen_ids = set(econ_qb["question_id"].astype(str))
    store.save_session_attempts(
        "SES_ECON",
        "DAILY_SUBJECT_DRILL",
        [{
            "attempt_id": f"A_{i}",
            "question_id": q["question_id"],
            "exam_cycle": q["exam_cycle"],
            "subject_id": q["subject_id"],
            "unit_id": q["unit_id"],
            "subtopic_id": q["subtopic_id"],
            "selected_option": "A",
            "correct_option": q["correct_option"],
            "outcome": "WRONG" if q["correct_option"] != "A" else "CORRECT",
            "confidence_tag": "SURE",
            "time_spent_sec": 20,
        } for i, (_, q) in enumerate(econ_qb.iterrows())],
    )
    monkeypatch.setattr(ws, "_STORE_CACHE", store)

    coach = SimpleNamespace(is_configured=False, store=store)
    res = respond(GuideRequest(question="25 unseen Economy QB questions, untimed", mode="Test", source="Both"), coach)
    bp = BlueprintModel.model_validate(res["blueprint"])
    assert bp.source == "QB"
    assert bp.attempt_status == "UNSEEN"
    assert bp.timed is False
    assert all(qid.startswith("QB_") for qid in bp.candidate_ids)
    assert seen_ids.isdisjoint(bp.candidate_ids)
    _assert_zero_fabricated_mcqs(bp.candidate_ids, res["items"])

    res_cycles = respond(GuideRequest(question="68th-70th BPSC Science PYQs", mode="Test", source="PYQ"), coach)
    bp_cycles = BlueprintModel.model_validate(res_cycles["blueprint"])
    assert bp_cycles.source == "PYQ"
    assert bp_cycles.candidate_ids
    pyq = ws.get_pyq_bank().set_index("question_id")
    for qid in bp_cycles.candidate_ids:
        cyc = str(pyq.loc[qid, "exam_cycle"])
        assert any(c in cyc for c in ("68th", "69th", "70th")), f"Unexpected cycle {cyc} for {qid}"


def test_test_blueprint_rebuild_endpoint_and_clamping(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("backend.ai_coach.resolve_gemini_api_key", lambda: "")
    store = AttemptStore(json_path=tmp_path / "rebuild.json", github_token="", github_repo="", database_url="")
    monkeypatch.setattr(ws, "_STORE_CACHE", store)
    client = TestClient(app)

    pyq = ws.get_pyq_bank()
    locked = [str(pyq.iloc[0]["question_id"])]
    payload = {
        "blueprint_id": "bp_test_1",
        "title": "Custom Mix",
        "total_count": 35,
        "requested_count": 35,
        "source": "Both",
        "attempt_status": "ALL",
        "timed": True,
        "duration_min": 28,
        "negative_marking": True,
        "locked_ids": locked,
        "slices": [
            {"subject_id": "HISTORY", "subject_name": "History", "count": 20},
            {"subject_id": "POLITY", "subject_name": "Polity", "count": 15},
        ],
    }
    r = client.post("/api/v1/ai/test-blueprint/rebuild", json=payload)
    assert r.status_code == 200, r.text
    bp = BlueprintModel.model_validate(r.json())
    assert bp.total_count == 35
    assert locked[0] in bp.candidate_ids
    _assert_zero_fabricated_mcqs(bp.candidate_ids)

    # Clamping when requesting a tiny subtopic/cycle intersection exceeding available pool
    tiny_payload = {
        "blueprint_id": "bp_clamp",
        "title": "Tiny Mix",
        "total_count": 140,
        "requested_count": 140,
        "source": "PYQ",
        "exam_cycles": ["71st"],
        "slices": [{"subject_id": "ECONOMY", "subject_name": "Economy", "count": 140}],
    }
    r_clamp = client.post("/api/v1/ai/test-blueprint/rebuild", json=tiny_payload)
    assert r_clamp.status_code == 200, r_clamp.text
    bp_clamp = BlueprintModel.model_validate(r_clamp.json())
    assert bp_clamp.total_count <= bp_clamp.available_pool_size
    assert bp_clamp.warnings, "Expected clamping warning when pool < requested"
    _assert_zero_fabricated_mcqs(bp_clamp.candidate_ids)


def test_ca72_static_linker_and_bilingual_hindi_retrieval(tmp_path: Path):
    store = AttemptStore(json_path=tmp_path / "ca_hi.json", github_token="", github_repo="", database_url="")
    coach = SimpleNamespace(is_configured=False, store=store)

    res_ca = respond(
        GuideRequest(question="Give me 10 Current Affairs 72nd BPSC questions linked to static economy", mode="Test", source="PYQ"),
        coach,
    )
    assert res_ca["kind"] == "test"
    assert res_ca["items"]
    assert any(item["id"].startswith("CA72_") for item in res_ca["items"])
    _assert_zero_fabricated_mcqs([i["id"] for i in res_ca["items"]], res_ca["items"])

    res_hi = respond(
        GuideRequest(question="चंपारण सत्याग्रह पर 5 प्रश्न दो", mode="Test", source="Both", language="hi"),
        coach,
    )
    assert res_hi["kind"] == "test"
    assert res_hi["items"]
    _assert_zero_fabricated_mcqs([i["id"] for i in res_hi["items"]], res_hi["items"])
