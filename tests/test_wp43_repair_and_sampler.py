"""WP43: garble gate, mocked online reconstruction/explanations, sampler stats."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from core.practice.garble_gate import evaluate_question, explanation_garble_flags
from core.practice.random_sampler import maybe_shuffle_options, sample_session_questions
from tools.wp43_repair_and_explain import checkpoint as cp_mod
from tools.wp43_repair_and_explain.reconstruct_garbled import reconstruct_question
from tools.wp43_repair_and_explain.upgrade_explanations import upgrade_batch

Q8_ROW = {
    "question_id": "69th_Q4",
    "exam_cycle": "69th",
    "stem_en": "Human Space- flight—Moon to Mars Select the correct answer using the codes given below.",
    "option_a": "a b c d 3 1 4 2",
    "option_b": "a b c d 3 1 4 2",
    "option_c": "a b c d 3 1 4 2",
    "option_d": "a b c d 3 1 2 4 2 3. Match List-I with List-II: List-II (Origin) a. Linen 1. Cocoon",
    "option_e": "Skip / Unattempted (0 marks)",
    "correct_option": "A",
}


def test_gate_catches_all_q8_defects():
    errs = evaluate_question(Q8_ROW).hard_errors
    joined = " | ".join(errs)
    assert "duplicate_options" in joined
    assert "mangled_code_string" in joined
    assert "bleed_marker_in_option_D" in joined
    assert "orphaned_match_stem" in joined


def test_gate_passes_clean_match_and_statement_rows():
    match_row = {
        "stem_en": "Match List-I with List-II:\n\n| List-I | List-II |\n|---|---|\n| a. Linen | 1. Cocoon |\n| b. Wool | 2. Sheep |",
        "option_a": "a-3, b-1, c-4, d-2", "option_b": "a-1, b-3, c-2, d-4",
        "option_c": "a-2, b-4, c-1, d-3", "option_d": "a-4, b-2, c-3, d-1",
        "option_e": "Skip / Unattempted (0 marks)", "correct_option": "A",
    }
    assert evaluate_question(match_row).hard_errors == []
    stmt_row = {
        "stem_en": "Consider the following statements:\n1. Bihar produces mica.\n2. Jharkhand has coal reserves.\nWhich is correct?",
        "option_a": "1 only", "option_b": "2 only", "option_c": "Both 1 and 2", "option_d": "Neither",
        "option_e": "", "correct_option": "C",
    }
    # 'Both 1 and 2' as an option is fine for the GATE (shuffle-refusal is separate).
    assert evaluate_question(stmt_row).hard_errors == []
    assert evaluate_question({"stem_en": "Faraday constant", "option_a": "x", "option_b": "y",
                              "option_c": "z", "option_d": "w", "option_e": ""}).hard_errors != []


def test_qb_practice_bank_ingested_clean_and_mapped():
    from pathlib import Path

    from core.practice.question_bank import load_qb_facts, load_qb_practice_bank
    from core.practice.release_holds import held_question_ids

    root = Path(__file__).resolve().parent.parent
    qb = load_qb_practice_bank(root)
    assert len(qb) >= 7000 - sum(uid.startswith("QB_") for uid in held_question_ids())
    assert set(qb["question_id"].astype(str).str[:6]) == {"QB_ET-"}
    assert {"POLITY", "HISTORY", "SCIENCE", "GEOGRAPHY", "ECONOMY", "BIHAR_SPECIAL"} <= set(
        qb["subject_id"].astype(str)
    )
    assert set(qb["correct_option"].astype(str)) <= {"A", "B", "C", "D"}
    assert (qb["option_e"].astype(str).str.startswith("Skip")).all()
    bad = [str(r["question_id"]) for _, r in qb.iterrows() if evaluate_question(r.to_dict()).hard_errors]
    assert bad == []
    facts = load_qb_facts(root)
    assert len(facts) > 2000 and {"fact", "subject", "subtopic"} <= set(facts.columns)


def test_gate_zero_hard_defects_in_playable_bank():
    from pathlib import Path

    from core.practice.analytics import playable_questions
    from core.practice.question_bank import load_question_bank

    bank = playable_questions(load_question_bank(Path(__file__).resolve().parent.parent))
    bad = [str(r["question_id"]) for _, r in bank.iterrows() if evaluate_question(r.to_dict()).hard_errors]
    assert bad == []
    restored = bank.set_index("question_id").loc["69th_Q4"]
    assert "Taeniasis" in restored.stem_en and "2." in restored.stem_en
    assert restored.correct_option == "C" and restored.option_c == "Both 1 and 2"
    assert "tapeworm" in restored.explanation_text

    reference = pd.read_csv(Path(__file__).with_name("pyq_key_reference.csv"))
    assert len(reference) == 804 and reference.question_id.is_unique
    checked = bank.merge(reference, on="question_id", validate="one_to_one")
    assert set(checked.series) == {"A", "B", "E", "I"}
    assert checked.correct_option.eq(checked.final_key).all()
    indexed = pd.read_parquet(Path(__file__).resolve().parents[1] / "data/processed/practice_bank_curated.parquet").set_index("question_id")
    assert bank.explanation_text.fillna("").str.strip().ne("").all()
    for qid, answer, clue in [
        ("69th_Q141", "* ÷ × %", "BEAD"),
        ("69th_Q146", "77", "52"),
        ("71st_Q9", "35", "84"),
        ("71st_Q15", "Madhubani", "Panchayati Raj"),
        ("71st_Q29", "Kutch Express", "Gujarati"),
        ("71st_Q97", "Kautilya", "Nalanda"),
        ("71st_Q45", "Himachal Pradesh", "NFHS-5"),
        ("71st_Q65", "Only 4", "Prorogation"),
        ("71st_Q100", "a-4, b-1, c-2, d-3", "Azad Dasta"),
    ]:
        row = indexed.loc[qid]
        assert clue in row.stem_en
        assert row["option_" + row.correct_option.lower()] == answer
        assert json.loads(row.explanation_structured_json)["core_answer"] == row.explanation_text
    assert "Panipat" in indexed.loc["71st_Q92", "explanation_text"]
    for qid, value in {"71st_Q123": "9 × 10⁸", "71st_Q126": "2,100 J",
                       "71st_Q137": "Tetraethyllead", "71st_Q148": "Mesocarp"}.items():
        row = bank.set_index("question_id").loc[qid]
        assert row["option_" + row.correct_option.lower()] == value


def test_every_playable_key_survives_all_display_orders():
    from itertools import permutations
    from pathlib import Path
    from core.practice.analytics import playable_questions
    from core.practice.question_bank import load_question_bank, load_qb_practice_bank
    from core.practice.random_sampler import apply_option_order
    from core.practice.release_holds import held_question_ids

    root = Path(__file__).resolve().parents[1]
    bank = playable_questions(load_question_bank(root))
    qb = load_qb_practice_bank(root)
    refs = pd.read_csv(root / "tests/qb_key_reference.csv", keep_default_na=False)
    held = held_question_ids()
    assert set(qb.question_id) == set(refs.question_id) - {"QB_ET-1349", "QB_ET-3993", "QB_ET-6755"} - held
    reviewed = qb.merge(refs, on="question_id", validate="one_to_one")
    # Keep the printed source reference frozen. Compare every runtime key
    # against that reference plus the independently recorded master changes.
    master_keys = """
        0032B 0067D 0681A 0683B 0831A 0868C 0937B 0979D 1380A 1534C
        1633D 1707B 1770B 1903D 1908D 2244D 2295A 2366D 2458D 2482A
        2576D 2774B 2954D 3193A 3338C 3429D 3616A 3673A 3674B 3680B
        3743D 3764A 3774C 4038B 4053C 4144D 4326C 4425B 4505D 4572B
        4594A 4643D 4774B 4935D 4980B 5017D 5058B 5059B 5105B 5224A
        5326C 5583C 5591D 5601D 5728A 5954B 5961C 5963D 6059A 6114B
        6168C 6312B 6442A 6467A 6476A 6816A 6828B 6946B 7149D 7291A
    """
    changes = {"QB_ET-" + token[:4]: token[4] for token in master_keys.split()}
    for token in "0004A 0983C 1692B 1875A 2236A 2476D 3610B 3896C 4217A 4875C 5620A 6852C 7116A".split():
        changes["QB_ET-" + token[:4]] = token[4]
    import json
    answers = json.loads((root / "tests/qb_review_answers.json").read_text(encoding="utf8"))
    for row in reviewed.itertuples():
        if row.question_id in answers:
            changes[row.question_id] = next(
                key for key in "ABCD" if getattr(row, "option_" + key.lower()) == answers[row.question_id]
            )
    expected = reviewed.question_id.map(changes).fillna(reviewed.reviewed_key)
    assert reviewed.correct_option.eq(expected).all()
    exceptions = reviewed[reviewed.printed_key != reviewed.reviewed_key]
    assert set(exceptions.question_id) == {
        "QB_ET-0227", "QB_ET-0847", "QB_ET-2323", "QB_ET-2364", "QB_ET-2371", "QB_ET-2557",
        "QB_ET-2995", "QB_ET-4122", "QB_ET-4124", "QB_ET-4600", "QB_ET-5327", "QB_ET-6529", "QB_ET-7009",
    } - held
    assert exceptions.explanation_text.str.len().gt(35).all()
    combined = pd.concat([bank, qb], ignore_index=True)
    assert combined.question_id.is_unique
    orders = ["".join(p) for p in permutations("ABCD")]
    for row in combined.to_dict("records"):
        answer = row["option_" + row["correct_option"].lower()]
        assert answer.strip() and not answer.lower().startswith("skip"), row["question_id"]
        for order in orders:
            shown = apply_option_order(row, order)
            assert shown["option_" + shown["correct_option"].lower()] == answer, row["question_id"]


def test_display_preserves_scientific_notation():
    from core.practice.question_bank import _clean_display_text
    assert _clean_display_text("CO₂, 10⁻³, I²R and V²/R") == "CO₂, 10⁻³, I²R and V²/R"


def test_reject_incomplete_and_contaminated_choices():
    row = dict(stem_en="Which number completes the sequence 2, 4, 6?",
               option_a="8", option_b="10", option_c="12", option_d="14",
               option_e="Skip", correct_option="A")
    assert evaluate_question(row).is_playable
    for change in (dict(correct_option="E"), dict(option_b=""),
                   dict(option_d="None of the above 44"), dict(stem_en="")):
        assert not evaluate_question({**row, **change}).is_playable


def _pool(n=200) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "question_id": f"Q{i}", "subject_id": f"S{i % 4}", "unit_id": f"U{i % 8}",
            "exam_cycle": f"C{i % 5}", "stem_en": f"Question number {i}?",
            "correct_option": "A",
        })
    return pd.DataFrame(rows)


def test_sampler_fresh_entropy_distinct_starts():
    pool = _pool(200)
    first_sets = []
    for _ in range(20):
        sampled, seed = sample_session_questions(pool, 20)
        assert seed  # fresh entropy seed returned
        first_sets.append(tuple(sorted(sampled["question_id"].head(5))))
    assert len(set(first_sets)) >= 18  # >=18 of 20 runs start with a distinct first-5 set


def test_sampler_cooldown_prevents_immediate_repeats():
    pool = _pool(200)
    first, _ = sample_session_questions(pool, 20, seed=42)
    recent = [first["question_id"].tolist()]
    second, _ = sample_session_questions(pool, 20, recent_draws=recent, seed=43)
    assert not (set(second["question_id"]) & set(recent[0]))


def test_sampler_anti_clumping_and_coverage():
    pool = _pool(200)
    sampled, _ = sample_session_questions(pool, 30, seed=7)
    units = sampled["unit_id"].tolist()
    adj_same_unit = sum(1 for a, b in zip(units, units[1:]) if a == b)
    assert adj_same_unit == 0  # greedy max-spread avoids back-to-back units
    cycles = sampled["exam_cycle"].tolist()
    adj_same_cycle = sum(1 for a, b in zip(cycles, cycles[1:]) if a == b)
    assert adj_same_cycle <= 3


def test_sampler_strata_quota():
    pool = _pool(200)
    sampled, _ = sample_session_questions(pool, 20, seed=3, strata_counts={"S0": 5, "S1": 15})
    assert sampled["subject_id"].value_counts().to_dict() == {"S0": 5, "S1": 15}


def test_option_shuffle_refuses_dependent_options_and_remaps_safely():
    import random as _random

    dependent = {"option_a": "Alpha", "option_b": "Beta", "option_c": "All of the above",
                 "option_d": "Gamma", "correct_option": "C"}
    out = maybe_shuffle_options(dependent, _random.Random(1))
    assert [out[f"option_{c}"] for c in "abcd"] == ["Alpha", "Beta", "All of the above", "Gamma"]
    assert out["correct_option"] == "C"

    both_row = {"option_a": "One", "option_b": "Two", "option_c": "Both A and B",
                "option_d": "None of the above", "correct_option": "A"}
    assert maybe_shuffle_options(both_row, _random.Random(2))["correct_option"] == "A"

    safe = {"option_a": "One", "option_b": "Two", "option_c": "Three", "option_d": "Four",
            "correct_option": "B"}
    shuffled = maybe_shuffle_options(safe, _random.Random(3))
    correct_text = shuffled[f"option_{shuffled['correct_option'].lower()}"]
    assert correct_text == "Two"  # answer followed its option text
    assert sorted(shuffled[f"option_{c}"] for c in "abcd") == ["Four", "One", "Three", "Two"]


class _FakeGenAIClient:
    """Returns canned JSON text regardless of prompt/model."""

    def __init__(self, payload: dict):
        self._payload = payload
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model=None, contents=None, config=None):
        return SimpleNamespace(text=json.dumps(self._payload))


_CLEAN_RECON = {
    "reconstructed_stem": "Consider the following statements about the Moon missions:\n1. Chandrayaan-3 landed near the lunar south pole.\n2. Gaganyaan is India's human spaceflight programme.",
    "option_a": "1 only", "option_b": "2 only", "option_c": "Both 1 and 2", "option_d": "Neither 1 nor 2",
    "option_e": None, "official_answer": "C",
    "source_url": "https://www.testbook.com/question-answer/example",
    "verification_confidence": 0.92, "status": "RECONSTRUCTED_VERIFIED",
}


def test_mocked_reconstruction_verified_and_checkpoint_resume(tmp_path):
    cp_path = tmp_path / "cp.sqlite"
    fake = _FakeGenAIClient(_CLEAN_RECON)
    res = reconstruct_question(Q8_ROW, client=fake, checkpoint_path=cp_path)
    assert res["status"] == "RECONSTRUCTED_VERIFIED"
    assert res["gate_errors"] == []

    class _Boom:
        models = SimpleNamespace(generate_content=lambda **kw: (_ for _ in ()).throw(AssertionError("API called")))

    resumed = reconstruct_question(Q8_ROW, client=_Boom(), checkpoint_path=cp_path)
    assert resumed == res  # served from checkpoint, zero new API spend


def test_mocked_reconstruction_low_confidence_quarantined(tmp_path):
    payload = dict(_CLEAN_RECON, verification_confidence=0.5, status="UNRECOVERABLE_QUARANTINE")
    res = reconstruct_question(Q8_ROW, client=_FakeGenAIClient(payload), checkpoint_path=tmp_path / "cp2.sqlite")
    assert res["status"] == "UNRECOVERABLE_QUARANTINE"


def test_mocked_explanation_upgrade_structured_and_markdown(tmp_path):
    row = {
        "question_id": "71st_Q1", "stem_en": "Who wrote the Indian Constitution's Preamble?",
        "option_a": "Jawaharlal Nehru", "option_b": "B. R. Ambedkar", "option_c": "Rajendra Prasad",
        "option_d": "Sardar Patel", "option_e": "", "correct_option": "A",
        "explanation_text": "Answer is (A).",
    }
    assert explanation_garble_flags(row)  # terse -> priority item
    payload = {"explanations": [{
        "question_id": "71st_Q1",
        "core_answer": "The Preamble was moved by Jawaharlal Nehru through the Objectives Resolution.",
        "key_facts": ["Adopted 26 November 1949", "Objectives Resolution moved by Nehru in Dec 1946"],
        "option_elimination": ["Ambedkar chaired the Drafting Committee, not the Preamble motion"],
        "memory_hook": "Nehru moved it, Ambedkar drafted it.",
    }]}
    out = upgrade_batch([row], client=_FakeGenAIClient(payload), checkpoint_path=tmp_path / "cp3.sqlite")
    assert "71st_Q1" in out
    assert "Core Answer" in out["71st_Q1"]["markdown"]
    assert out["71st_Q1"]["structured"]["key_facts"]

    from backend.workspace_service import _serialize_question

    parsed = _serialize_question({**row, "explanation_structured_json": json.dumps(out["71st_Q1"]["structured"])})["explanation_structured"]
    assert parsed and parsed["core_answer"]


def test_explanation_flags_short_and_answer_only():
    flags = explanation_garble_flags({"explanation_text": "Answer is (B)"})
    assert "explanation_too_short" in flags and "explanation_answer_only" in flags
