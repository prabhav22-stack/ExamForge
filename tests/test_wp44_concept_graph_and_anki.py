"""WP44: concept graph + PPR, study synthesizer (mocked Gemini + deterministic
fallback), Anki .apkg export, FastAPI endpoints."""

from __future__ import annotations

import io
import json
import zipfile
from types import SimpleNamespace

import pandas as pd
import pytest


def _synthetic_bank() -> pd.DataFrame:
    rows = [
        {  # A: wrong option "Angora goat" bridges to B's stem
            "question_id": "A", "exam_cycle": "69th", "subject_id": "GEOGRAPHY", "unit_id": "GEO_ANIMALS",
            "subtopic_id": "GEO_LIVESTOCK", "stem_en": "Pashmina wool is obtained from which animal?",
            "option_a": "Changthangi goat", "option_b": "Angora goat", "option_c": "Alpaca", "option_d": "Merino sheep",
            "option_e": "", "correct_option": "A", "booklet_refs": "Geography Ch.5 pp.31-55",
            "explanation_text": "Pashmina comes from the Changthangi goat.",
            "explanation_structured_json": json.dumps({
                "core_answer": "Pashmina wool is obtained from the Changthangi goat of Ladakh.",
                "key_facts": ["Changthangi goats are reared in Ladakh", "Pashmina is among the finest wools"],
                "option_elimination": ["Angora goat gives angora mohair-like fibre, not pashmina"],
                "memory_hook": "Pashmina = Changthangi of Ladakh.",
            }),
        },
        {  # B: stem contains A's wrong option entity
            "question_id": "B", "exam_cycle": "70th", "subject_id": "GEOGRAPHY", "unit_id": "GEO_ANIMALS",
            "subtopic_id": "GEO_LIVESTOCK", "stem_en": "The Angora goat is mainly reared for which product?",
            "option_a": "Mohair", "option_b": "Pashmina", "option_c": "Shahtoosh", "option_d": "Cashmere",
            "option_e": "", "correct_option": "A", "booklet_refs": "Geography Ch.5 pp.40-50",
            "explanation_text": "Angora goats produce mohair.",
            "explanation_structured_json": json.dumps({
                "core_answer": "Angora goats are reared for mohair fibre.",
                "key_facts": ["Mohair comes from Angora goats"],
                "option_elimination": ["Pashmina comes from Changthangi goats"],
                "memory_hook": "",
            }),
        },
        {  # C: 2-hop from A via B (shared unit + similar stem words)
            "question_id": "C", "exam_cycle": "71st", "subject_id": "GEOGRAPHY", "unit_id": "GEO_ANIMALS",
            "subtopic_id": "GEO_LIVESTOCK", "stem_en": "Mohair production in India is concentrated in which state?",
            "option_a": "Uttarakhand", "option_b": "Punjab", "option_c": "Bihar", "option_d": "Odisha",
            "option_e": "", "correct_option": "A", "booklet_refs": "Economy Ch.2 pp.10-20",
            "explanation_text": "Uttarakhand leads mohair production.",
            "explanation_structured_json": "",
        },
        {  # D: unrelated filler
            "question_id": "D", "exam_cycle": "68th", "subject_id": "POLITY", "unit_id": "POL_PARLIAMENT",
            "subtopic_id": "POL_LOKSABHA", "stem_en": "What is the maximum strength of the Lok Sabha?",
            "option_a": "552", "option_b": "545", "option_c": "530", "option_d": "560",
            "option_e": "", "correct_option": "B", "booklet_refs": "Polity Ch.5 pp.100-110",
            "explanation_text": "Lok Sabha maximum strength is 552.",
            "explanation_structured_json": "",
        },
        {  # E: second filler sharing subtopic with D
            "question_id": "E", "exam_cycle": "67th", "subject_id": "POLITY", "unit_id": "POL_PARLIAMENT",
            "subtopic_id": "POL_LOKSABHA", "stem_en": "Who presides over a joint sitting of Parliament?",
            "option_a": "Speaker of Lok Sabha", "option_b": "Vice President", "option_c": "Prime Minister",
            "option_d": "Chief Justice", "option_e": "", "correct_option": "A",
            "booklet_refs": "Polity Ch.5 pp.105-115", "explanation_text": "The Lok Sabha Speaker presides.",
            "explanation_structured_json": "",
        },
    ]
    return pd.DataFrame(rows)


def test_distractor_bridge_edge_and_ppr_top_rank():
    from core.practice.concept_graph import ConceptGraph, query_connected_concepts

    graph = ConceptGraph.build(_synthetic_bank())
    res = query_connected_concepts(graph, "A", top_k=3)
    direct_ids = [d["question_id"] for d in res.direct_connected_pyqs]
    assert "B" in direct_ids[:3]
    b_entry = next(d for d in res.direct_connected_pyqs if d["question_id"] == "B")
    assert any(str(r).startswith("DISTRACTOR_BRIDGE") for r in b_entry["edge_reasons"])
    assert any("Geography" in ref for ref in res.shared_booklet_refs)


def test_two_hop_unseen_angles_exclude_attempted_and_mastered():
    from core.practice.concept_graph import ConceptGraph, query_connected_concepts

    graph = ConceptGraph.build(_synthetic_bank())
    res = query_connected_concepts(graph, "A", top_k=5, attempted_ids=["C"], mastered_ids=["D"])
    angle_qids = [a.get("question_id") for a in res.possible_adjacent_angles]
    assert "C" not in angle_qids  # attempted excluded from unseen angles
    assert "D" not in angle_qids  # mastered excluded
    assert "A" not in angle_qids  # seeds never angle


def test_graph_builds_on_real_playable_bank(tmp_path):
    from pathlib import Path

    from core.practice.analytics import playable_questions
    from core.practice.concept_graph import load_or_build, query_connected_concepts
    from core.practice.question_bank import load_question_bank

    bank = playable_questions(load_question_bank(Path(__file__).resolve().parent.parent))
    graph = load_or_build(bank.head(300), artifact_dir=tmp_path)
    assert graph.stats["nodes"] == 300
    assert graph.stats["edges"] > 0
    total_by_type = sum(graph.stats["edges_by_type"].values())
    assert total_by_type >= graph.stats["edges"]
    res = query_connected_concepts(graph, str(bank.iloc[0]["question_id"]), top_k=3)
    assert res.seed_question_ids


def test_deterministic_fallback_synthesis_and_exports(tmp_path):
    from core.practice.concept_graph import ConceptGraph, query_connected_concepts
    from backend.anki_exporter import deck_id_for, export_anki_apkg, export_notes_markdown
    from backend.study_synthesizer import StudySynthesizer

    bank = _synthetic_bank()
    graph = ConceptGraph.build(bank)
    cluster = query_connected_concepts(graph, "A", attempts=[{"question_id": "A", "outcome": "WRONG", "confidence_tag": "SURE"}])
    bank_by_id = {str(r["question_id"]): dict(r) for _, r in bank.iterrows()}
    bundle = StudySynthesizer(client_factory=lambda: None).synthesize_deterministic(
        [bank_by_id["A"]], cluster, bank_by_id, {"A": "CONCEPT_TRAP"}
    )
    assert bundle.generation_mode == "DETERMINISTIC_FALLBACK"
    assert bundle.packet.core_distillate
    assert bundle.packet.confusable_comparison_table.rows
    assert bundle.cards and all(c.card_type in {"CONTRAST_QA", "TRAP_ALERT", "CLOZE"} for c in bundle.cards)
    assert any("angora" in c.front.lower() or "angora" in c.back.lower() for c in bundle.cards)

    md = export_notes_markdown(bundle.packet)
    assert "| ---" in md or "|---" in md
    assert "Geography Ch.5" in md  # WP22 citation rendered

    apkg = export_anki_apkg(bundle.cards, deck_name="ExamForge Revision")
    assert apkg[:2] == b"PK"
    zf = zipfile.ZipFile(io.BytesIO(apkg))
    names = zf.namelist()
    assert any(n.startswith("collection.anki") for n in names)
    assert deck_id_for("ExamForge Revision") == deck_id_for("ExamForge Revision")  # stable


def test_cloze_syntax_preserved_in_apkg():
    from backend.anki_exporter import export_anki_apkg
    from backend.study_schemas import AtomicAnkiCard

    card = AtomicAnkiCard(
        card_id="X-CLOZE-1", card_type="CLOZE",
        front="The {{c1::Changthangi goat}} of Ladakh gives pashmina wool.",
        back="Pashmina source · Booklet: Geography Ch.5 pp.31-55",
        tags=["BPSC72::GEOGRAPHY"], source_question_id="X",
    )
    apkg = export_anki_apkg([card], deck_name="ClozeDeck")
    zf = zipfile.ZipFile(io.BytesIO(apkg))
    joined = b"".join(zf.read(n) for n in zf.namelist() if n.startswith("collection.anki"))
    assert b"c1::Changthangi goat" in joined


class _FakeStudyClient:
    def __init__(self, payload):
        self._payload = payload
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, model=None, contents=None, config=None):
        return SimpleNamespace(text=json.dumps(self._payload))


def test_mocked_gemini_synthesis_path(tmp_path):
    from core.practice.concept_graph import ConceptGraph, query_connected_concepts
    from backend.study_synthesizer import StudySynthesizer

    payload = {
        "packet": {
            "title": "Pashmina vs Mohair", "subject_id": "GEOGRAPHY", "unit_ids": ["GEO_ANIMALS"],
            "booklet_refs": ["Geography Ch.5 pp.31-55"],
            "core_distillate": ["Pashmina comes from the Changthangi goat."],
            "confusable_comparison_table": {"columns": ["Concept", "Correct"], "rows": [["Pashmina", "Changthangi"]]},
            "connected_pyq_links": [], "possible_72nd_angles": [], "memory_hooks": ["Pashmina = Changthangi"],
        },
        "cards": [{
            "card_id": "A-CLOZE-1", "card_type": "CLOZE",
            "front": "Pashmina wool comes from the {{c1::Changthangi goat}}.",
            "back": "Ladakh breed · Booklet: Geography Ch.5 pp.31-55",
            "tags": ["BPSC72::GEOGRAPHY::GEO_ANIMALS"], "source_question_id": "A",
        }],
    }
    bank = _synthetic_bank()
    bank_by_id = {str(r["question_id"]): dict(r) for _, r in bank.iterrows()}
    cluster = query_connected_concepts(ConceptGraph.build(bank), "A")
    synth = StudySynthesizer(client_factory=lambda: _FakeStudyClient(payload))
    bundle = synth.synthesize([bank_by_id["A"]], cluster, bank_by_id)
    assert bundle.generation_mode == "GEMINI_SYNTHESIZED", getattr(synth, "last_error", None)
    assert bundle.cards and bundle.cards[0].card_type == "CLOZE"


def test_revision_studio_has_separate_notes_and_anki_buttons(tmp_path: Path, monkeypatch):
    from pathlib import Path as _P

    root = _P(__file__).resolve().parent.parent
    vault_path = root / "ui" / "page_mistake_vault.py"
    if not vault_path.exists():
        vault_path = root / "archive" / "streamlit" / "ui" / "page_mistake_vault.py"
    src = vault_path.read_text(encoding="utf-8")
    assert '"Generate Revision Notes"' in src and '"Generate Anki Cards"' in src
    assert "Generate Revision Notes & Anki Cards" not in src
    assert 'key="wp44_generate_notes"' in src and 'key="wp44_generate_anki"' in src
    assert "wp44_show_notes" in src and "wp44_show_anki" in src

    # Live page check: both distinct buttons render on Revision (disabled
    # with an empty scope, but present and correctly labelled).
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path / "personal"))
    from streamlit.testing.v1 import AppTest

    harness = tmp_path / "vault_harness.py"
    harness.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        f"sys.path.insert(0, {str(root / 'archive' / 'streamlit')!r})\n"
        "from pathlib import Path\n"
        "import app as _app\n"
        "from core.practice.attempt_store import AttemptStore\n"
        "from ui.page_mistake_vault import render_mistake_vault_page\n"
        "_payload = _app.build_studio_payloads(_app.ROOT)\n"
        "_store = _payload['store'] or AttemptStore(json_path=Path('harness_ledger.json'), github_token='', github_repo='', database_url='')\n"
        "render_mistake_vault_page(_payload['bank_df'], _store)\n",
        encoding="utf-8",
    )
    at = AppTest.from_file(str(harness), default_timeout=90).run()
    assert len(at.exception) == 0, f"vault harness raised: {at.exception}"
    assert not any(b.label == "Generate Revision Notes" for b in at.button)
    at.session_state["notes_anki_studio"] = True
    at.run()
    assert not at.exception
    labels = [b.label or "" for b in at.button]
    assert "Generate Revision Notes" in labels
    assert "Generate Anki Cards" in labels
    assert "Generate Revision Notes & Anki Cards" not in labels


def test_fastapi_concept_and_study_endpoints(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import backend.service as svc_mod
    from backend import api as api_mod
    from core.practice.concept_graph import ConceptGraph

    bank = _synthetic_bank()
    graph = ConceptGraph.build(bank)

    class _SvcStub:
        bank_df = bank

        def get_connected_concepts(self, question_id, top_k=8):
            from core.practice.concept_graph import query_connected_concepts

            return query_connected_concepts(graph, question_id, top_k=top_k).to_dict()

        def get_mistake_cluster(self, subject_id=None, days_window=14, top_k=8):
            return self.get_connected_concepts("A", top_k=top_k)

        def synthesize_study(self, question_ids=None, subject_id=None, days_window=14, store=None):
            from backend.study_synthesizer import StudySynthesizer
            from core.practice.concept_graph import query_connected_concepts as _q

            bank_by_id = {str(r["question_id"]): dict(r) for _, r in bank.iterrows()}
            cluster = _q(graph, (question_ids or ["A"])[0])
            return StudySynthesizer(client_factory=lambda: None).synthesize_deterministic(
                [bank_by_id["A"]], cluster, bank_by_id).model_dump()

    monkeypatch.setattr(api_mod, "_load_service", lambda extra_ids=(): (_SvcStub(), "test", {}))
    client = TestClient(api_mod.app)

    r = client.get("/v1/concepts/connected", params={"question_id": "A", "top_k": 3})
    assert r.status_code == 200, r.text
    assert r.json()["seed_question_ids"] == ["A"]
    assert r.json()["direct_connected_pyqs"]

    r = client.get("/v1/concepts/mistake-cluster", params={"days_window": 14})
    assert r.status_code == 200 and r.json()["seed_question_ids"] == ["A"]

    r = client.post("/v1/study/synthesize", json={"question_ids": ["A"]})
    assert r.status_code == 200, r.text
    assert r.json()["generation_mode"] == "DETERMINISTIC_FALLBACK"

    cards = r.json()["cards"]
    r = client.post("/v1/study/export-apkg", json={"deck_name": "ExamForge Revision", "cards": cards})
    assert r.status_code == 200, r.text
    assert r.content[:2] == b"PK"
    assert "attachment" in r.headers.get("content-disposition", "")
