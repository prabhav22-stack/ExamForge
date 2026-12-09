"""
WP42 Verification: deterministic PYQ error forensics, mistake-driven
unit/subtopic focus, CA theme analyser, service methods, and FastAPI contracts
(populated + cold-start). 100% zero-LLM — synthetic ledgers only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from backend.error_analyser import attach_mistake_severity, compute_error_forensics, enrich_attempts
from backend.service import DiagnosticService

TODAY = "2026-12-09"


def _bank_row(qid, subject, unit, subtopic, cycle="71st", fmt="SINGLE_FACT", bihar=False,
              cp72=False, rep=0, cluster="", cycles="", disp="CLEAN", correct="A"):
    return {
        "question_id": qid, "subject_id": subject, "unit_id": unit, "subtopic_id": subtopic,
        "exam_cycle": cycle, "question_format": fmt, "repeat_cluster_id": cluster,
        "repeat_cycle_count": rep, "repeat_cycles": cycles, "is_bihar_context": bihar,
        "is_72nd_ca_counterpart": cp72, "is_active_practice": True, "qa_disposition": disp,
        "booklet_refs": "WP22: Test Booklet Ch.1 pp.1-5", "correct_option": correct,
        "stem_en": f"Question {qid}", "explanation_text": "Expl.",
    }


def _att(qid, subject, unit, subtopic, outcome, conf="NONE", tag="NONE", when="2026-12-08",
         correct="A", sel="B", fmt=None, struck=None, sec=30.0, cycle="71st"):
    row = {
        "question_id": qid, "session_id": "S1", "subject_id": subject, "unit_id": unit,
        "subtopic_id": subtopic, "exam_cycle": cycle, "selected_option": sel,
        "correct_option": correct, "outcome": outcome, "confidence_tag": conf,
        "error_tag": tag, "time_spent_sec": sec, "created_at": f"{when}T10:00:00",
        "struck_options": struck if struck is not None else [],
    }
    if fmt:
        row["question_format"] = fmt
    return row


def _master():
    units = [
        ("HIS_ANCIENT", "HISTORY", 5.6), ("POL_CONSTITUTION", "POLITY", 4.0),
        ("CA_BIHAR_STATE", "CURRENT_AFFAIRS", 3.5), ("CA_BUDGET_SURVEY", "CURRENT_AFFAIRS", 3.0),
        ("CA_INDICES_REPORTS", "CURRENT_AFFAIRS", 2.5),
    ]
    subs = [
        ("HIS_ANCIENT_MODERN", "HIS_ANCIENT", "HISTORY"),
        ("POL_FUNDAMENTAL", "POL_CONSTITUTION", "POLITY"),
        ("CA_BIHAR_STATE", "CA_BIHAR_STATE", "CURRENT_AFFAIRS"),
        ("CA_BUDGET_SURVEY", "CA_BUDGET_SURVEY", "CURRENT_AFFAIRS"),
        ("CA_INDICES_REPORTS", "CA_INDICES_REPORTS", "CURRENT_AFFAIRS"),
    ]
    return {
        "unit_forecast": {"units": [
            {"unit_id": u, "subject_id": s, "expected_q_reconciled": e} for u, s, e in units
        ]},
        "unit_intelligence_briefs": [
            {"unit_id": u, "unit_name": u.title().replace("_", " "),
             "booklet_refs": [{"citation": "Test Booklet Ch.1 pp.1-5"}]} for u, _, _ in units
        ],
        "subtopic_priority_matrix": [
            {"subtopic_id": st, "unit_id": u, "subject_id": s,
             "subtopic_name": st.title().replace("_", " "),
             "booklet_citations": "Test Booklet Ch.1 pp.1-5"} for st, u, s in subs
        ],
    }


AUDIT = {"p3_unit_classifications": [
    {"unit_id": u, "reliability_class": "INFORMATIVE-ROBUST"}
    for u in ("HIS_ANCIENT", "POL_CONSTITUTION", "CA_BIHAR_STATE", "CA_BUDGET_SURVEY", "CA_INDICES_REPORTS")
]}


def _populated():
    bank_rows = []
    # Static leaks
    for i in range(1, 9):
        bank_rows.append(_bank_row(f"H{i}", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN"))
    for i in range(1, 7):
        bank_rows.append(_bank_row(f"P{i}", "POLITY", "POL_CONSTITUTION", "POL_FUNDAMENTAL", fmt="STATEMENT_EVAL"))
    # CA themes: leaking Bihar + Budget, untouched Indices (5 counterparts)
    for i in range(1, 7):
        bank_rows.append(_bank_row(f"B{i}", "CURRENT_AFFAIRS", "CA_BIHAR_STATE", "CA_BIHAR_STATE",
                                   cycle="72nd_CA_2027" if i <= 2 else "71st", bihar=True, cp72=i <= 2))
    for i in range(1, 7):
        bank_rows.append(_bank_row(f"G{i}", "CURRENT_AFFAIRS", "CA_BUDGET_SURVEY", "CA_BUDGET_SURVEY",
                                   cycle="72nd_CA_2027" if i == 1 else "70th", cp72=i == 1))
    for i in range(1, 6):
        bank_rows.append(_bank_row(f"I{i}", "CURRENT_AFFAIRS", "CA_INDICES_REPORTS", "CA_INDICES_REPORTS",
                                   cycle="72nd_CA_2027", cp72=True))
    bank_rows.append(_bank_row("Q_BAD", "CURRENT_AFFAIRS", "CA_BIHAR_STATE", "CA_BIHAR_STATE", disp="QUARANTINE"))
    for th in ("CA_NATIONAL_SCHEMES", "CA_AWARDS_SPORTS", "CA_SUMMITS_INTL", "CA_SCI_SPACE_DEFENCE",
               "CA_ENV_CONSERVATION", "CA_APPOINTMENTS_PERSONS", "CA_BOOKS_DAYS_MISC"):
        bank_rows.append(_bank_row(f"F_{th}", "CURRENT_AFFAIRS", th, th))
    bank = pd.DataFrame(bank_rows)

    atts = []
    for i in range(1, 6):  # HIS: 5 SURE FACT_GAP misses + 1 correct
        atts.append(_att(f"H{i}", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN", "WRONG", "SURE", "FACT_GAP"))
    atts.append(_att("H6", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN", "CORRECT", "SURE", sel="A"))
    for i in range(1, 5):  # POL: 4 CONCEPT_TRAP fifty-fifty misses
        atts.append(_att(f"P{i}", "POLITY", "POL_CONSTITUTION", "POL_FUNDAMENTAL", "WRONG", "FIFTY_FIFTY", "CONCEPT_TRAP"))
    for i in range(1, 5):  # CA_BIHAR_STATE: 4 SURE misses
        atts.append(_att(f"B{i}", "CURRENT_AFFAIRS", "CA_BIHAR_STATE", "CA_BIHAR_STATE", "WRONG", "SURE", "FACT_GAP", cycle="71st"))
    atts.append(_att("B5", "CURRENT_AFFAIRS", "CA_BIHAR_STATE", "CA_BIHAR_STATE", "CORRECT", "SURE", sel="A"))
    for i in range(1, 4):  # CA_BUDGET_SURVEY: 3 SURE misses
        atts.append(_att(f"G{i}", "CURRENT_AFFAIRS", "CA_BUDGET_SURVEY", "CA_BUDGET_SURVEY", "WRONG", "SURE", "FACT_GAP", cycle="70th"))
    attempts = pd.DataFrame(atts)

    vault = pd.DataFrame([
        {"question_id": "H1", "review_stage": 0, "bookmarked": False, "personal_note": "", "error_tag": "FACT_GAP",
         "next_review_date": "2026-12-09", "last_outcome": "WRONG", "updated_at": "2026-12-08T10:00:00",
         "ca_update_note": "", "is_ca_update_hook": False},
        {"question_id": "B1", "review_stage": 0, "bookmarked": False, "personal_note": "", "error_tag": "FACT_GAP",
         "next_review_date": "2026-12-09", "last_outcome": "WRONG", "updated_at": "2026-12-08T10:00:00",
         "ca_update_note": "2026-27 Bihar update", "is_ca_update_hook": True},
    ])
    return bank, attempts, vault


def _svc(bank, attempts, vault):
    return DiagnosticService(
        bank_df=bank, attempts_df=attempts, sessions_df=pd.DataFrame(),
        vault_df=vault, master_json=_master(), audit_json=AUDIT, today=TODAY,
    )


# ----------------------------------------------------------------------
# 1. Severity & forensics
# ----------------------------------------------------------------------
def test_severity_ordering_sure_and_repeat_beat_single_guess():
    bank = pd.DataFrame([
        _bank_row("Q_SURE", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN"),
        _bank_row("Q_REP", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN", rep=3, cluster="RC1", cycles="69th,70th,71st"),
        _bank_row("Q_GUESS", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN"),
    ])
    attempts = pd.DataFrame([
        _att("Q_SURE", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN", "WRONG", "SURE", "FACT_GAP", when="2026-12-08"),
        _att("Q_REP", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN", "WRONG", "GUESS", "FACT_GAP", when="2026-12-08"),
        _att("Q_REP", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN", "WRONG", "GUESS", "FACT_GAP", when="2026-11-19"),
        _att("Q_GUESS", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN", "WRONG", "GUESS", "FACT_GAP", when="2026-12-08"),
    ])
    enriched = attach_mistake_severity(enrich_attempts(attempts, bank), today=TODAY)
    sev = enriched["_severity"].tolist()
    by_qid_recent = {r["question_id"]: r["_severity"] for _, r in enriched.iterrows() if r["created_at"].startswith("2026-12-08")}
    assert by_qid_recent["Q_SURE"] > by_qid_recent["Q_GUESS"]
    assert by_qid_recent["Q_REP"] > by_qid_recent["Q_GUESS"]
    assert sev[0] > 0  # SURE row positive


def test_premature_elimination_and_format_flag():
    bank_rows = [_bank_row(f"N{i}", "POLITY", "POL_CONSTITUTION", "POL_FUNDAMENTAL", fmt="NEGATIVE_STEM") for i in range(1, 6)]
    bank_rows += [_bank_row(f"S{i}", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN") for i in range(1, 16)]
    bank = pd.DataFrame(bank_rows)
    atts = [_att("N1", "POLITY", "POL_CONSTITUTION", "POL_FUNDAMENTAL", "WRONG", "SURE", "CONCEPT_TRAP", struck=["A"])]
    atts += [_att(f"N{i}", "POLITY", "POL_CONSTITUTION", "POL_FUNDAMENTAL", "WRONG", "NONE", "CONCEPT_TRAP") for i in range(2, 5)]
    atts.append(_att("N5", "POLITY", "POL_CONSTITUTION", "POL_FUNDAMENTAL", "CORRECT", "SURE", sel="A"))
    atts += [_att(f"S{i}", "HISTORY", "HIS_ANCIENT", "HIS_ANCIENT_MODERN", "CORRECT", "SURE", sel="A") for i in range(1, 16)]
    attempts = pd.DataFrame(atts)

    summary = compute_error_forensics(attempts, bank, today=TODAY)
    assert summary.elimination_forensics.premature_correct_eliminations == 1
    assert summary.elimination_forensics.premature_question_ids == ["N1"]
    neg = [r for r in summary.format_error_profile if r.question_format == "NEGATIVE_STEM"][0]
    assert neg.attempted == 5 and neg.error_rate == 80.0
    assert neg.flag_reason != ""  # >=10pp above overall (20%)


# ----------------------------------------------------------------------
# 2. Focus + CA themes
# ----------------------------------------------------------------------
def test_focus_and_ca_theme_ranking():
    bank, attempts, vault = _populated()
    svc = _svc(bank, attempts, vault)
    focus = svc.get_mistake_driven_focus(top_units=8, top_subtopics=15)

    unit_ids = [u.unit_id for u in focus.top_focus_units]
    assert "HIS_ANCIENT" in unit_ids[:2]
    assert "POL_CONSTITUTION" in unit_ids[:3]
    top_unit = focus.top_focus_units[0]
    assert top_unit.booklet_refs != ""
    assert top_unit.drill_question_ids

    sub_ids = [s.subtopic_id for s in focus.top_focus_subtopics]
    assert "HIS_ANCIENT_MODERN" in sub_ids and "POL_FUNDAMENTAL" in sub_ids
    assert sub_ids.index("HIS_ANCIENT_MODERN") < sub_ids.index("POL_FUNDAMENTAL")
    assert focus.top_focus_subtopics[sub_ids.index("HIS_ANCIENT_MODERN")].bucket == "MISTAKE_HOTSPOTS"

    tiers = {t.theme_id: t.priority_tier for t in focus.ca_theme_report.themes}
    assert tiers["CA_BIHAR_STATE"] == "CRITICAL_THEME"
    assert tiers["CA_BUDGET_SURVEY"] == "CRITICAL_THEME"
    assert tiers["CA_INDICES_REPORTS"] == "BLINDSPOT_UNTOUCHED"
    assert len(focus.ca_theme_report.themes) == 10
    assert set(focus.ca_theme_report.bihar_vs_national_split.keys()) == {"BIHAR", "NATIONAL_INTL"}
    assert set(focus.ca_theme_report.era_split.keys()) == {"72ND_COUNTERPART", "RECENT_69_71", "EVERGREEN"}

    rx = focus.next_session_prescription
    assert len(rx["error_fix_drill"]["question_ids"]) <= 20
    assert rx["ca_theme_drill"]["top_theme_id"] == focus.ca_theme_report.top_ca_themes_to_focus[0].theme_id


def test_targeted_drill_ids_valid_and_no_quarantine():
    bank, attempts, vault = _populated()
    svc = _svc(bank, attempts, vault)
    active = set(bank[bank["qa_disposition"] == "CLEAN"]["question_id"].astype(str))

    for ttype, tid in [("unit", "HIS_ANCIENT"), ("subtopic", "HIS_ANCIENT_MODERN"),
                       ("ca_theme", "CA_BIHAR_STATE"), ("ca_theme", "CA_INDICES_REPORTS")]:
        ids = svc.get_targeted_drill_ids(ttype, tid, limit=15)
        assert ids, f"{ttype}:{tid} returned no drill ids"
        assert "Q_BAD" not in ids
        assert set(ids) <= active


# ----------------------------------------------------------------------
# 3. FastAPI contracts (populated + cold start)
# ----------------------------------------------------------------------
def test_fastapi_contracts_populated_and_cold(monkeypatch):
    from fastapi.testclient import TestClient

    import backend.api as api_mod

    bank, attempts, vault = _populated()

    def _load_populated():
        return _svc(bank, attempts, vault), "test", {}

    monkeypatch.setattr(api_mod, "_load_service", _load_populated)
    client = TestClient(api_mod.app)

    r = client.get("/v1/errors/forensics")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total_attempts"] == len(attempts)
    assert body["overconfident_sure_misses"] >= 5

    r = client.get("/v1/errors/focus-recommendations", params={"top_units": 3, "top_subtopics": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["top_focus_units"] and body["ca_theme_report"]["themes"]

    r = client.get("/v1/errors/ca-themes")
    assert r.status_code == 200, r.text
    assert len(r.json()["themes"]) == 10

    r = client.get("/v1/errors/drill-ids", params={"target_type": "ca_theme", "target_id": "CA_BIHAR_STATE", "limit": 5})
    assert r.status_code == 200, r.text
    assert r.json()["count"] >= 1

    # Cold start: empty ledger
    empty_att = pd.DataFrame(columns=list(attempts.columns))
    empty_vault = pd.DataFrame(columns=list(vault.columns))

    def _load_cold():
        return _svc(bank, empty_att, empty_vault), "test", {}

    monkeypatch.setattr(api_mod, "_load_service", _load_cold)
    r = client.get("/v1/errors/forensics")
    assert r.status_code == 200 and r.json()["total_attempts"] == 0
    r = client.get("/v1/errors/ca-themes")
    assert r.status_code == 200 and len(r.json()["themes"]) == 10
    r = client.get("/v1/errors/focus-recommendations")
    assert r.status_code == 200
    r = client.get("/v1/errors/drill-ids", params={"target_type": "ca_theme", "target_id": "CA_INDICES_REPORTS"})
    assert r.status_code == 200 and r.json()["count"] >= 3  # blindspot counterparts still drillable


def test_ui_handoff_keys_wired():
    ledger_src = (Path(__file__).resolve().parent.parent / "ui" / "page_ledger.py").read_text(encoding="utf-8")
    studio_src = (Path(__file__).resolve().parent.parent / "ui" / "page_test_studio.py").read_text(encoding="utf-8")
    assert "Error & CA Themes" in ledger_src
    assert "wp42_drill_ids" in ledger_src and "wp42_drill_ids" in studio_src
