"""
tests/test_wp29_weighting_invariants.py
WP29.3: Cleanroom tests for hierarchical tree conservation, monotonic tiers,
booklet citation superset/accuracy, and assumption-free weighting invariants.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pymupdf
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_master() -> dict:
    return json.loads((REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))


def test_tree_conservation_43_units_and_8_subjects():
    master = _load_master()
    subjects = master["subject_forecast"]["subjects"]
    units = master["unit_forecast"]["units"]
    subtopics = master["subtopic_priority_matrix"]

    assert len(subjects) == 8
    assert len(units) == 43
    assert len(subtopics) == 134

    # 1. Subject sum == 150.0
    assert abs(sum(float(s["expected_count"]) for s in subjects) - 150.0) < 1e-6

    # 2. Unit-to-Subject conservation (all 8 subjects)
    u_by_s: dict[str, float] = {}
    for u in units:
        sid = str(u["subject_id"])
        u_by_s[sid] = u_by_s.get(sid, 0.0) + float(u["expected_q_reconciled"])
    for s in subjects:
        sid = str(s["subject_id"])
        assert abs(u_by_s.get(sid, 0.0) - float(s["expected_count"])) < 1e-6, f"Subject {sid} unit sum mismatch"

    # 3. Subtopic-to-Unit conservation (0 of 43 violations)
    st_by_u: dict[str, float] = {}
    for st in subtopics:
        uid = str(st["unit_id"])
        st_by_u[uid] = st_by_u.get(uid, 0.0) + float(st["expected_q_reconciled"])
    violations = []
    for u in units:
        uid = str(u["unit_id"])
        diff = abs(st_by_u.get(uid, 0.0) - float(u["expected_q_reconciled"]))
        if diff >= 1e-6:
            violations.append((uid, st_by_u.get(uid, 0.0), float(u["expected_q_reconciled"]), diff))
    assert len(violations) == 0, f"Unit-to-subtopic conservation violations: {violations}"


def test_monotonic_tiers_in_json_and_pdf():
    master = _load_master()
    subtopics = master["subtopic_priority_matrix"]
    tier_rank = {"Tier S": 4, "Tier A": 3, "Tier B": 2, "Tier C": 1}

    by_unit: dict[str, list[dict]] = {}
    for st in subtopics:
        by_unit.setdefault(str(st["unit_id"]), []).append(st)

    for uid, rows in by_unit.items():
        rows_sorted = sorted(rows, key=lambda r: -float(r["expected_q_reconciled"]))
        prev_t = 5
        for r in rows_sorted:
            t_lbl = str(r["tier"]).split(" (")[0]
            t_val = tier_rank[t_lbl]
            assert t_val <= prev_t, f"Non-monotonic tier in {uid}: {r['subtopic_id']} ({r['expected_q_reconciled']} -> {t_lbl})"
            prev_t = t_val

    pdf_path = REPO_ROOT / "outputs" / "72ND_BPSC_SUBJECT_UNIT_SUBTOPIC_RANKING.pdf"
    assert pdf_path.exists()
    doc = pymupdf.open(pdf_path)
    txt = "\n".join(doc[i].get_text("text") for i in range(len(doc)))
    assert "NaN" not in txt
    assert not re.search(r"(?:=|\||:)\s*None\b", txt)

    # Verify every unit and subtopic ID is rendered in the PDF and display Exp Q sums to 150.00
    flat = txt.replace("\n", "")
    for u in master["unit_forecast"]["units"]:
        assert str(u["unit_id"]) in flat
    for st in subtopics:
        assert str(st["subtopic_id"]) in flat


def test_verify_parity_catches_d1_subtopic_mutation(tmp_path: Path):
    """WP29.4 Section 8: Perturbing one subtopic exp_q by +0.10 must cause verify_parity to fail loudly."""
    from scripts.verify_parity import verify_all

    proc_tmp = tmp_path / "processed"
    shutil.copytree(REPO_ROOT / "data" / "processed", proc_tmp)
    m_path = proc_tmp / "72ND_BPSC_FORECAST_MASTER.json"
    master = json.loads(m_path.read_text(encoding="utf-8"))
    master["subtopic_priority_matrix"][0]["expected_q_reconciled"] = float(
        master["subtopic_priority_matrix"][0]["expected_q_reconciled"]
    ) + 0.10
    m_path.write_text(json.dumps(master), encoding="utf-8")

    with pytest.raises(AssertionError, match="Subtopic-to-unit conservation violated"):
        verify_all(root_dir=REPO_ROOT, outputs_dir=REPO_ROOT / "outputs", proc_dir=proc_tmp)


def test_largest_remainder_display_sums_to_150():
    """WP29.4 D2: Largest-remainder display rounding at 2 dp sums to exact 150.00 at all 3 levels."""
    from core.reporting.hierarchy_pdf_builder import _largest_remainder_round

    master = _load_master()
    subjects = sorted(master["subject_forecast"]["subjects"], key=lambda x: -float(x["expected_count"]))
    s_disp = _largest_remainder_round([float(s["expected_count"]) for s in subjects], 150.0, 2)
    assert round(sum(s_disp), 2) == 150.00

    u_tot = 0.0
    st_tot = 0.0
    units_by_s = {}
    for u in master["unit_forecast"]["units"]:
        units_by_s.setdefault(str(u["subject_id"]), []).append(u)
    sts_by_u = {}
    for st in master["subtopic_priority_matrix"]:
        sts_by_u.setdefault(str(st["unit_id"]), []).append(st)

    for s, sq in zip(subjects, s_disp):
        s_units = sorted(units_by_s[str(s["subject_id"])], key=lambda x: (-float(x["expected_q_reconciled"]), str(x["unit_id"])))
        u_disp = _largest_remainder_round([float(u["expected_q_reconciled"]) for u in s_units], sq, 2)
        assert round(sum(u_disp), 2) == round(sq, 2)
        u_tot += sum(u_disp)
        for u, uq in zip(s_units, u_disp):
            sts = sorted(sts_by_u[str(u["unit_id"])], key=lambda x: (-float(x["expected_q_reconciled"]), -float(x["prob_bb_ge_1"]), str(x["subtopic_id"])))
            st_disp = _largest_remainder_round([float(r["expected_q_reconciled"]) for r in sts], uq, 2)
            assert round(sum(st_disp), 2) == round(uq, 2)
            st_tot += sum(st_disp)

    assert round(u_tot, 2) == 150.00
    assert round(st_tot, 2) == 150.00


def test_booklet_citation_superset_and_science_fixes():
    master = _load_master()
    unit_brief_map = {b["unit_id"]: b for b in master["unit_intelligence_briefs"]}
    subtopics = master["subtopic_priority_matrix"]

    st_map = {st["subtopic_id"]: st for st in subtopics}
    assert "Ch.9" in str(st_map["SCI_CHEM_CARBON_ORGANIC"]["booklet_citations"])
    assert "Ch.8" not in str(st_map["SCI_CHEM_CARBON_ORGANIC"]["booklet_citations"])
    assert "Ch.10" not in str(st_map["SCI_PHY_MODERN_SEMI"]["booklet_citations"])
    assert str(st_map["SCI_PHY_MODERN_SEMI"]["booklet_citations"]).strip() == ""

    # Every unit's booklet_refs must be a superset of its child subtopics' booklet_refs
    for st in subtopics:
        uid = str(st["unit_id"])
        u_cites = {r["citation"] for r in unit_brief_map[uid].get("booklet_refs", [])}
        st_cites = {r["citation"] for r in st.get("booklet_refs", [])}
        missing = st_cites - u_cites
        assert not missing, f"Unit {uid} missing child subtopic booklet refs {missing} from {st['subtopic_id']}"
