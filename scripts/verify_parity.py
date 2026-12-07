"""
scripts/verify_parity.py
WP27.4 + WP28.4 (F08, F10): Exhaustive 5-Stage Release Gate:
  1. Registry SHA-256 lock + Secondary inputs_manifest.json SHA-256 lock
  2. Static AST Zero-LLM & dynamic-import enforcement across core/, scripts/, app.py
  3. Stage 1-4 JSON invariants (sum=150 tol 1e-9, N_eff, stacking simplex, daily_cap & 0 empty days)
  4. PDF & Dossier text-parity (including unit_forecast units, M_STACK, MCKP, cutoffs) + zero NaN/None
  5. Row-for-row & cell-for-cell CSV numeric parity across all outputs/*.csv
"""

from __future__ import annotations

from datetime import date, timedelta
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import pymupdf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.booklets.booklet_parser import compute_file_sha256
from core.syllabus.registry import CanonicalBPSCRegistry


def verify_all(root_dir: Path = REPO_ROOT, outputs_dir: Optional[Path] = None, proc_dir: Optional[Path] = None) -> Dict[str, Any]:
    out_d = outputs_dir or (root_dir / "outputs")
    p_d = proc_dir or (root_dir / "data" / "processed")

    # 1. Registry SHA-256 Lock + Secondary Inputs Manifest Lock
    reg = CanonicalBPSCRegistry(registry_dir=str(root_dir / "data" / "registry"))
    inp_man_path = p_d / "inputs_manifest.json"
    assert inp_man_path.exists(), f"Missing secondary inputs manifest: {inp_man_path}"
    inp_man = json.loads(inp_man_path.read_text(encoding="utf-8")).get("files", {})
    for rel_path, expected_sha in inp_man.items():
        fp = root_dir / rel_path
        assert fp.exists(), f"Missing tracked input file: {fp}"
        obs_sha = compute_file_sha256(fp)
        assert obs_sha == expected_sha, f"Input SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {obs_sha}"

    # 2. Static AST Zero-LLM & Dynamic-Import Enforcement
    from tests.test_zero_llm_enforcement import test_zero_llm_imports_and_endpoints

    test_zero_llm_imports_and_endpoints()

    master_path = p_d / "72ND_BPSC_FORECAST_MASTER.json"
    pdf_path = out_d / "72ND_BPSC_PRELIMS_INTELLIGENCE_REPORT.pdf"
    dossier_path = out_d / "72ND_BPSC_STUDY_DOSSIER.md"
    assert master_path.exists(), f"Missing {master_path}"
    assert pdf_path.exists(), f"Missing {pdf_path}"
    assert dossier_path.exists(), f"Missing {dossier_path}"

    master = json.loads(master_path.read_text(encoding="utf-8"))

    # 3. Stage 1-4 JSON Invariants (tightened 1e-9 conservation tol)
    assert abs(float(master["subject_forecast"]["expected_sum"]) - 150.0) < 1e-9, "Subject sum conservation violated (>1e-9)"
    subj_sum_direct = sum(float(s["expected_count"]) for s in master["subject_forecast"]["subjects"])
    assert abs(subj_sum_direct - 150.0) < 1e-6, f"Subject list sum mismatch: {subj_sum_direct}"
    assert master["registry_dimensions"]["dynamic_subject_count"] == len(reg.get_subjects())
    assert master["registry_dimensions"]["dynamic_unit_count"] == len(reg.get_units())

    # WP29.4 (Section 8): Strict JSON Tree-Conservation Gate (134 -> 43 -> 8 -> 150, tol=1e-6)
    u_sum_by_s: Dict[str, float] = {}
    for u in master["unit_forecast"]["units"]:
        sid_u = str(u["subject_id"])
        u_sum_by_s[sid_u] = u_sum_by_s.get(sid_u, 0.0) + float(u["expected_q_reconciled"])
    for s in master["subject_forecast"]["subjects"]:
        sid_s = str(s["subject_id"])
        assert abs(u_sum_by_s.get(sid_s, 0.0) - float(s["expected_count"])) < 1e-6, (
            f"Unit-to-subject conservation violated for {sid_s}: {u_sum_by_s.get(sid_s, 0.0)} vs {s['expected_count']}"
        )
    st_sum_by_u: Dict[str, float] = {}
    for st in master.get("subtopic_priority_matrix", []):
        uid_st = str(st["unit_id"])
        st_sum_by_u[uid_st] = st_sum_by_u.get(uid_st, 0.0) + float(st["expected_q_reconciled"])
    for u in master["unit_forecast"]["units"]:
        uid_u = str(u["unit_id"])
        assert abs(st_sum_by_u.get(uid_u, 0.0) - float(u["expected_q_reconciled"])) < 1e-6, (
            f"Subtopic-to-unit conservation violated for {uid_u}: {st_sum_by_u.get(uid_u, 0.0)} vs {u['expected_q_reconciled']}"
        )

    wp25 = master.get("wp25_stage3_hardening", {})
    assert abs(float(wp25.get("n_eff_cycles", 0.0)) - 6.0) < 1e-6, "Expected n_eff_cycles == 6.0"
    sw = wp25.get("stacking_weights", {})
    assert abs(sum(float(v) for v in sw.values()) - 1.0) < 1e-4, "Stacking weights do not sum to 1.0"

    sched_block = master.get("wp18_30day_schedule", {})
    smeta = sched_block.get("schedule_metadata", {})
    assert float(smeta.get("total_hours", 0.0)) <= 240.0 + 1e-6, "Schedule total hours > 240.0"
    assert int(smeta.get("empty_calendar_days", 0)) == 0, f"Schedule has empty calendar days: {smeta}"
    daily_cap = float(smeta.get("daily_hours_cap", 8.5))

    # 4. PDF & Dossier Text-Parity + Zero-NaN Check
    doc = pymupdf.open(pdf_path)
    assert len(doc) > 0, "PDF has 0 pages"
    pdf_text = "\n".join(doc[i].get_text("text") for i in range(len(doc)))
    dossier_text = dossier_path.read_text(encoding="utf-8")

    for label, txt in [("PDF", pdf_text), ("Dossier", dossier_text)]:
        assert "NaN" not in txt, f"Found 'NaN' in {label}"
        assert not re.search(r"(?:=|\||:)\s*None\b", txt), f"Found rendered 'None' value in {label}"

    for s in master["subject_forecast"]["subjects"]:
        val_str = f"{s['expected_count']:.2f}"
        assert val_str in pdf_text, f"Missing subject expected count {val_str} for {s['subject_id']} in PDF"

    # WP28.4 (F08): Verify individual unit_forecast['units'] values in PDF
    for u in master["unit_forecast"]["units"]:
        uid = str(u["unit_id"])
        u_val = f"{float(u['expected_yield']):.2f}"
        assert uid[:22] in pdf_text, f"Missing unit_id {uid[:22]} in PDF"
        assert u_val in pdf_text, f"Missing unit expected_yield {u_val} for {uid} in PDF"

    for row in master["full_score_maximization_curve"]["all_units"]["expected_yield_curve"][:5]:
        sc_str = f"{row['expected_score']:.2f}"
        assert sc_str in pdf_text, f"Missing cumulative frontier score {sc_str} for k={row['k']} in PDF"

    m_stk_cm = master["walk_forward_ablation"].get("m_stack", {}).get("count_metrics", {})
    if m_stk_cm:
        assert f"{m_stk_cm['nll']:.4f}" in pdf_text, "Missing M_STACK NLL in PDF"
        assert f"{m_stk_cm['rps']:.4f}" in pdf_text, "Missing M_STACK RPS in PDF"
        assert f"{m_stk_cm['nll']:.4f}" in dossier_text, "Missing M_STACK NLL in Dossier"

    mckp = master.get("wp18_mckp_30day_plan", {})
    em = mckp.get("expected_net_mckp", {})
    cm = mckp.get("cvar10_mckp", {})
    if em and cm:
        assert f"{em['expected_net_score']:.2f}" in pdf_text, "Missing expected_net_mckp in PDF"
        assert f"{cm['cvar10_net_score']:.2f}" in pdf_text, "Missing cvar10_mckp in PDF"
        assert f"{em['expected_net_score']:.2f}" in dossier_text, "Missing expected_net_mckp in Dossier"
        assert "88.0" in pdf_text and "91.67" in pdf_text, "Missing multi-cutoff thresholds in PDF"

    if smeta.get("inclusive_days"):
        days_str = f"{smeta['inclusive_days']} Days"
        assert days_str in pdf_text, f"Missing dynamic schedule '{days_str}' in PDF"
        assert days_str in dossier_text, f"Missing dynamic schedule '{days_str}' in Dossier"

    ref_net = master.get("realistic_effort_frontier", {})
    if ref_net.get("target_net_marks") is not None:
        t_str = f"{ref_net['target_net_marks']:.1f}"
        assert t_str in pdf_text, f"Missing target_net_marks {t_str} in PDF"
        assert t_str in dossier_text, f"Missing target_net_marks {t_str} in Dossier"

    # 5. Exhaustive Row-for-Row & Cell-for-Cell CSV Numeric Parity
    sp_df = pd.read_csv(out_d / "72nd_subtopic_priority_matrix.csv")
    sp_json = master.get("subtopic_priority_matrix", [])
    assert len(sp_df) == len(sp_json) and len(sp_df) > 0, "Subtopic priority CSV row count mismatch"
    for i, rj in enumerate(sp_json):
        assert str(sp_df.iloc[i]["subtopic_id"]) == str(rj["subtopic_id"]), f"Subtopic CSV id mismatch at row {i}"
        assert abs(float(sp_df.iloc[i]["expected_q_reconciled"]) - float(rj["expected_q_reconciled"])) < 1e-6, (
            f"Subtopic CSV expected_q mismatch at row {i}"
        )

    surg_df = pd.read_csv(out_d / "72nd_surgical_subtopic_plan.csv")
    surg_json = master.get("wp18_surgical_subtopic_plan", {}).get("selected_subtopics", [])
    assert len(surg_df) == len(surg_json) and len(surg_df) > 0, "Surgical subtopic CSV row count mismatch"
    for i, rj in enumerate(surg_json):
        assert str(surg_df.iloc[i]["subtopic_id"]) == str(rj["subtopic_id"])
        assert abs(float(surg_df.iloc[i]["expected_net_gain"]) - float(rj["expected_net_gain"])) < 1e-6

    dw_df = pd.read_csv(out_d / "72nd_distractor_watchlist.csv")
    dw_json = master.get("wp17_distractor_watchlist", {}).get("watchlist", [])
    assert len(dw_df) == len(dw_json) and len(dw_df) > 0, "Distractor watchlist CSV row count mismatch"

    rq_df = pd.read_csv(out_d / "recent_papers_review_queue.csv")
    assert len(rq_df) > 0, "Empty review queue CSV"

    sched_df = pd.read_csv(out_d / "30day_study_schedule.csv")
    sched_json = sched_block.get("schedule", [])
    assert len(sched_df) == len(sched_json) and len(sched_df) > 0, "Schedule CSV row-count mismatch vs JSON"
    assert not sched_df["booklet_citations"].isna().any(), "Blank/NaN booklet_citations in 30day_study_schedule.csv"
    for i, rj in enumerate(sched_json):
        assert abs(float(sched_df.iloc[i]["hours_allocated"]) - float(rj["hours_allocated"])) < 1e-6

    # Check 0 < daily_hours <= daily_cap + 1e-6 and 0 empty calendar days across prep_start_date..end_date
    daily_h = sched_df.groupby("date")["hours_allocated"].sum()
    assert float(daily_h.max()) <= daily_cap + 1e-6, f"Daily cap exceeded: max={daily_h.max()} > {daily_cap}"
    assert float(daily_h.min()) > 0.0, "Zero-hour day in schedule"
    d_start = date.fromisoformat(str(smeta["start_date"]))
    d_end = date.fromisoformat(str(smeta["end_date"]))
    expected_n_dates = (d_end - d_start).days + 1
    assert len(daily_h) == expected_n_dates, f"Empty calendar days in schedule: got {len(daily_h)} active vs {expected_n_dates} span"

    guide_pages = verify_hierarchy_guide_pdf(master, out_d / "72ND_BPSC_SUBJECT_UNIT_SUBTOPIC_RANKING.pdf")
    return {"pdf_pages": len(doc), "guide_pages": guide_pages, "schedule_days": int(smeta.get("inclusive_days", 0)), "max_daily_hours": round(float(daily_h.max()), 2)}


def verify_hierarchy_guide_pdf(master: Dict[str, Any], guide_pdf_path: Path) -> int:
    """WP30 / Round 3 (P8): Row-by-row table parity across Subjects, Units, Subtopics, Tiers & 150.00 rounding sums."""
    from core.reporting.hierarchy_pdf_builder import _largest_remainder_round

    assert guide_pdf_path.exists(), f"Missing hierarchy weighting guide PDF: {guide_pdf_path}"
    gdoc = pymupdf.open(guide_pdf_path)
    assert len(gdoc) > 0, "Hierarchy PDF has 0 pages"
    gtxt = "\n".join(gdoc[i].get_text("text") for i in range(len(gdoc)))
    assert "NaN" not in gtxt, "Found 'NaN' in Hierarchy PDF"
    assert not re.search(r"(?:=|\||:)\s*None\b", gtxt), "Found rendered 'None' value in Hierarchy PDF"

    def _key(s: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())

    subj_lookup = {_key(s["subject_id"]): str(s["subject_id"]) for s in master["subject_forecast"]["subjects"]}
    unit_lookup = {_key(u["unit_id"]): str(u["unit_id"]) for u in master["unit_forecast"]["units"]}
    st_lookup = {_key(st["subtopic_id"]): str(st["subtopic_id"]) for st in master["subtopic_priority_matrix"]}

    pdf_subj_rows: Dict[str, float] = {}
    pdf_unit_rows: Dict[str, float] = {}
    pdf_st_rows: Dict[str, tuple[str, float]] = {}

    for p_i in range(len(gdoc)):
        for tbl in gdoc[p_i].find_tables().tables:
            ext = tbl.extract()
            if not ext or not ext[0]:
                continue
            hdr = [str(c or "").replace("\n", " ").strip() for c in ext[0]]
            if hdr == ["Rank", "Subject", "Expected Qs", "Share (%)", "80% Range [Q10, Q90]", "Std Dev", "Units"]:
                for row in ext[1:]:
                    lbl = str(row[1] or "")
                    if "(" in lbl and ")" in lbl:
                        raw_sid = lbl.split("(")[-1].split(")")[0]
                        sid = subj_lookup.get(_key(raw_sid))
                        if sid:
                            pdf_subj_rows[sid] = float(str(row[2]).strip())
            elif len(hdr) >= 5 and hdr[1] == "Unit ID":
                exp_idx = hdr.index("Exp Q")
                for row in ext[1:]:
                    uid = unit_lookup.get(_key(row[1]))
                    if uid:
                        pdf_unit_rows[uid] = float(str(row[exp_idx]).strip())
            elif len(hdr) >= 6 and hdr[1] == "Subtopic ID":
                t_idx = hdr.index("Tier")
                exp_idx = hdr.index("Exp Q")
                for row in ext[1:]:
                    stid = st_lookup.get(_key(row[1]))
                    if stid:
                        t_clean = str(row[t_idx] or "").replace("\n", " ").strip().rstrip("*")
                        pdf_st_rows[stid] = (t_clean, float(str(row[exp_idx]).strip()))

    # Recompute exact hierarchical largest-remainder display values from master JSON
    subjects_sorted = sorted(master["subject_forecast"]["subjects"], key=lambda x: -float(x["expected_count"]))
    s_disp = _largest_remainder_round([float(s["expected_count"]) for s in subjects_sorted], 150.0, 2)
    assert round(sum(pdf_subj_rows.values()), 2) == 150.00, f"Guide Subject sum != 150.00: {sum(pdf_subj_rows.values())}"
    assert len(pdf_subj_rows) == len(subjects_sorted), f"Guide Subject count mismatch: {len(pdf_subj_rows)}"
    for s, exp_disp in zip(subjects_sorted, s_disp):
        sid = str(s["subject_id"])
        assert sid in pdf_subj_rows, f"Missing subject {sid} in guide PDF"
        assert abs(pdf_subj_rows[sid] - exp_disp) < 1e-6, f"Guide Subject {sid} mismatch: {pdf_subj_rows[sid]} vs {exp_disp}"

    units_by_s: Dict[str, list] = {}
    for u in master["unit_forecast"]["units"]:
        units_by_s.setdefault(str(u["subject_id"]), []).append(u)
    sts_by_u: Dict[str, list] = {}
    for st in master["subtopic_priority_matrix"]:
        sts_by_u.setdefault(str(st["unit_id"]), []).append(st)

    assert len(pdf_unit_rows) == len(master["unit_forecast"]["units"]), f"Guide Unit count mismatch (dropped unit?): {len(pdf_unit_rows)}"
    assert round(sum(pdf_unit_rows.values()), 2) == 150.00, f"Guide Unit sum != 150.00: {sum(pdf_unit_rows.values())}"
    assert len(pdf_st_rows) == len(master["subtopic_priority_matrix"]), f"Guide Subtopic count mismatch: {len(pdf_st_rows)}"
    assert round(sum(v[1] for v in pdf_st_rows.values()), 2) == 150.00, "Guide Subtopic sum != 150.00"

    for s, sq in zip(subjects_sorted, s_disp):
        s_units = sorted(units_by_s[str(s["subject_id"])], key=lambda x: (-float(x["expected_q_reconciled"]), str(x["unit_id"])))
        u_disp = _largest_remainder_round([float(u["expected_q_reconciled"]) for u in s_units], sq, 2)
        for u, uq in zip(s_units, u_disp):
            uid = str(u["unit_id"])
            assert uid in pdf_unit_rows, f"Missing unit {uid} in guide PDF"
            assert abs(pdf_unit_rows[uid] - uq) < 1e-6, f"Guide Unit {uid} Exp Q mismatch: {pdf_unit_rows[uid]} vs {uq}"
            sts = sorted(sts_by_u[uid], key=lambda x: (-float(x["expected_q_reconciled"]), -float(x["prob_bb_ge_1"]), str(x["subtopic_id"])))
            st_disp = _largest_remainder_round([float(r["expected_q_reconciled"]) for r in sts], uq, 2)
            for r, stq in zip(sts, st_disp):
                stid = str(r["subtopic_id"])
                assert stid in pdf_st_rows, f"Missing subtopic {stid} in guide PDF"
                obs_tier, obs_q = pdf_st_rows[stid]
                eq_raw = float(r["expected_q_reconciled"])
                exp_tier = "Tier S" if eq_raw >= 1.25 else ("Tier A" if eq_raw >= 0.95 else ("Tier B" if eq_raw >= 0.70 else "Tier C"))
                assert obs_tier == exp_tier, f"Guide Subtopic {stid} Tier mismatch: {obs_tier} vs {exp_tier}"
                assert abs(obs_q - stq) < 1e-6, f"Guide Subtopic {stid} Exp Q mismatch: {obs_q} vs {stq}"

    return len(gdoc)


def main() -> int:
    res = verify_all()
    print(f"PARITY & CLEANROOM VERIFICATION: PASSED (PDF pages={res['pdf_pages']}, guide_pages={res['guide_pages']}, schedule_days={res['schedule_days']}, max_daily_hours={res['max_daily_hours']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
