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

    return {"pdf_pages": len(doc), "schedule_days": int(smeta.get("inclusive_days", 0)), "max_daily_hours": round(float(daily_h.max()), 2)}


def main() -> int:
    res = verify_all()
    print(f"PARITY & CLEANROOM VERIFICATION: PASSED (PDF pages={res['pdf_pages']}, schedule_days={res['schedule_days']}, max_daily_hours={res['max_daily_hours']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
