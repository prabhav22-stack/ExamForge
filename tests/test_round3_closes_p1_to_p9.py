"""
tests/test_round3_closes_p1_to_p9.py
Round 3: Tests proving P1-P9 fixes, P8 full mutation matrix across both JSON & Guide PDF,
and P9 survey-weighted partial/full scoring.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pymupdf
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_master() -> dict:
    return json.loads((REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))


def _load_r3() -> dict:
    return json.loads((REPO_ROOT / "data" / "processed" / "round3_audit_report.json").read_text(encoding="utf-8"))


def test_p1_canonical_ess_and_independent_numpy_match():
    from core.forecasting.dirichlet_multinomial import compute_cycle_group_kish_ess

    master = _load_master()
    wp25 = master["wp25_stage3_hardening"]
    w = wp25["winner_weights"]
    # Cycle groups in chronological order for 8 papers: 66, 67, 67, 68, 69, 70, 70, 71
    grps = ["66", "67", "67", "68", "69", "70", "70", "71"]
    ess_recomp = compute_cycle_group_kish_ess(w, grps)
    assert abs(sum(w) - ess_recomp) < 1e-4
    assert abs(ess_recomp - float(wp25["n_eff_kish_decayed"])) < 1e-4

    r3 = _load_r3()
    p1 = r3["p1_independent_reimpl"]
    assert p1["max_weight_diff"] < 1e-6
    assert p1["ess_diff"] < 1e-6
    assert p1["max_subject_diff"] < 1e-6
    assert p1["max_unit_S_u_diff"] < 1e-6
    assert p1["max_E_eff_diff"] < 1e-6
    assert p1["max_unit_gp_diff"] < 1e-6
    assert p1["max_unit_bb_diff"] < 1e-6


def test_p2_p3_exact_base_parity_and_classes():
    r3 = _load_r3()
    assert r3["p2_base_parity"]["max_unit_diff"] < 1e-9
    assert r3["p2_base_parity"]["max_subtopic_diff"] < 1e-9
    units = r3["p3_unit_classifications"]
    assert len(units) == 43
    classes = {u["reliability_class"] for u in units}
    assert classes.issubset({"INFORMATIVE-ROBUST", "PRIOR-DRIVEN", "FRAGILE"})


def test_p6_p7_exploratory_json_and_guide_buckets_labels():
    master = _load_master()
    for r in master["subtopic_priority_matrix"]:
        assert r.get("prob_bb_ge_1_exploratory") is True
        assert r.get("prob_bb_bucket") in {"Likely", "Possible", "Unlikely"}

    guide = REPO_ROOT / "outputs" / "72ND_BPSC_SUBJECT_UNIT_SUBTOPIC_RANKING.pdf"
    doc = pymupdf.open(guide)
    txt = "\n".join(doc[i].get_text("text") for i in range(len(doc)))
    assert "Prior-driven, no data" in txt
    assert "Likely" in txt or "Possible" in txt or "Unlikely" in txt
    assert "Calibration Warning" in txt or "Calibration & Precision Notes" in txt


def _tamper_pdf_first_match(src_pdf: Path, dst_pdf: Path, old_str: str, new_str: str, start_page: int = 1) -> bool:
    doc = pymupdf.open(src_pdf)
    changed = False
    for page in doc[start_page:]:
        rects = page.search_for(old_str)
        if rects:
            r = rects[0]
            page.add_redact_annot(r, text=new_str, fontsize=7.0, fill=(1, 1, 1), text_color=(0, 0, 0))
            page.apply_redactions()
            changed = True
            break
    doc.save(dst_pdf)
    return changed


def test_p8_full_mutation_matrix_caught(tmp_path: Path):
    from scripts.verify_parity import verify_all, verify_hierarchy_guide_pdf

    master = _load_master()
    guide_src = REPO_ROOT / "outputs" / "72ND_BPSC_SUBJECT_UNIT_SUBTOPIC_RANKING.pdf"

    # Mutation 1: change one subtopic Exp Q value in guide PDF only -> CAUGHT
    from core.reporting.hierarchy_pdf_builder import _largest_remainder_round
    first_s = sorted(master["subject_forecast"]["subjects"], key=lambda x: -float(x["expected_count"]))[0]
    s_disp = _largest_remainder_round([float(s["expected_count"]) for s in sorted(master["subject_forecast"]["subjects"], key=lambda x: -float(x["expected_count"]))], 150.0, 2)[0]
    u0 = sorted([u for u in master["unit_forecast"]["units"] if u["subject_id"] == first_s["subject_id"]], key=lambda x: (-float(x["expected_q_reconciled"]), str(x["unit_id"])))[0]
    u_disp = _largest_remainder_round([float(u["expected_q_reconciled"]) for u in sorted([u for u in master["unit_forecast"]["units"] if u["subject_id"] == first_s["subject_id"]], key=lambda x: (-float(x["expected_q_reconciled"]), str(x["unit_id"])))], s_disp, 2)[0]
    sts0 = sorted([st for st in master["subtopic_priority_matrix"] if st["unit_id"] == u0["unit_id"]], key=lambda x: (-float(x["expected_q_reconciled"]), -float(x["prob_bb_ge_1"]), str(x["subtopic_id"])))
    st0_disp = _largest_remainder_round([float(r["expected_q_reconciled"]) for r in sts0], u_disp, 2)[0]
    bad_pdf_q = tmp_path / "mutated_q.pdf"
    assert _tamper_pdf_first_match(guide_src, bad_pdf_q, f"{st0_disp:.2f}", f"{st0_disp + 0.50:.2f}")
    with pytest.raises(AssertionError):
        verify_hierarchy_guide_pdf(master, bad_pdf_q)

    # Mutation 2: break parent=sum(children) by +0.10 in JSON -> CAUGHT
    proc_tmp = tmp_path / "processed"
    shutil.copytree(REPO_ROOT / "data" / "processed", proc_tmp)
    m_mut = json.loads((proc_tmp / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    m_mut["subtopic_priority_matrix"][0]["expected_q_reconciled"] += 0.10
    (proc_tmp / "72ND_BPSC_FORECAST_MASTER.json").write_text(json.dumps(m_mut), encoding="utf-8")
    with pytest.raises(AssertionError, match="Subtopic-to-unit conservation violated"):
        verify_all(root_dir=REPO_ROOT, outputs_dir=REPO_ROOT / "outputs", proc_dir=proc_tmp)

    # Mutation 3: change a Tier label in guide PDF -> CAUGHT
    bad_pdf_tier = tmp_path / "mutated_tier.pdf"
    assert _tamper_pdf_first_match(guide_src, bad_pdf_tier, "Tier S", "Tier C")
    with pytest.raises(AssertionError):
        verify_hierarchy_guide_pdf(master, bad_pdf_tier)

    # Mutation 4: drop a unit from JSON -> CAUGHT
    proc_drop = tmp_path / "processed_drop"
    shutil.copytree(REPO_ROOT / "data" / "processed", proc_drop)
    m_drop = json.loads((proc_drop / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    m_drop["unit_forecast"]["units"] = m_drop["unit_forecast"]["units"][:-1]
    (proc_drop / "72ND_BPSC_FORECAST_MASTER.json").write_text(json.dumps(m_drop), encoding="utf-8")
    with pytest.raises(AssertionError):
        verify_all(root_dir=REPO_ROOT, outputs_dir=REPO_ROOT / "outputs", proc_dir=proc_drop)


def test_p9_partial_and_full_ground_truth_scoring(tmp_path: Path):
    from scripts.score_ground_truth_sample import score_ground_truth

    gt_src = REPO_ROOT / "outputs" / "round2_label_ground_truth_sample_120.csv"
    df = pd.read_csv(gt_src, dtype=str).fillna("")
    assert {"inclusion_prob", "sampling_weight", "stratum"}.issubset(set(df.columns))
    assert len(df) == 120

    # Partial 40-row simulated human labels vs full 120-row labels -> partial CI must be wider
    df_full = df.copy()
    df_full["human_label"] = df_full["engine_unit"]
    df_full.loc[:9, "human_label"] = "OTHER_UNIT"
    p_full_csv = tmp_path / "full.csv"
    df_full.to_csv(p_full_csv, index=False)
    res_full = score_ground_truth(p_full_csv, tmp_path / "full.json")

    df_part = df.copy()
    df_part.loc[:39, "human_label"] = df_full.loc[:39, "human_label"]
    p_part_csv = tmp_path / "part.csv"
    df_part.to_csv(p_part_csv, index=False)
    res_part = score_ground_truth(p_part_csv, tmp_path / "part.json")

    w_full = res_full["wilson_95_ci"][1] - res_full["wilson_95_ci"][0]
    w_part = res_part["wilson_95_ci"][1] - res_part["wilson_95_ci"][0]
    assert res_part["is_partial"] is True
    assert res_part["n_labelled"] == 40
    assert w_part > w_full


def test_p4_p5_p6_audit_invariants(tmp_path: Path):
    from scripts.rerun_sensitivity_measured_noise import run_measured_noise_sweep
    from scripts.score_ground_truth_sample import score_ground_truth

    r3 = _load_r3()
    p4 = r3["p4_null_decomposition"]
    assert abs(p4["shuffle_all_labels"]["rho_mean"]) < 0.05

    p5 = r3["p5_synthetic_calibration"]
    cov_a = p5["scenarios_fresh_500"]["(a)_stationary_DM"]["calibrated_80pct_cov"]
    assert 0.75 <= cov_a <= 0.85, f"Calibrated (a) coverage out of [0.75, 0.85]: {cov_a}"

    p6 = r3["p6_brier_skill_score"]
    assert len(p6["units"]["reliability_5bins"]) > 0
    assert len(p6["subtopics"]["reliability_5bins"]) > 0

    # Test P9.2 measured-noise rerun script using simulated measured error JSON
    gt_src = REPO_ROOT / "outputs" / "round2_label_ground_truth_sample_120.csv"
    df_sim = pd.read_csv(gt_src, dtype=str).fillna("")
    df_sim["human_label"] = df_sim["engine_unit"]
    df_sim.loc[:5, "human_label"] = "HIS_MEDIEVAL"
    sim_csv = tmp_path / "sim_gt.csv"
    sim_json = tmp_path / "measured.json"
    df_sim.to_csv(sim_csv, index=False)
    score_ground_truth(sim_csv, sim_json)
    m_res = run_measured_noise_sweep(sim_json, n_seeds=2)
    assert m_res["n_seeds"] == 2
    assert m_res["measured_error_rate"] > 0.0
