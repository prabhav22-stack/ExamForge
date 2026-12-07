"""
scripts/run_decision_regret_backtest.py
WP28.3: 240h Decision-Regret & Label-Perturbation Stress Backtest.
Evaluates realized net marks on held-out 70th_reexam and 71st papers comparing:
  1. ExamForge Nested-Stack 240h MCKP
  2. CumMean 240h Plan
  3. EWMA_0.75 240h Plan
  4. Subject-Balanced Uniform 240h Plan
  5. EduTeria-Only Historical Benchmark Plan
Also runs deterministic 5% and 15% label-perturbation stress tests (seed=42)
seeded from eduteria_chapter_parity_audit.csv drift rates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.calibration.evaluator import CalibrationEvaluator
from core.forecasting.dirichlet_multinomial import compute_calendar_exam_weights, fit_dirichlet_multinomial
from core.forecasting.gamma_poisson import fit_gamma_poisson_units, reconcile_gamma_poisson_units
from core.portfolio_optimisation.coverage_optimizer import solve_mckp_30day_plan
from core.portfolio_optimisation.progress_optimizer import load_or_init_prep_state, net_yield_per_question
from core.syllabus.registry import CanonicalBPSCRegistry


def _solve_240h_plan_from_mu(
    mu_u: np.ndarray,
    unit_ids: List[str],
    unit_subjects: List[str],
    eta_curr: np.ndarray,
    eta_targ: np.ndarray,
    est_hours: np.ndarray,
    eff_f: tuple = (0.00, 0.30, 0.70, 1.00),
    gain_f: tuple = (0.00, 0.55, 0.85, 1.00),
    budget_hours: float = 240.0,
) -> np.ndarray:
    """Solves deterministic 240h MCKP given a unit mean vector mu_u (used identically across all baselines)."""
    mc_det = np.tile(np.maximum(0.0, mu_u), (10, 1))
    res = solve_mckp_30day_plan(
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        mc_draws=mc_det,
        eta_curr=eta_curr,
        eta_targ=eta_targ,
        est_hours=est_hours,
        budget_hours=budget_hours,
        target_net_marks=88.0,
        effort_fractions=eff_f,
        gain_fractions=gain_f,
        cvar_subsample=10,
    )
    tiers = np.array([u["tier_idx"] for u in res["expected_net_mckp"]["unit_tiers"]], dtype=int)
    gain_arr = np.asarray(gain_f, dtype=float)
    return eta_curr + np.maximum(0.0, eta_targ - eta_curr) * gain_arr[tiers]


def _eduteria_unit_means(
    reg: CanonicalBPSCRegistry,
    prior_cycles: List[str],
    unit_ids: List[str],
    unit_subjects: List[str],
) -> np.ndarray:
    """Builds a pure EduTeria chapter-analysis unit forecast from prior_cycles ONLY (zero leakage)."""
    sections = reg.eduteria_chapter_analysis.get("sections", {}) or {}
    tag_map = reg.eduteria_tag_map.get("chapters", {}) or {}
    u_to_idx = {u: i for i, u in enumerate(unit_ids)}
    mu = np.zeros(len(unit_ids), dtype=float)
    valid_cycs = [c for c in prior_cycles if c != "67th_cancelled"]
    n_cyc = max(1, len(valid_cycs))
    for sec in sections.values():
        for ch in sec.get("chapters", []) or []:
            tag = str(ch.get("tag", ""))
            counts = ch.get("counts", {}) or {}
            avg_q = sum(float(counts.get(c, 0) or 0) for c in valid_cycs) / n_cyc
            if avg_q <= 0:
                continue
            mapped_u = [u for u in (tag_map.get(tag, {}).get("unit_ids") or []) if u in u_to_idx]
            if not mapped_u:
                continue
            share = avg_q / len(mapped_u)
            for u in mapped_u:
                mu[u_to_idx[u]] += share
    ma_idxs = [i for i, s in enumerate(unit_subjects) if s == "MENTAL_ABILITY"]
    if ma_idxs:
        for i in ma_idxs:
            mu[i] = 10.0 / len(ma_idxs)
    tot = float(np.sum(mu))
    return mu * (150.0 / max(1e-9, tot)) if tot > 0 else np.full(len(unit_ids), 150.0 / len(unit_ids))


def main() -> int:
    reg = CanonicalBPSCRegistry(str(REPO_ROOT / "data" / "registry"))
    cls_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")
    with open(REPO_ROOT / "config" / "engine_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    with open(REPO_ROOT / "config" / "bpsc_cycle_rules.yaml", "r", encoding="utf-8") as f:
        rules = yaml.safe_load(f) or {}

    rcfg_pm = cfg.get("realistic_prep_mode", {})
    mckp_cfg = rcfg_pm.get("mckp_tiers", {})
    eff_f = tuple(mckp_cfg.get("effort_fractions", [0.00, 0.30, 0.70, 1.00]))
    gain_f = tuple(mckp_cfg.get("gain_fractions", [0.00, 0.55, 0.85, 1.00]))
    neg_pen = float(cfg["target_exam"].get("negative_marking_penalty", 1.0 / 3.0))

    sids = [s["subject_id"] for s in reg.get_subjects()]
    uids = [u["unit_id"] for u in reg.get_units()]
    usub = [u["subject_id"] for u in reg.get_units()]
    U = len(uids)

    unit_st_counts = {u["unit_id"]: len(reg.get_subtopics(u["unit_id"])) for u in reg.get_units()}
    prep_df = load_or_init_prep_state(REPO_ROOT / "data" / "personal" / "prep_state.csv", reg.get_units(), unit_st_counts, rcfg_pm)
    ps_idx = prep_df.set_index("unit_id")
    eta_curr = np.array([net_yield_per_question(float(ps_idx.loc[u, "current_attempt_rate"]), float(ps_idx.loc[u, "current_cond_accuracy"]), neg_pen) for u in uids])
    eta_targ = np.array([net_yield_per_question(float(ps_idx.loc[u, "target_attempt_rate"]), float(ps_idx.loc[u, "target_cond_accuracy"]), neg_pen) for u in uids])
    est_hrs = np.array([float(ps_idx.loc[u, "est_hours_to_target"]) for u in uids])

    active = cls_df[~cls_df["is_deleted"].astype(bool)].copy()
    ordered_cycles = [c for c in rules.get("cycles", {}) if c in set(active["exam_cycle"])]
    dates = [rules["cycles"][c]["exam_date"] for c in ordered_cycles]
    cg = [rules["cycles"][c]["cycle_group"] for c in ordered_cycles]
    cw = np.array([0.5 if rules["cycles"].get(c, {}).get("cycle_weight", 1.0) < 1.0 else 1.0 for c in ordered_cycles])

    U_mat = np.zeros((len(ordered_cycles), U))
    S_mat = np.zeros((len(ordered_cycles), len(sids)))
    act_tot = np.zeros(len(ordered_cycles))
    for ei, cyc in enumerate(ordered_cycles):
        sub = active[active["exam_cycle"] == cyc]
        act_tot[ei] = len(sub)
        uvc, svc = sub["unit_id"].value_counts(), sub["subject_id"].value_counts()
        for j, u in enumerate(uids): U_mat[ei, j] = uvc.get(u, 0)
        for k, s in enumerate(sids): S_mat[ei, k] = svc.get(s, 0)

    eval_targets = ["70th_reexam", "71st"]
    methods = ["Engine_NestedStack", "CumMean", "EWMA_0.75", "SubjectBalanced_Uniform", "EduTeria_Only"]
    by_target: Dict[str, Dict[str, Any]] = {}

    for t_cyc in eval_targets:
        t_idx = ordered_cycles.index(t_cyc)
        tr_idx = [i for i in range(t_idx) if cg[i] != cg[t_idx]]
        Q_tr, S_tr, N_tr = U_mat[tr_idx], S_mat[tr_idx], act_tot[tr_idx]
        y_real = U_mat[t_idx]
        tau_te = act_tot[t_idx] / 150.0
        U_norm_tr = Q_tr * (150.0 / N_tr[:, None]) * tau_te
        cw_tr = cw[tr_idx] / cw[tr_idx].sum()
        w_ew = compute_calendar_exam_weights(len(tr_idx), decay=0.75, cycle_weights=cw[tr_idx], cycle_groups=[cg[i] for i in tr_idx])
        w_ew /= w_ew.sum()

        # Nested-Stack / HL=3.0y Engine mean
        w_eng = compute_calendar_exam_weights(len(tr_idx), exam_dates=[dates[i] for i in tr_idx], target_exam_date=dates[t_idx], cycle_weights=cw[tr_idx], half_life_years=3.0, cycle_groups=[cg[i] for i in tr_idx])
        dm = fit_dirichlet_multinomial(S_tr, sids, exam_weights=w_eng)
        gp = reconcile_gamma_poisson_units(fit_gamma_poisson_units(Q_tr, N_tr, uids, usub, exam_weights=w_eng), {s["subject_id"]: s["expected_count"] for s in dm["subjects"]})
        mu_eng = np.array([u["expected_q_reconciled"] for u in gp["units"]]) * tau_te

        # Oracle full-knowledge benchmark on realized y_real
        eta_oracle = _solve_240h_plan_from_mu(y_real, uids, usub, eta_curr, eta_targ, est_hrs, eff_f, gain_f)
        oracle_net = float(y_real @ eta_oracle)

        mu_map = {
            "Engine_NestedStack": mu_eng,
            "CumMean": np.sum(cw_tr[:, None] * U_norm_tr, axis=0),
            "EWMA_0.75": np.sum(w_ew[:, None] * U_norm_tr, axis=0),
            "SubjectBalanced_Uniform": np.full(U, act_tot[t_idx] / U),
            "EduTeria_Only": _eduteria_unit_means(reg, [ordered_cycles[i] for i in tr_idx], uids, usub) * tau_te,
        }

        t_res = {"oracle_net_marks": round(oracle_net, 2), "models": {}}
        for mname in methods:
            eta_p = _solve_240h_plan_from_mu(mu_map[mname], uids, usub, eta_curr, eta_targ, est_hrs, eff_f, gain_f)
            realized = float(y_real @ eta_p)
            t_res["models"][mname] = {
                "realized_net_marks": round(realized, 2),
                "oracle_regret_marks": round(oracle_net - realized, 2),
                "top15_captured_qs": round(float(np.sum(y_real[np.argsort(-mu_map[mname], kind="mergesort")[:15]])), 1),
            }
        by_target[t_cyc] = t_res

    # Label-Perturbation Sensitivity (5% & 15%, seed=42) on 71st fold
    rng = np.random.default_rng(42)
    t_71 = ordered_cycles.index("71st")
    tr_71 = [i for i in range(t_71) if cg[i] != cg[t_71]]
    active_tr = active[active["exam_cycle"].isin([ordered_cycles[i] for i in tr_71])].copy()
    w_71 = compute_calendar_exam_weights(len(tr_71), exam_dates=[dates[i] for i in tr_71], target_exam_date=dates[t_71], cycle_weights=cw[tr_71], half_life_years=3.0, cycle_groups=[cg[i] for i in tr_71])

    def _fit_from_df(df_sub: pd.DataFrame) -> np.ndarray:
        Qm = np.zeros((len(tr_71), U))
        Sm = np.zeros((len(tr_71), len(sids)))
        Nm = np.zeros(len(tr_71))
        for ei, idx_c in enumerate(tr_71):
            cyc = ordered_cycles[idx_c]
            s_df = df_sub[df_sub["exam_cycle"] == cyc]
            Nm[ei] = len(s_df)
            uvc, svc = s_df["unit_id"].value_counts(), s_df["subject_id"].value_counts()
            for j, u in enumerate(uids): Qm[ei, j] = uvc.get(u, 0)
            for k, s in enumerate(sids): Sm[ei, k] = svc.get(s, 0)
        dm_x = fit_dirichlet_multinomial(Sm, sids, exam_weights=w_71)
        gp_x = reconcile_gamma_poisson_units(fit_gamma_poisson_units(Qm, Nm, uids, usub, exam_weights=w_71), {s["subject_id"]: s["expected_count"] for s in dm_x["subjects"]})
        return np.array([u["expected_q_reconciled"] for u in gp_x["units"]]) * (act_tot[t_71] / 150.0)

    mu_clean = _fit_from_df(active_tr)
    net_clean = by_target["71st"]["models"]["Engine_NestedStack"]["realized_net_marks"]
    subj_to_units = {}
    for u in reg.get_units():
        subj_to_units.setdefault(u["subject_id"], []).append(u["unit_id"])

    pert_res: Dict[str, Any] = {}
    for p_rate in [0.05, 0.15]:
        df_p = active_tr.copy()
        mask = rng.random(len(df_p)) < p_rate
        for row_i in np.where(mask)[0]:
            if rng.random() < 0.5:
                nu = uids[int(rng.integers(0, U))]
                ns = reg.units_by_id[nu]["subject_id"]
                df_p.iat[row_i, df_p.columns.get_loc("unit_id")] = nu
                df_p.iat[row_i, df_p.columns.get_loc("subject_id")] = ns
            else:
                rs = df_p.iloc[row_i]["subject_id"]
                cands = subj_to_units.get(rs, uids)
                df_p.iat[row_i, df_p.columns.get_loc("unit_id")] = cands[int(rng.integers(0, len(cands)))]
        mu_p = _fit_from_df(df_p)
        eta_p = _solve_240h_plan_from_mu(mu_p, uids, usub, eta_curr, eta_targ, est_hrs, eff_f, gain_f)
        net_p = float(U_mat[t_71] @ eta_p)
        pert_res[f"flip_{int(p_rate*100)}pct"] = {
            "n_flipped_questions": int(mask.sum()),
            "unit_l1_forecast_shift": round(float(np.sum(np.abs(mu_p - mu_clean))), 3),
            "realized_71st_net_marks": round(net_p, 2),
            "net_regret_vs_unperturbed": round(net_clean - net_p, 2),
        }

    out = {"decision_regret_by_paper": by_target, "label_perturbation_stress": pert_res}
    out_path = REPO_ROOT / "data" / "processed" / "decision_regret_backtest.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
