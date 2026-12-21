"""
core/forecasting/master_forecaster.py
Orchestrates the entire 100% Zero-LLM Probabilistic Forecasting, Regime-Shift Audit,
Concept Mining, Walk-Forward Model Selection (M01-M08), and Assumption-Free
Score-Maximization Frontier Optimizer -> data/processed/72ND_BPSC_FORECAST_MASTER.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core.booklets.coverage_auditor import audit_booklet_blind_spots, compute_booklet_page_map_and_roi
from core.booklets.lexicon_miner import mine_lexicon_candidates
from core.booklets.pyq_reconciler import reconcile_pyq_anchors
from core.calibration.evaluator import CalibrationEvaluator
from core.classification.eduteria_verifier import verify_eduteria_chapter_parity
from core.forecasting.beta_binomial import fit_beta_binomial_binary
from core.forecasting.concept_miner import compute_repeatability_stats, mine_unit_repeat_clusters
from core.forecasting.dirichlet_multinomial import (
    compute_calendar_exam_weights,
    compute_cycle_group_kish_ess,
    fit_dirichlet_multinomial,
    forecast_orthogonal_bihar_footprint,
)
from core.forecasting.gamma_poisson import fit_gamma_poisson_units, reconcile_gamma_poisson_units, reconcile_subtopics_to_units
from core.forecasting.regime_and_trends import (
    compute_fdr_trends,
    compute_unit_substitution_pairs,
    permutation_regime_shift_test,
)
from core.portfolio_optimisation.coverage_optimizer import (
    optimize_unconstrained_frontiers,
    run_walk_forward_portfolio_backtest,
)
from core.portfolio_optimisation.progress_optimizer import load_or_init_prep_state
from core.preparation.ca_window import compute_empirical_ca_window
from core.preparation.unit_briefs import build_unit_intelligence_briefs
from core.syllabus.registry import CanonicalBPSCRegistry


def _load_stage1_health_summary(audit_path: Path) -> Dict[str, Any]:
    if not audit_path.exists():
        return {"status": "NOT_RUN"}
    try:
        data = json.loads(audit_path.read_text(encoding="utf-8"))
        return {
            "schema_contracts": {k: v.get("status") for k, v in (data.get("schema_contracts") or {}).items()},
            "pyq_status": (data.get("pyq_corpus_audit") or {}).get("status"),
            "total_papers": (data.get("pyq_corpus_audit") or {}).get("total_papers"),
            "hindi_sanity_summary": data.get("hindi_sanity_summary", {}),
            "corrupted_hindi_font_pdfs": [
                f["pdf_name"] for f in data.get("pyq_font_audits", []) if f.get("has_corrupted_hindi_fonts")
            ],
            "ocr_repairs_applied_count": data.get("ocr_repairs_applied_count", 0),
            "booklet_100pct_page_accounting": all(
                bool(b.get("exact_100pct", False)) for b in data.get("booklet_page_accounting", [])
            ) if data.get("booklet_page_accounting") else False,
            "zero_leakage_gate": (data.get("zero_leakage_gate") or {}).get("status"),
        }
    except Exception:
        return {"status": "ERROR"}


def run_master_forecast(
    classified_df: pd.DataFrame,
    registry: CanonicalBPSCRegistry,
    config: Dict[str, Any],
    cycle_rules: Dict[str, Any],
    out_json_path: Optional[Path] = None,
    fast_stage3_only: bool = False,
) -> Dict[str, Any]:
    target_cfg = config.get("target_exam", {})
    repro_cfg = config.get("reproducibility", {})
    fc_cfg = config.get("forecasting", {})
    opt_cfg = config.get("optimizer", {})

    seed = int(repro_cfg.get("rng_seed", 42))
    n_draws = int(repro_cfg.get("monte_carlo_draws", 25000))
    cvar_sub = int(repro_cfg.get("cvar_subsample_draws", 1000))
    cvar_alpha = float(repro_cfg.get("cvar_alpha", 0.10))
    target_date = str(target_cfg.get("exam_date", "2027-01-17"))
    total_q = int(target_cfg.get("total_questions", 150))

    active = classified_df[~classified_df["is_deleted"].astype(bool)].copy()
    ordered_meta = active[["exam_cycle", "exam_date"]].drop_duplicates().sort_values("exam_date")
    exam_cycles = ordered_meta["exam_cycle"].astype(str).tolist()
    exam_dates = ordered_meta["exam_date"].astype(str).tolist()
    E = len(exam_cycles)
    if E < 3:
        raise ValueError(f"Need at least 3 historical exams for chronological forecasting; got {E}")

    # Dynamic registry extraction (ZERO hardcoded subject or unit counts!)
    subjects = registry.get_subjects(include_ca=True)
    subject_ids = [s["subject_id"] for s in subjects]
    subject_names = {s["subject_id"]: s["subject_name"] for s in subjects}
    ca_subject_ids = registry.get_ca_subject_ids()

    units = registry.get_units(include_ca=True)
    unit_ids = [u["unit_id"] for u in units]
    unit_subjects = [u["subject_id"] for u in units]
    unit_names = {u["unit_id"]: u["unit_name"] for u in units}

    subtopics = registry.get_subtopics()
    subtopic_ids = [st["subtopic_id"] for st in subtopics]
    subtopic_subjects = [st["subject_id"] for st in subtopics]
    subtopic_names = {st["subtopic_id"]: st["subtopic_name"] for st in subtopics}
    unit_subtopic_counts: Dict[str, int] = {}
    for st in subtopics:
        unit_subtopic_counts[st["unit_id"]] = unit_subtopic_counts.get(st["unit_id"], 0) + 1

    # Build chronological count matrices (E x K), (E x U), (E x V)
    active_totals = np.array([int((active["exam_cycle"] == cyc).sum()) for cyc in exam_cycles], dtype=float)

    S_mat = np.zeros((E, len(subject_ids)), dtype=float)
    U_mat = np.zeros((E, len(unit_ids)), dtype=float)
    V_mat = np.zeros((E, len(subtopic_ids)), dtype=float)
    bihar_counts = np.zeros(E, dtype=float)

    arch_list = sorted(active["structural_archetype"].dropna().unique().tolist())
    A_mat = np.zeros((E, len(arch_list)), dtype=float)

    for e_idx, cyc in enumerate(exam_cycles):
        sub_e = active[active["exam_cycle"] == cyc]
        s_vc = sub_e["subject_id"].value_counts().to_dict()
        u_vc = sub_e["unit_id"].value_counts().to_dict()
        v_vc = sub_e["subtopic_id"].value_counts().to_dict()
        a_vc = sub_e["structural_archetype"].value_counts().to_dict()

        for j, sid in enumerate(subject_ids):
            S_mat[e_idx, j] = float(s_vc.get(sid, 0))
        for j, uid in enumerate(unit_ids):
            U_mat[e_idx, j] = float(u_vc.get(uid, 0))
        for j, stid in enumerate(subtopic_ids):
            V_mat[e_idx, j] = float(v_vc.get(stid, 0))
        for j, aname in enumerate(arch_list):
            A_mat[e_idx, j] = float(a_vc.get(aname, 0))
        bihar_counts[e_idx] = float(sub_e["is_bihar_context"].astype(bool).sum())

    # Pre-68th vs Post-68th era mask (68th exam_date = 2023-02-12 introduced negative marking)
    is_post_68_mask = np.array([ed >= "2023-02-12" for ed in exam_dates], dtype=bool)
    cycles_meta = cycle_rules.get("cycles", {})
    cycle_groups = [str(cycles_meta.get(cyc, {}).get("cycle_group", cyc)) for cyc in exam_cycles]
    paired_reexam_weight = float(fc_cfg.get("paired_reexam_weight", 0.5))
    grp_counts = {g: cycle_groups.count(g) for g in set(cycle_groups)}
    cycle_weights = np.array(
        [
            paired_reexam_weight if grp_counts.get(grp, 1) > 1 else float(cycles_meta.get(cyc, {}).get("cycle_weight", 1.0))
            for cyc, grp in zip(exam_cycles, cycle_groups)
        ],
        dtype=float,
    )

    # WP4 Conservation Guard: dual BUDGET_SURVEY_DATA items occupy strictly 1.0 slot in S_mat & U_mat
    assert np.allclose(np.sum(S_mat, axis=1), active_totals), "Subject slot conservation violated!"
    assert np.allclose(np.sum(U_mat, axis=1), active_totals), "Unit slot conservation violated!"

    # 1. Walk-Forward Ablation (M01-M09) strictly zero-leakage & zero paired-cycle leakage
    gp_cfg = config.get("gamma_poisson", {})
    prior_df = float(gp_cfg.get("prior_df", 5.0))
    b0_unit_bounds = tuple(float(x) for x in gp_cfg.get("b0_unit_bounds", [0.5, 4.0]))
    b0_subtopic_bounds = tuple(float(x) for x in gp_cfg.get("b0_subtopic_bounds", [0.3, 2.5]))

    min_tr = int(fc_cfg.get("min_training_folds", 2))
    hurdle_thresh = float(fc_cfg.get("hurdle_zero_excess_threshold", 0.15))
    hl_grid = [float(x) for x in fc_cfg.get("half_life_grid", [2.0, 3.0, 4.5, 6.0])]
    stacking_l2 = float(fc_cfg.get("stacking_l2_lambda", 0.05))
    min_delta_mean = float(fc_cfg.get("regime_min_delta_mean", 0.75))
    t_pipe0 = time.perf_counter()
    print("[STEP 1/8] Walk-Forward Ablation & Calendar Decay Selection ...", flush=True)
    ablation = CalibrationEvaluator.run_walk_forward_ablation(
        unit_counts_matrix=U_mat,
        active_totals=active_totals,
        exam_cycles=exam_cycles,
        is_post_68_mask=is_post_68_mask,
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        min_training_folds=min_tr,
        hurdle_excess_threshold=hurdle_thresh,
        exam_dates=exam_dates,
        cycle_weights=cycle_weights,
        half_life_grid=hl_grid,
        post_68_regime_multiplier=1.5,
        cycle_groups=cycle_groups,
        b0_bounds=b0_unit_bounds,
        stacking_l2_lambda=stacking_l2,
    )
    winner_decay = float(ablation["winner_decay"])
    winner_half_life = ablation.get("winner_half_life_years")
    winner_p68_mult = float(ablation.get("winner_post68_multiplier", 1.0))
    winner_hurdle = bool(ablation["winner_use_hurdle"])

    # WP25.2: Compute convex Bayesian stacked exam weights across M01..M08
    st_w = ablation.get("stacking_weights") or {}
    if st_w and sum(float(v) for v in st_w.values()) > 0:
        ab_by_id = {r["id"]: r for r in ablation.get("ablation_table", []) if "id" in r}
        winner_weights = np.zeros(E, dtype=float)
        for mid, wm in st_w.items():
            w_val = float(wm)
            if w_val <= 0 or mid not in ab_by_id:
                continue
            sp = ab_by_id[mid]
            w_m = compute_calendar_exam_weights(
                n_exams=E,
                decay=float(sp.get("decay", 1.0)),
                exam_dates=exam_dates,
                target_exam_date=target_date,
                cycle_weights=cycle_weights,
                half_life_years=sp.get("half_life"),
                is_post_68_mask=is_post_68_mask,
                post_68_regime_multiplier=float(sp.get("regime_mult", 1.0)),
                cycle_groups=cycle_groups,
            )
            winner_weights += w_val * w_m
        if float(np.sum(winner_weights)) <= 0:
            winner_weights = compute_calendar_exam_weights(
                n_exams=E, decay=winner_decay, exam_dates=exam_dates, target_exam_date=target_date,
                cycle_weights=cycle_weights, half_life_years=winner_half_life,
                is_post_68_mask=is_post_68_mask, post_68_regime_multiplier=winner_p68_mult, cycle_groups=cycle_groups,
            )
    else:
        winner_weights = compute_calendar_exam_weights(
            n_exams=E,
            decay=winner_decay,
            exam_dates=exam_dates,
            target_exam_date=target_date,
            cycle_weights=cycle_weights,
            half_life_years=winner_half_life,
            is_post_68_mask=is_post_68_mask,
            post_68_regime_multiplier=winner_p68_mult,
            cycle_groups=cycle_groups,
        )

    # Canonical Cycle-Group Kish ESS rescaling so sum(winner_weights) == compute_cycle_group_kish_ess(...) everywhere
    _kish_decayed = compute_cycle_group_kish_ess(winner_weights, cycle_groups)
    winner_weights = winner_weights * (_kish_decayed / max(1e-12, float(np.sum(winner_weights))))

    # 2. Level 1: Anchored + Constrained 150-Q Dirichlet-Multinomial Subject Allocation
    l1_cfg = config.get("level1_allocation", {})
    print(f"[STEP 2/8] Level 1-3 Hierarchical Forecasting (elapsed {time.perf_counter()-t_pipe0:.1f}s) ...", flush=True)
    dm_fit = fit_dirichlet_multinomial(
        counts_matrix=S_mat,
        subject_ids=subject_ids,
        decay=winner_decay,
        total_questions=total_q,
        exam_weights=winner_weights,
        low_variance_anchor_auto_detect=bool(l1_cfg.get("low_variance_anchor_auto_detect", True)),
        anchor_sd_threshold=float(l1_cfg.get("anchor_sd_threshold", 0.75)),
        explicit_anchored_subjects=list(l1_cfg.get("explicit_anchored_subjects", [])),
    )
    bihar_footprint = forecast_orthogonal_bihar_footprint(
        bihar_counts=bihar_counts,
        active_totals=active_totals,
        decay=winner_decay,
        total_questions=total_q,
        exam_weights=winner_weights,
    )

    # 3. Level 2/3: Empirical Bayes Beta-Binomial (Units & Subtopics) & Gamma-Poisson -> NegBin/Hurdle
    div_thresh = float(fc_cfg.get("prob_divergence_flag_threshold", 0.12))
    gp_raw = fit_gamma_poisson_units(
        unit_counts_matrix=U_mat,
        active_totals=active_totals,
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        decay=winner_decay,
        total_questions=total_q,
        hurdle_excess_threshold=hurdle_thresh,
        use_hurdle_where_flagged=False,
        exam_weights=winner_weights,
        b0_bounds=b0_unit_bounds,
        prior_df=prior_df,
        cycle_groups=cycle_groups,
        post68_mask=is_post_68_mask,
        cycle_weights=cycle_weights,
    )
    nb_prob_map = {u["unit_id"]: u["prob_nb_ge_1"] for u in gp_raw["units"]}

    bb_units_fit = fit_beta_binomial_binary(
        counts_matrix=U_mat,
        item_ids=unit_ids,
        item_subjects=unit_subjects,
        active_totals=active_totals,
        decay=winner_decay,
        total_questions=total_q,
        nb_probs=nb_prob_map,
        divergence_threshold=div_thresh,
        exam_weights=winner_weights,
    )
    bb_unit_map = {x["item_id"]: x["prob_bb_ge_1"] for x in bb_units_fit["items"]}

    gp_final = fit_gamma_poisson_units(
        unit_counts_matrix=U_mat,
        active_totals=active_totals,
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        decay=winner_decay,
        total_questions=total_q,
        hurdle_excess_threshold=hurdle_thresh,
        bb_appearance_probs=bb_unit_map,
        use_hurdle_where_flagged=winner_hurdle,
        exam_weights=winner_weights,
        b0_bounds=b0_unit_bounds,
        prior_df=prior_df,
        cycle_groups=cycle_groups,
        post68_mask=is_post_68_mask,
        cycle_weights=cycle_weights,
    )

    # 3b. Consistent Subject-to-Unit NB Reconciliation: NB(r_u, p_rec_u).mean() == expected_q_reconciled
    subj_exp_map = {s["subject_id"]: float(s["expected_count"]) for s in dm_fit["subjects"]}
    reconcile_gamma_poisson_units(gp_final, subj_exp_map)

    bb_subtopics_fit = fit_beta_binomial_binary(
        counts_matrix=V_mat,
        item_ids=subtopic_ids,
        item_subjects=subtopic_subjects,
        active_totals=active_totals,
        decay=winner_decay,
        total_questions=total_q,
        exam_weights=winner_weights,
    )
    bb_st_map = {x["item_id"]: x["prob_bb_ge_1"] for x in bb_subtopics_fit["items"]}
    gp_subtopics = fit_gamma_poisson_units(
        unit_counts_matrix=V_mat,
        active_totals=active_totals,
        unit_ids=subtopic_ids,
        unit_subjects=subtopic_subjects,
        decay=winner_decay,
        total_questions=total_q,
        hurdle_excess_threshold=hurdle_thresh,
        bb_appearance_probs=bb_st_map,
        use_hurdle_where_flagged=False,
        exam_weights=winner_weights,
        b0_bounds=b0_subtopic_bounds,
        prior_df=prior_df,
        cycle_groups=cycle_groups,
        post68_mask=is_post_68_mask,
        cycle_weights=cycle_weights,
    )
    st_parent_unit = {st["subtopic_id"]: st["unit_id"] for st in subtopics}
    unit_exp_map = {u["unit_id"]: float(u["expected_q_reconciled"]) for u in gp_final["units"]}
    reconcile_subtopics_to_units(gp_subtopics, unit_exp_map, st_parent_unit)

    if fast_stage3_only:
        return {
            "dm_fit": dm_fit,
            "gp_final": gp_final,
            "gp_subtopics": gp_subtopics,
            "bb_units_fit": bb_units_fit,
            "bb_subtopics_fit": bb_subtopics_fit,
            "winner_weights": winner_weights,
            "n_eff_kish_decayed": float(_kish_decayed),
            "n_eff_unweighted": float(np.sum(cycle_weights)),
            "ablation": ablation,
        }

    # 4. Regime-Shift Audit (Block-Permuted by Cycle Group), BH-FDR Secular Trends & Substitution Pairs
    n_perm = int(fc_cfg.get("permutation_iterations", 10000))
    fdr_q = float(fc_cfg.get("fdr_q_threshold", 0.10))
    regime_audit = {
        "subjects": permutation_regime_shift_test(S_mat, is_post_68_mask, n_perm=n_perm, seed=seed, cycle_groups=cycle_groups, cycle_weights=cycle_weights),
        "units": permutation_regime_shift_test(U_mat, is_post_68_mask, n_perm=n_perm, seed=seed, cycle_groups=cycle_groups, cycle_weights=cycle_weights),
        "archetypes": permutation_regime_shift_test(A_mat, is_post_68_mask, n_perm=n_perm, seed=seed, cycle_groups=cycle_groups, cycle_weights=cycle_weights),
        "archetype_labels": arch_list,
    }

    subj_trends = compute_fdr_trends(
        {sid: (S_mat[:, i] / active_totals) for i, sid in enumerate(subject_ids)},
        fdr_q_threshold=fdr_q,
        cycle_groups=cycle_groups,
        cycle_weights=cycle_weights,
        min_delta_mean=min_delta_mean,
    )
    unit_trends = compute_fdr_trends(
        {uid: (U_mat[:, i] / active_totals) for i, uid in enumerate(unit_ids)},
        fdr_q_threshold=fdr_q,
        cycle_groups=cycle_groups,
        cycle_weights=cycle_weights,
        min_delta_mean=min_delta_mean,
    )
    bihar_share_trend = compute_fdr_trends(
        {"TOTAL_BIHAR_FOOTPRINT": bihar_counts / active_totals},
        fdr_q_threshold=fdr_q,
        cycle_groups=cycle_groups,
        cycle_weights=cycle_weights,
        min_delta_mean=min_delta_mean,
    )
    arch_trends = compute_fdr_trends(
        {aname: (A_mat[:, i] / active_totals) for i, aname in enumerate(arch_list)},
        fdr_q_threshold=fdr_q,
        cycle_groups=cycle_groups,
        cycle_weights=cycle_weights,
        min_delta_mean=min_delta_mean,
    )
    substitution_matrix = compute_unit_substitution_pairs(U_mat, unit_ids, cycle_groups=cycle_groups, cycle_weights=cycle_weights)

    # 4b. Attach Rich Assumption-Free Unit Stability, Volatility, Format-Shift & Concentration Telemetry
    complex_archs = {"MULTI_STATEMENT", "MATCH_LISTS", "CHRONOLOGICAL", "ASSERTION_REASON"}
    pre68_cycles = {cyc for cyc, m in zip(exam_cycles, is_post_68_mask) if not m}
    post68_cycles = {cyc for cyc, m in zip(exam_cycles, is_post_68_mask) if m}
    u_col_map = {uid: i for i, uid in enumerate(unit_ids)}
    for u in gp_final["units"]:
        uid = u["unit_id"]
        col_i = u_col_map[uid]
        norm_series = 150.0 * (U_mat[:, col_i] / np.maximum(1.0, active_totals))
        h_mean = float(np.mean(norm_series))
        h_std = float(np.std(norm_series, ddof=1)) if len(norm_series) > 1 else 0.0
        u["hist_min"] = int(u["min_q"])
        u["hist_median"] = float(u["median_q"])
        u["hist_max"] = int(u["max_q"])
        u["appearances_k_of_E"] = f"{int(u['appearances_k'])}/{int(u['total_exams_E'])}"
        u["floor_ratio"] = round(float(u["min_q"]) / max(0.01, h_mean), 4)
        u["unit_cv"] = round(h_std / max(0.01, h_mean), 4)
        u["is_hurdle_flagged"] = bool(u["hurdle_flagged"])
        u["p_appear_nb"] = float(u["prob_nb_ge_1"])
        u["p_appear_bb"] = float(bb_unit_map.get(uid, u["prob_ge_1"]))

        tr = unit_trends.get(uid, {})
        u["mk_tau"] = float(tr.get("mk_tau", 0.0))
        u["mk_p_value"] = float(tr.get("mk_p_value", 1.0))
        u["fdr_q_value"] = float(tr.get("fdr_q_value", 1.0))
        u["trend_label"] = str(tr.get("trend_label", "STABLE / NO SIGNIFICANT TREND"))

        u_df = active[active["unit_id"] == uid]
        u_pre = u_df[u_df["exam_cycle"].isin(pre68_cycles)]
        u_post = u_df[u_df["exam_cycle"].isin(post68_cycles)]
        pre_sh = float(u_pre["structural_archetype"].isin(complex_archs).mean() * 100.0) if len(u_pre) > 0 else 0.0
        post_sh = float(u_post["structural_archetype"].isin(complex_archs).mean() * 100.0) if len(u_post) > 0 else 0.0
        u["complex_format_pre68"] = round(pre_sh, 1)
        u["complex_format_post68"] = round(post_sh, 1)
        u["complex_format_shift"] = round(post_sh - pre_sh, 1)

        n_st_active = max(1, int(u_df["subtopic_id"].nunique())) if len(u_df) > 0 else max(1, unit_subtopic_counts.get(uid, 1))
        u["observable_subtopic_count"] = int(unit_subtopic_counts.get(uid, 1))
        u["active_subtopics_in_unit"] = n_st_active
        u["observable_subtopic_density"] = round(float(u["expected_q_reconciled"]) / n_st_active, 4)
        if len(u_df) > 0:
            st_shares = u_df["subtopic_id"].value_counts(normalize=True).values
            u["top2_subtopic_concentration"] = round(float(st_shares[:2].sum() * 100.0), 1)
            u["bihar_share_in_unit"] = round(float(u_df["is_bihar_context"].astype(bool).mean() * 100.0), 1)
        else:
            u["top2_subtopic_concentration"] = 0.0
            u["bihar_share_in_unit"] = 0.0

    # 5. Zero-LLM Repeat Concept Clustering (WP11: Boilerplate-free, cycle_group-aware)
    cg_by_cycle = {cyc: cg for cyc, cg in zip(exam_cycles, cycle_groups)}
    repeat_clusters = mine_unit_repeat_clusters(
        classified_df, unit_ids=unit_ids, seed=seed, cycle_groups_by_cycle=cg_by_cycle
    )
    rep_stats = compute_repeatability_stats(classified_df, repeat_clusters, unit_ids=unit_ids, subtopic_ids=subtopic_ids)
    for u in gp_final["units"]:
        ust = rep_stats["units"].get(u["unit_id"], {})
        u["repeat_cluster_count"] = ust.get("repeat_cluster_count", 0)
        u["repeat_cluster_rate"] = ust.get("repeat_cluster_rate", 0.0)
        u["top_recurring_anchors"] = ust.get("top_recurring_anchors", [])

    # 6. Frontier Optimizers + WP10 30-Day Hours-Budget Knapsack MILP
    repo_root = Path(__file__).resolve().parent.parent.parent
    prep_state_path = repo_root / "data" / "personal" / "prep_state.csv"
    prep_state_df = load_or_init_prep_state(
        prep_state_path, gp_final["units"], unit_names, unit_subtopic_counts, realistic_cfg=config.get("realistic_prep_mode", {})
    )
    target_net_marks = float(target_cfg.get("safety_net_target_net", 100.0))
    total_hours_budget = float(target_cfg.get("total_30day_study_hours", 240.0))

    ref_targets = [int(x) for x in opt_cfg.get("reference_targets", [80, 85, 88, 90, 92, 95, 100, 105, 110, 120])]
    cutoffs_df = registry.get_cutoffs()
    print(f"[STEP 3/8] Joint 25k MC + Exact/Net Frontiers (elapsed {time.perf_counter()-t_pipe0:.1f}s) ...", flush=True)
    frontiers = optimize_unconstrained_frontiers(
        dm_fit=dm_fit,
        gp_fit=gp_final,
        unit_counts_matrix=U_mat,
        active_totals=active_totals,
        unit_ids=unit_ids,
        unit_names=unit_names,
        unit_subtopic_counts=unit_subtopic_counts,
        ca_subject_ids=ca_subject_ids,
        subject_ids=subject_ids,
        cutoffs_df=cutoffs_df,
        reference_targets=ref_targets,
        n_draws=n_draws,
        cvar_subsample_draws=cvar_sub,
        cvar_alpha=cvar_alpha,
        decay=winner_decay,
        seed=seed,
        realistic_cfg=config.get("realistic_prep_mode", {}),
        prep_state_df=prep_state_df,
        target_net_marks=target_net_marks,
        total_hours_budget=total_hours_budget,
    )

    print(f"[STEP 4/8] Walk-Forward Portfolio Calibration & Backtest (elapsed {time.perf_counter()-t_pipe0:.1f}s) ...", flush=True)
    portfolio_sum_cal = CalibrationEvaluator.run_portfolio_sum_calibration(
        unit_counts_matrix=U_mat,
        active_totals=active_totals,
        exam_cycles=exam_cycles,
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        subject_ids=subject_ids,
        winner_decay=winner_decay,
        winner_use_hurdle=winner_hurdle,
        min_training_folds=min_tr,
        seed=seed,
        exam_dates=exam_dates,
        cycle_weights=cycle_weights,
        winner_half_life_years=winner_half_life,
        is_post_68_mask=is_post_68_mask,
        winner_post68_multiplier=winner_p68_mult,
        cycle_groups=cycle_groups,
        b0_bounds=b0_unit_bounds,
    )

    wf_portfolio_bt = run_walk_forward_portfolio_backtest(
        unit_counts_matrix=U_mat,
        active_totals=active_totals,
        exam_cycles=exam_cycles,
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        subject_ids=subject_ids,
        cutoffs_df=cutoffs_df,
        winner_decay=winner_decay,
        winner_use_hurdle=winner_hurdle,
        min_training_folds=min_tr,
        targets=[int(x) for x in opt_cfg.get("walk_forward_targets", [90, 95, 100])],
        pass_prob_threshold=float(opt_cfg.get("walk_forward_target_pass_prob", 0.90)),
        seed=seed,
        exam_dates=exam_dates,
        cycle_weights=cycle_weights,
        winner_half_life_years=winner_half_life,
        is_post_68_mask=is_post_68_mask,
        winner_post68_multiplier=winner_p68_mult,
    )

    # 7. CA Lookback Window & Data-Derived Unit Intelligence Briefs
    ca_window = compute_empirical_ca_window(
        classified_df=classified_df,
        gp_units=gp_final["units"],
        unit_names=unit_names,
        ca_subject_ids=ca_subject_ids,
        target_exam_date=target_date,
    )
    unit_briefs = build_unit_intelligence_briefs(
        classified_df=classified_df,
        gp_units=gp_final["units"],
        bb_units=bb_units_fit["items"],
        bb_subtopics=bb_subtopics_fit["items"],
        unit_trends=unit_trends,
        repeat_clusters=repeat_clusters,
        unit_names=unit_names,
        subtopic_names=subtopic_names,
    )

    # 8. WP11 134-Subtopic Action Matrix & Consolidated Bihar Special View
    st_gp_map = {u["unit_id"]: u for u in gp_subtopics["units"]}
    rcfg_pm = config.get("realistic_prep_mode", {})
    pw = rcfg_pm.get("subtopic_priority_weights", {"expected_q": 0.40, "post68_mean": 0.25, "prob_bb": 0.20, "repeatability": 0.15})
    conceptual_archs_st = {"MULTI_STATEMENT", "ASSERTION_REASON", "CHRONOLOGICAL", "MATCH_LISTS"}
    recent_70_71 = {"70th", "70th_reexam", "71st"}

    max_st_eq = max([float(st_gp_map[s]["expected_q_reconciled"]) for s in subtopic_ids] + [1e-6])
    max_st_p68 = max([float(st_gp_map[s]["post68_weighted_mean"]) for s in subtopic_ids] + [1e-6])
    st_matrix_rows: List[Dict[str, Any]] = []
    for stid in subtopic_ids:
        st_rec = st_gp_map[stid]
        st_rep = rep_stats["subtopics"].get(stid, {})
        st_df = active[active["subtopic_id"] == stid]
        st_p68 = st_df[st_df["exam_date"].astype(str) >= "2023-02-12"]
        dom_arch = str(st_p68["structural_archetype"].value_counts().index[0]) if len(st_p68) > 0 else "DIRECT_FACTUAL"
        conc_sh = round(float(st_p68["structural_archetype"].isin(conceptual_archs_st).mean()), 4) if len(st_p68) > 0 else 0.0
        sid_st = st_rec["subject_id"]
        if sid_st == "CURRENT_AFFAIRS":
            smode = "CA Beat Digest + Budget/Survey Tables"
        elif sid_st == "MENTAL_ABILITY":
            smode = "Formula + PYQ Timed Drill"
        elif conc_sh >= 0.35:
            smode = "NCERT Conceptual + Elimination Practice"
        else:
            smode = "Fact-Sheet / Ghatna Chakra / Chronology Drill"
        eq_val = float(st_rec["expected_q_reconciled"])
        p68_val = float(st_rec["post68_weighted_mean"])
        p_bb_val = float(bb_st_map.get(stid, 0.0))
        rep_val = float(st_rep.get("repeat_cluster_rate", 0.0))
        prio = (
            float(pw.get("expected_q", 0.40)) * (eq_val / max_st_eq)
            + float(pw.get("post68_mean", 0.25)) * (p68_val / max_st_p68)
            + float(pw.get("prob_bb", 0.20)) * p_bb_val
            + float(pw.get("repeatability", 0.15)) * rep_val
        )
        st_matrix_rows.append({
            "subtopic_id": stid,
            "subtopic_name": subtopic_names.get(stid, stid),
            "unit_id": st_parent_unit.get(stid, ""),
            "subject_id": sid_st,
            "expected_q_reconciled": float(eq_val),
            "b0_used": st_rec["b0_used"],
            "data_weight": st_rec["data_weight"],
            "post68_weighted_mean": round(p68_val, 4),
            "raw_total_count_all": int(len(st_df)),
            "raw_count_70_71": int(st_df["exam_cycle"].isin(recent_70_71).sum()),
            "cycles_appeared": int(st_rec["cycles_appeared"]),
            "prob_bb_ge_1": round(p_bb_val, 4),
            "prob_bb_ge_1_exploratory": True,
            "prob_bb_bucket": "Likely" if p_bb_val >= 0.70 else ("Possible" if p_bb_val >= 0.40 else "Unlikely"),
            "repeat_cluster_rate": round(rep_val, 4),
            "bihar_context_share": round(float(st_df["is_bihar_context"].astype(bool).mean()), 4) if len(st_df) > 0 else 0.0,
            "dominant_archetype_post68": dom_arch,
            "conceptual_archetype_share_post68": conc_sh,
            "recommended_study_mode": smode,
            "top_recurring_anchors": " | ".join(st_rep.get("top_recurring_anchors", [])),
            "priority_score": round(prio, 4),
        })
    st_matrix_rows.sort(key=lambda r: (-r["expected_q_reconciled"], -r["priority_score"], r["subtopic_id"]))
    tot_st_eq = sum(r["expected_q_reconciled"] for r in st_matrix_rows) or 1.0
    cum_eq = 0.0
    for idx_r, r in enumerate(st_matrix_rows, start=1):
        r["rank"] = idx_r
        cum_eq += r["expected_q_reconciled"]
        share = cum_eq / tot_st_eq
        r["cum_expected_share"] = round(share, 4)
        eq_r = float(r["expected_q_reconciled"])
        if eq_r >= 1.25:
            r["tier"] = "Tier S (Exp Q >= 1.25)"
        elif eq_r >= 0.95:
            r["tier"] = "Tier A (0.95 <= Exp Q < 1.25)"
        elif eq_r >= 0.70:
            r["tier"] = "Tier B (0.70 <= Exp Q < 0.95)"
        else:
            r["tier"] = "Tier C (Exp Q < 0.70)"

    # WP15: Variance Decomposition, Conjugate DLM, CMP, MinT
    print(f"[STEP 5/8] WP15 Variance Decomp, DLM, CMP & MinT (elapsed {time.perf_counter()-t_pipe0:.1f}s) ...", flush=True)
    from core.forecasting.cmp_model import fit_cmp_units
    from core.forecasting.dlm_bma import fit_conjugate_dlm
    from core.forecasting.mint_reconciliation import mint_reconcile_hierarchy
    from core.forecasting.variance_decomposition import compute_paired_variance_decomposition

    U_norm = np.vstack([U_mat[i] * (150.0 / max(1.0, active_totals[i])) for i in range(len(exam_cycles))])
    ordered_grps: List[str] = []
    grp_rows_idx: Dict[str, List[int]] = {}
    for i, g in enumerate(cycle_groups):
        if g not in grp_rows_idx:
            grp_rows_idx[g] = []
            ordered_grps.append(g)
        grp_rows_idx[g].append(i)
    U_grp_mat = np.vstack([np.mean(U_norm[grp_rows_idx[g], :], axis=0) for g in ordered_grps])

    var_decomp = compute_paired_variance_decomposition(
        U_norm, cycle_groups, unit_ids, unit_subjects, base_half_life=float(winner_half_life or 4.5),
    )
    dlm_fit = fit_conjugate_dlm(U_grp_mat, unit_ids, unit_subjects)
    cmp_fit = fit_cmp_units(U_norm, winner_weights, unit_ids)
    subj_idx_lookup = {sid: i for i, sid in enumerate(subject_ids)}
    unit_idx_lookup = {uid: i for i, uid in enumerate(unit_ids)}
    mint_res = mint_reconcile_hierarchy(
        y_hat_subjects=np.array([float(s["expected_count"]) for s in dm_fit["subjects"]], dtype=float),
        y_hat_units=np.array([float(u["expected_q_reconciled"]) for u in gp_final["units"]], dtype=float),
        y_hat_subtopics=np.array([float(st["expected_q_reconciled"]) for st in gp_subtopics["units"]], dtype=float),
        unit_to_subject_idx=[subj_idx_lookup[s] for s in unit_subjects],
        subtopic_to_unit_idx=[unit_idx_lookup[st_parent_unit[stid]] for stid in subtopic_ids],
        total_target=float(total_q),
    )

    # WP17: Rebound Watch & Distractor Watchlist
    from core.classification.distractor_miner import mine_distractor_watchlist
    from core.forecasting.rebound_detector import compute_rebound_signals

    ST_norm = np.vstack([V_mat[i] * (150.0 / max(1.0, active_totals[i])) for i in range(len(exam_cycles))])
    ST_grp_mat = np.vstack([np.mean(ST_norm[grp_rows_idx[g], :], axis=0) for g in ordered_grps])
    unit_rebound = compute_rebound_signals(U_grp_mat, unit_ids, {b["unit_id"]: b["prob_bb_ge_1"] for b in unit_briefs})
    unit_rebound_ungrouped = compute_rebound_signals(U_norm, unit_ids, {b["unit_id"]: b["prob_bb_ge_1"] for b in unit_briefs})
    st_rebound = compute_rebound_signals(ST_grp_mat, subtopic_ids, bb_st_map)
    for b in unit_briefs:
        rb = unit_rebound.get(b["unit_id"], {})
        b["rebound_watch"] = bool(rb.get("rebound_watch", False))
        b["over_saturated_71st"] = bool(rb.get("over_saturated_71st", False))
        b["cycles_since_last_seen"] = int(rb.get("cycles_since_last_seen", 0))
    for r in st_matrix_rows:
        rb = st_rebound.get(r["subtopic_id"], {})
        r["rebound_watch"] = bool(rb.get("rebound_watch", False))
        r["over_saturated_71st"] = bool(rb.get("over_saturated_71st", False))
        r["cycles_since_last_seen"] = int(rb.get("cycles_since_last_seen", 0))

    st_tier_short = {r["subtopic_id"]: ("S" if "Tier S" in r["tier"] else ("A" if "Tier A" in r["tier"] else ("B" if "Tier B" in r["tier"] else "C"))) for r in st_matrix_rows}
    cycle_grp_map = {c: g for c, g in zip(exam_cycles, cycle_groups)}
    root_dir = Path(__file__).resolve().parent.parent.parent
    distractor_res = mine_distractor_watchlist(
        classified_df=classified_df,
        subtopic_tiers=st_tier_short,
        cycle_groups_by_cycle=cycle_grp_map,
        ordered_cycle_groups=ordered_grps,
        priors_path=root_dir / "data" / "overrides" / "entity_subtopic_priors.yaml",
        gazetteer_path=root_dir / "data" / "registry" / "bihar_gazetteer.yaml",
    )

    # WP18 & WP19: Mock Bayesian Update -> MCKP 30-Day Plan -> Surgical Subtopic Knapsack -> Schedule -> Exam Sim -> Stress Test
    print(f"[STEP 6/8] WP18-19 MCKP, Subtopic Knapsack, Schedule & Stress (elapsed {time.perf_counter()-t_pipe0:.1f}s) ...", flush=True)
    from core.portfolio_optimisation.coverage_optimizer import generate_joint_mc_draws, solve_mckp_30day_plan
    from core.portfolio_optimisation.exam_day_simulator import build_120min_pacing_table, simulate_exam_day_policies
    from core.portfolio_optimisation.mock_tracker import load_or_init_mock_logs, update_proficiency_from_mocks
    from core.portfolio_optimisation.progress_optimizer import net_yield_per_question
    from core.portfolio_optimisation.stress_tester import run_adversarial_stress_tests
    from core.portfolio_optimisation.subtopic_optimizer import solve_fixed_charge_subtopic_knapsack
    from core.preparation.schedule_compiler import compile_30day_forgetting_schedule

    mc_draws_wp = generate_joint_mc_draws(
        dm_fit=dm_fit,
        gp_fit=gp_final,
        unit_ids=unit_ids,
        subject_ids=subject_ids,
        n_draws=n_draws,
        seed=seed,
        epistemic_boot_kappa=float(config.get("level1_allocation", {}).get("epistemic_boot_kappa", 2.0)),
        level1_mc_mode=str(config.get("level1_allocation", {}).get("level1_mc_mode", "dirichlet_multinomial")),
    )
    # WP29.2.5: Posterior Rank-Uncertainty Bands across 25,000 MC Draws
    from scipy.stats import rankdata as _rankdata
    _mc_ranks = _rankdata(-mc_draws_wp, method="average", axis=1)
    _rk_q10 = np.quantile(_mc_ranks, 0.10, axis=0)
    _rk_q90 = np.quantile(_mc_ranks, 0.90, axis=0)
    _p_top15 = np.mean(_mc_ranks <= 15.0, axis=0)
    _p_top25 = np.mean(_mc_ranks <= 25.0, axis=0)
    for _ui, _urec in enumerate(gp_final["units"]):
        _urec["rank_q10"] = round(float(_rk_q10[_ui]), 1)
        _urec["rank_q90"] = round(float(_rk_q90[_ui]), 1)
        _urec["prob_top_15"] = round(float(_p_top15[_ui]), 4)
        _urec["prob_top_25"] = round(float(_p_top25[_ui]), 4)
    mock_df = load_or_init_mock_logs(root_dir / "data" / "personal" / "mock_logs.csv")
    mock_upd = update_proficiency_from_mocks(
        prep_state_df=prep_state_df,
        mock_logs_df=mock_df,
        mc_draws=mc_draws_wp,
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        target_net_marks=target_net_marks,
        neg_penalty=float(target_cfg.get("negative_marking_penalty", 1.0 / 3.0)),
    )
    eta_curr_vec = np.asarray(mock_upd["updated_eta_curr"], dtype=float)
    ps_idx = prep_state_df.set_index("unit_id")
    neg_pen = float(target_cfg.get("negative_marking_penalty", 1.0 / 3.0))
    eta_targ_vec = np.array([
        net_yield_per_question(float(ps_idx.loc[uid, "target_attempt_rate"]), float(ps_idx.loc[uid, "target_cond_accuracy"]), neg_pen)
        if uid in ps_idx.index else 0.70
        for uid in unit_ids
    ], dtype=float)
    est_hrs_vec = np.array([
        float(ps_idx.loc[uid, "est_hours_to_target"]) if uid in ps_idx.index else 6.0
        for uid in unit_ids
    ], dtype=float)

    mckp_cfg = rcfg_pm.get("mckp_tiers", {})
    bin_net = frontiers["realistic_effort_frontier"].get("budget_T_plan", {}).get("expected_net_score")
    ur_71_series = cutoffs_df.loc[cutoffs_df["cycle"].astype(str) == "71st", "ur_male"]
    ur_71st = float(ur_71_series.iloc[0]) if len(ur_71_series) > 0 else 88.0
    p68_series = cutoffs_df.loc[cutoffs_df["cycle"].astype(str).isin(["68th", "69th", "70th", "71st"]), "ur_male"]
    ur_p68_peak = float(p68_series.max()) if len(p68_series) > 0 else 91.67
    cutoff_thresholds = {
        "ur_71st": round(ur_71st, 2),
        "ur_post68_peak": round(ur_p68_peak, 2),
        "safe_buffer": 95.0,
    }
    proficiency_source = "COLD_START_PRIORS" if mock_df.empty else "MOCK_CALIBRATED"
    mock_upd["proficiency_source"] = proficiency_source

    mckp_plan = solve_mckp_30day_plan(
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        mc_draws=mc_draws_wp,
        eta_curr=eta_curr_vec,
        eta_targ=eta_targ_vec,
        est_hours=est_hrs_vec,
        budget_hours=total_hours_budget,
        target_net_marks=target_net_marks,
        effort_fractions=tuple(mckp_cfg.get("effort_fractions", [0.00, 0.30, 0.70, 1.00])),
        gain_fractions=tuple(mckp_cfg.get("gain_fractions", [0.00, 0.55, 0.85, 1.00])),
        binary_expected_net=bin_net,
        cvar_alpha=float(repro_cfg.get("cvar_alpha", 0.10)),
        cvar_subsample=int(repro_cfg.get("cvar_subsample_draws", 1000)),
        cutoff_thresholds=cutoff_thresholds,
    )
    mckp_plan["proficiency_source"] = proficiency_source
    mckp_plan["cutoff_thresholds"] = cutoff_thresholds

    unit_hrs_map = {uid: float(est_hrs_vec[i]) for i, uid in enumerate(unit_ids)}
    unit_d_eta_map = {uid: max(0.0, float(eta_targ_vec[i] - eta_curr_vec[i])) for i, uid in enumerate(unit_ids)}

    # WP22.5 & WP22.6: Page-mapped booklet references, ROI density & optional effort-prior blending
    proc_dir = root_dir / "data" / "processed"
    bk_idx_path = proc_dir / "booklet_index.parquet"
    bk_anc_path = proc_dir / "booklet_pyq_anchors.parquet"
    bk_man_path = proc_dir / "booklet_manifest.json"
    page_roi = compute_booklet_page_map_and_roi(bk_idx_path, registry, gp_final["units"], st_matrix_rows)
    unit_refs_map = page_roi.get("unit_refs", {})
    subtopic_refs_map = page_roi.get("subtopic_refs", {})
    roi_by_uid = {r["unit_id"]: r for r in page_roi.get("unit_roi_table", [])}

    for urec in gp_final["units"]:
        uid_k = urec["unit_id"]
        urec["booklet_refs"] = unit_refs_map.get(uid_k, [])
        urec["booklet_pages"] = roi_by_uid.get(uid_k, {}).get("booklet_pages", 0)
        urec["booklet_roi_density"] = roi_by_uid.get(uid_k, {}).get("booklet_roi_density", 0.0)
    for b_rec in unit_briefs:
        uid_k = b_rec["unit_id"]
        b_rec["booklet_refs"] = unit_refs_map.get(uid_k, [])
        b_rec["booklet_pages"] = roi_by_uid.get(uid_k, {}).get("booklet_pages", 0)
        b_rec["booklet_roi_density"] = roi_by_uid.get(uid_k, {}).get("booklet_roi_density", 0.0)
    for st_rec in st_matrix_rows:
        stid_k = st_rec["subtopic_id"]
        srefs = subtopic_refs_map.get(stid_k, [])
        st_pages = sum(r["pages"] for r in srefs)
        st_rec["booklet_refs"] = srefs
        st_rec["booklet_pages"] = st_pages
        st_rec["booklet_citations"] = "; ".join(r["citation"] for r in srefs[:3])
        st_rec["booklet_roi_density"] = round(float(st_rec.get("expected_q_reconciled", 0.0)) / st_pages, 4) if st_pages > 0 else 0.0

    if bool(config.get("preparation", {}).get("use_booklet_effort_priors", False)):
        for uid_k, rinfo in roi_by_uid.items():
            bp = int(rinfo.get("booklet_pages", 0))
            if bp > 0 and uid_k in unit_hrs_map:
                unit_hrs_map[uid_k] = round(0.5 * unit_hrs_map[uid_k] + 0.5 * max(2.0, bp * 0.35), 2)

    surgical_subtopic_plan = solve_fixed_charge_subtopic_knapsack(
        subtopic_rows=st_matrix_rows,
        unit_hours_map=unit_hrs_map,
        unit_delta_eta_map=unit_d_eta_map,
        budget_hours=total_hours_budget,
        setup_hours_per_unit=float(mckp_cfg.get("subtopic_setup_hours", 0.5)),
    )
    for sel_st in surgical_subtopic_plan.get("selected_subtopics", []):
        srefs = subtopic_refs_map.get(sel_st["subtopic_id"], [])
        sel_st["booklet_citations"] = "; ".join(r["citation"] for r in srefs[:3])

    brief_mode_map = {b["unit_id"]: b.get("recommended_study_mode", "") for b in unit_briefs}
    brief_rb_map = {b["unit_id"]: bool(b.get("rebound_watch", False)) for b in unit_briefs}
    mckp_selected = [
        {**u, "recommended_study_mode": brief_mode_map.get(u["unit_id"], ""), "rebound_watch": brief_rb_map.get(u["unit_id"], False)}
        for u in mckp_plan["expected_net_mckp"]["unit_tiers"]
    ]
    fc_cfg = rcfg_pm.get("forgetting_curve", {})
    sched_daily_cap = float(fc_cfg.get("daily_hours_cap", 8.5))
    thirty_day_sched = compile_30day_forgetting_schedule(
        selected_units=mckp_selected,
        prep_start_date=str(target_cfg.get("prep_start_date", "2026-12-17")),
        target_exam_date=target_date,
        total_hours_budget=total_hours_budget,
        hl_rote=float(fc_cfg.get("half_life_rote_days", 8.0)),
        hl_conceptual=float(fc_cfg.get("half_life_conceptual_days", 20.0)),
        hl_procedural=float(fc_cfg.get("half_life_procedural_days", 35.0)),
        daily_hours_cap=sched_daily_cap,
    )
    for srow in thirty_day_sched.get("schedule", []):
        uid_k = str(srow.get("unit_id", ""))
        urefs = unit_refs_map.get(uid_k, [])
        cit = "; ".join(r["citation"] for r in urefs[:3]) if urefs else "EXTERNAL_PREP"
        srow["booklet_citations"] = cit
        srow["booklet_refs"] = cit

    from datetime import date as _dt_date, timedelta as _td
    _sched_list = thirty_day_sched.get("schedule", [])
    _s_dates = [str(r["date"]) for r in _sched_list] if _sched_list else []
    _s_start = min(_s_dates) if _s_dates else str(target_cfg.get("prep_start_date", ""))
    _s_end = max(_s_dates) if _s_dates else ""
    _inc_days = (_dt_date.fromisoformat(_s_end) - _dt_date.fromisoformat(_s_start)).days + 1 if (_s_start and _s_end) else 0
    _tot_h = round(sum(float(r.get("hours_allocated", 0.0)) for r in _sched_list), 2)
    _ext_rows = sum(1 for r in _sched_list if str(r.get("booklet_citations", "")) == "EXTERNAL_PREP")
    _daily_totals: Dict[str, float] = {}
    for _r in _sched_list:
        _d = str(_r["date"])
        _daily_totals[_d] = _daily_totals.get(_d, 0.0) + float(_r.get("hours_allocated", 0.0))
    _empty_days = 0
    if _s_start and _s_end:
        _cur = _dt_date.fromisoformat(_s_start)
        _end_d = _dt_date.fromisoformat(_s_end)
        while _cur <= _end_d:
            if _daily_totals.get(_cur.isoformat(), 0.0) <= 0.0:
                _empty_days += 1
            _cur += _td(days=1)
    thirty_day_sched["schedule_metadata"] = {
        "start_date": _s_start,
        "end_date": _s_end,
        "inclusive_days": int(_inc_days),
        "empty_calendar_days": int(_empty_days),
        "daily_hours_cap": round(float(thirty_day_sched.get("daily_hours_cap", sched_daily_cap)), 2),
        "max_daily_hours": round(max(_daily_totals.values()) if _daily_totals else 0.0, 2),
        "total_hours": _tot_h,
        "avg_hours_per_day": round(_tot_h / max(1, _inc_days), 2),
        "total_rows": len(_sched_list),
        "booklet_cited_rows": len(_sched_list) - _ext_rows,
        "external_prep_rows": _ext_rows,
    }

    exam_sim = simulate_exam_day_policies(
        mc_draws=mc_draws_wp,
        unit_cond_acc=np.asarray(mock_upd["updated_cond_accuracies"], dtype=float),
        target_net_marks=target_net_marks,
        neg_penalty=neg_pen,
        seed=seed,
    )
    pacing_tbl = build_120min_pacing_table(dm_fit["subjects"], unit_briefs, total_minutes=float(target_cfg.get("duration_minutes", 120)))

    gain_f_arr = np.asarray(mckp_cfg.get("gain_fractions", [0.00, 0.55, 0.85, 1.00]), dtype=float)
    chosen_t_idx = np.array([u["tier_idx"] for u in mckp_plan["expected_net_mckp"]["unit_tiers"]], dtype=int)
    eta_plan_vec = eta_curr_vec + np.maximum(0.0, eta_targ_vec - eta_curr_vec) * gain_f_arr[chosen_t_idx]
    qci_p68_vec = np.array([float(next((b.get("qci_post68", 1.15) for b in unit_briefs if b["unit_id"] == uid), 1.15)) for uid in unit_ids], dtype=float)
    bhr_sh_vec = np.array([float(next((u.get("bihar_share_in_unit", 0.0) for u in gp_final["units"] if u["unit_id"] == uid), 0.0)) / 100.0 for uid in unit_ids], dtype=float)
    stress_res = run_adversarial_stress_tests(
        mc_draws=mc_draws_wp,
        eta_plan=eta_plan_vec,
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        unit_qci_post68=qci_p68_vec,
        bihar_share_by_unit=bhr_sh_vec,
        target_net_marks=target_net_marks,
    )

    print(f"[STEP 7/8] WP20 Promotion Gate Ablation (elapsed {time.perf_counter()-t_pipe0:.1f}s) ...", flush=True)
    wp14_16_promo = CalibrationEvaluator.run_wp14_16_promotion_ablation(
        unit_counts_matrix=U_mat,
        active_totals=active_totals,
        exam_cycles=exam_cycles,
        unit_ids=unit_ids,
        unit_subjects=unit_subjects,
        subject_ids=subject_ids,
        baseline_ablation=ablation,
        exam_dates=exam_dates,
        cycle_weights=cycle_weights,
        cycle_groups=cycle_groups,
        min_training_folds=min_tr,
        b0_bounds=b0_unit_bounds,
    )

    bhr_active = active[active["is_bihar_context"].astype(bool)]
    bhr_by_subj = []
    for (sid_b, uid_b), grp_b in bhr_active.groupby(["subject_id", "unit_id"]):
        bhr_by_subj.append({
            "subject_id": str(sid_b),
            "unit_id": str(uid_b),
            "unit_name": unit_names.get(str(uid_b), str(uid_b)),
            "total_bihar_pyqs": int(len(grp_b)),
            "post68_bihar_pyqs": int((grp_b["exam_date"].astype(str) >= "2023-02-12").sum()),
        })
    bhr_by_subj.sort(key=lambda x: (-x["total_bihar_pyqs"], x["unit_id"]))
    bihar_consolidated = {
        "orthogonal_forecast": bihar_footprint,
        "breakdown_by_subject_unit": bhr_by_subj,
        "top_bihar_subtopics": [r for r in st_matrix_rows if r["bihar_context_share"] >= 0.50][:20],
    }

    # WP21: Orthogonal-to-Traditional Coaching Taxonomy Reconciliation Bridge
    static_roll_sids = {"HISTORY", "GEOGRAPHY", "POLITY", "ECONOMY"}
    bridge_papers = []
    for cyc in exam_cycles:
        sub_c = active[active["exam_cycle"] == cyc]
        orth_counts = sub_c["subject_id"].value_counts().to_dict()
        bhr_roll = sub_c[(sub_c["is_bihar_context"].astype(bool)) & (sub_c["subject_id"].isin(static_roll_sids))]
        roll_counts = dict(orth_counts)
        rolled_total = 0
        for sid_r in static_roll_sids:
            c_r = int((bhr_roll["subject_id"] == sid_r).sum())
            roll_counts[sid_r] = int(roll_counts.get(sid_r, 0)) - c_r
            rolled_total += c_r
        roll_counts["BIHAR_SPECIAL_TRADITIONAL_ROLLUP"] = int(roll_counts.get("BIHAR_SPECIAL", 0)) + rolled_total
        bridge_papers.append({
            "exam_cycle": cyc,
            "orthogonal_counts": {k: int(v) for k, v in orth_counts.items()},
            "traditional_rollup_counts": {k: int(v) for k, v in roll_counts.items()},
            "total_is_bihar_context": int(sub_c["is_bihar_context"].astype(bool).sum()),
        })
    taxonomy_reconciliation_bridge = {
        "note": "Reconciles Engine Orthogonal View (Bihar History/Geo under primary domain + is_bihar_context=True) with Traditional Coaching Roll-Up View.",
        "by_paper": bridge_papers,
    }

    # Attach subject_name & trend_label cleanly to subject summary
    for srec in dm_fit["subjects"]:
        sid = srec["subject_id"]
        srec["subject_name"] = subject_names.get(sid, sid)
        srec["trend_label"] = subj_trends.get(sid, {}).get("trend_label", "STABLE / NO SIGNIFICANT TREND")
        srec["fdr_q_value"] = subj_trends.get(sid, {}).get("fdr_q_value", 1.0)

    # WP22.3 + WP22.5 Intelligence Summary (strictly structural metadata, zero copyrighted prose)
    bk_cfg = config.get("booklets", {})
    bk_manifest_meta = json.loads(bk_man_path.read_text(encoding="utf-8")) if bk_man_path.exists() else {}
    if bk_anc_path.exists():
        anc_df = pd.read_parquet(bk_anc_path)
        reconcile_summary = reconcile_pyq_anchors(
            anc_df,
            classified_df,
            registry,
            proc_dir / "booklet_reconciliation_audit.csv",
            min_sim=float(bk_cfg.get("reconcile_min_sim", 0.28)),
            min_margin=float(bk_cfg.get("reconcile_min_margin", 0.04)),
        )
    else:
        reconcile_summary = {"total_matched_pyqs": 0, "agreement_breakdown": {}}

    blind_spots_summary = audit_booklet_blind_spots(
        bk_idx_path,
        registry,
        distractor_res.get("watchlist", []),
        repeat_clusters,
        proc_dir / "booklet_blind_spots.csv",
    )
    lex_summary = mine_lexicon_candidates(
        bk_idx_path,
        registry,
        proc_dir / "lexicon_enrichment_candidates.yaml",
        eduteria_parquet_path=proc_dir / "eduteria_pyq_reference.parquet",
    )
    wp22_booklet_intel = {
        "manifest_summary": {
            "total_booklets": bk_manifest_meta.get("total_booklets", 0),
            "total_chunks": bk_manifest_meta.get("total_chunks", 0),
            "total_pyq_anchors": bk_manifest_meta.get("total_pyq_anchors", 0),
            "booklets": bk_manifest_meta.get("booklets", []),
        },
        "reconciliation_summary": reconcile_summary,
        "blind_spots_summary": blind_spots_summary,
        "lexicon_candidates_summary": lex_summary,
        "top_roi_units": page_roi.get("unit_roi_table", [])[:15],
        "covered_units": page_roi.get("covered_units", []),
        "booklet_weight_active": float(config.get("classification", {}).get("booklet_weight", 0.0)),
    }

    ch_parity_summary = verify_eduteria_chapter_parity(
        classified_df,
        registry,
        proc_dir / "eduteria_chapter_parity_audit.csv",
    )

    # MC analytic moment parity (canonical _kish_decayed already computed from compute_cycle_group_kish_ess)
    _mc_u_mean = np.mean(mc_draws_wp, axis=0)
    _mc_u_se = np.std(mc_draws_wp, axis=0, ddof=1) / np.sqrt(max(1, mc_draws_wp.shape[0]))
    _gp_u_mean = np.array([float(u["expected_q_reconciled"]) for u in gp_final["units"]], dtype=float)
    _abs_diff = np.abs(_mc_u_mean - _gp_u_mean)
    _z_scores = _abs_diff / np.maximum(1e-6, _mc_u_se)
    _mc_moment_parity = {
        "n_draws": int(mc_draws_wp.shape[0]),
        "epistemic_bootstrap_enabled": True,
        "max_abs_mean_diff": round(float(np.max(_abs_diff)), 5),
        "mean_abs_mean_diff": round(float(np.mean(_abs_diff)), 5),
        "max_mc_se": round(float(np.max(_mc_u_se)), 5),
        "max_z_score": round(float(np.max(_z_scores)), 3),
    }

    _dr_bt_path = proc_dir / "decision_regret_backtest.json"
    _dr_bt = json.loads(_dr_bt_path.read_text(encoding="utf-8")) if _dr_bt_path.exists() else {}

    master: Dict[str, Any] = {
        "schema_version": "72nd_bpsc_master_v2",
        "target_exam": {
            "cycle": target_cfg.get("cycle", "72nd"),
            "name": target_cfg.get("name", "72nd BPSC CCE Prelims"),
            "exam_date": target_date,
            "prep_start_date": target_cfg.get("prep_start_date", "2026-12-17"),
            "total_questions": total_q,
            "num_options": int(target_cfg.get("num_options", 4)),
            "has_option_e": bool(target_cfg.get("has_option_e", False)),
            "category_profile": target_cfg.get("category_profile", "ur_male"),
            "safety_net_target_net": target_net_marks,
            "total_30day_study_hours": total_hours_budget,
            "scoring_objective": "M(S) = sum_{u in S} Q_u (theoretical 100%-coverage upper bound) + Realistic -1/3 Net Knapsack",
            "audit_metadata_only": cycle_rules.get("cycles", {}).get("72nd", {}),
        },
        "reproducibility": {
            "rng_seed": seed,
            "monte_carlo_draws": n_draws,
            "zero_llm_enforced": True,
        },
        "historical_papers": [
            {
                "exam_cycle": cyc,
                "cycle_group": cg,
                "cycle_weight": float(cw),
                "exam_date": ed,
                "active_questions": int(ne),
                "deleted_questions": int(150 - ne),
                "bihar_context_questions": int(bc),
            }
            for cyc, cg, cw, ed, ne, bc in zip(exam_cycles, cycle_groups, cycle_weights, exam_dates, active_totals, bihar_counts)
        ],
        "registry_dimensions": {
            "dynamic_subject_count": len(subject_ids),
            "dynamic_unit_count": len(unit_ids),
            "dynamic_subtopic_count": len(subtopic_ids),
        },
        "subject_forecast": dm_fit,
        "orthogonal_bihar_footprint": bihar_footprint,
        "unit_forecast": gp_final,
        "unit_binary_appearance": bb_units_fit,
        "subtopic_binary_appearance": bb_subtopics_fit,
        "full_score_maximization_curve": {
            "n_draws": frontiers["n_draws"],
            "seed": frontiers["seed"],
            "mc_vs_gp_mean_mae": frontiers["mc_vs_gp_mean_mae"],
            "mc_vs_reconciled_mean_mae": frontiers["mc_vs_reconciled_mean_mae"],
            "all_units": frontiers["all_units"],
            "static_units_only": frontiers["static_units_only"],
            "cutoff_milestones": frontiers["cutoff_milestones"],
        },
        "realistic_effort_frontier": frontiers["realistic_effort_frontier"],
        "walk_forward_ablation": ablation,
        "portfolio_sum_calibration": portfolio_sum_cal,
        "walk_forward_portfolio_backtest": wf_portfolio_bt,
        "regime_shift_and_trends": {
            "regime_audit": regime_audit,
            "subject_trends": subj_trends,
            "unit_trends": unit_trends,
            "bihar_footprint_trend": bihar_share_trend,
            "archetype_trends": arch_trends,
            "substitution_matrix": substitution_matrix,
        },
        "ca_empirical_window": ca_window,
        "bihar_special_consolidated": bihar_consolidated,
        "wp21_taxonomy_reconciliation_bridge": taxonomy_reconciliation_bridge,
        "subtopic_priority_matrix": st_matrix_rows,
        "unit_intelligence_briefs": unit_briefs,
        "official_cutoffs_table": cutoffs_df.to_dict(orient="records"),
        "wp15_variance_decomposition": var_decomp,
        "wp15_conjugate_dlm": dlm_fit,
        "wp15_cmp_dispersion": cmp_fit,
        "wp15_mint_reconciliation": {
            "total": round(mint_res["total"], 4),
            "subjects": [round(float(x), 4) for x in mint_res["subjects"]],
            "nn_mint_converged": bool(mint_res.get("nn_mint_converged", True)),
            "min_covariance_eig": mint_res.get("min_covariance_eig"),
        },
        "wp25_stage3_hardening": {
            "t_papers": int(E),
            "n_eff_cycles": round(float(np.sum(cycle_weights)), 4),
            "n_eff_unweighted": round(float(np.sum(cycle_weights)), 4),
            "n_eff_kish_decayed": round(_kish_decayed, 8),
            "winner_weights": [round(float(x), 8) for x in winner_weights],
            "n_cycle_groups_evaluated": int((ablation.get("stacking_meta") or {}).get("n_cycle_groups_evaluated", 0)),
            "t_papers_evaluated": int((ablation.get("stacking_meta") or {}).get("t_papers_evaluated", 0)),
            "paired_reexam_weight": paired_reexam_weight,
            "stacking_weights": ablation.get("stacking_weights", {}),
            "m_stack": ablation.get("m_stack", {}),
            "mc_moment_parity": _mc_moment_parity,
            "decision_regret_backtest": _dr_bt,
            "unit_trends_fdr_only_count": sum(1 for v in unit_trends.values() if v.get("fdr_only_significant")),
            "unit_trends_wp25_gated_count": sum(1 for v in unit_trends.values() if v.get("trend_label") != "STABLE / NO SIGNIFICANT TREND"),
            "unit_rebound_ungrouped_count": sum(1 for v in unit_rebound_ungrouped.values() if v.get("rebound_watch")),
            "unit_rebound_cycle_grouped_count": sum(1 for v in unit_rebound.values() if v.get("rebound_watch")),
            "unit_oversat_ungrouped_count": sum(1 for v in unit_rebound_ungrouped.values() if v.get("over_saturated_71st")),
            "unit_oversat_cycle_grouped_count": sum(1 for v in unit_rebound.values() if v.get("over_saturated_71st")),
        },
        "wp17_distractor_watchlist": distractor_res,
        "wp18_mckp_30day_plan": mckp_plan,
        "wp18_surgical_subtopic_plan": surgical_subtopic_plan,
        "wp18_30day_schedule": thirty_day_sched,
        "wp19_mock_bayesian_update": mock_upd,
        "wp19_exam_day_simulation": {**exam_sim, "pacing_120min": pacing_tbl},
        "wp19_adversarial_stress_tests": stress_res,
        "wp20_promotion_ablation": wp14_16_promo,
        "wp22_booklet_intelligence": wp22_booklet_intel,
        "wp23_stage1_health_summary": _load_stage1_health_summary(proc_dir / "stage1_ingestion_audit.json"),
        "wp24_audit_summary": {
            "verified_labels_count": int(len(pd.read_csv(root_dir / "data" / "overrides" / "verified_labels.csv"))) if (root_dir / "data" / "overrides" / "verified_labels.csv").exists() else 0,
            "macro_benchmark_flagged_count": int(pd.read_csv(proc_dir / "macro_benchmark_reconciliation.csv")["flag_discrepancy"].astype(bool).sum()) if (proc_dir / "macro_benchmark_reconciliation.csv").exists() else 0,
            "macro_benchmark_total_cells": int(len(pd.read_csv(proc_dir / "macro_benchmark_reconciliation.csv"))) if (proc_dir / "macro_benchmark_reconciliation.csv").exists() else 0,
        },
        "eduteria_chapter_parity_summary": ch_parity_summary,
    }

    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(master, f, indent=2, sort_keys=False)

    return master


def forecast_v4(root, seed=7291, mock_logs=None, budget=250, cutoff=91., copies=20,
                config_path=None, beta=.75, ca_effect=.15, shock_effect=1.5, sigma=1.5,
                use_concept_costs=False):
    """Local next-paper fit. Personal plans are returned only to the caller."""
    from core.forecasting.bp_pp_dtm import Tree
    from core.forecasting.quantification import ingest, complete
    from core.portfolio_optimisation.cvar_optimizer import concept_costs, parameters, solve, cutoffs
    from core.portfolio_optimisation.mock_tracker import update_proficiency_from_mocks
    from core.paper_model import distributions
    from core.paper_validation import summary
    from threadpoolctl import threadpool_limits

    tree = Tree(root)
    config = json.loads((config_path or root/"data/syllabus_effort_config.json").read_text())
    with threadpool_limits(1):
        papers = ingest(root,seed)
        data = complete(papers,np.random.default_rng(seed),copies=copies)
        cycles = [p["cycle"] for p in papers]
        from core.forecasting.bp_pp_dtm import ensemble
        draws, shock, fits = ensemble(tree,data,cycles,seed,50000)
        levels = tree.aggregate(draws)
        exact = tree.aggregate(np.mean([fit["expected"] for fit in fits],axis=0))
        mastery = {}
        if mock_logs is not None:
            unit_ids = tree.ids["unit"]
            subjects = [tree.subject[g[0]] for g in tree.groups["unit"]]
            updated = update_proficiency_from_mocks(pd.DataFrame(),mock_logs,levels["unit"],unit_ids,subjects)
            mastery = dict(zip(unit_ids,updated["updated_cond_accuracies"]))
        params = parameters(tree,config,mastery)
        if use_concept_costs:
            params = concept_costs(params, papers)
        thresholds = cutoffs(draws[:,tree.ca].sum(1),shock,np.random.default_rng(seed+100),
                             cutoff,ca_effect,shock_effect,sigma)
        hours, diagnostics = solve(draws,thresholds,params,budget,beta)
        return dict(version=4, seed=seed, budget=budget, cutoff=cutoff, beta=beta,
                    effort="concept_density" if use_concept_costs else "configured",
                    costs=dict(zip(tree.ids["subtopic"], params.cost)),
                    fits=fits, diagnostics=diagnostics,
                    hours={l:dict(zip(tree.ids[l],v)) for l,v in tree.aggregate(hours).items()},
                    forecast={l:summary(pmf,tree.ids[l],exact[l])
                              for l,pmf in distributions(levels).items()})
