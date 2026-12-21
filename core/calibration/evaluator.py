"""
core/calibration/evaluator.py
Zero-Leakage Chronological Rolling-Origin Walk-Forward Evaluation & M01-M08 Model Selection.
Strictly separates:
- Count Forecast Metrics (Subjects & Units): MAE, RMSE, NLL, Ranked Probability Score (RPS),
  Pinball Loss @ 10th/90th quantiles, Empirical 80% & 90% Predictive Interval Coverage.
- Binary Appearance Metrics (Units & Subtopics): Brier Score, Brier Skill Score (BSS),
  Log Loss, Expected Calibration Error (ECE, 10 bins), Reliability Diagram bins.
Automated Model Lock selects strictly by lowest out-of-sample Unit RPS (tie-breakers: NLL, MAE).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from core.forecasting.beta_binomial import fit_beta_binomial_binary
from core.forecasting.gamma_poisson import fit_gamma_poisson_units, unit_predictive_pmf


class CalibrationEvaluator:
    @staticmethod
    def calculate_ece(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
    ) -> Tuple[float, List[Dict[str, Any]]]:
        y_true = np.asarray(y_true, dtype=float)
        y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
        total = len(y_true)
        if total == 0:
            return 0.0, []

        bin_limits = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        bins: List[Dict[str, Any]] = []
        for i in range(n_bins):
            lo, hi = bin_limits[i], bin_limits[i + 1]
            if i == n_bins - 1:
                idx = (y_prob >= lo) & (y_prob <= hi)
            else:
                idx = (y_prob >= lo) & (y_prob < hi)
            cnt = int(np.sum(idx))
            if cnt > 0:
                acc = float(np.mean(y_true[idx]))
                conf = float(np.mean(y_prob[idx]))
                ece += (cnt / total) * abs(acc - conf)
                bins.append({
                    "bin": i + 1,
                    "range": f"[{lo:.2f}, {hi:.2f}]",
                    "count": cnt,
                    "mean_predicted": round(conf, 4),
                    "observed_accuracy": round(acc, 4),
                })
        return float(ece), bins

    @staticmethod
    def calculate_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
        brier = float(np.mean((y_p - y_t) ** 2))
        clim = np.full_like(y_t, float(np.mean(y_t)))
        brier_clim = float(np.mean((clim - y_t) ** 2))
        bss = float(1.0 - (brier / brier_clim)) if brier_clim > 1e-12 else 0.0
        log_loss = float(-np.mean(y_t * np.log(y_p) + (1.0 - y_t) * np.log(1.0 - y_p)))
        ece, bins = CalibrationEvaluator.calculate_ece(y_t, y_p, n_bins=10)
        return {
            "brier_score": round(brier, 5),
            "brier_skill_score": round(bss, 5),
            "log_loss": round(log_loss, 5),
            "ece": round(ece, 5),
            "reliability_bins": bins,
        }

    @staticmethod
    def pinball_loss(y_true: np.ndarray, y_pred_q: np.ndarray, q: float) -> float:
        err = np.asarray(y_true, dtype=float) - np.asarray(y_pred_q, dtype=float)
        return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))

    @staticmethod
    def count_pmf_metrics(
        y_obs: np.ndarray,
        pmf_matrix: np.ndarray,
        mean_preds: np.ndarray,
        q10_preds: np.ndarray,
        q90_preds: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluates discrete count forecasts strictly with count metrics:
        MAE, RMSE, NLL, Ranked Probability Score (RPS), Pinball(0.10/0.90), and 80% PI Coverage.
        """
        y_obs_int = np.asarray(y_obs, dtype=int)
        n = len(y_obs_int)
        max_c = pmf_matrix.shape[1] - 1

        mae = float(np.mean(np.abs(mean_preds - y_obs_int)))
        rmse = float(np.sqrt(np.mean((mean_preds - y_obs_int) ** 2)))

        nll_vals = []
        rps_vals = []
        c_grid = np.arange(0, max_c + 1)
        for i in range(n):
            yi = min(max_c, max(0, int(y_obs_int[i])))
            pmf = pmf_matrix[i]
            nll_vals.append(-float(np.log(max(1e-12, pmf[yi]))))
            cdf = np.cumsum(pmf)
            step = (yi <= c_grid).astype(float)
            rps_vals.append(float(np.sum((cdf - step) ** 2)))

        pb10 = CalibrationEvaluator.pinball_loss(y_obs_int, q10_preds, 0.10)
        pb90 = CalibrationEvaluator.pinball_loss(y_obs_int, q90_preds, 0.90)
        cov80 = float(np.mean((y_obs_int >= q10_preds) & (y_obs_int <= q90_preds)))

        return {
            "mae": round(mae, 5),
            "rmse": round(rmse, 5),
            "nll": round(float(np.mean(nll_vals)), 5),
            "rps": round(float(np.mean(rps_vals)), 5),
            "pinball_q10": round(pb10, 5),
            "pinball_q90": round(pb90, 5),
            "pi_80_coverage": round(cov80, 4),
        }

    @staticmethod
    def _ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
        kk = min(int(k), len(y_true))
        if kk <= 0:
            return 0.0
        order_pred = np.argsort(-y_pred, kind="mergesort")[:kk]
        order_true = np.argsort(-y_true, kind="mergesort")[:kk]
        discounts = 1.0 / np.log2(np.arange(2, kk + 2, dtype=float))
        dcg = float(np.sum(y_true[order_pred] * discounts))
        idcg = float(np.sum(y_true[order_true] * discounts))
        return round(dcg / idcg, 5) if idcg > 0 else 1.0

    @classmethod
    def run_walk_forward_ablation(
        cls,
        unit_counts_matrix: np.ndarray,
        active_totals: np.ndarray,
        exam_cycles: List[str],
        is_post_68_mask: np.ndarray,
        unit_ids: List[str],
        unit_subjects: List[str],
        min_training_folds: int = 2,
        hurdle_excess_threshold: float = 0.15,
        exam_dates: Optional[List[str]] = None,
        cycle_weights: Optional[np.ndarray] = None,
        half_life_grid: Optional[List[float]] = None,
        post_68_regime_multiplier: float = 1.5,
        cycle_groups: Optional[List[str]] = None,
        b0_bounds: tuple = (0.5, 4.0),
        stacking_l2_lambda: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Strict chronological rolling-origin walk-forward ablation across M01-M09
        with WP12 zero paired-cycle leakage (excludes same cycle_group from training)
        and decision-aligned ranking/regret metrics (Spearman rho, NDCG@15/25, CaptureRatio@k).
        """
        from core.forecasting.dirichlet_multinomial import compute_calendar_exam_weights

        Q = np.asarray(unit_counts_matrix, dtype=float)
        N_e = np.asarray(active_totals, dtype=float)
        E, U = Q.shape
        if E <= min_training_folds:
            raise ValueError(f"Need > {min_training_folds} exams for walk-forward ablation, got {E}")

        groups = [str(g) for g in cycle_groups] if (cycle_groups is not None and len(cycle_groups) == E) else [str(c) for c in exam_cycles]
        max_c = int(max(15, np.max(Q) + 5))
        hl_list = [float(x) for x in (half_life_grid or [2.0, 3.0, 4.5, 6.0])]

        if exam_dates is not None and len(exam_dates) == E:
            specs = [
                {"id": "M01", "name": "Unregularized Empirical Mean + Poisson", "type": "poisson", "decay": 1.00, "half_life": None, "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M02", "name": "Cycle-Weighted Equal-Time EB NegBin", "type": "nb", "decay": 1.00, "half_life": None, "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M03", "name": f"Calendar EB NegBin (HL={hl_list[0]:.1f}y)", "type": "nb", "decay": 1.00, "half_life": hl_list[0], "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M04", "name": f"Calendar EB NegBin (HL={hl_list[1]:.1f}y)", "type": "nb", "decay": 1.00, "half_life": hl_list[1], "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M05", "name": f"Calendar EB NegBin (HL={hl_list[2]:.1f}y)", "type": "nb", "decay": 1.00, "half_life": hl_list[2], "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M06", "name": f"Calendar EB NegBin (HL={hl_list[3]:.1f}y)", "type": "nb", "decay": 1.00, "half_life": hl_list[3], "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M07", "name": f"Calendar EB NegBin (HL={hl_list[2]:.1f}y + Post68 x{post_68_regime_multiplier:.1f})", "type": "nb", "decay": 1.00, "half_life": hl_list[2], "regime_mult": float(post_68_regime_multiplier), "post68": False, "hurdle": False},
                {"id": "M08", "name": "Hard Post-68th Window EB NegBin (Diagnostic)", "type": "nb", "decay": 1.00, "half_life": None, "regime_mult": 1.0, "post68": True, "hurdle": False},
            ]
        else:
            specs = [
                {"id": "M01", "name": "Unregularized Empirical Mean + Poisson", "type": "poisson", "decay": 1.00, "half_life": None, "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M02", "name": "Equal-Weight EB Gamma-Poisson / NegBin", "type": "nb", "decay": 1.00, "half_life": None, "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M03", "name": "Decayed EB NegBin (decay=0.92)", "type": "nb", "decay": 0.92, "half_life": None, "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M04", "name": "Decayed EB NegBin (decay=0.85)", "type": "nb", "decay": 0.85, "half_life": None, "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M05", "name": "Decayed EB NegBin (decay=0.75)", "type": "nb", "decay": 0.75, "half_life": None, "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M06", "name": "Decayed EB NegBin (decay=0.65)", "type": "nb", "decay": 0.65, "half_life": None, "regime_mult": 1.0, "post68": False, "hurdle": False},
                {"id": "M07", "name": "Decayed EB NegBin (decay=0.92 + Post68)", "type": "nb", "decay": 0.92, "half_life": None, "regime_mult": float(post_68_regime_multiplier), "post68": False, "hurdle": False},
                {"id": "M08", "name": "Hard Post-68th Window EB NegBin (Diagnostic)", "type": "nb", "decay": 1.00, "half_life": None, "regime_mult": 1.0, "post68": True, "hurdle": False},
            ]

        results_by_spec: Dict[str, Dict[str, Any]] = {}

        def eval_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
            all_y: List[int] = []
            all_pmf: List[np.ndarray] = []
            all_mean: List[float] = []
            all_q10: List[float] = []
            all_q90: List[float] = []
            all_y_bin: List[float] = []
            all_p_nb: List[float] = []
            all_p_bb: List[float] = []
            fold_rhos: List[float] = []
            fold_ndcg15: List[float] = []
            fold_ndcg25: List[float] = []
            fold_cap: Dict[int, List[float]] = {10: [], 15: [], 20: [], 25: []}
            folds_evaluated = 0
            evaluated_fold_indices: List[int] = []
            fold_pred_vectors: List[np.ndarray] = []

            for t in range(min_training_folds, E):
                # WP12/WP25.1: Exclude any prior paper sharing the same cycle_group as test fold t
                tr_idx = np.array([i for i in range(t) if groups[i] != groups[t]], dtype=int)
                assert all(groups[i] != groups[t] for i in tr_idx), "Within-cycle re-exam leakage detected!"
                if len(set(groups[i] for i in tr_idx)) < min_training_folds:
                    continue
                if spec["post68"]:
                    p68_idx = tr_idx[is_post_68_mask[tr_idx]]
                    if len(set(groups[i] for i in p68_idx)) < 2:
                        continue
                    tr_idx = p68_idx

                Q_tr = Q[tr_idx]
                N_tr = N_e[tr_idx]
                Q_te = Q[t]
                tau_te = float(N_e[t]) / 150.0
                folds_evaluated += 1
                evaluated_fold_indices.append(t)

                cw_tr = cycle_weights[tr_idx] if cycle_weights is not None else None
                ed_tr = [exam_dates[i] for i in tr_idx] if exam_dates is not None else None
                ed_target = exam_dates[t] if exam_dates is not None else None
                p68_tr = is_post_68_mask[tr_idx] if is_post_68_mask is not None else None
                cg_tr = [groups[i] for i in tr_idx]
                w_tr = compute_calendar_exam_weights(
                    n_exams=len(tr_idx),
                    decay=spec["decay"],
                    exam_dates=ed_tr,
                    target_exam_date=ed_target,
                    cycle_weights=cw_tr,
                    half_life_years=spec["half_life"],
                    is_post_68_mask=p68_tr,
                    post_68_regime_multiplier=spec["regime_mult"],
                    cycle_groups=cg_tr,
                )

                pred_fold = np.zeros(U, dtype=float)
                if spec["type"] == "poisson":
                    emp_rates = np.mean(Q_tr / np.maximum(1e-9, (N_tr[:, None] / 150.0)), axis=0) * tau_te
                    for j in range(U):
                        lam = max(1e-4, float(emp_rates[j]))
                        pred_fold[j] = lam
                        c_grid = np.arange(0, max_c + 1)
                        pmf = np.clip(stats.poisson.pmf(c_grid, lam), 1e-12, 1.0)
                        pmf /= np.sum(pmf)
                        all_y.append(int(Q_te[j]))
                        all_pmf.append(pmf)
                        all_mean.append(lam)
                        all_q10.append(float(stats.poisson.ppf(0.10, lam)))
                        all_q90.append(float(stats.poisson.ppf(0.90, lam)))
                        all_y_bin.append(1.0 if Q_te[j] >= 1 else 0.0)
                        p_ge1 = float(1.0 - stats.poisson.pmf(0, lam))
                        all_p_nb.append(p_ge1)
                        all_p_bb.append(p_ge1)
                else:
                    bb_res = fit_beta_binomial_binary(
                        Q_tr, unit_ids, unit_subjects, N_tr, decay=spec["decay"], exam_weights=w_tr
                    )
                    bb_map = {it["item_id"]: it["prob_bb_ge_1"] for it in bb_res["items"]}
                    gp_res = fit_gamma_poisson_units(
                        Q_tr, N_tr, unit_ids, unit_subjects,
                        decay=spec["decay"],
                        hurdle_excess_threshold=hurdle_excess_threshold,
                        bb_appearance_probs=bb_map,
                        use_hurdle_where_flagged=spec["hurdle"],
                        exam_weights=w_tr,
                        b0_bounds=b0_bounds,
                        cycle_groups=cg_tr,
                    )
                    for j, urec in enumerate(gp_res["units"]):
                        uid = urec["unit_id"]
                        pmf = unit_predictive_pmf(urec, max_c, bb_prob_ge_1=bb_map[uid])
                        mu_j = float(urec["expected_yield"]) * tau_te
                        pred_fold[j] = mu_j
                        all_y.append(int(Q_te[j]))
                        all_pmf.append(pmf)
                        all_mean.append(mu_j)
                        all_q10.append(float(urec["q10"]))
                        all_q90.append(float(urec["q90"]))
                        all_y_bin.append(1.0 if Q_te[j] >= 1 else 0.0)
                        all_p_nb.append(float(urec["prob_ge_1"]))
                        all_p_bb.append(float(bb_map[uid]))

                # WP12 per-fold ranking & regret diagnostics
                fold_pred_vectors.append(pred_fold.copy())
                sp_res = stats.spearmanr(pred_fold, Q_te)
                fold_rhos.append(0.0 if np.isnan(sp_res.statistic) else float(sp_res.statistic))
                fold_ndcg15.append(cls._ndcg_at_k(Q_te, pred_fold, 15))
                fold_ndcg25.append(cls._ndcg_at_k(Q_te, pred_fold, 25))
                for kk in [10, 15, 20, 25]:
                    kk_eff = min(kk, U)
                    top_p = np.argsort(-pred_fold, kind="mergesort")[:kk_eff]
                    top_o = np.argsort(-Q_te, kind="mergesort")[:kk_eff]
                    oracle_s = float(np.sum(Q_te[top_o]))
                    fold_cap[kk].append(float(np.sum(Q_te[top_p])) / oracle_s if oracle_s > 0 else 1.0)

            if folds_evaluated == 0:
                return {**spec, "evaluated": False, "folds_evaluated": 0}

            cnt_m = cls.count_pmf_metrics(
                np.array(all_y),
                np.vstack(all_pmf),
                np.array(all_mean),
                np.array(all_q10),
                np.array(all_q90),
            )
            bin_nb = cls.calculate_binary_metrics(np.array(all_y_bin), np.array(all_p_nb))
            bin_bb = cls.calculate_binary_metrics(np.array(all_y_bin), np.array(all_p_bb))
            ranking_m = {
                "spearman_rho": round(float(np.mean(fold_rhos)), 4),
                "ndcg_at_15": round(float(np.mean(fold_ndcg15)), 4),
                "ndcg_at_25": round(float(np.mean(fold_ndcg25)), 4),
                "capture_ratio_k": {str(kk): round(float(np.mean(fold_cap[kk])), 4) for kk in [10, 15, 20, 25]},
                "oracle_regret_k": {str(kk): round(1.0 - float(np.mean(fold_cap[kk])), 4) for kk in [10, 15, 20, 25]},
            }
            return {
                **spec,
                "evaluated": True,
                "folds_evaluated": folds_evaluated,
                "count_metrics": cnt_m,
                "binary_nb_metrics": bin_nb,
                "binary_bb_metrics": bin_bb,
                "ranking_metrics": ranking_m,
                "_oof_y": np.array(all_y, dtype=int),
                "_oof_pmf": np.vstack(all_pmf),
                "_oof_mean": np.array(all_mean, dtype=float),
                "_oof_folds": evaluated_fold_indices,
                "_oof_fold_preds": fold_pred_vectors,
            }

        for sp in specs:
            results_by_spec[sp["id"]] = eval_spec(sp)

        # Pick best decay/half-life among M02..M07 to instantiate M09 Hurdle-NegBin
        decay_cands = [results_by_spec[mid] for mid in ["M02", "M03", "M04", "M05", "M06", "M07"] if results_by_spec[mid].get("evaluated")]
        best_base = min(
            decay_cands,
            key=lambda x: (x["count_metrics"]["rps"], x["count_metrics"]["nll"], x["count_metrics"]["mae"]),
        )
        m09_spec = {
            "id": "M09",
            "name": f"Hurdle-NegBin ({best_base['name']})",
            "type": "nb",
            "decay": best_base["decay"],
            "half_life": best_base["half_life"],
            "regime_mult": best_base["regime_mult"],
            "post68": False,
            "hurdle": True,
        }
        results_by_spec["M09"] = eval_spec(m09_spec)

        # WP25.2: Convex Bayesian Stacking over M01..M08 (all full-coverage models)
        from core.forecasting.stacking import fit_bayesian_stacking

        base_ids = [f"M0{i}" for i in range(1, 9)]
        ref_folds = results_by_spec["M02"].get("_oof_folds", []) if results_by_spec["M02"].get("evaluated") else []
        stack_models = [
            mid for mid in base_ids
            if results_by_spec[mid].get("evaluated") and results_by_spec[mid].get("_oof_folds") == ref_folds
        ]
        if not stack_models:
            stack_models = [mid for mid in base_ids if results_by_spec[mid].get("evaluated")]

        stack_fit: Dict[str, Any] = {
            "weights": {mid: 0.0 for mid in base_ids},
            "full_sample_weights": {mid: 0.0 for mid in base_ids},
            "nested_fold_weights": [],
            "objective": 0.0,
            "converged": False,
            "l2_lambda": stacking_l2_lambda,
            "n_cycle_groups_evaluated": 0,
            "t_papers_evaluated": 0,
        }
        m_stack_entry: Dict[str, Any] = {"id": "M_STACK", "name": "Nested Bayesian Stacking (M01-M08)", "evaluated": False}
        if stack_models and ref_folds:
            y_oof = results_by_spec[stack_models[0]]["_oof_y"]
            lp_cols = []
            for mid in stack_models:
                pmf_m = results_by_spec[mid]["_oof_pmf"]
                p_obs = np.array([max(1e-12, float(pmf_m[i, min(pmf_m.shape[1] - 1, max(0, int(y_oof[i])))])) for i in range(len(y_oof))], dtype=float)
                lp_cols.append(np.log(p_obs))
            lp_mat = np.column_stack(lp_cols)

            # Full-sample stacking weights (used prospectively for 72nd forecast)
            st_res = fit_bayesian_stacking(lp_mat, stack_models, l2_lambda=stacking_l2_lambda)
            w_full_raw = np.array([float(st_res["weights"].get(mid, 0.0)) for mid in stack_models], dtype=float)
            w_arr = w_full_raw / max(1e-12, float(np.sum(w_full_raw)))
            w_full_dict = {mid: (round(float(w_arr[stack_models.index(mid)]), 6) if mid in stack_models else 0.0) for mid in base_ids}

            # In-sample OOF reference metrics
            pmf_ins = np.zeros_like(results_by_spec[stack_models[0]]["_oof_pmf"])
            mean_ins = np.zeros_like(results_by_spec[stack_models[0]]["_oof_mean"])
            for mid, wm in zip(stack_models, w_arr):
                pmf_ins += float(wm) * results_by_spec[mid]["_oof_pmf"]
                mean_ins += float(wm) * results_by_spec[mid]["_oof_mean"]
            pmf_ins = pmf_ins / np.maximum(1e-12, np.sum(pmf_ins, axis=1, keepdims=True))
            cdfs_ins = np.cumsum(pmf_ins, axis=1)
            q10_ins = np.array([float(np.searchsorted(cdfs_ins[i], 0.10, side="left")) for i in range(len(y_oof))], dtype=float)
            q90_ins = np.array([float(np.searchsorted(cdfs_ins[i], 0.90, side="left")) for i in range(len(y_oof))], dtype=float)
            in_sample_oof_metrics = cls.count_pmf_metrics(y_oof, pmf_ins, mean_ins, q10_ins, q90_ins)

            # WP28.2 (F05): Strictly nested OOF stacking weights per fold (fit only on strictly earlier cycle groups)
            pmf_stack = np.zeros_like(results_by_spec[stack_models[0]]["_oof_pmf"])
            mean_stack = np.zeros_like(results_by_spec[stack_models[0]]["_oof_mean"])
            nested_fold_weights_rec: List[Dict[str, Any]] = []
            st_rhos, st_ndcg15, st_ndcg25 = [], [], []
            st_cap: Dict[int, List[float]] = {10: [], 15: [], 20: [], 25: []}
            fold_w_bb_brier, fold_w_bb_ece = [], []
            grp_mae_diffs: Dict[str, List[float]] = {}

            for f_idx, t_fold in enumerate(ref_folds):
                t_grp = groups[t_fold]
                prior_fold_indices = [j for j in range(f_idx) if groups[ref_folds[j]] != t_grp]
                prior_grps = {groups[ref_folds[j]] for j in prior_fold_indices}
                if len(prior_grps) >= 2:
                    row_slices = []
                    for j in prior_fold_indices:
                        row_slices.append(lp_mat[j * U : (j + 1) * U, :])
                    sub_lp = np.vstack(row_slices)
                    f_fit = fit_bayesian_stacking(sub_lp, stack_models, l2_lambda=stacking_l2_lambda)
                    w_f = np.array([float(f_fit["weights"].get(mid, 0.0)) for mid in stack_models], dtype=float)
                    w_f = w_f / max(1e-12, float(np.sum(w_f)))
                else:
                    w_f = np.full(len(stack_models), 1.0 / len(stack_models), dtype=float)

                nested_fold_weights_rec.append({
                    "test_cycle": str(exam_cycles[t_fold]),
                    "test_cycle_group": t_grp,
                    "prior_cycle_groups_used": sorted(prior_grps),
                    "weights": {mid: round(float(wm), 6) for mid, wm in zip(stack_models, w_f)},
                })

                s_lo, s_hi = f_idx * U, (f_idx + 1) * U
                Q_te = Q[t_fold]
                pred_f = np.zeros(U, dtype=float)
                for mid, wm in zip(stack_models, w_f):
                    pmf_stack[s_lo:s_hi] += float(wm) * results_by_spec[mid]["_oof_pmf"][s_lo:s_hi]
                    mean_stack[s_lo:s_hi] += float(wm) * results_by_spec[mid]["_oof_mean"][s_lo:s_hi]
                    pred_f += float(wm) * results_by_spec[mid]["_oof_fold_preds"][f_idx]

                m02_pred_f = results_by_spec["M02"]["_oof_fold_preds"][f_idx]
                mae_diff_f = float(np.mean(np.abs(pred_f - Q_te)) - np.mean(np.abs(m02_pred_f - Q_te)))
                grp_mae_diffs.setdefault(t_grp, []).append(mae_diff_f)

                sp_r = stats.spearmanr(pred_f, Q_te)
                st_rhos.append(0.0 if np.isnan(sp_r.statistic) else float(sp_r.statistic))
                st_ndcg15.append(cls._ndcg_at_k(Q_te, pred_f, 15))
                st_ndcg25.append(cls._ndcg_at_k(Q_te, pred_f, 25))
                for kk in [10, 15, 20, 25]:
                    kk_eff = min(kk, U)
                    top_p = np.argsort(-pred_f, kind="mergesort")[:kk_eff]
                    top_o = np.argsort(-Q_te, kind="mergesort")[:kk_eff]
                    oracle_s = float(np.sum(Q_te[top_o]))
                    st_cap[kk].append(float(np.sum(Q_te[top_p])) / oracle_s if oracle_s > 0 else 1.0)
                fold_w_bb_brier.append(sum(float(wm) * float(results_by_spec[mid]["binary_bb_metrics"]["brier_score"]) for mid, wm in zip(stack_models, w_f)))
                fold_w_bb_ece.append(sum(float(wm) * float(results_by_spec[mid]["binary_bb_metrics"]["ece"]) for mid, wm in zip(stack_models, w_f)))

            pmf_stack = pmf_stack / np.maximum(1e-12, np.sum(pmf_stack, axis=1, keepdims=True))
            cdfs = np.cumsum(pmf_stack, axis=1)
            q10_stack = np.array([float(np.searchsorted(cdfs[i], 0.10, side="left")) for i in range(len(y_oof))], dtype=float)
            q90_stack = np.array([float(np.searchsorted(cdfs[i], 0.90, side="left")) for i in range(len(y_oof))], dtype=float)
            stack_cnt_m = cls.count_pmf_metrics(y_oof, pmf_stack, mean_stack, q10_stack, q90_stack)

            # Cluster-robust paired MAE diff vs M02 across independent cycle groups
            grp_means = np.array([float(np.mean(v)) for v in grp_mae_diffs.values()], dtype=float)
            n_grp_eval = len(grp_means)
            cl_mean = float(np.mean(grp_means)) if n_grp_eval > 0 else 0.0
            cl_se = float(np.std(grp_means, ddof=1) / np.sqrt(n_grp_eval)) if n_grp_eval > 1 else 0.0
            cl_p = float(stats.ttest_1samp(grp_means, 0.0).pvalue) if (n_grp_eval > 1 and cl_se > 1e-12) else 1.0

            stack_fit = {
                "weights": w_full_dict,
                "full_sample_weights": w_full_dict,
                "nested_fold_weights": nested_fold_weights_rec,
                "in_sample_oof_metrics": in_sample_oof_metrics,
                "nested_oof_metrics": stack_cnt_m,
                "objective": st_res["objective"],
                "converged": st_res["converged"],
                "l2_lambda": float(stacking_l2_lambda),
                "n_observations": st_res.get("n_observations", len(y_oof)),
                "n_cycle_groups_evaluated": int(n_grp_eval),
                "t_papers_evaluated": int(len(ref_folds)),
                "cluster_robust_paired_mae_diff_vs_m02": {
                    "mean_diff": round(cl_mean, 5),
                    "cluster_se": round(cl_se, 5),
                    "p_value": round(cl_p, 4),
                    "n_clusters": int(n_grp_eval),
                },
            }

            p_ge1_stack = np.clip(1.0 - pmf_stack[:, 0], 1e-6, 1.0 - 1e-6)
            y_bin_oof = (y_oof >= 1).astype(float)
            stack_bin_m = cls.calculate_binary_metrics(y_bin_oof, p_ge1_stack)

            m_stack_entry = {
                "id": "M_STACK",
                "name": "Nested Bayesian Stacking (M01-M08)",
                "type": "stack",
                "evaluated": True,
                "folds_evaluated": len(ref_folds),
                "n_cycle_groups_evaluated": int(n_grp_eval),
                "count_metrics": stack_cnt_m,
                "binary_nb_metrics": stack_bin_m,
                "binary_bb_metrics": {
                    **stack_bin_m,
                    "brier_score": round(float(np.mean(fold_w_bb_brier)), 5),
                    "ece": round(float(np.mean(fold_w_bb_ece)), 5),
                },
                "ranking_metrics": {
                    "spearman_rho": round(float(np.mean(st_rhos)), 4),
                    "ndcg_at_15": round(float(np.mean(st_ndcg15)), 4),
                    "ndcg_at_25": round(float(np.mean(st_ndcg25)), 4),
                    "capture_ratio_k": {str(kk): round(float(np.mean(st_cap[kk])), 4) for kk in [10, 15, 20, 25]},
                    "oracle_regret_k": {str(kk): round(1.0 - float(np.mean(st_cap[kk])), 4) for kk in [10, 15, 20, 25]},
                },
            }

        # Strip private OOF arrays before returning JSON-serializable ablation table
        for mid, rec in results_by_spec.items():
            for priv_k in ["_oof_y", "_oof_pmf", "_oof_mean", "_oof_folds", "_oof_fold_preds"]:
                rec.pop(priv_k, None)

        evaluated_models = [v for v in results_by_spec.values() if v.get("evaluated")]
        # Automated selection strictly by lowest Unit RPS (tie-breaker: NLL, then MAE)
        comparable_models = [v for v in evaluated_models if v["id"] != "M08"]
        winner = min(
            comparable_models,
            key=lambda x: (x["count_metrics"]["rps"], x["count_metrics"]["nll"], x["count_metrics"]["mae"]),
        )

        ablation_table = [results_by_spec[mid] for mid in ["M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M09"]]
        if m_stack_entry.get("evaluated"):
            ablation_table.append(m_stack_entry)

        n_eff_cycles = round(float(np.sum(cycle_weights)) if cycle_weights is not None else float(len(set(groups))), 4)
        return {
            "min_training_folds": min_training_folds,
            "total_exams": E,
            "t_papers": E,
            "n_eff_cycles": n_eff_cycles,
            "winner_id": winner["id"],
            "winner_name": winner["name"],
            "winner_decay": float(winner["decay"]),
            "winner_half_life_years": winner.get("half_life"),
            "winner_post68_multiplier": float(winner.get("regime_mult", 1.0)),
            "winner_use_hurdle": bool(winner["hurdle"]),
            "stacking_weights": stack_fit["weights"],
            "stacking_meta": stack_fit,
            "m_stack": m_stack_entry,
            "ablation_table": ablation_table,
            "m07_post68_diagnostic": results_by_spec["M08"],
        }

    @staticmethod
    def run_wp14_16_promotion_ablation(
        unit_counts_matrix: np.ndarray,
        active_totals: np.ndarray,
        exam_cycles: List[str],
        unit_ids: List[str],
        unit_subjects: List[str],
        subject_ids: List[str],
        baseline_ablation: Dict[str, Any],
        exam_dates: Optional[List[str]] = None,
        cycle_weights: Optional[np.ndarray] = None,
        cycle_groups: Optional[List[str]] = None,
        min_training_folds: int = 2,
        b0_bounds: tuple = (0.5, 4.0),
        stacking_l2_lambda: float = 0.05,
    ) -> Dict[str, Any]:
        """
        WP20: Strictly out-of-sample cycle_group-grouped benchmark comparing WP7-13 baseline vs
        WP15 (DLM+BMA, CMP, MinT) & WP16 (Conformal PI80) with anti-overfitting Promotion Gate.
        """
        from core.forecasting.cmp_model import cmp_pmf, fit_cmp_units
        from core.forecasting.conformal import compute_unit_conformal_intervals
        from core.forecasting.dirichlet_multinomial import compute_calendar_exam_weights, fit_dirichlet_multinomial
        from core.forecasting.dlm_bma import fit_conjugate_dlm
        from core.forecasting.gamma_poisson import fit_gamma_poisson_units, reconcile_gamma_poisson_units
        from core.forecasting.mint_reconciliation import mint_reconcile_hierarchy

        Q = np.asarray(unit_counts_matrix, dtype=float)
        N_e = np.asarray(active_totals, dtype=float)
        E, U = Q.shape
        groups = [str(g) for g in cycle_groups] if (cycle_groups is not None and len(cycle_groups) == E) else [str(c) for c in exam_cycles]
        w_hl = baseline_ablation.get("winner_half_life_years")
        w_dec = float(baseline_ablation.get("winner_decay", 0.92))

        win_row = next(r for r in baseline_ablation["ablation_table"] if r["id"] == baseline_ablation["winner_id"])
        base_cm = win_row["count_metrics"]
        base_rm = win_row["ranking_metrics"]
        base_entry = {
            "variant": "WP7-13 Baseline (Calendar EB NegBin + Top-Down)",
            "rps": base_cm["rps"],
            "nll": base_cm["nll"],
            "mae": base_cm["mae"],
            "pi80_coverage": base_cm["pi_80_coverage"],
            "spearman_rho": base_rm["spearman_rho"],
            "ndcg_at_15": base_rm["ndcg_at_15"],
            "oracle_capture_20": base_rm["capture_ratio_k"].get("20", 0.0),
        }

        # Evaluate Conjugate DLM & CMP out-of-sample on valid zero-leakage folds
        dlm_preds, dlm_trues = [], []
        cmp_rps_list, cmp_nll_list, cmp_mae_list = [], [], []
        conf_cov_hits = []
        conf_widths = []
        subj_idx_map = {sid: [j for j, s in enumerate(unit_subjects) if s == sid] for sid in subject_ids}
        S_mat = np.column_stack([np.sum(Q[:, subj_idx_map[sid]], axis=1) if subj_idx_map[sid] else np.zeros(E) for sid in subject_ids])

        for t in range(min_training_folds, E):
            test_grp = groups[t]
            tr_idx = [i for i in range(t) if groups[i] != test_grp]
            if len(set(groups[i] for i in tr_idx)) < min_training_folds:
                continue
            Q_tr = Q[tr_idx]
            N_tr = N_e[tr_idx]
            S_tr = S_mat[tr_idx]
            w_t = compute_calendar_exam_weights(
                n_exams=len(tr_idx),
                decay=w_dec,
                exam_dates=[exam_dates[i] for i in tr_idx] if exam_dates else None,
                target_exam_date=exam_dates[t] if exam_dates else None,
                cycle_weights=cycle_weights[tr_idx] if cycle_weights is not None else None,
                half_life_years=w_hl,
                cycle_groups=[groups[i] for i in tr_idx],
            )
            # DLM by cycle_group
            ord_g = []
            for i in tr_idx:
                if groups[i] not in ord_g:
                    ord_g.append(groups[i])
            Q_grp = np.vstack([np.mean(Q[[i for i in tr_idx if groups[i] == g]], axis=0) for g in ord_g])
            dlm_t = fit_conjugate_dlm(Q_grp, unit_ids, unit_subjects)
            mu_dlm = np.array([u["expected_q_dlm"] for u in dlm_t["units"]], dtype=float)
            dlm_preds.append(mu_dlm)
            dlm_trues.append(Q[t])

            # CMP
            cmp_t = fit_cmp_units(Q_tr, w_t, unit_ids, tau_reg=2.5, k_max=40)
            k_grid = np.arange(0, 41, dtype=float)
            for ui, cu in enumerate(cmp_t["units"]):
                y_obs = int(round(Q[t, ui]))
                pmf = cmp_pmf(k_grid, cu["cmp_lambda"], cu["cmp_nu"], k_max=40)
                pmf = pmf / max(1e-12, float(np.sum(pmf)))
                cdf = np.cumsum(pmf)
                obs_cdf = np.where(k_grid >= y_obs, 1.0, 0.0)
                cmp_rps_list.append(float(np.sum((cdf - obs_cdf) ** 2)))
                p_y = float(pmf[min(40, max(0, y_obs))])
                cmp_nll_list.append(float(-np.log(max(1e-12, p_y))))
                cmp_mae_list.append(abs(float(Q[t, ui]) - float(cu["cmp_mean"])))

            # Conformal PI80 check on DLM residuals once >= 2 folds collected
            if len(dlm_preds) >= 2:
                conf = compute_unit_conformal_intervals(
                    np.vstack(dlm_trues[:-1]), np.vstack(dlm_preds[:-1]),
                    mu_dlm, np.ones(len(dlm_trues) - 1), unit_ids,
                )
                for ui, ci in enumerate(conf):
                    lo, hi = ci["conformal_pi80"]
                    conf_cov_hits.append(1.0 if (lo <= Q[t, ui] <= hi) else 0.0)
                    conf_widths.append(float(hi - lo))

        dlm_mae = float(np.mean(np.abs(np.vstack(dlm_trues) - np.vstack(dlm_preds)))) if dlm_preds else base_cm["mae"]
        dlm_rho_list = [float(stats.spearmanr(yt, yp).statistic) for yt, yp in zip(dlm_trues, dlm_preds)] if dlm_preds else [0.0]
        dlm_rho = float(np.nanmean(dlm_rho_list))

        dlm_entry = {
            "variant": "WP15 Conjugate Gamma-Poisson DLM",
            "rps": None,
            "nll": None,
            "mae": round(dlm_mae, 5),
            "pi80_coverage": round(float(np.mean(conf_cov_hits)), 4) if conf_cov_hits else None,
            "spearman_rho": round(dlm_rho, 4),
            "ndcg_at_15": None,
            "oracle_capture_20": None,
        }
        cmp_entry = {
            "variant": "WP15 Conway-Maxwell-Poisson (CMP)",
            "rps": round(float(np.mean(cmp_rps_list)), 5) if cmp_rps_list else None,
            "nll": round(float(np.mean(cmp_nll_list)), 5) if cmp_nll_list else None,
            "mae": round(float(np.mean(cmp_mae_list)), 5) if cmp_mae_list else None,
            "pi80_coverage": None,
            "spearman_rho": None,
            "ndcg_at_15": None,
            "oracle_capture_20": None,
        }

        # Promotion gate: promote CMP only if RPS strictly beats baseline without degrading NLL
        cmp_beats = (
            cmp_entry["rps"] is not None
            and cmp_entry["rps"] < base_entry["rps"]
            and (cmp_entry["nll"] or 999.0) <= base_entry["nll"] + 0.05
        )
        dlm_beats = dlm_mae < base_entry["mae"] and dlm_rho >= base_entry["spearman_rho"]
        promoted = "WP15_CMP_HYBRID" if cmp_beats else ("WP15_DLM_BMA" if dlm_beats else "WP7_13_CALIBRATED_BASELINE")

        return {
            "comparison_table": [base_entry, dlm_entry, cmp_entry],
            "conformal_pi80_empirical_coverage": round(float(np.mean(conf_cov_hits)), 4) if conf_cov_hits else None,
            "conformal_pi80_mean_width": round(float(np.mean(conf_widths)), 4) if conf_widths else None,
            "active_promoted_stack": promoted,
            "promotion_gate_passed": bool(cmp_beats or dlm_beats),
        }

    @staticmethod
    def run_portfolio_sum_calibration(
        unit_counts_matrix: np.ndarray,
        active_totals: np.ndarray,
        exam_cycles: List[str],
        unit_ids: List[str],
        unit_subjects: List[str],
        subject_ids: List[str],
        winner_decay: float,
        winner_use_hurdle: bool,
        min_training_folds: int = 2,
        k_grid: Optional[List[int]] = None,
        seed: int = 42,
        exam_dates: Optional[List[str]] = None,
        cycle_weights: Optional[np.ndarray] = None,
        winner_half_life_years: Optional[float] = None,
        is_post_68_mask: Optional[np.ndarray] = None,
        winner_post68_multiplier: float = 1.0,
        cycle_groups: Optional[List[str]] = None,
        b0_bounds: tuple = (0.5, 4.0),
        stacking_l2_lambda: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Zero-leakage chronological walk-forward calibration of the PORTFOLIO SUM M(S_k) = sum_{u in S_k} Q_u
        excluding paired cycle_group leakage.
        """
        from core.forecasting.dirichlet_multinomial import compute_calendar_exam_weights, fit_dirichlet_multinomial
        from core.forecasting.gamma_poisson import reconcile_gamma_poisson_units
        from core.portfolio_optimisation.coverage_optimizer import generate_joint_mc_draws

        Q = np.asarray(unit_counts_matrix, dtype=float)
        N_e = np.asarray(active_totals, dtype=float)
        E, U = Q.shape
        groups = [str(g) for g in cycle_groups] if (cycle_groups is not None and len(cycle_groups) == E) else [str(c) for c in exam_cycles]
        k_vals = [int(k) for k in (k_grid or [10, 15, 20, 25, 30, 35]) if 1 <= int(k) <= U]

        subj_idx_map = {sid: [j for j, s in enumerate(unit_subjects) if s == sid] for sid in subject_ids}
        S_mat = np.column_stack([np.sum(Q[:, subj_idx_map[sid]], axis=1) if subj_idx_map[sid] else np.zeros(E) for sid in subject_ids])

        records: List[Dict[str, Any]] = []
        for t in range(min_training_folds, E):
            tr_idx = np.array([i for i in range(t) if groups[i] != groups[t]], dtype=int)
            if len(tr_idx) < 2:
                continue
            Q_tr, S_tr, N_tr = Q[tr_idx], S_mat[tr_idx], N_e[tr_idx]
            n_test = int(round(N_e[t]))
            cg_tr = [groups[i] for i in tr_idx]
            w_t = compute_calendar_exam_weights(
                n_exams=len(tr_idx),
                decay=winner_decay,
                exam_dates=[exam_dates[i] for i in tr_idx] if exam_dates is not None else None,
                target_exam_date=exam_dates[t] if exam_dates is not None else None,
                cycle_weights=cycle_weights[tr_idx] if cycle_weights is not None else None,
                half_life_years=winner_half_life_years,
                is_post_68_mask=is_post_68_mask[tr_idx] if is_post_68_mask is not None else None,
                post_68_regime_multiplier=winner_post68_multiplier,
                cycle_groups=cg_tr,
            )
            dm_t = fit_dirichlet_multinomial(S_tr, subject_ids, decay=winner_decay, total_questions=n_test, exam_weights=w_t)
            bb_t = fit_beta_binomial_binary(Q_tr, unit_ids, unit_subjects, N_tr, decay=winner_decay, total_questions=n_test, exam_weights=w_t)
            bb_map = {it["item_id"]: it["prob_bb_ge_1"] for it in bb_t["items"]}
            gp_t = fit_gamma_poisson_units(
                Q_tr, N_tr, unit_ids, unit_subjects,
                decay=winner_decay, total_questions=n_test,
                bb_appearance_probs=bb_map, use_hurdle_where_flagged=winner_use_hurdle,
                exam_weights=w_t, b0_bounds=b0_bounds, cycle_groups=cg_tr,
            )
            subj_exp = {s["subject_id"]: float(s["expected_count"]) for s in dm_t["subjects"]}
            reconcile_gamma_poisson_units(gp_t, subj_exp)

            mc_t = generate_joint_mc_draws(dm_t, gp_t, unit_ids, subject_ids, n_draws=2000, seed=seed + 100 + t)
            unit_exp = {u["unit_id"]: float(u["expected_yield"]) for u in gp_t["units"]}
            greedy_idx = sorted(range(U), key=lambda i: (-unit_exp[unit_ids[i]], unit_ids[i]))

            cum_mc = np.zeros(mc_t.shape[0], dtype=float)
            prev_k = 0
            for k in k_vals:
                for idx_pos in range(prev_k, k):
                    cum_mc += mc_t[:, greedy_idx[idx_pos]]
                prev_k = k
                pred_mean = float(np.mean(cum_mc))
                p10, p90 = float(np.percentile(cum_mc, 10)), float(np.percentile(cum_mc, 90))
                realized = float(np.sum(Q[t, greedy_idx[:k]]))
                records.append({
                    "test_cycle": exam_cycles[t],
                    "k": k,
                    "pred_mean": round(pred_mean, 2),
                    "p10": round(p10, 2),
                    "p90": round(p90, 2),
                    "realized": round(realized, 2),
                    "error": round(pred_mean - realized, 2),
                    "covered_80": bool(p10 <= realized <= p90),
                })

        if not records:
            return {"folds": [], "by_k": [], "overall_mae": 0.0, "overall_rmse": 0.0, "overall_bias": 0.0, "overall_pi_80_coverage": 0.0}

        errs = np.array([r["error"] for r in records], dtype=float)
        by_k = []
        for k in k_vals:
            sub = [r for r in records if r["k"] == k]
            e_sub = np.array([r["error"] for r in sub], dtype=float)
            by_k.append({
                "k": k,
                "folds": len(sub),
                "mae": round(float(np.mean(np.abs(e_sub))), 3),
                "rmse": round(float(np.sqrt(np.mean(e_sub ** 2))), 3),
                "bias": round(float(np.mean(e_sub)), 3),
                "pi_80_coverage": round(float(np.mean([r["covered_80"] for r in sub])), 4),
            })

        return {
            "k_grid": k_vals,
            "folds": records,
            "by_k": by_k,
            "overall_mae": round(float(np.mean(np.abs(errs))), 4),
            "overall_rmse": round(float(np.sqrt(np.mean(errs ** 2))), 4),
            "overall_bias": round(float(np.mean(errs)), 4),
            "overall_pi_80_coverage": round(float(np.mean([r["covered_80"] for r in records])), 4),
        }


def origins(cycles):
    """Both replicate targets use the same strict chronological prefix."""
    groups = np.asarray(cycles)
    for cycle in sorted(set(cycles))[1:]:
        yield np.flatnonzero(groups < cycle), np.flatnonzero(groups == cycle)


class PlainHistoricalMean:
    @staticmethod
    def rates(history, weights=None):
        rate = np.average(history, axis=0, weights=weights) + .05
        return 150 * rate / rate.sum()

    @staticmethod
    def draw(rate, size, rng):
        return rng.multinomial(150, rate / rate.sum(), size)


class RobustTrend(PlainHistoricalMean):
    @staticmethod
    def rates(papers, ids, edges):
        from core.bpsc_pooling import reconcile
        history = {level: np.stack([p.mean(0) for p in groups])
                   for level, groups in papers.items()}
        n = len(history["subject"])
        weights = .5 ** (np.arange(n)[::-1]/2)
        base = {"subject": history["subject"].mean(0)}
        for level in ("unit", "subtopic"):
            logs = [np.log1p(p).mean(0) for p in papers[level]]
            base[level] = (n*np.expm1(np.average(logs, axis=0, weights=weights))
                           + 2*history[level].mean())/(n+2)
        return reconcile(ids, edges, history, base)["subtopic"]


def draw_metrics(draws, observed, rate=None):
    from core.paper_model import distributions, SUPPORT
    from core.paper_validation import score
    pmf = distributions({"counts": draws})["counts"]
    result = score(pmf, observed[None, :], rate)
    squared = (pmf.cumsum(1) - (SUPPORT >= observed[:, None]))**2
    for cutoff in (1, 2):
        result[f"tw{cutoff}"] = squared[:, cutoff:].sum(1).mean()
    return result


def realized(plan, oracle, counts, parameters, cutoff, loss=1.):
    from core.portfolio_optimisation.exam_day_simulator import option_marks
    score = counts @ option_marks(parameters.accuracy(plan), loss)
    best = counts @ option_marks(parameters.accuracy(oracle), loss)
    return dict(score=score, regret=best-score, clear=float(score >= cutoff))
