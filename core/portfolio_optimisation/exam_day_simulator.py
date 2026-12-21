"""
core/portfolio_optimisation/exam_day_simulator.py
WP19: Exam-Day 4-Option Attempt Policy & 120-Minute QCI-Weighted Pacing Simulator.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def simulate_exam_day_policies(
    mc_draws: np.ndarray,
    unit_cond_acc: np.ndarray,
    target_net_marks: float = 100.0,
    neg_penalty: float = 1.0 / 3.0,
    seed: int = 42,
    omr_option_e_blank_miss_rate: float = 0.0,
) -> Dict[str, Any]:
    """
    Simulates 4 attempt policies across confidence tiers over 25,000 MC draws (4-option, -1/3):
      - conservative: Sure-Shot (p=0.95) + 50/50 (p=0.52)
      - ev_optimal: Sure-Shot + 50/50 + 1-Eliminated (p=0.35 > 0.25 break-even)
      - cutoff_seeking_state_dependent: EV-optimal, adding blind guesses (p=0.25) ONLY if projected < target
      - aggressive_all: attempt all 150
    WP28.3 (F13): Models official BPSC OMR Option-E ("Unattempted") blank-row penalty (-1/3 if neither A-D nor E bubbled).
    """
    rng = np.random.default_rng(seed)
    B, U = mc_draws.shape
    total_q = np.sum(mc_draws, axis=1).astype(float)
    mean_acc = float(np.clip(np.mean(unit_cond_acc), 0.35, 0.92))

    # Tier shares calibrated from mean_acc (sum = 1.0)
    sh_sure = float(np.clip(0.55 * mean_acc, 0.25, 0.65))
    sh_5050 = float(np.clip(0.22, 0.12, 0.30))
    sh_1elim = float(np.clip(0.18, 0.10, 0.25))
    sh_blind = max(0.02, 1.0 - sh_sure - sh_5050 - sh_1elim)

    p_sure, p_5050, p_1elim, p_blind = 0.95, 0.52, 0.35, 0.25

    def _ev_tier(p: float) -> float:
        return p - neg_penalty * (1.0 - p)

    # Small aleatoric outcome noise around each policy's expected net
    noise = rng.normal(0.0, 2.2, size=B)
    miss_rate = float(np.clip(omr_option_e_blank_miss_rate, 0.0, 1.0))
    # Skipped shares for each policy (1 - attempted_share) incur -neg_penalty if candidate forgets Option E
    skip_cons = max(0.0, 1.0 - (sh_sure + sh_5050))
    skip_opt = max(0.0, 1.0 - (sh_sure + sh_5050 + sh_1elim))

    ev_cons = total_q * (sh_sure * _ev_tier(p_sure) + sh_5050 * _ev_tier(p_5050) - skip_cons * miss_rate * neg_penalty)
    ev_opt = total_q * (sh_sure * _ev_tier(p_sure) + sh_5050 * _ev_tier(p_5050) + sh_1elim * _ev_tier(p_1elim) - skip_opt * miss_rate * neg_penalty)
    # State-dependent adds blind guesses (zero EV, higher variance) when behind target
    need_gamble = ev_opt < float(target_net_marks)
    gamble_noise = rng.normal(0.0, 4.5, size=B)
    ev_state = np.where(need_gamble, ev_opt + gamble_noise, ev_opt)
    ev_aggr = ev_opt + total_q * (sh_blind * _ev_tier(p_blind)) + gamble_noise

    policies = {}
    for name, arr_raw in [
        ("conservative", ev_cons + noise),
        ("ev_optimal", ev_opt + noise),
        ("cutoff_seeking_state_dependent", ev_state + noise),
        ("aggressive_all", ev_aggr + noise),
    ]:
        arr = np.clip(arr_raw, -50.0, 150.0)
        policies[name] = {
            "expected_net": round(float(np.mean(arr)), 2),
            "p10": round(float(np.quantile(arr, 0.10)), 2),
            "p50": round(float(np.quantile(arr, 0.50)), 2),
            "p90": round(float(np.quantile(arr, 0.90)), 2),
            "prob_clear_cutoff": round(float(np.mean(arr >= float(target_net_marks))), 4),
        }

    # Sensitivity sweep over unbubbled-Option-E miss rates [0%, 2%, 5%]
    mean_q = float(np.mean(total_q))
    omr_sweep = {}
    for mr in [0.0, 0.02, 0.05]:
        omr_sweep[f"{int(mr*100)}pct"] = {
            "ev_optimal_drag_marks": round(mean_q * skip_opt * mr * neg_penalty, 3),
            "conservative_drag_marks": round(mean_q * skip_cons * mr * neg_penalty, 3),
        }

    return {
        "target_net_marks": float(target_net_marks),
        "omr_option_e_blank_miss_rate": miss_rate,
        "omr_blank_penalty_sweep": omr_sweep,
        "tier_shares": {
            "sure_shot": round(sh_sure, 3),
            "fifty_fifty": round(sh_5050, 3),
            "one_eliminated": round(sh_1elim, 3),
            "blind_guess": round(sh_blind, 3),
        },
        "policies": policies,
    }


def build_120min_pacing_table(
    subject_rows: List[Dict[str, Any]],
    unit_briefs: List[Dict[str, Any]],
    total_minutes: float = 120.0,
    omr_buffer_minutes: float = 10.0,
) -> Dict[str, Any]:
    """Allocates 110 active minutes + 10 min OMR/review buffer proportional to expected_q * qci_post68."""
    active_mins = max(60.0, float(total_minutes) - float(omr_buffer_minutes))
    qci_by_subj: Dict[str, List[float]] = {}
    for b in unit_briefs:
        sid = str(b.get("subject_id", ""))
        qci_by_subj.setdefault(sid, []).append(float(b.get("qci_post68", 1.15)))

    loads = []
    for s in subject_rows:
        sid = str(s["subject_id"])
        eq = float(s["expected_count"])
        qci_s = float(np.mean(qci_by_subj.get(sid, [1.15])))
        loads.append((sid, eq, qci_s, max(0.1, eq * qci_s)))

    tot_load = sum(x[3] for x in loads)
    table = []
    for sid, eq, qci_s, ld in loads:
        mins = round(active_mins * (ld / max(1e-9, tot_load)), 1)
        table.append({
            "subject_id": sid,
            "expected_questions": round(eq, 2),
            "avg_qci_post68": round(qci_s, 3),
            "allocated_minutes": mins,
            "sec_per_question": round((mins * 60.0) / max(1.0, eq), 1),
        })
    return {
        "total_minutes": float(total_minutes),
        "active_solving_minutes": active_mins,
        "omr_review_buffer_minutes": float(omr_buffer_minutes),
        "by_subject": sorted(table, key=lambda r: -r["allocated_minutes"]),
    }


def option_marks(accuracy, loss_aversion=1.):
    if loss_aversion <= 0:
        raise ValueError("Loss aversion must be positive")
    p = np.asarray(accuracy)
    return np.where(p >= loss_aversion/(3+loss_aversion), (4*p-1)/3, 0.)


def execution_variance(accuracy):
    return (16/9)*accuracy*(1-accuracy)
