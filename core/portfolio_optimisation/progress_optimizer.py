"""
core/portfolio_optimisation/progress_optimizer.py
Interactive Personal Study-Progress & "Next Best Unit" Optimizer (Assumption-Free).
Computes live telemetry for any user-selected studied unit set S_done under M(S) = sum_{u in S} Q_u
and ranks every remaining unstudied unit u not in S_done by marginal expected marks,
marginal historical floor, marginal CVaR-10%, and marginal cutoff-clearance lift.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np


DEFAULT_PROGRESS_REL = Path("data") / "user_progress" / "studied_units.json"


def load_studied_units(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"studied_unit_ids": [], "studied_subtopic_ids": []}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "studied_unit_ids": [str(x) for x in data.get("studied_unit_ids", [])],
        "studied_subtopic_ids": [str(x) for x in data.get("studied_subtopic_ids", [])],
    }


def save_studied_units(path: Path, studied_unit_ids: List[str], studied_subtopic_ids: Optional[List[str]] = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "studied_unit_ids": sorted(set(str(x) for x in studied_unit_ids)),
        "studied_subtopic_ids": sorted(set(str(x) for x in (studied_subtopic_ids or []))),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def _portfolio_stats(
    indices: List[int],
    mc_draws: np.ndarray,
    q_hist_norm: np.ndarray,
    target_goal: float,
    cvar_alpha: float = 0.10,
) -> Dict[str, Any]:
    if not indices:
        return {
            "expected_score": 0.0,
            "p10_score": 0.0,
            "p50_score": 0.0,
            "p90_score": 0.0,
            "cvar_10_score": 0.0,
            "hist_worst_score": 0.0,
            "cutoff_clearance_prob": 0.0 if target_goal > 0 else 1.0,
            "per_paper_scores": [0.0] * q_hist_norm.shape[0],
        }
    mc_sum = np.sum(mc_draws[:, indices], axis=1).astype(float)
    hist_vec = np.sum(q_hist_norm[:, indices], axis=1).astype(float)
    tail_cut = np.percentile(mc_sum, cvar_alpha * 100.0)
    cvar_val = float(np.mean(mc_sum[mc_sum <= tail_cut]))
    return {
        "expected_score": float(np.mean(mc_sum)),
        "p10_score": float(np.percentile(mc_sum, 10)),
        "p50_score": float(np.percentile(mc_sum, 50)),
        "p90_score": float(np.percentile(mc_sum, 90)),
        "cvar_10_score": cvar_val,
        "hist_worst_score": float(np.min(hist_vec)),
        "cutoff_clearance_prob": float(np.mean(mc_sum >= target_goal)),
        "per_paper_scores": [round(float(x), 2) for x in hist_vec],
    }


def evaluate_studied_and_next_best(
    studied_unit_ids: List[str],
    unit_ids: List[str],
    unit_names: Dict[str, str],
    unit_subtopic_counts: Dict[str, int],
    mc_draws: np.ndarray,
    q_hist_norm: np.ndarray,
    exam_cycles: List[str],
    target_goal: float,
    cvar_alpha: float = 0.10,
) -> Dict[str, Any]:
    """
    Computes live score telemetry for studied set S_done and ranks every remaining
    unstudied unit u not in S_done by marginal expected gain, floor gain, and CVaR lift.
    """
    uid_to_idx = {uid: i for i, uid in enumerate(unit_ids)}
    done_set: Set[str] = {uid for uid in studied_unit_ids if uid in uid_to_idx}
    done_idx = sorted(uid_to_idx[uid] for uid in done_set)

    base = _portfolio_stats(done_idx, mc_draws, q_hist_norm, target_goal=target_goal, cvar_alpha=cvar_alpha)
    per_paper = [
        {"exam_cycle": cyc, "realized_norm_score": sc}
        for cyc, sc in zip(exam_cycles, base["per_paper_scores"])
    ]

    next_rows: List[Dict[str, Any]] = []
    for uid in unit_ids:
        if uid in done_set:
            continue
        cand_idx = done_idx + [uid_to_idx[uid]]
        cand = _portfolio_stats(cand_idx, mc_draws, q_hist_norm, target_goal=target_goal, cvar_alpha=cvar_alpha)
        d_exp = cand["expected_score"] - base["expected_score"]
        st_cnt = max(1, int(unit_subtopic_counts.get(uid, 1)))
        next_rows.append({
            "unit_id": uid,
            "unit_name": unit_names.get(uid, uid),
            "delta_expected": round(d_exp, 4),
            "delta_hist_floor": round(cand["hist_worst_score"] - base["hist_worst_score"], 2),
            "delta_cvar10": round(cand["cvar_10_score"] - base["cvar_10_score"], 2),
            "delta_cutoff_prob": round(cand["cutoff_clearance_prob"] - base["cutoff_clearance_prob"], 4),
            "new_expected_score": round(cand["expected_score"], 2),
            "observable_subtopics": st_cnt,
            "observable_subtopic_density": round(d_exp / st_cnt, 4),
        })

    next_rows.sort(key=lambda r: (-r["delta_expected"], -r["delta_hist_floor"], r["unit_id"]))
    return {
        "studied_count": len(done_idx),
        "total_units": len(unit_ids),
        "studied_unit_ids": [unit_ids[i] for i in done_idx],
        "target_goal": float(target_goal),
        "expected_score": round(base["expected_score"], 2),
        "surplus_vs_goal": round(base["expected_score"] - float(target_goal), 2),
        "p10_score": round(base["p10_score"], 2),
        "p50_score": round(base["p50_score"], 2),
        "p90_score": round(base["p90_score"], 2),
        "cvar_10_score": round(base["cvar_10_score"], 2),
        "hist_worst_score": round(base["hist_worst_score"], 2),
        "cutoff_clearance_prob": round(base["cutoff_clearance_prob"], 4),
        "per_paper_realized": per_paper,
        "next_best_units": next_rows,
    }


def net_yield_per_question(
    attempt_rate: float,
    cond_accuracy: float,
    neg_penalty: float = 1.0 / 3.0,
) -> float:
    """
    WP9 exact negative-marking net marks per question (four answer choices, explicit E skip):
      eta(a, p) = a * (p - gamma * (1 - p)) = a * ((1 + gamma) * p - gamma)
    """
    a = float(np.clip(attempt_rate, 0.0, 1.0))
    p = float(np.clip(cond_accuracy, 0.0, 1.0))
    g = float(max(0.0, neg_penalty))
    return float(a * (p - g * (1.0 - p)))


def elimination_ev(num_options_remaining: int, neg_penalty: float = 1.0 / 3.0) -> float:
    """Expected net marks of random guessing among m remaining options under -gamma penalty."""
    m = max(1, int(num_options_remaining))
    p = 1.0 / float(m)
    return float(p - float(neg_penalty) * (1.0 - p))


def load_or_init_prep_state(
    path: Path,
    gp_units: List[Dict[str, Any]],
    unit_names: Dict[str, str],
    unit_subtopic_counts: Dict[str, int],
    realistic_cfg: Optional[Dict[str, Any]] = None,
) -> "pd.DataFrame":
    """WP10: Loads data/personal/prep_state.csv (outside data/registry/), auto-creating template if missing."""
    import pandas as pd

    rcfg = realistic_cfg or {}
    def_ba = float(rcfg.get("default_base_attempt_rate", 0.45))
    def_bp = float(rcfg.get("default_base_cond_accuracy", 0.50))
    def_ta = float(rcfg.get("default_target_attempt_rate", 0.90))
    def_tp = float(rcfg.get("default_target_cond_accuracy", 0.85))
    s_ba = rcfg.get("subject_base_attempt_rate", {}) or {}
    s_bp = rcfg.get("subject_base_cond_accuracy", {}) or {}
    s_ta = rcfg.get("subject_target_attempt_rate", {}) or {}
    s_tp = rcfg.get("subject_target_cond_accuracy", {}) or {}

    defaults_by_uid = {}
    for u in gp_units:
        uid = u["unit_id"]
        sid = u["subject_id"]
        st_cnt = max(1, int(unit_subtopic_counts.get(uid, 1)))
        # Sensible initial hour estimate scaled by subtopic breadth (~3.5 hrs/subtopic, bounded [4, 24])
        est_hrs = round(float(np.clip(st_cnt * 3.5, 4.0, 24.0)), 1)
        defaults_by_uid[uid] = {
            "unit_id": uid,
            "subject_id": sid,
            "unit_name": unit_names.get(uid, uid),
            "observable_subtopics": st_cnt,
            "est_hours_to_target": est_hrs,
            "current_attempt_rate": float(s_ba.get(sid, def_ba)),
            "current_cond_accuracy": float(s_bp.get(sid, def_bp)),
            "target_attempt_rate": float(s_ta.get(sid, def_ta)),
            "target_cond_accuracy": float(s_tp.get(sid, def_tp)),
            "status": "untouched",
        }

    if path.exists():
        df = pd.read_csv(path)
        existing = {str(r["unit_id"]): r.to_dict() for _, r in df.iterrows() if str(r.get("unit_id", "")) in defaults_by_uid}
        rows = [existing.get(uid, d) for uid, d in defaults_by_uid.items()]
        return pd.DataFrame(rows)

    path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(list(defaults_by_uid.values()))
    out_df.to_csv(path, index=False)
    return out_df


def score_realistic_net(
    studied_unit_ids: List[str],
    gp_units: List[Dict[str, Any]],
    realistic_cfg: Optional[Dict[str, Any]] = None,
    prep_state_df: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    WP9 exact negative-marking net expected score:
      NetScore = sum_{u} E[Q_u] * (eta_base + I(u in studied) * (eta_target - eta_base))
    """
    rcfg = realistic_cfg or {}
    neg_pen = float(rcfg.get("negative_marking_penalty", 1.0 / 3.0))
    def_ba = float(rcfg.get("default_base_attempt_rate", 0.45))
    def_bp = float(rcfg.get("default_base_cond_accuracy", 0.50))
    def_ta = float(rcfg.get("default_target_attempt_rate", 0.90))
    def_tp = float(rcfg.get("default_target_cond_accuracy", 0.85))
    s_ba = rcfg.get("subject_base_attempt_rate", {}) or {}
    s_bp = rcfg.get("subject_base_cond_accuracy", {}) or {}
    s_ta = rcfg.get("subject_target_attempt_rate", {}) or {}
    s_tp = rcfg.get("subject_target_cond_accuracy", {}) or {}

    prep_map = {}
    if prep_state_df is not None and len(prep_state_df) > 0:
        prep_map = {str(r["unit_id"]): r for _, r in prep_state_df.iterrows()}

    done = set(str(x) for x in studied_unit_ids)
    total_net = 0.0
    studied_only_net = 0.0
    for u in gp_units:
        uid = u["unit_id"]
        sid = u["subject_id"]
        if uid in prep_map:
            pr = prep_map[uid]
            ba = float(pr.get("current_attempt_rate", s_ba.get(sid, def_ba)))
            bp = float(pr.get("current_cond_accuracy", s_bp.get(sid, def_bp)))
            ta = float(pr.get("target_attempt_rate", s_ta.get(sid, def_ta)))
            tp = float(pr.get("target_cond_accuracy", s_tp.get(sid, def_tp)))
        else:
            ba = float(s_ba.get(sid, def_ba))
            bp = float(s_bp.get(sid, def_bp))
            ta = float(s_ta.get(sid, def_ta))
            tp = float(s_tp.get(sid, def_tp))
        eta_base = net_yield_per_question(ba, bp, neg_pen)
        eta_targ = net_yield_per_question(ta, tp, neg_pen)
        eq = float(u["expected_yield"])
        if uid in done:
            total_net += eq * eta_targ
            studied_only_net += eq * eta_targ
        else:
            total_net += eq * eta_base
    return {
        "studied_count": len(done),
        "expected_net_score": round(total_net, 2),
        "studied_units_net_contribution": round(studied_only_net, 2),
    }
