"""
core/portfolio_optimisation/mock_tracker.py
WP19: Closed-Loop Mock-Test Bayesian Proficiency Updater.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from core.portfolio_optimisation.progress_optimizer import net_yield_per_question


MOCK_COLUMNS = ["mock_id", "date", "scope_type", "scope_id", "total_qs", "attempted", "correct", "wrong"]


def load_or_init_mock_logs(mock_path: Path) -> pd.DataFrame:
    if not mock_path.exists():
        mock_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(columns=MOCK_COLUMNS)
        df.to_csv(mock_path, index=False)
        return df
    df = pd.read_csv(mock_path)
    for col in MOCK_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col in {"mock_id", "date", "scope_type", "scope_id"} else 0
    return df


def update_proficiency_from_mocks(
    prep_state_df: pd.DataFrame,
    mock_logs_df: pd.DataFrame,
    mc_draws: np.ndarray,
    unit_ids: List[str],
    unit_subjects: List[str],
    target_net_marks: float = 100.0,
    neg_penalty: float = 1.0 / 3.0,
    prior_strength: float = 10.0,
    recency_decay: float = 0.85,
) -> Dict[str, Any]:
    """
    Runs recency-weighted conjugate Beta-Binomial updating over prior (attempt_rate, cond_accuracy)
    from prep_state_df and returns updated eta_curr, live exam-today distribution, and bleed units.
    """
    ps = prep_state_df.set_index("unit_id") if not prep_state_df.empty else pd.DataFrame()
    U = len(unit_ids)
    a_post = np.zeros(U, dtype=float)
    p_post = np.zeros(U, dtype=float)
    bleed_by_unit: Dict[str, float] = {uid: 0.0 for uid in unit_ids}

    for ui, uid in enumerate(unit_ids):
        sid = unit_subjects[ui]
        if uid in ps.index:
            a0 = float(ps.loc[uid, "current_attempt_rate"])
            p0 = float(ps.loc[uid, "current_cond_accuracy"])
        else:
            a0, p0 = 0.45, 0.50

        alpha_p = prior_strength * p0
        beta_p = prior_strength * (1.0 - p0)
        alpha_a = prior_strength * a0
        beta_a = prior_strength * (1.0 - a0)

        if not mock_logs_df.empty:
            sub = mock_logs_df[
                ((mock_logs_df["scope_type"] == "unit") & (mock_logs_df["scope_id"] == uid))
                | ((mock_logs_df["scope_type"] == "subject") & (mock_logs_df["scope_id"] == sid))
            ].copy()
            if not sub.empty:
                sub = sub.sort_values("date")
                n_m = len(sub)
                for idx_m, (_, r) in enumerate(sub.iterrows()):
                    w_m = float(recency_decay ** (n_m - 1 - idx_m))
                    if str(r["scope_type"]) == "subject":
                        w_m *= 0.35
                    tot = max(0.0, float(r.get("total_qs", 0.0)))
                    att = max(0.0, float(r.get("attempted", 0.0)))
                    cor = max(0.0, float(r.get("correct", 0.0)))
                    wrg = max(0.0, float(r.get("wrong", 0.0)))
                    alpha_p += w_m * cor
                    beta_p += w_m * wrg
                    alpha_a += w_m * att
                    beta_a += w_m * max(0.0, tot - att)
                    if str(r["scope_type"]) == "unit":
                        bleed_by_unit[uid] += wrg * neg_penalty

        a_post[ui] = float(np.clip(alpha_a / max(1e-9, alpha_a + beta_a), 0.05, 0.98))
        p_post[ui] = float(np.clip(alpha_p / max(1e-9, alpha_p + beta_p), 0.05, 0.98))

    eta_updated = np.array(
        [net_yield_per_question(a_post[i], p_post[i], neg_penalty) for i in range(U)],
        dtype=float,
    )
    today_draws = mc_draws @ eta_updated
    bleed_ranked = [
        {"unit_id": uid, "negative_marking_bleed": round(val, 3)}
        for uid, val in sorted(bleed_by_unit.items(), key=lambda kv: (-kv[1], kv[0]))
        if val > 0
    ]

    return {
        "n_mock_rows": int(len(mock_logs_df)),
        "updated_attempt_rates": a_post.tolist(),
        "updated_cond_accuracies": p_post.tolist(),
        "updated_eta_curr": eta_updated.tolist(),
        "if_exam_were_today": {
            "expected_net": round(float(np.mean(today_draws)), 2),
            "p10": round(float(np.quantile(today_draws, 0.10)), 2),
            "p50": round(float(np.quantile(today_draws, 0.50)), 2),
            "p90": round(float(np.quantile(today_draws, 0.90)), 2),
            "prob_clear_cutoff": round(float(np.mean(today_draws >= float(target_net_marks))), 4),
        },
        "top_negative_bleed_units": bleed_ranked[:10],
    }
