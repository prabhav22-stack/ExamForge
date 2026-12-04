"""
core/forecasting/rebound_detector.py
WP17: Examiner Cooldown / Renewal Detector (REBOUND_WATCH & OVER_SATURATED_71ST).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def compute_rebound_signals(
    counts_by_cycle_group: np.ndarray,
    item_ids: List[str],
    prob_bb_ge_1_map: Dict[str, float],
) -> Dict[str, Dict[str, Any]]:
    """
    counts_by_cycle_group: shape (G, M) ordered chronologically from earliest (66th) to latest (71st).
    """
    Q = np.asarray(counts_by_cycle_group, dtype=float)
    G, M = Q.shape
    out: Dict[str, Dict[str, Any]] = {}

    for j, iid in enumerate(item_ids):
        col = Q[:, j]
        seen_idx = [t for t in range(G) if col[t] > 0]
        cycles_appeared = len(seen_idx)
        if not seen_idx:
            cycles_since = G
        else:
            cycles_since = (G - 1) - seen_idx[-1]

        if len(seen_idx) >= 2:
            gaps = [seen_idx[k] - seen_idx[k - 1] for k in range(1, len(seen_idx))]
            mean_gap = float(np.mean(gaps))
        else:
            mean_gap = float(G)

        due_ratio = float(cycles_since / max(mean_gap, 1.0))
        p_bb = float(prob_bb_ge_1_map.get(iid, 0.0))
        rebound_watch = bool(cycles_appeared >= 3 and p_bb >= 0.45 and cycles_since >= 1)

        count_last = float(col[-1]) if G >= 1 else 0.0
        non_last_mean = float(np.mean(col[:-1])) if G >= 2 else 0.0
        over_sat = bool(count_last >= 3.0 and count_last >= 3.0 * non_last_mean)

        out[iid] = {
            "cycles_appeared": cycles_appeared,
            "cycles_since_last_seen": int(cycles_since),
            "mean_inter_arrival_gap": round(mean_gap, 3),
            "due_ratio": round(due_ratio, 3),
            "rebound_watch": rebound_watch,
            "over_saturated_71st": over_sat,
        }
    return out
