"""
scripts/rerun_sensitivity_measured_noise.py
Round 3 (P9.2): Re-runs Stage 3 sensitivity using the empirical weighted error rate
and confusion matrix from data/processed/measured_label_error.json (instead of uniform flips).
"""

from __future__ import annotations

import argparse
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

from core.forecasting.master_forecaster import run_master_forecast
from core.syllabus.registry import CanonicalBPSCRegistry


def run_measured_noise_sweep(measured_json: Path, n_seeds: int = 5) -> Dict[str, Any]:
    m_err = json.loads(measured_json.read_text(encoding="utf-8"))
    err_rate = float(m_err["weighted_error_rate"])
    conf_pairs = m_err.get("confusion_pairs", [])

    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    cfg = yaml.safe_load((REPO_ROOT / "config" / "engine_config.yaml").read_text(encoding="utf-8"))
    cycle_rules = yaml.safe_load((REPO_ROOT / "config" / "bpsc_cycle_rules.yaml").read_text(encoding="utf-8"))
    master = json.loads((REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json").read_text(encoding="utf-8"))
    df_cls = pd.read_csv(REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv")

    base_u = {u["unit_id"]: float(u["expected_q_reconciled"]) for u in master["unit_forecast"]["units"]}
    unit_ids = [u["unit_id"] for u in reg.get_units()]
    unit_subj_map = {u["unit_id"]: u["subject_id"] for u in reg.get_units()}
    sts_by_u: Dict[str, List[str]] = {}
    for st in reg.get_subtopics():
        sts_by_u.setdefault(st["unit_id"], []).append(st["subtopic_id"])

    # Empirical confusion weights per engine_unit -> target_unit
    conf_by_u: Dict[str, Dict[str, float]] = {}
    for cp in conf_pairs:
        src, dst, wt = str(cp["engine_unit"]), str(cp["human_label"]), float(cp["weighted_count"])
        if dst in unit_subj_map and src != dst:
            conf_by_u.setdefault(src, {})[dst] = wt

    max_deltas = {uid: 0.0 for uid in unit_ids}
    for sd in range(42, 42 + n_seeds):
        rng = np.random.default_rng(sd)
        dfn = df_cls.copy()
        active_idx = dfn.index[~dfn["is_deleted"].astype(bool)].to_numpy()
        flips = active_idx[rng.random(len(active_idx)) < err_rate]
        for r_i in flips:
            cur_u = str(dfn.at[r_i, "unit_id"])
            cur_s = str(dfn.at[r_i, "subject_id"])
            if cur_u in conf_by_u and conf_by_u[cur_u]:
                cands = list(conf_by_u[cur_u].keys())
                probs = np.array([conf_by_u[cur_u][k] for k in cands], dtype=float)
                probs /= np.sum(probs)
                new_u = cands[int(rng.choice(len(cands), p=probs))]
            else:
                cands = [u for u in unit_ids if unit_subj_map[u] == cur_s and u != cur_u]
                new_u = cands[int(rng.integers(0, len(cands)))] if cands else cur_u
            dfn.at[r_i, "unit_id"] = new_u
            dfn.at[r_i, "subject_id"] = unit_subj_map.get(new_u, cur_s)
            st_cands = sts_by_u.get(new_u, [])
            if st_cands:
                dfn.at[r_i, "subtopic_id"] = st_cands[int(rng.integers(0, len(st_cands)))]

        res = run_master_forecast(dfn, reg, cfg, cycle_rules, fast_stage3_only=True)
        for u in res["gp_final"]["units"]:
            uid = u["unit_id"]
            max_deltas[uid] = max(max_deltas[uid], abs(float(u["expected_q_reconciled"]) - base_u[uid]))

    fragile = [uid for uid, d in max_deltas.items() if d >= 1.0]
    return {
        "measured_error_rate": err_rate,
        "n_seeds": n_seeds,
        "max_unit_delta_q": round(max(max_deltas.values()), 4),
        "units_exceeding_1q": fragile,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured", type=Path, default=REPO_ROOT / "data" / "processed" / "measured_label_error.json")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    out = run_measured_noise_sweep(args.measured, args.seeds)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
