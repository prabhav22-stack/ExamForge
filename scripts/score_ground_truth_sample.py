"""
scripts/score_ground_truth_sample.py
Round 3 (P9.1 & P9.3): Scores a partially (>=40 rows) or fully (120 rows) labelled
outputs/round2_label_ground_truth_sample_120.csv using Horvitz-Thompson survey weights
(1 / inclusion_prob) and effective-sample Wilson 95% CIs.
Exports: data/processed/measured_label_error.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def _wilson_ci(p_hat: float, n_eff: float, z: float = 1.96) -> tuple[float, float]:
    if n_eff <= 0:
        return (0.0, 1.0)
    denom = 1.0 + (z ** 2) / n_eff
    center = (p_hat + (z ** 2) / (2.0 * n_eff)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + (z ** 2) / (4.0 * n_eff)) / n_eff)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def score_ground_truth(csv_path: Path, out_json_path: Path) -> Dict[str, Any]:
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    df["sampling_weight"] = pd.to_numeric(df.get("sampling_weight", 1.0), errors="coerce").fillna(1.0)

    labelled = df[df["human_label"].str.strip() != ""].copy()
    n_lab = len(labelled)
    if n_lab < 40:
        raise ValueError(f"Need at least 40 labelled rows for valid estimate; got {n_lab}")

    # Unit-level error (human_label compared against engine_unit, or subject:unit)
    labelled["is_error"] = (labelled["human_label"].str.strip() != labelled["engine_unit"].str.strip()).astype(float)

    # Re-scale weights within subject strata if partially labelled so stratum totals stay unbiased
    if n_lab < len(df):
        full_w_by_s = df.groupby("engine_subject")["sampling_weight"].sum().to_dict()
        lab_w_by_s = labelled.groupby("engine_subject")["sampling_weight"].sum().to_dict()
        labelled["adj_weight"] = labelled.apply(
            lambda r: float(r["sampling_weight"]) * (full_w_by_s.get(r["engine_subject"], 1.0) / max(1e-9, lab_w_by_s.get(r["engine_subject"], 1.0))),
            axis=1,
        )
    else:
        labelled["adj_weight"] = labelled["sampling_weight"]

    w = labelled["adj_weight"].to_numpy(dtype=float)
    e = labelled["is_error"].to_numpy(dtype=float)
    p_hat = float(np.sum(w * e) / max(1e-12, float(np.sum(w))))
    n_kish = float((np.sum(w) ** 2) / max(1e-12, float(np.sum(w ** 2))))
    ci_lo, ci_hi = _wilson_ci(p_hat, n_kish, z=1.96)

    by_subject = {}
    for sid, sub in labelled.groupby("engine_subject"):
        ws = sub["adj_weight"].to_numpy(dtype=float)
        es = sub["is_error"].to_numpy(dtype=float)
        by_subject[str(sid)] = {
            "n_labelled": int(len(sub)),
            "weighted_error_rate": round(float(np.sum(ws * es) / max(1e-12, float(np.sum(ws)))), 4),
        }

    by_tier = {}
    for tier, sub in labelled.groupby("classification_tier"):
        wt = sub["adj_weight"].to_numpy(dtype=float)
        et = sub["is_error"].to_numpy(dtype=float)
        by_tier[str(tier)] = {
            "n_labelled": int(len(sub)),
            "weighted_error_rate": round(float(np.sum(wt * et) / max(1e-12, float(np.sum(wt)))), 4),
        }

    errs = labelled[labelled["is_error"] > 0.5]
    conf_pairs = []
    if not errs.empty:
        grp = errs.groupby(["engine_unit", "human_label"])["adj_weight"].sum().reset_index().sort_values("adj_weight", ascending=False)
        for _, r in grp.iterrows():
            conf_pairs.append({
                "engine_unit": str(r["engine_unit"]),
                "human_label": str(r["human_label"]),
                "weighted_count": round(float(r["adj_weight"]), 4),
            })

    out = {
        "n_total_sample": int(len(df)),
        "n_labelled": int(n_lab),
        "is_partial": bool(n_lab < len(df)),
        "effective_kish_n": round(n_kish, 2),
        "weighted_error_rate": round(p_hat, 4),
        "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "by_subject": by_subject,
        "by_tier": by_tier,
        "confusion_pairs": conf_pairs,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=REPO_ROOT / "outputs" / "round2_label_ground_truth_sample_120.csv")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "processed" / "measured_label_error.json")
    args = ap.parse_args()
    res = score_ground_truth(args.csv, args.out)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
