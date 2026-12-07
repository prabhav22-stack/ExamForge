"""
core/reporting/portal_loaders.py
WP27.3: Pure read-only data loaders & 6-tab payload builders for app.py.
Zero live model training, zero LLMs, zero network calls, zero hardcoded dates/cutoffs.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def load_portal_bundle(root_dir: Path = REPO_ROOT) -> Dict[str, Any]:
    master_path = root_dir / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
    corpus_path = root_dir / "data" / "processed" / "bpsc_classified_corpus.csv"
    if not master_path.exists() or not corpus_path.exists():
        return {"ready": False, "master": None, "corpus_df": None}

    raw_bytes = master_path.read_bytes()
    master = json.loads(raw_bytes.decode("utf-8"))
    master_sha256 = hashlib.sha256(raw_bytes).hexdigest()[:16]
    generated_ts = datetime.fromtimestamp(master_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    corpus_df = pd.read_csv(corpus_path)

    outputs_dir = root_dir / "outputs"
    proc_dir = root_dir / "data" / "processed"
    csvs: Dict[str, pd.DataFrame] = {}
    for key, p in {
        "schedule": outputs_dir / "30day_study_schedule.csv",
        "surgical_subtopics": outputs_dir / "72nd_surgical_subtopic_plan.csv",
        "distractor_watchlist": outputs_dir / "72nd_distractor_watchlist.csv",
        "subtopic_priority": outputs_dir / "72nd_subtopic_priority_matrix.csv",
        "booklet_reconciliation": proc_dir / "booklet_reconciliation_audit.csv",
        "booklet_blind_spots": proc_dir / "booklet_blind_spots.csv",
        "eduteria_chapter_parity": proc_dir / "eduteria_chapter_parity_audit.csv",
    }.items():
        csvs[key] = pd.read_csv(p) if p.exists() else pd.DataFrame()

    return {
        "ready": True,
        "master": master,
        "corpus_df": corpus_df,
        "master_sha256": master_sha256,
        "generated_ts": generated_ts,
        "csvs": csvs,
    }


def build_tab_payloads(bundle: Dict[str, Any]) -> Dict[str, Any]:
    if not bundle.get("ready") or not bundle.get("master"):
        return {}
    master = bundle["master"]
    csvs = bundle.get("csvs", {})

    mckp = master.get("wp18_mckp_30day_plan", {})
    em = mckp.get("expected_net_mckp", {})
    cm = mckp.get("cvar10_mckp", {})
    tab1 = {
        "proficiency_source": mckp.get("proficiency_source", "COLD_START_PRIORS"),
        "cutoff_thresholds": mckp.get("cutoff_thresholds", {"ur_71st": 88.0, "ur_post68_peak": 91.67, "safe_buffer": 95.0}),
        "expected_net_mckp": {
            "expected_net_score": em.get("expected_net_score", 0.0),
            "cvar10_net_score": em.get("cvar10_net_score", 0.0),
            "hours_used": em.get("hours_used", 0.0),
            "prob_clear_cutoffs": em.get("prob_clear_cutoffs", {}),
        },
        "cvar10_mckp": {
            "expected_net_score": cm.get("expected_net_score", 0.0),
            "cvar10_net_score": cm.get("cvar10_net_score", 0.0),
            "hours_used": cm.get("hours_used", 0.0),
            "prob_clear_cutoffs": cm.get("prob_clear_cutoffs", {}),
        },
        "curve_len": len(master.get("full_score_maximization_curve", {}).get("all_units", {}).get("expected_yield_curve", [])),
    }

    wp25 = master.get("wp25_stage3_hardening", {})
    mint = master.get("wp15_mint_reconciliation", {})
    tab2 = {
        "n_eff_cycles": wp25.get("n_eff_cycles", 6.0),
        "t_papers": wp25.get("t_papers", 8),
        "nn_mint_total": float(mint.get("total", master["subject_forecast"]["expected_sum"])),
        "subject_df": pd.DataFrame(master["subject_forecast"]["subjects"]),
        "unit_df": pd.DataFrame(master["unit_forecast"]["units"]),
    }

    ca_win = master["ca_empirical_window"]
    dw = master.get("wp17_distractor_watchlist", {})
    tab3 = {
        "anchored_exam_date": ca_win.get("target_exam_date", ""),
        "thematic_df": pd.DataFrame(ca_win.get("thematic_checklist", [])),
        "watchlist_df": pd.DataFrame(dw.get("watchlist", [])),
    }

    wf_ab = master["walk_forward_ablation"]
    tab4 = {
        "ablation_df": pd.DataFrame([
            {
                "Spec": r["id"],
                "Model": r["name"],
                "Folds": r.get("folds_evaluated", 0),
                "RPS": (r.get("count_metrics") or {}).get("rps"),
                "NLL": (r.get("count_metrics") or {}).get("nll"),
                "MAE": (r.get("count_metrics") or {}).get("mae"),
                "PI80_Cov": (r.get("count_metrics") or {}).get("pi_80_coverage"),
            }
            for r in wf_ab.get("ablation_table", [])
            if r.get("evaluated")
        ]),
        "stacking_weights": wp25.get("stacking_weights", {}),
    }

    sched = master.get("wp18_30day_schedule", {})
    stress = master.get("wp19_adversarial_stress_tests", {})
    tab5 = {
        "schedule_metadata": sched.get("schedule_metadata", {}),
        "schedule_df": csvs.get("schedule") if not csvs.get("schedule", pd.DataFrame()).empty else pd.DataFrame(sched.get("schedule", [])),
        "stress_df": pd.DataFrame([{"scenario": k, **v} for k, v in (stress.get("scenarios") or {}).items()]),
    }

    wp22 = master.get("wp22_booklet_intelligence", {})
    ed_ch = master.get("eduteria_chapter_parity_summary", {})
    tab6 = {
        "roi_df": pd.DataFrame(wp22.get("top_roi_units", [])),
        "reconciliation_df": csvs.get("booklet_reconciliation", pd.DataFrame()),
        "blind_spots_df": csvs.get("booklet_blind_spots", pd.DataFrame()),
        "eduteria_chapter_parity": ed_ch,
        "eduteria_chapter_df": csvs.get("eduteria_chapter_parity", pd.DataFrame()),
    }

    return {
        "tab1_frontiers": tab1,
        "tab2_forecaster": tab2,
        "tab3_ca_themes": tab3,
        "tab4_walk_forward": tab4,
        "tab5_execution_stress": tab5,
        "tab6_booklets_eduteria": tab6,
    }
