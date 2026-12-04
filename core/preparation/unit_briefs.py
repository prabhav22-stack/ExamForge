"""
core/preparation/unit_briefs.py
Data-Derived Unit Intelligence Briefs for ALL canonical units dynamically.
Generates empirical PYQ unit intelligence dossiers with strictly factual statistics,
FDR-controlled trends, Bihar integration share, structural archetype mix, and repeat themes.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def build_unit_intelligence_briefs(
    classified_df: pd.DataFrame,
    gp_units: List[Dict[str, Any]],
    bb_units: List[Dict[str, Any]],
    bb_subtopics: List[Dict[str, Any]],
    unit_trends: Dict[str, Dict[str, Any]],
    repeat_clusters: Dict[str, List[Dict[str, Any]]],
    unit_names: Dict[str, str],
    subtopic_names: Dict[str, str],
) -> List[Dict[str, Any]]:
    active = classified_df[~classified_df["is_deleted"].astype(bool)].copy()
    bb_u_map = {x["item_id"]: x for x in bb_units}

    # Group subtopics by unit via classified corpus / BB output
    st_to_unit: Dict[str, str] = {}
    for _, r in active[["subtopic_id", "unit_id"]].drop_duplicates().iterrows():
        if str(r["subtopic_id"]).strip():
            st_to_unit[str(r["subtopic_id"])] = str(r["unit_id"])

    briefs: List[Dict[str, Any]] = []
    for u in gp_units:
        uid = u["unit_id"]
        u_df = active[active["unit_id"] == uid]
        n_q = len(u_df)

        bihar_pct = round(float(u_df["is_bihar_context"].astype(bool).mean() * 100.0), 2) if n_q > 0 else 0.0
        arch_mix = {
            str(k): round(float(v) * 100.0, 1)
            for k, v in u_df["structural_archetype"].value_counts(normalize=True).to_dict().items()
        } if n_q > 0 else {}
        u_post68 = u_df[u_df["exam_date"].astype(str) >= "2023-02-12"] if (n_q > 0 and "exam_date" in u_df.columns) else u_df
        arch_mix_post68 = {
            str(k): round(float(v) * 100.0, 1)
            for k, v in u_post68["structural_archetype"].value_counts(normalize=True).to_dict().items()
        } if len(u_post68) > 0 else arch_mix
        conceptual_archs = {"MULTI_STATEMENT", "ASSERTION_REASON", "CHRONOLOGICAL", "MATCH_LISTS"}
        conceptual_share_p68 = round(float(u_post68["structural_archetype"].isin(conceptual_archs).mean()), 4) if len(u_post68) > 0 else 0.0
        dom_arch_p68 = str(u_post68["structural_archetype"].value_counts().index[0]) if len(u_post68) > 0 else "DIRECT_FACTUAL"
        if u["subject_id"] == "CURRENT_AFFAIRS":
            study_mode = "CA Beat Digest + Budget/Survey Tables"
        elif u["subject_id"] == "MENTAL_ABILITY":
            study_mode = "Formula + PYQ Timed Drill"
        elif conceptual_share_p68 >= 0.35:
            study_mode = "NCERT Conceptual + Elimination Practice"
        else:
            study_mode = "Fact-Sheet / Ghatna Chakra / Chronology Drill"

        # Subtopics belonging to this unit ranked by Beta-Binomial posterior probability
        u_subtopics = [
            {
                "subtopic_id": st["item_id"],
                "subtopic_name": subtopic_names.get(st["item_id"], st["item_id"]),
                "prob_bb_ge_1": st["prob_bb_ge_1"],
                "ci_90_lower": st["ci_90_lower"],
                "ci_90_upper": st["ci_90_upper"],
                "appearances_k": st["appearances_k"],
            }
            for st in bb_subtopics
            if st_to_unit.get(st["item_id"]) == uid or st["item_id"].startswith(uid.split("_")[0] + "_") and st["subject_id"] == u["subject_id"]
        ]
        # Exact subtopic filter from corpus if matched, else fallback cleanly
        corpus_sts = set(u_df["subtopic_id"].dropna().astype(str).tolist())
        exact_sts = [st for st in bb_subtopics if st["item_id"] in corpus_sts]
        ranked_sts = sorted(
            [
                {
                    "subtopic_id": st["item_id"],
                    "subtopic_name": subtopic_names.get(st["item_id"], st["item_id"]),
                    "prob_bb_ge_1": st["prob_bb_ge_1"],
                    "appearances_k": st["appearances_k"],
                }
                for st in exact_sts
            ],
            key=lambda x: (-x["prob_bb_ge_1"], -x["appearances_k"]),
        )

        rep_pyqs = [
            {
                "exam_cycle": str(r["exam_cycle"]),
                "q_num": int(r["q_num"]),
                "question_text": str(r["question_text"])[:240],
                "structural_archetype": str(r["structural_archetype"]),
            }
            for _, r in u_df.sort_values(["exam_date", "q_num"], ascending=[False, True]).head(5).iterrows()
        ]

        bb_rec = bb_u_map.get(uid, {})
        tr_rec = unit_trends.get(uid, {})

        u_pre68 = u_df[u_df["exam_date"].astype(str) < "2023-02-12"]
        if "qci_score" in u_df.columns:
            qci_pre = float(u_pre68["qci_score"].mean()) if len(u_pre68) > 0 else 1.0
            qci_post = float(u_post68["qci_score"].mean()) if len(u_post68) > 0 else qci_pre
        else:
            qci_pre, qci_post = 1.0, 1.0
        upsc_delta = round(qci_post - qci_pre, 4)

        briefs.append({
            "unit_id": uid,
            "unit_name": unit_names.get(uid, uid),
            "subject_id": u["subject_id"],
            "expected_yield": u["expected_yield"],
            "expected_q_reconciled": u.get("expected_q_reconciled", u["expected_yield"]),
            "qci_post68": round(qci_post, 4),
            "upsc_ification_delta": upsc_delta,
            "floor_ratio": u.get("floor_ratio", 0.0),
            "unit_cv": u.get("unit_cv", 0.0),
            "complex_format_shift": u.get("complex_format_shift", 0.0),
            "top2_subtopic_concentration": u.get("top2_subtopic_concentration", 0.0),
            "observable_subtopic_density": u.get("observable_subtopic_density", 0.0),
            "prob_nb_ge_1": u["prob_nb_ge_1"],
            "prob_bb_ge_1": bb_rec.get("prob_bb_ge_1", u["prob_ge_1"]),
            "nb_bb_divergence_flag": bb_rec.get("divergence_flag", False),
            "q10": u["q10"],
            "q50": u["q50"],
            "q90": u["q90"],
            "min_q": u["min_q"],
            "median_q": u["median_q"],
            "max_q": u["max_q"],
            "trend_label": tr_rec.get("trend_label", "STABLE / NO SIGNIFICANT TREND"),
            "fdr_q_value": tr_rec.get("fdr_q_value", 1.0),
            "bihar_context_pct": bihar_pct,
            "total_historical_questions": int(n_q),
            "archetype_mix_pct": arch_mix,
            "archetype_mix_post68_pct": arch_mix_post68,
            "dominant_archetype_post68": dom_arch_p68,
            "conceptual_archetype_share_post68": conceptual_share_p68,
            "recommended_study_mode": study_mode,
            "b0_used": u.get("b0_used", 0.0),
            "data_weight": u.get("data_weight", 0.0),
            "post68_weighted_mean": u.get("post68_weighted_mean", 0.0),
            "cycles_appeared": u.get("cycles_appeared", 0),
            "repeat_cluster_rate": u.get("repeat_cluster_rate", 0.0),
            "repeat_cluster_count": u.get("repeat_cluster_count", 0),
            "top_recurring_anchors": u.get("top_recurring_anchors", []),
            "top_subtopics": ranked_sts[:8],
            "repeat_concept_clusters": repeat_clusters.get(uid, [])[:5],
            "representative_pyqs": rep_pyqs,
        })

    briefs.sort(key=lambda b: (-b["expected_yield"], -b["prob_nb_ge_1"]))
    return briefs
