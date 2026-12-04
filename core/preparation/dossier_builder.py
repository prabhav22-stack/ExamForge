"""
core/preparation/dossier_builder.py
Generates outputs/72ND_BPSC_STUDY_DOSSIER.md strictly from 72ND_BPSC_FORECAST_MASTER.json.
Ordered along the full unconstrained k = 1 .. |U| score-maximization climb.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def generate_study_dossier(master_json_path: Path, out_md_path: Path) -> Path:
    with open(master_json_path, "r", encoding="utf-8") as f:
        master: Dict[str, Any] = json.load(f)

    texam = master["target_exam"]
    dims = master["registry_dimensions"]
    exp_curve = master["full_score_maximization_curve"]["all_units"]["expected_yield_curve"]
    wc_curve = master["full_score_maximization_curve"]["all_units"]["worst_case_curve"]
    ur_med = master["full_score_maximization_curve"]["cutoff_milestones"]["regimes"]["negative_marking_era"].get("ur_male", {}).get("median", 91.0)
    ca_win = master["ca_empirical_window"]
    briefs_by_id = {b["unit_id"]: b for b in master["unit_intelligence_briefs"]}
    unit_meta = {u["unit_id"]: u for u in master["unit_forecast"]["units"]}

    lines: List[str] = [
        f"# ExamForge Study Dossier — {texam['name']}",
        "",
        f"- **Target Exam Date:** `{texam['exam_date']}`",
        f"- **Scoring Objective:** `{texam['scoring_objective']}`",
        f"- **Dynamic Registry:** {dims['dynamic_subject_count']} Subjects / {dims['dynamic_unit_count']} Units / {dims['dynamic_subtopic_count']} Subtopics",
        f"- **UR Male Median Cutoff Benchmark (Milestone Only):** {ur_med:.1f} / 150",
        "",
        "## Section 1: Complete Score-Maximization Climb (k = 1 to |U|)",
        "| k | Unit ID | Unit Name | Unit Exp Q | Cum E[M(S_k)] | [P10, P90] | Hist Floor | Milestone |",
        "|---:|---|---|---:|---:|---|---:|---|",
    ]

    wc_by_k = {r["k"]: r["historical_maximin_norm"] for r in wc_curve}
    for row in exp_curve:
        k = row["k"]
        flag = ">= UR Median" if row["expected_score"] >= ur_med else "-"
        lines.append(
            f"| {k} | `{row['added_unit_id']}` | {row['added_unit_name']} | "
            f"{row['unit_expected_yield']:.2f} | {row['expected_score']:.2f} | "
            f"[{row['p10_score']:.0f}, {row['p90_score']:.0f}] | {wc_by_k.get(k, row['historical_worst_norm']):.1f} | {flag} |"
        )

    lines.extend([
        "",
        f"## Section 2: 72nd BPSC Current Affairs Action Plan (Anchored to {ca_win['target_exam_date']})",
        f"- **Core 80th-Percentile Lookback Window ({ca_win['p80_lag_months']} mo):** `{ca_win['core_window']['start_date']}` to `{ca_win['core_window']['end_date']}`",
        f"- **Extended 95th-Percentile Window ({ca_win['p95_lag_months']} mo):** `{ca_win['extended_window']['start_date']}` to `{ca_win['extended_window']['end_date']}`",
        f"- **Median Empirical Lag:** {ca_win['p50_lag_months']} months ({ca_win['dated_ca_questions']}/{ca_win['total_ca_questions']} dated CA PYQs)",
    ])
    nat_ca = ca_win.get("national_intl_ca")
    bhr_ca = ca_win.get("bihar_anchored_ca")
    if nat_ca and bhr_ca:
        lines.extend([
            f"- **National & Intl CA Window (`is_bihar_context=False`):** 80% = `{nat_ca['window_80pct']['start_date']}` ({nat_ca['p80_lag_months']} mo) | 90% = `{nat_ca['window_90pct']['start_date']}` ({nat_ca['p90_lag_months']} mo) ({nat_ca['dated_questions']} dated PYQs)",
            f"- **Bihar-Anchored CA Window (`is_bihar_context=True`):** 80% = `{bhr_ca['window_80pct']['start_date']}` ({bhr_ca['p80_lag_months']} mo) | 90% = `{bhr_ca['window_90pct']['start_date']}` ({bhr_ca['p90_lag_months']} mo) ({bhr_ca['dated_questions']} dated PYQs)",
        ])
    ref_net = master.get("realistic_effort_frontier", {})
    if ref_net.get("marks_vs_effort_curve"):
        target_nm = ref_net.get("target_net_marks", 100.0)
        k_cross = ref_net.get("k_cross_target_net")
        eff_cross = ref_net.get("effort_cross_target_net")
        ceil_net = ref_net.get("full_ceiling_net_score", 0.0)
        lines.extend([
            "",
            f"### Realistic Prep Mode (72nd 4-Option, -1/3 Negative Marking, No Option E)",
            f"- **Target Net-Marks Milestone ({target_nm:.1f}):** Reached at `k = {k_cross}` units (`cumulative effort = {eff_cross}`, full ceiling = `{ceil_net:.2f}` net marks).",
        ])
        bplan = ref_net.get("budget_T_plan", {})
        if bplan:
            lines.append(
                f"- **30-Day Study Budget ({ref_net.get('total_hours_budget', 240.0):.0f} hrs Knapsack MILP):** "
                f"`{bplan.get('n_units_selected', 0)}` units selected (`{bplan.get('hours_used', 0.0):.1f}` hrs), "
                f"Expected Net = `{bplan.get('expected_net_marks', 0.0):.2f}`, CVaR-10% Net = `{bplan.get('cvar10_net_marks', 0.0):.2f}` "
                f"(Min hours for target = `{ref_net.get('min_hours_to_clear_target_net')}`)."
            )
        sp_matrix = master.get("subtopic_priority_matrix", [])
        tier_s = [r for r in sp_matrix if isinstance(r, dict) and r.get("tier") == "S"]
        if tier_s:
            lines.extend(["", "### Top Tier S Subtopics (72nd Priority Matrix)"])
            for r in tier_s[:15]:
                lines.append(
                    f"- **{r.get('subtopic_id')} — {r.get('subtopic_name')}** (`{r.get('subject_id')}`, "
                    f"E[Q]=`{r.get('expected_q_reconciled', 0.0):.2f}`, P(>=1)=`{r.get('prob_bb_ge_1', 0.0):.2f}`, "
                    f"Mode=`{r.get('recommended_study_mode', '')}`)"
                )
        bihar_cons = master.get("bihar_special_consolidated", {})
        if bihar_cons:
            ortho = bihar_cons.get("orthogonal_forecast", {})
            bd = bihar_cons.get("breakdown_by_subject_unit", [])
            lines.extend([
                "",
                "### Bihar Special Consolidated",
                f"- **Total Expected Questions:** `{ortho.get('expected_total_bihar_questions', 0.0):.2f}` across `{len(bd)}` Bihar-tagged units.",
            ])
        mckp = master.get("wp18_mckp_30day_plan", {})
        if mckp.get("expected_net_mckp"):
            em = mckp["expected_net_mckp"]
            cm = mckp["cvar10_mckp"]
            lines.extend([
                "",
                "### WP18: Multi-Tier 30-Day MCKP & Forgetting-Curve Schedule",
                f"- **Expected-Net MCKP:** `{em['expected_net_score']:.2f}` net marks (`{em['hours_used']:.1f}` hrs, CVaR-10% = `{em['cvar10_net_score']:.2f}`, Gain vs Binary = `{mckp.get('gain_over_binary_knapsack')}`)",
                f"- **CVaR-10% MCKP:** `{cm['cvar10_net_score']:.2f}` tail net (`P(>=Target)` = `{cm['prob_clear_cutoff']*100:.1f}%`)",
            ])
        sched = master.get("wp18_30day_schedule", {})
        if sched.get("schedule"):
            lines.append(
                f"- **Forgetting-Curve Advantage:** Retained Net Gain = `{sched['retention_adjusted_expected_net_gain']:.2f}` "
                f"(vs Naive Reverse = `{sched['naive_reverse_order_retained_gain']:.2f}`, Advantage = `{sched['forgetting_curve_advantage']:+.2f}`)"
            )
        dw = master.get("wp17_distractor_watchlist", {})
        if dw.get("watchlist"):
            lines.extend([
                "",
                "### WP17: Unasked Distractor Watchlist (70th/71st Wrong Options)",
                f"- **Empirical Distractor-to-Stem Promotion Rate:** `{dw.get('distractor_to_stem_promotion_rate', 0.0)*100:.1f}%` across `{dw.get('total_unasked_watchlist_entities', 0)}` unasked entities.",
            ])
        stress = master.get("wp19_adversarial_stress_tests", {})
        if stress.get("scenarios"):
            lines.extend([
                "",
                "### WP19: Adversarial Stress-Test & Exam-Day Policy",
                f"- **Minimax Expected Net:** `{stress['minimax_expected_net']:.2f}` (Worst Scenario: `{stress['worst_scenario']}`, Top Vulnerability: `{stress['top_vulnerability_unit']}`)",
            ])
        promo = master.get("wp20_promotion_ablation", {})
        if promo.get("active_promoted_stack"):
            lines.append(f"- **WP20 Active Promoted Stack:** `{promo['active_promoted_stack']}`")
        bridge = master.get("wp21_taxonomy_reconciliation_bridge", {})
        if bridge.get("by_paper"):
            lines.extend(["", "### WP21: Orthogonal vs Traditional Coaching Bridge (Per Paper)"])
            for bp in bridge["by_paper"]:
                oc = bp["orthogonal_counts"]
                rc = bp["traditional_rollup_counts"]
                lines.append(
                    f"- **{bp['exam_cycle']}:** Orthogonal `BIHAR_SPECIAL={oc.get('BIHAR_SPECIAL', 0)}`, "
                    f"Traditional Roll-Up `BIHAR_SPECIAL={rc.get('BIHAR_SPECIAL_TRADITIONAL_ROLLUP', 0)}`, "
                    f"`is_bihar_context={bp['total_is_bihar_context']}`"
                )
    lines.extend([
        "",
        "| CA Unit ID | Beat Name | P(>=1) | Expected Qs | Q10-Q90 | Appearances |",
        "|---|---|---:|---:|---:|---|",
    ])
    for ca_item in ca_win["thematic_checklist"]:
        lines.append(
            f"| `{ca_item['unit_id']}` | {ca_item['unit_name']} | {ca_item['prob_ge_1']:.3f} | "
            f"{ca_item['expected_yield']:.2f} | {ca_item['q10']:.0f}-{ca_item['q90']:.0f} | "
            f"{ca_item['appearances_k']}/{ca_item['total_exams_E']} |"
        )

    lines.extend(["", "## Section 3: Unit-by-Unit Intelligence Sheets (Ordered by Climb Rank)"])
    for row in exp_curve:
        uid = row["added_unit_id"]
        b = briefs_by_id.get(uid, {})
        um = unit_meta.get(uid, {})
        lines.extend([
            "",
            f"### {row['k']}. `{uid}` — {row['added_unit_name']} ({b.get('subject_id', '')})",
            f"- **Reconciled Expected Yield:** {um.get('expected_q_reconciled', row['unit_expected_yield']):.2f} Qs | "
            f"**P(>=1) NB / BB:** {um.get('p_appear_nb', 0):.3f} / {um.get('p_appear_bb', 0):.3f} | "
            f"**Hist Range:** {um.get('hist_min', 0)}–{um.get('hist_max', 0)} (`{um.get('appearances_k_of_E', '')}`)",
            f"- **Stability & Shift:** `floor_ratio={um.get('floor_ratio', 0):.2f}` | `unit_cv={um.get('unit_cv', 0):.2f}` | "
            f"`complex_format_shift={um.get('complex_format_shift', 0):+.1f}%` | `bihar_share={um.get('bihar_share_in_unit', 0):.1f}%` | "
            f"**Trend:** {um.get('trend_label', 'STABLE')}",
        ])
        sts = b.get("top_subtopics", [])
        if sts:
            lines.append("- **Ranked Subtopics (Beta-Binomial):** " + "; ".join(
                f"`{s['subtopic_id']}` ({s['prob_bb_ge_1']:.2f}, {s['appearances_k']}/{um.get('total_exams_E', 8)})"
                for s in sts[:5]
            ))
        clusters = b.get("repeat_concept_clusters", [])
        if clusters:
            lines.append("- **Cross-Exam Repeat Clusters:**")
            for cl in clusters[:3]:
                ex = cl["member_pyqs"][0] if cl.get("member_pyqs") else {}
                ex_str = f"[{ex.get('exam_cycle', '')} Q{ex.get('q_num', '')}] {ex.get('question_text', '')[:110]}" if ex else ""
                lines.append(f"  - **{cl['theme_label']}** ({cl['repeat_cycle_count']} cycles, {cl['total_questions']} Qs): {ex_str}")

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines), encoding="utf-8")
    return out_md_path
