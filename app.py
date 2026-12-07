"""
app.py
ExamForge — 72nd BPSC Prelims CCE Zero-LLM Probabilistic Forecasting & Score-Maximization Portal.
Reads exclusively from data/processed/72ND_BPSC_FORECAST_MASTER.json and
data/processed/bpsc_classified_corpus.csv (zero live model training, zero LLMs, zero network calls).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import uuid

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.portfolio_optimisation.coverage_optimizer import generate_joint_mc_draws
from core.portfolio_optimisation.progress_optimizer import (
    DEFAULT_PROGRESS_REL,
    evaluate_studied_and_next_best,
    load_studied_units,
    save_studied_units,
)
from core.practice.analytics import (
    compute_confidence_ev_audit,
    compute_score_summary,
    compute_unit_diagnostics,
    select_adaptive_questions,
)
from core.practice.attempt_store import (
    load_attempts_df,
    load_sessions_df,
    save_session_attempts,
    score_response,
    sync_to_mock_logs,
    update_attempt_error_tag,
)
from core.practice.question_bank import load_practice_bundle
from core.reporting.portal_loaders import build_tab_payloads, load_portal_bundle


def _in_streamlit_runtime() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


ROOT = Path(__file__).resolve().parent
MASTER_PATH = ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
CORPUS_PATH = ROOT / "data" / "processed" / "bpsc_classified_corpus.csv"
PDF_PATH = ROOT / "outputs" / "72ND_BPSC_PRELIMS_INTELLIGENCE_REPORT.pdf"
MD_PATH = ROOT / "outputs" / "72ND_BPSC_FORECAST_SUMMARY.md"
DOSSIER_PATH = ROOT / "outputs" / "72ND_BPSC_STUDY_DOSSIER.md"
QUEUE_PATH = ROOT / "outputs" / "manual_review_queue.csv"
GOLD_METRICS_PATH = ROOT / "outputs" / "classification_gold_metrics.md"
PROGRESS_PATH = ROOT / DEFAULT_PROGRESS_REL


@st.cache_data
def load_artifacts():
    bundle = load_portal_bundle(ROOT)
    return bundle.get("master"), bundle.get("corpus_df"), bundle


@st.cache_data
def load_practice_bank_cached():
    return load_practice_bundle(ROOT).get("bank_df", pd.DataFrame())


if _in_streamlit_runtime():
    st.set_page_config(
        page_title="ExamForge | 72nd BPSC Prelims CCE Intelligence Portal",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    master, corpus_df, _portal_bundle = load_artifacts()
    _tab_payloads = build_tab_payloads(_portal_bundle) if _portal_bundle.get("ready") else {}
else:
    master, corpus_df, _portal_bundle, _tab_payloads = None, None, {}, {}

if _in_streamlit_runtime() and (master is None or corpus_df is None):
    st.error("Forecast artifacts not found. Run `python scripts/run_pipeline.py` first.")
    st.stop()

if _in_streamlit_runtime():

    texam = master["target_exam"]
    dims = master["registry_dimensions"]
    wf_ab = master["walk_forward_ablation"]
    frontiers = master["full_score_maximization_curve"]
    ca_win = master["ca_empirical_window"]
    bihar_fp = master["orthogonal_bihar_footprint"]

    st.title(f"ExamForge: {texam['name']}")
    st.caption(
        f"Target Date: {texam['exam_date']} | Zero-LLM Runtime Core (127 Offline-Audited Overrides, Seed {master['reproducibility']['rng_seed']}) | "
        f"Dynamic Registry: {dims['dynamic_subject_count']} Subjects, {dims['dynamic_unit_count']} Units, {dims['dynamic_subtopic_count']} Subtopics | "
        f"3-Tier Classifier (Tier 4 SVC dormant) | 134-Subtopic Ranking Exploratory"
    )

    with st.sidebar:
        st.header("Frontier & Goal Controls")
        include_ca = st.toggle("Include Current Affairs Units", value=True)
        prep_mode = st.radio(
            "Scoring Mode",
            ["Baseline: Exact Coverage M(S) (W=0)", "Realistic Prep: 4-Option -1/3 & 30-Day Hours Knapsack"],
        )
        frontier_mode = st.radio(
            "Optimization Curve",
            ["Expected-Yield Frontier", "Worst-Case Historical MILP", "CVaR-10% Tail-Risk MILP"],
        )
        regime_choice = st.selectbox(
            "Cutoff Reference Regime",
            ["negative_marking_era", "neg_third_4opt", "no_negative_5opt_historical_only"],
            format_func=lambda x: (
                "Negative-Marking Era (68th–71st)" if x == "negative_marking_era"
                else ("4-Option -1/3 Regime (69th–71st)" if x == "neg_third_4opt" else "Pre-68th 5-Option (Historical Only)")
            ),
        )
        cat_choice = st.selectbox(
            "Category Benchmark Goalpost",
            ["ur_male", "ur_female", "ews_male", "ews_female", "bc_male", "bc_female", "ebc_male", "sc_male", "st_male"],
            format_func=lambda c: c.upper().replace("_", " "),
        )
        cat_stats = frontiers["cutoff_milestones"]["regimes"][regime_choice].get(cat_choice, {})
        default_goal = int(round(cat_stats.get("median") or 91))
        custom_goal = st.slider("Custom Target Score Goal (C*)", min_value=50, max_value=145, value=default_goal, step=1)

        st.markdown("---")
        st.markdown(f"**Walk-Forward Winner:** `{wf_ab['winner_id']}`")
        st.caption(wf_ab["winner_name"])
        st.metric("Orthogonal Bihar Footprint", f"{bihar_fp['expected_total_bihar_questions']:.1f} Qs", f"10–90%: {bihar_fp['q10']:.0f}–{bihar_fp['q90']:.0f}")
        st.caption(f"Master SHA-256: `{_portal_bundle.get('master_sha256', '')}` | Generated: `{_portal_bundle.get('generated_ts', '')}`")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "1. Score-Maximization Frontier",
        "2. Subject & Unit Forecaster",
        "3. Current Affairs, Themes & PYQs",
        "4. Walk-Forward Audit & Exports",
        "5. 30-Day Execution & Mock/Stress",
        "6. Booklet Intelligence & Page Guide",
        "7. PYQ Tester",
        "8. Performance Analyzer",
    ])

    # ------------------------------------------------------------------
    # TAB 1: DYNAMIC UNCONSTRAINED SCORE-MAXIMIZATION FRONTIER
    # ------------------------------------------------------------------
    with tab1:
        ref_net = master.get("realistic_effort_frontier", {})
        if prep_mode.startswith("Realistic Prep") and ref_net.get("marks_vs_effort_curve"):
            rcurve = ref_net["marks_vs_effort_curve"]
            target_nm = ref_net.get("target_net_marks", 100.0)
            k_cross = ref_net.get("k_cross_target_net")
            eff_cross = ref_net.get("effort_cross_target_net")
            ceil_net = ref_net.get("full_ceiling_net_score", 0.0)
            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric("Target Net Milestone", f"{target_nm:.1f} / 150")
            rc2.metric("Units to Cross Target", f"k = {k_cross if k_cross is not None else 'N/A'}")
            rc3.metric("Cumulative Effort Needed", f"{eff_cross if eff_cross is not None else 'N/A'}")
            rc4.metric("Full-Syllabus Net Ceiling", f"{ceil_net:.2f} / 150")

            bplan = ref_net.get("budget_T_plan", {})
            if bplan:
                st.subheader(f"30-Day Study Budget Knapsack ({ref_net.get('total_hours_budget', 240.0):.0f} Hours)")
                bc1, bc2, bc3, bc4 = st.columns(4)
                bc1.metric("Selected Units", f"{bplan.get('n_units_selected', 0)}")
                bc2.metric("Hours Used", f"{bplan.get('hours_used', 0.0):.1f} h")
                bc3.metric("Expected Net Marks", f"{bplan.get('expected_net_marks', 0.0):.2f}")
                bc4.metric("CVaR-10% Net Marks", f"{bplan.get('cvar10_net_marks', 0.0):.2f}")
                hb_front = ref_net.get("hours_budget_frontier", [])
                if hb_front:
                    st.dataframe(pd.DataFrame(hb_front), use_container_width=True, hide_index=True)

            fig_eff = go.Figure()
            fig_eff.add_trace(go.Scatter(
                x=[r["cumulative_effort"] for r in rcurve],
                y=[r["p90_net_score"] for r in rcurve],
                mode="lines", line=dict(width=0), showlegend=False,
            ))
            fig_eff.add_trace(go.Scatter(
                x=[r["cumulative_effort"] for r in rcurve],
                y=[r["p10_net_score"] for r in rcurve],
                fill="tonexty", fillcolor="rgba(5, 150, 105, 0.14)",
                line=dict(width=0), name="Net P10–P90 Band",
            ))
            fig_eff.add_trace(go.Scatter(
                x=[r["cumulative_effort"] for r in rcurve],
                y=[r["expected_net_score"] for r in rcurve],
                mode="lines+markers", name="Expected Net Score (72nd 4-Option -1/3)",
                line=dict(color="#059669", width=3),
                text=[f"k={r['k']}: {r['added_unit_id']}" for r in rcurve],
            ))
            fig_eff.add_hline(y=float(custom_goal), line_dash="dash", line_color="#DC2626", annotation_text=f"Goal C* = {custom_goal}")
            fig_eff.update_layout(title="Realistic Prep Mode: Net Marks vs. Cumulative Unit Effort (72nd 4-Option -1/3)", xaxis_title="Cumulative Effort Weight", yaxis_title="Expected Net Marks", height=440)
            st.plotly_chart(fig_eff, use_container_width=True)
            st.dataframe(pd.DataFrame(rcurve)[["k", "added_unit_id", "added_unit_name", "effort_weight", "cumulative_effort", "net_factor", "unit_net_expected", "expected_net_score", "p10_net_score", "p90_net_score"]], use_container_width=True, hide_index=True)
            st.markdown("---")

        variant = frontiers["all_units"] if include_ca else frontiers["static_units_only"]
        exp_curve = variant["expected_yield_curve"]
        wc_curve = variant["worst_case_curve"]
        cvar_curve = variant["cvar10_curve"]

        max_k = len(exp_curve)
        if frontier_mode == "Expected-Yield Frontier":
            active_curve = exp_curve
            y_vals = [r["expected_score"] for r in active_curve]
            y_label = "Expected Score E[M(S_k)]"
        elif frontier_mode == "Worst-Case Historical MILP":
            active_curve = wc_curve
            y_vals = [r["historical_maximin_norm"] for r in active_curve]
            y_label = "Historical Maximin Floor (150-Norm)"
        else:
            active_curve = cvar_curve
            y_vals = [r["cvar_10_score"] for r in active_curve]
            y_label = "Simulated Tail-Risk CVaR-10%"

        k_selected = st.slider("Inspect Unit Count k (Full Climb 1 to |U|)", min_value=1, max_value=max_k, value=max_k)
        sel_row = active_curve[k_selected - 1]
        sel_exp_row = exp_curve[k_selected - 1]
        ceiling_score = exp_curve[-1]["expected_score"] if exp_curve else 0.0
        surplus = sel_exp_row["expected_score"] - float(custom_goal)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Score at k={k_selected} ({frontier_mode.split()[0]})", f"{y_vals[k_selected - 1]:.2f} / 150")
        c2.metric("Expected Score Surplus vs Goal C*", f"{surplus:+.2f}", f"Goal C* = {custom_goal}")
        c3.metric("P10 – P90 Score Band", f"{sel_exp_row['p10_score']:.0f} – {sel_exp_row['p90_score']:.0f}", f"P50 = {sel_exp_row['p50_score']:.0f}")
        c4.metric("Full-Variant Ceiling (All |U|)", f"{ceiling_score:.2f} / 150", f"{max_k} Units")

        fig = go.Figure()
        ks = [r["k"] for r in exp_curve]
        fig.add_trace(go.Scatter(
            x=ks + ks[::-1],
            y=[r["p90_score"] for r in exp_curve] + [r["p10_score"] for r in exp_curve][::-1],
            fill="toself",
            fillcolor="rgba(59, 130, 246, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="10th–90th Percentile Band (MC 25k)",
        ))
        if exp_curve and "bootstrap_p90" in exp_curve[0]:
            fig.add_trace(go.Scatter(x=ks, y=[r["bootstrap_p10"] for r in exp_curve], mode="lines", name="Empirical Bootstrap P10", line=dict(color="#64748B", width=1.3, dash="dash")))
            fig.add_trace(go.Scatter(x=ks, y=[r["bootstrap_p90"] for r in exp_curve], mode="lines", name="Empirical Bootstrap P90", line=dict(color="#64748B", width=1.3, dash="dash")))
        fig.add_trace(go.Scatter(x=ks, y=[r["expected_score"] for r in exp_curve], mode="lines+markers", name="Expected Yield E[M(S_k)]", line=dict(color="#1E3A8A", width=3)))
        fig.add_trace(go.Scatter(x=ks, y=[r["historical_maximin_norm"] for r in wc_curve], mode="lines", name="Worst-Case Historical MILP Floor", line=dict(color="#D97706", width=2)))
        fig.add_trace(go.Scatter(x=ks, y=[r["cvar_10_score"] for r in cvar_curve], mode="lines", name="Tail-Risk CVaR-10% (MILP)", line=dict(color="#059669", width=2, dash="dot")))

        fig.add_hline(y=custom_goal, line_dash="dash", line_color="#DC2626", annotation_text=f"Goal C* = {custom_goal}")
        if cat_stats.get("median"):
            fig.add_hline(y=cat_stats["median"], line_dash="dot", line_color="#7C3AED", annotation_text=f"{cat_choice.upper()} Median ({cat_stats['median']:.1f})")
        if cat_stats.get("max"):
            fig.add_hline(y=cat_stats["max"], line_dash="dot", line_color="#991B1B", annotation_text=f"{cat_choice.upper()} Max ({cat_stats['max']:.1f})")

        fig.update_layout(
            title="Full Cumulative Score-Maximization Trajectory (k = 1 to |U|) — Cutoff Shown as Milestone Reference Only",
            xaxis_title="Number of Units Studied (k)",
            yaxis_title="Marks out of 150",
            yaxis_range=[0, 155],
            height=470,
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        col_left, col_right = st.columns([1.4, 1.0])
        with col_left:
            st.subheader(f"Complete Unconstrained Ranking & Cumulative Climb ({max_k} Units)")
            rows_tbl = []
            for ec, wc, cv in zip(exp_curve, wc_curve, cvar_curve):
                rows_tbl.append({
                    "k": ec["k"],
                    "Unit Added": ec["added_unit_name"],
                    "Unit ID": ec["added_unit_id"],
                    "Unit Exp Q": ec["unit_expected_yield"],
                    "Cum Expected": ec["expected_score"],
                    "+Marginal Gain": ec["marginal_gain"],
                    "P10": ec["p10_score"],
                    "P90": ec["p90_score"],
                    "Hist Floor": wc["historical_maximin_norm"],
                    "CVaR-10%": cv["cvar_10_score"],
                    "Subtopics": ec["observable_subtopic_count"],
                    "Yield/Subtopic": ec["observable_yield_per_subtopic"],
                })
            st.dataframe(pd.DataFrame(rows_tbl), use_container_width=True, hide_index=True)

        with col_right:
            st.subheader("Marginal Gain & Walk-Forward Backtest")
            fig_mg = go.Figure(go.Bar(x=ks, y=[r["marginal_gain"] for r in exp_curve], marker_color="#2563EB", name="Marginal Gain"))
            fig_mg.update_layout(title="Marginal Expected Marks Added at Step k", xaxis_title="k", yaxis_title="+Marks", height=260)
            st.plotly_chart(fig_mg, use_container_width=True)

            st.markdown("**Walk-Forward Out-of-Sample Portfolio Backtest (Zero Leakage)**")
            bt_sum = master["walk_forward_portfolio_backtest"]["summary_by_target"]
            bt_rows = [
                {
                    "Target C*": tgt,
                    "Folds": vals["folds"],
                    "Avg Units Selected": vals["avg_selected_k"],
                    "Target Pass Rate": f"{(vals['target_pass_rate'] or 0)*100:.1f}%",
                    "UR Cutoff Pass Rate": f"{(vals['official_ur_pass_rate'] or 0)*100:.1f}%" if vals["official_ur_pass_rate"] is not None else "N/A",
                }
                for tgt, vals in bt_sum.items()
            ]
            st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)

            st.markdown(f"**Units Selected at k = {k_selected} ({frontier_mode}):**")
            st.code(", ".join(sel_row["unit_ids"]))

        st.markdown("---")
        st.subheader("Interactive Personal Study Tracker & Next Best Unit Recommender")
        u_list = master["unit_forecast"]["units"]
        u_ids_all = [u["unit_id"] for u in u_list]
        u_names_map = {b["unit_id"]: b["unit_name"] for b in master["unit_intelligence_briefs"]}
        u_st_counts = {u["unit_id"]: int(u.get("observable_subtopic_count", 1)) for u in u_list}
        saved_prog = load_studied_units(PROGRESS_PATH)
        selected_studied = st.multiselect(
            "Check off Units You Have Completed",
            options=u_ids_all,
            default=[u for u in saved_prog["studied_unit_ids"] if u in u_ids_all],
            format_func=lambda uid: f"{uid} — {u_names_map.get(uid, uid)}",
        )
        if st.button("Save Studied Units Progress"):
            save_studied_units(PROGRESS_PATH, selected_studied)
            st.success(f"Saved {len(selected_studied)} studied units to {DEFAULT_PROGRESS_REL}.")

        @st.cache_data
        def _build_mc_and_hist(_master: dict, _corpus: pd.DataFrame):
            act = _corpus[~_corpus["is_deleted"].astype(bool)].copy()
            cycles = [h["exam_cycle"] for h in _master["historical_papers"]]
            sids = [s["subject_id"] for s in _master["subject_forecast"]["subjects"]]
            uids = [u["unit_id"] for u in _master["unit_forecast"]["units"]]
            mc = generate_joint_mc_draws(
                dm_fit=_master["subject_forecast"],
                gp_fit=_master["unit_forecast"],
                unit_ids=uids,
                subject_ids=sids,
                n_draws=int(_master["reproducibility"]["monte_carlo_draws"]),
                seed=int(_master["reproducibility"]["rng_seed"]),
            )
            q_norm = np.zeros((len(cycles), len(uids)), dtype=float)
            for ei, cyc in enumerate(cycles):
                sub_e = act[act["exam_cycle"] == cyc]
                ne = max(1, len(sub_e))
                vc = sub_e["unit_id"].value_counts().to_dict()
                for ui, uid in enumerate(uids):
                    q_norm[ei, ui] = 150.0 * float(vc.get(uid, 0)) / ne
            return mc, q_norm, cycles

        mc_mat, q_hist_norm_mat, hist_cycles = _build_mc_and_hist(master, corpus_df)
        prog_res = evaluate_studied_and_next_best(
            studied_unit_ids=selected_studied,
            unit_ids=u_ids_all,
            unit_names=u_names_map,
            unit_subtopic_counts=u_st_counts,
            mc_draws=mc_mat,
            q_hist_norm=q_hist_norm_mat,
            exam_cycles=hist_cycles,
            target_goal=float(custom_goal),
        )
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Studied Units", f"{prog_res['studied_count']} / {prog_res['total_units']}")
        pm2.metric("Live Expected Score", f"{prog_res['expected_score']:.2f} / 150", f"Surplus vs C*: {prog_res['surplus_vs_goal']:+.2f}")
        pm3.metric("Live [P10, P90] Band", f"{prog_res['p10_score']:.0f} – {prog_res['p90_score']:.0f}", f"P(>=C*): {prog_res['cutoff_clearance_prob']*100:.1f}%")
        pm4.metric("Historical Worst-Case", f"{prog_res['hist_worst_score']:.2f} / 150", f"CVaR-10%: {prog_res['cvar_10_score']:.1f}")

        pcol1, pcol2 = st.columns([1.0, 1.4])
        with pcol1:
            st.plotly_chart(
                go.Figure(go.Bar(
                    x=[r["exam_cycle"] for r in prog_res["per_paper_realized"]],
                    y=[r["realized_norm_score"] for r in prog_res["per_paper_realized"]],
                    marker_color="#059669",
                )).update_layout(title="Realized Score of Studied Set Across Historical Papers", height=280, yaxis_range=[0, 150]),
                use_container_width=True,
            )
        with pcol2:
            st.markdown("**Next Best Unstudied Units (Incremental Marginal Gain)**")
            if prog_res["next_best_units"]:
                st.dataframe(pd.DataFrame(prog_res["next_best_units"]).head(15), use_container_width=True, hide_index=True)
            else:
                st.success("All units completed — 100% syllabus coverage achieved!")

    # ------------------------------------------------------------------
    # TAB 2: SUBJECT & UNIT FORECASTER
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Subject-Level Constrained 150-Question Allocation (Dirichlet-Multinomial)")
        subj_df = pd.DataFrame(master["subject_forecast"]["subjects"]).sort_values("expected_count", ascending=False)
        st.dataframe(
            subj_df[["subject_id", "subject_name", "expected_count", "q10", "q50", "q90", "std_dev", "svi", "historical_min", "historical_median", "historical_max", "trend_label", "fdr_q_value"]],
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("All Canonical Units Forecast & Intelligence Briefs")
        briefs = master["unit_intelligence_briefs"]
        briefs_df = pd.DataFrame([
            {
                "unit_id": b["unit_id"],
                "unit_name": b["unit_name"],
                "subject_id": b["subject_id"],
                "expected_yield": b["expected_yield"],
                "prob_nb_ge_1": b["prob_nb_ge_1"],
                "prob_bb_ge_1": b["prob_bb_ge_1"],
                "floor_ratio": b.get("floor_ratio", 0.0),
                "unit_cv": b.get("unit_cv", 0.0),
                "format_shift%": b.get("complex_format_shift", 0.0),
                "top2_st%": b.get("top2_subtopic_concentration", 0.0),
                "bihar_pct": b["bihar_context_pct"],
                "trend_label": b["trend_label"],
            }
            for b in briefs
        ])
        st.dataframe(briefs_df, use_container_width=True, hide_index=True)

        sel_uid = st.selectbox("Inspect Unit Intelligence Brief", options=[b["unit_id"] for b in briefs])
        b_obj = next(b for b in briefs if b["unit_id"] == sel_uid)
        bc1, bc2, bc3 = st.columns(3)
        bc1.metric("Expected Yield (72nd)", f"{b_obj['expected_yield']:.2f} Qs", f"10–90%: {b_obj['q10']:.0f}–{b_obj['q90']:.0f}")
        bc2.metric("P(>=1) NegBin / BetaBin", f"{b_obj['prob_nb_ge_1']:.3f} / {b_obj['prob_bb_ge_1']:.3f}", b_obj["trend_label"])
        bc3.metric("Bihar Context Share", f"{b_obj['bihar_context_pct']:.1f}%", f"Total PYQs: {b_obj['total_historical_questions']}")

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown("**Top Recurring Subtopics (Beta-Binomial)**")
            if b_obj["top_subtopics"]:
                st.dataframe(pd.DataFrame(b_obj["top_subtopics"]), use_container_width=True, hide_index=True)
            st.markdown("**Structural Archetype Mix (%)**")
            st.json(b_obj["archetype_mix_pct"])
        with col_b2:
            st.markdown("**Cross-Exam Repeat Concept Clusters (Zero-LLM TF-IDF + SVD)**")
            if b_obj["repeat_concept_clusters"]:
                for cl in b_obj["repeat_concept_clusters"]:
                    with st.expander(f"{cl['theme_label']} ({cl['repeat_cycle_count']} cycles, {cl['total_questions']} Qs)"):
                        st.write("Cycles:", ", ".join(cl["exam_cycles_list"]))
                        for mq in cl["member_pyqs"]:
                            st.markdown(f"- `[{mq['exam_cycle']} Q{mq['q_num']}]` {mq['question_text']}")
            else:
                st.info("No multi-cycle repeat clusters passed threshold for this unit.")

        sp_matrix = master.get("subtopic_priority_matrix", [])
        if sp_matrix:
            st.markdown("---")
            st.subheader("134-Subtopic Priority Matrix (Tiers S / A / B / C)")
            sp_df = pd.DataFrame(sp_matrix)
            tier_sel = st.multiselect("Filter by Tier", ["S", "A", "B", "C"], default=["S", "A"])
            if tier_sel and "tier" in sp_df.columns:
                sp_df = sp_df[sp_df["tier"].isin(tier_sel)]
            st.dataframe(sp_df, use_container_width=True, hide_index=True)

        bihar_cons = master.get("bihar_special_consolidated", {})
        if bihar_cons.get("breakdown_by_subject_unit"):
            ortho = bihar_cons.get("orthogonal_forecast", {})
            bd = bihar_cons["breakdown_by_subject_unit"]
            st.subheader(f"Bihar Special Consolidated ({ortho.get('expected_total_bihar_questions', 0.0):.2f} Expected Qs across {len(bd)} units)")
            st.dataframe(pd.DataFrame(bd), use_container_width=True, hide_index=True)

        bridge = master.get("wp21_taxonomy_reconciliation_bridge", {})
        if bridge.get("by_paper"):
            st.subheader("WP21: Orthogonal vs Traditional Coaching Roll-Up Bridge")
            st.dataframe(pd.DataFrame([
                {
                    "exam_cycle": bp["exam_cycle"],
                    "ortho_bihar": bp["orthogonal_counts"].get("BIHAR_SPECIAL", 0),
                    "rollup_bihar": bp["traditional_rollup_counts"].get("BIHAR_SPECIAL_TRADITIONAL_ROLLUP", 0),
                    "total_bihar_ctx": bp["total_is_bihar_context"],
                    "ortho_science": bp["orthogonal_counts"].get("SCIENCE", 0),
                    "ortho_ca": bp["orthogonal_counts"].get("CURRENT_AFFAIRS", 0),
                    "ortho_maths": bp["orthogonal_counts"].get("MENTAL_ABILITY", 0),
                }
                for bp in bridge["by_paper"]
            ]), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: CURRENT AFFAIRS, REPEAT THEMES & PYQ EXPLORER
    # ------------------------------------------------------------------
    with tab3:
        st.subheader(f"Empirical Current Affairs Window (Anchored to {ca_win['target_exam_date']})")
        ca1, ca2, ca3 = st.columns(3)
        ca1.metric("Core Lookback Window (80th Pct)", f"{ca_win['p80_lag_months']} Months", f"{ca_win['core_window']['start_date']} -> {ca_win['core_window']['end_date']}")
        ca2.metric("Extended Window (95th Pct)", f"{ca_win['p95_lag_months']} Months", f"{ca_win['extended_window']['start_date']} -> {ca_win['extended_window']['end_date']}")
        ca3.metric("Dated / Total CA PYQs", f"{ca_win['dated_ca_questions']} / {ca_win['total_ca_questions']}", f"Median Lag: {ca_win['p50_lag_months']} mo")

        nat_ca = ca_win.get("national_intl_ca")
        bhr_ca = ca_win.get("bihar_anchored_ca")
        if nat_ca and bhr_ca:
            sc1, sc2 = st.columns(2)
            sc1.info(f"**National & Intl CA (`is_bihar_context=False`, n={nat_ca['dated_questions']} dated):** 80% = `{nat_ca['window_80pct']['start_date']}` ({nat_ca['p80_lag_months']} mo) | 90% = `{nat_ca['window_90pct']['start_date']}` ({nat_ca['p90_lag_months']} mo)")
            sc2.info(f"**Bihar-Anchored CA (`is_bihar_context=True`, n={bhr_ca['dated_questions']} dated):** 80% = `{bhr_ca['window_80pct']['start_date']}` ({bhr_ca['p80_lag_months']} mo) | 90% = `{bhr_ca['window_90pct']['start_date']}` ({bhr_ca['p90_lag_months']} mo)")

        col_ca1, col_ca2 = st.columns(2)
        with col_ca1:
            b_names = ["0–6 mo", "7–12 mo", "13–18 mo", ">18 mo"]
            b_vals = [
                ca_win["lag_buckets_pct"]["0_to_6_months"],
                ca_win["lag_buckets_pct"]["7_to_12_months"],
                ca_win["lag_buckets_pct"]["13_to_18_months"],
                ca_win["lag_buckets_pct"]["gt_18_months"],
            ]
            st.plotly_chart(go.Figure(go.Bar(x=b_names, y=b_vals, marker_color="#0284C7")).update_layout(title="Historical CA Lag Distribution (%)", height=300), use_container_width=True)
        with col_ca2:
            st.markdown("**72nd BPSC CA Thematic Checklist**")
            st.dataframe(pd.DataFrame(ca_win["thematic_checklist"]), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Searchable Classified PYQ Explorer")
        active_pyqs = corpus_df[~corpus_df["is_deleted"].astype(bool)].copy()
        fc1, fc2, fc3, fc4 = st.columns(4)
        f_cycle = fc1.multiselect("Exam Cycle", sorted(active_pyqs["exam_cycle"].unique().tolist()))
        f_subj = fc2.multiselect("Subject", sorted(active_pyqs["subject_id"].unique().tolist()))
        f_arch = fc3.multiselect("Structural Archetype", sorted(active_pyqs["structural_archetype"].unique().tolist()))
        f_bihar = fc4.selectbox("Bihar Context", ["All", "Bihar Context Only", "Non-Bihar Only"])
        q_search = st.text_input("Keyword Search in Question / Options")

        sub_q = active_pyqs
        if f_cycle:
            sub_q = sub_q[sub_q["exam_cycle"].isin(f_cycle)]
        if f_subj:
            sub_q = sub_q[sub_q["subject_id"].isin(f_subj)]
        if f_arch:
            sub_q = sub_q[sub_q["structural_archetype"].isin(f_arch)]
        if f_bihar == "Bihar Context Only":
            sub_q = sub_q[sub_q["is_bihar_context"].astype(bool)]
        elif f_bihar == "Non-Bihar Only":
            sub_q = sub_q[~sub_q["is_bihar_context"].astype(bool)]
        if q_search.strip():
            sub_q = sub_q[sub_q["question_text"].fillna("").str.contains(q_search.strip(), case=False, regex=False)]

        st.caption(f"Showing {len(sub_q)} matching questions")
        st.dataframe(
            sub_q[["exam_cycle", "q_num", "subject_id", "unit_id", "temporality_class", "is_bihar_context", "structural_archetype", "confidence_margin", "question_text"]].head(300),
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # TAB 4: WALK-FORWARD AUDIT, CALIBRATION & EXPORTS
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Chronological Walk-Forward Ablation Table (M01–M08)")
        ab_rows = []
        for r in wf_ab["ablation_table"]:
            if not r.get("evaluated"):
                ab_rows.append({"Spec": r["id"], "Model": r["name"], "Folds": 0})
                continue
            cm = r["count_metrics"]
            bm = r["binary_bb_metrics"]
            ab_rows.append({
                "Spec": r["id"] + (" [WINNER]" if r["id"] == wf_ab["winner_id"] else ""),
                "Model": r["name"],
                "Folds": r["folds_evaluated"],
                "Unit RPS": cm["rps"],
                "Unit NLL": cm["nll"],
                "Unit MAE": cm["mae"],
                "Unit RMSE": cm["rmse"],
                "PI80 Cov": cm["pi_80_coverage"],
                "BB Brier": bm["brier_score"],
                "BB BSS": bm["brier_skill_score"],
                "BB ECE": bm["ece"],
            })
        st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)

        col_a1, col_a2 = st.columns(2)
        with col_a1:
            win_row = next(r for r in wf_ab["ablation_table"] if r["id"] == wf_ab["winner_id"])
            bins = win_row["binary_bb_metrics"]["reliability_bins"]
            if bins:
                fig_rel = go.Figure()
                fig_rel.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(dash="dash", color="gray")))
                fig_rel.add_trace(go.Scatter(
                    x=[b["mean_predicted"] for b in bins],
                    y=[b["observed_accuracy"] for b in bins],
                    mode="lines+markers",
                    name="Beta-Binomial Out-of-Sample",
                    line=dict(color="#1E3A8A", width=2.5),
                ))
                fig_rel.update_layout(title="Reliability Diagram (Winning Spec)", xaxis_title="Predicted Probability", yaxis_title="Observed Frequency", height=320)
                st.plotly_chart(fig_rel, use_container_width=True)

        with col_a2:
            st.markdown("**Pre-68th vs Post-68th Regime-Shift Audit (JSD + 10k Permutation)**")
            ra = master["regime_shift_and_trends"]["regime_audit"]
            st.json({k: ra[k] for k in ["subjects", "units", "archetypes"] if k in ra})
            st.markdown("**Negative-Correlation Substitution Pairs (Spearman r < -0.25)**")
            sub_pairs = master["regime_shift_and_trends"]["substitution_matrix"]["negative_substitution_pairs"]
            if sub_pairs:
                st.dataframe(pd.DataFrame(sub_pairs[:10]), use_container_width=True, hide_index=True)

        if wf_ab.get("stacking_weights"):
            st.markdown("**WP25 Learned Bayesian Stacking Weights (M01–M08)**")
            sw_df = pd.DataFrame([{"Model": k, "Weight": v} for k, v in wf_ab["stacking_weights"].items()])
            st.bar_chart(sw_df.set_index("Model"), height=220)

        p_cal = master.get("portfolio_sum_calibration", {})
        if p_cal.get("by_k"):
            st.markdown("**Walk-Forward Portfolio-Sum Calibration (Zero Leakage)**")
            st.caption(f"Overall MAE = {p_cal['overall_mae']:.3f} | RMSE = {p_cal['overall_rmse']:.3f} | Bias = {p_cal['overall_bias']:+.3f} | 80% PI Coverage = {p_cal['overall_pi_80_coverage']*100:.1f}%")
            st.dataframe(pd.DataFrame(p_cal["by_k"]), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Verified Artifact Downloads")
        dl1, dl2, dl3, dl4, dl5 = st.columns(5)
        if MASTER_PATH.exists():
            dl1.download_button("Download MASTER JSON", data=MASTER_PATH.read_bytes(), file_name=MASTER_PATH.name, mime="application/json", use_container_width=True)
        if CORPUS_PATH.exists():
            dl2.download_button("Download Classified CSV", data=CORPUS_PATH.read_bytes(), file_name=CORPUS_PATH.name, mime="text/csv", use_container_width=True)
        if PDF_PATH.exists():
            dl3.download_button("Download ReportLab PDF", data=PDF_PATH.read_bytes(), file_name=PDF_PATH.name, mime="application/pdf", use_container_width=True)
        if DOSSIER_PATH.exists():
            dl4.download_button("Download Study Dossier MD", data=DOSSIER_PATH.read_bytes(), file_name=DOSSIER_PATH.name, mime="text/markdown", use_container_width=True)
        if QUEUE_PATH.exists():
            dl5.download_button("Download Review Queue CSV", data=QUEUE_PATH.read_bytes(), file_name=QUEUE_PATH.name, mime="text/csv", use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 5: WP17–WP20 30-DAY EXECUTION, MOCK TRACKER & STRESS TESTS
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("WP18: Multi-Tier MCKP & Surgical 134-Subtopic Knapsack")
        mckp = master.get("wp18_mckp_30day_plan", {})
        if mckp.get("expected_net_mckp"):
            em = mckp["expected_net_mckp"]
            cm = mckp["cvar10_mckp"]
            pc_em = em.get("prob_clear_cutoffs", {})
            st.caption(
                f"Proficiency Source: `{mckp.get('proficiency_source', 'COLD_START_PRIORS')}` | "
                f"Multi-Cutoff Pass Probs: P(>=88.0)={pc_em.get('ur_71st', 0.0)*100:.1f}%, "
                f"P(>=91.67)={pc_em.get('ur_post68_peak', 0.0)*100:.1f}%, P(>=95.0)={pc_em.get('safe_buffer', 0.0)*100:.1f}%"
            )
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Expected-Net MCKP", f"{em['expected_net_score']:.2f}", f"vs Binary: {mckp.get('gain_over_binary_knapsack', 0.0):+.2f}")
            mc2.metric("CVaR-10% MCKP", f"{cm['cvar10_net_score']:.2f}", f"P(>=Target): {cm['prob_clear_cutoff']*100:.1f}%")
            mc3.metric("Hours Used", f"{em['hours_used']:.1f} / {mckp.get('budget_hours', 240.0):.0f} h")
            mc4.metric("Active Units", f"{em['n_units_active']}")
            st.dataframe(pd.DataFrame(em["unit_tiers"]), use_container_width=True, hide_index=True)

        surg = master.get("wp18_surgical_subtopic_plan", {})
        if surg.get("unit_strategy_summary"):
            st.markdown(f"**Surgical 134-Subtopic Plan:** {surg['n_subtopics_selected']} subtopics across {surg['n_units_touched']} units ({surg['hours_used']:.1f}h, +{surg['expected_gain_net']:.2f} net)")
            st.dataframe(pd.DataFrame(surg["unit_strategy_summary"]), use_container_width=True, hide_index=True)

        sched = master.get("wp18_30day_schedule", {})
        if sched.get("schedule"):
            smeta = sched.get("schedule_metadata", {})
            st.subheader(f"WP18/WP26: Forgetting-Curve Study Calendar ({smeta.get('inclusive_days', len(sched['schedule']))} Days)")
            st.caption(
                f"Window: {smeta.get('start_date', '')} to {smeta.get('end_date', '')} ({smeta.get('total_hours', 0.0):.2f}h, "
                f"{smeta.get('avg_hours_per_day', 0.0):.2f}h/day) | Retained Net Gain = {sched['retention_adjusted_expected_net_gain']:.2f} "
                f"vs Naive Reverse = {sched['naive_reverse_order_retained_gain']:.2f} (Advantage = {sched['forgetting_curve_advantage']:+.2f})"
            )
            st.dataframe(pd.DataFrame(sched["schedule"]), use_container_width=True, hide_index=True)

        dw = master.get("wp17_distractor_watchlist", {})
        if dw.get("watchlist"):
            st.subheader(f"WP17: Unasked Distractor Watchlist (Promotion Rate = {dw.get('distractor_to_stem_promotion_rate', 0.0)*100:.1f}%)")
            st.dataframe(pd.DataFrame(dw["watchlist"][:40]), use_container_width=True, hide_index=True)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.subheader("WP19: Live Mock-Test Bayesian Updater")
            mk = master.get("wp19_mock_bayesian_update", {})
            if mk.get("if_exam_were_today"):
                td = mk["if_exam_were_today"]
                st.metric("If Exam Were Today (Expected Net)", f"{td['expected_net']:.2f}", f"P(>=Target): {td['prob_clear_cutoff']*100:.1f}% | P10–P90: {td['p10']:.1f}–{td['p90']:.1f}")
                if mk.get("top_negative_bleed_units"):
                    st.dataframe(pd.DataFrame(mk["top_negative_bleed_units"]), use_container_width=True, hide_index=True)
            st.subheader("WP19: 120-Min QCI-Weighted Exam Pacing")
            esim = master.get("wp19_exam_day_simulation", {})
            if esim.get("pacing_120min", {}).get("by_subject"):
                st.dataframe(pd.DataFrame(esim["pacing_120min"]["by_subject"]), use_container_width=True, hide_index=True)
        with col_m2:
            st.subheader("WP19: 4-Option Attempt Policies & Adversarial Stress Tests")
            if esim.get("policies"):
                st.dataframe(pd.DataFrame([{"policy": k, **v} for k, v in esim["policies"].items()]), use_container_width=True, hide_index=True)
            stress = master.get("wp19_adversarial_stress_tests", {})
            if stress.get("scenarios"):
                st.caption(f"Minimax Net = {stress['minimax_expected_net']:.2f} ({stress['worst_scenario']}) | Top Vulnerability = {stress['top_vulnerability_unit']}")
                st.dataframe(pd.DataFrame([{"scenario": k, **v} for k, v in stress["scenarios"].items()]), use_container_width=True, hide_index=True)

        promo = master.get("wp20_promotion_ablation", {})
        if promo.get("comparison_table"):
            st.subheader(f"WP20 Promotion Gate: {promo.get('active_promoted_stack', '')}")
            st.dataframe(pd.DataFrame(promo["comparison_table"]), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 6: WP22 BOOKLET INTELLIGENCE, RECONCILIATION & PAGE GUIDE
    # ------------------------------------------------------------------
    with tab6:
        wp22 = master.get("wp22_booklet_intelligence", {})
        if not wp22:
            st.info("WP22 booklet intelligence not yet generated. Run `python scripts/run_pipeline.py`.")
        else:
            ms = wp22.get("manifest_summary", {})
            rec = wp22.get("reconciliation_summary", {})
            ab = rec.get("agreement_breakdown", {})
            bs = wp22.get("blind_spots_summary", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Ingested Booklets", f"{ms.get('total_booklets', 0)} PDFs", f"{ms.get('total_chunks', 0)} chunks")
            c2.metric("PYQ Anchors Matched", f"{rec.get('total_matched_pyqs', 0)}", f"Unit+ Match: {rec.get('unit_or_better_rate', 0)*100:.1f}%")
            c3.metric("Reconciliation Conflicts", f"{ab.get('CONFLICT', 0)}", f"Exact Subtopic: {ab.get('EXACT_SUBTOPIC', 0)}")
            c4.metric("Booklet Blind Spots", f"{bs.get('total_blind_spots', 0)}", f"Covered Domains: {bs.get('covered_domain_blind_spots', 0)}")

            st.subheader("Unit-to-Booklet Page References & ROI Density")
            roi_tbl = wp22.get("top_roi_units", [])
            if roi_tbl:
                st.dataframe(pd.DataFrame(roi_tbl), use_container_width=True, hide_index=True)

            rec_csv = ROOT / "data" / "processed" / "booklet_reconciliation_audit.csv"
            if rec_csv.exists():
                st.subheader("Same-Cycle PYQ Reconciliation & Conflict Explorer")
                rec_df = pd.read_csv(rec_csv)
                ag_filter = st.multiselect("Agreement Level", ["CONFLICT", "SUBJECT_MATCH", "UNIT_MATCH", "EXACT_SUBTOPIC"], default=["CONFLICT"])
                view_rec = rec_df[rec_df["agreement_level"].isin(ag_filter)] if ag_filter else rec_df
                st.dataframe(view_rec, use_container_width=True, hide_index=True)

            bs_csv = ROOT / "data" / "processed" / "booklet_blind_spots.csv"
            if bs_csv.exists():
                st.subheader("Booklet Blind-Spot Watchlist (High-Yield Entities Missing in Booklets)")
                st.dataframe(pd.read_csv(bs_csv).head(50), use_container_width=True, hide_index=True)

            ed_ch = master.get("eduteria_chapter_parity_summary", {})
            if ed_ch:
                st.subheader("WP24.8 EduTeria Chapter-Level Parity Summary")
                st.caption(
                    f"Total Cells={ed_ch.get('total_cells', 0)} | EXACT={ed_ch.get('exact_rate', 0.0)*100:.1f}% | "
                    f"WITHIN_1={ed_ch.get('within_1_rate', 0.0)*100:.1f}% | DRIFT_GE_2={ed_ch.get('drift_ge_2_count', 0)} | MAE={ed_ch.get('mae', 0.0):.3f}"
                )

    # ------------------------------------------------------------------
    # TAB 7: PYQ TESTER (@st.fragment QUIZ RUNNER)
    # ------------------------------------------------------------------
    SQLITE_PATH = ROOT / "data" / "personal" / "pyq_attempts.sqlite"
    MOCK_LOGS_PATH = ROOT / "data" / "personal" / "mock_logs.csv"
    bank_df = load_practice_bank_cached()

    with tab7:
        st.subheader("Closed-Loop PYQ Tester (Authentic +1 / -1/3 / Option-E = 0)")
        if bank_df.empty:
            st.warning("Unified PYQ bank is empty. Run `python scripts/run_pipeline.py` first.")
        else:
            sc1, sc2, sc3, sc4 = st.columns([1.2, 1.0, 1.0, 0.8])
            mode_label = sc1.selectbox(
                "Practice Mode",
                ["FULL_MOCK", "WEAK_UNIT_DRILL", "TOPIC_PRACTICE", "MISTAKE_REDRILL"],
                format_func=lambda m: {
                    "FULL_MOCK": "Full Mock (150 Qs)",
                    "WEAK_UNIT_DRILL": "Weak-Unit Drill",
                    "TOPIC_PRACTICE": "Topic Practice",
                    "MISTAKE_REDRILL": "Mistake Re-Drill",
                }[m],
            )
            cycles_avail = sorted(bank_df[~bank_df["is_pre_66th"].astype(bool)]["exam_cycle"].astype(str).unique().tolist())
            subj_avail = ["ALL"] + sorted(bank_df["subject_id"].astype(str).unique().tolist())
            sel_cycle = sc2.selectbox("Cycle Filter", ["ALL"] + cycles_avail if mode_label != "FULL_MOCK" else cycles_avail, index=len(cycles_avail) - 1 if mode_label == "FULL_MOCK" and cycles_avail else 0)
            sel_subj = sc3.selectbox("Subject Filter", subj_avail, disabled=(mode_label == "FULL_MOCK"))
            n_qs_req = sc4.number_input("Questions", min_value=5, max_value=150, value=150 if mode_label == "FULL_MOCK" else 20, step=5, disabled=(mode_label == "FULL_MOCK"))

            tf1, tf2, tf3, tf4 = st.columns([1.2, 1.0, 1.0, 1.0])
            unit_cands = ["ALL"] + sorted(bank_df[(bank_df["subject_id"] == sel_subj) if sel_subj != "ALL" else (bank_df["unit_id"] != "")]["unit_id"].replace("", np.nan).dropna().unique().tolist())
            sel_unit = tf1.selectbox("Unit Filter", unit_cands, disabled=(mode_label != "TOPIC_PRACTICE"))
            feedback_mode = tf2.toggle("Instant Feedback", value=(mode_label != "FULL_MOCK"))
            enforce_blank = tf3.toggle("Enforce Blank -1/3 Penalty", value=(mode_label == "FULL_MOCK"))
            include_pre66 = tf4.toggle("Include Pre-66th Drills", value=False, disabled=(mode_label != "TOPIC_PRACTICE"))

            if st.button("Start New Session", type="primary"):
                att_hist = load_attempts_df(SQLITE_PATH)
                q_df = select_adaptive_questions(
                    bank_df=bank_df,
                    attempts_df=att_hist,
                    mode=mode_label,
                    filters={
                        "exam_cycle": sel_cycle,
                        "subject_id": sel_subj,
                        "unit_id": sel_unit,
                        "include_pre66": include_pre66,
                    },
                    n_questions=int(n_qs_req),
                    seed=int(time.time()) % 100000,
                )
                if q_df.empty:
                    st.warning("No matching questions found for the selected filters.")
                else:
                    st.session_state["wp30_quiz"] = {
                        "session_id": f"SES_{uuid.uuid4().hex[:10]}",
                        "mode": mode_label,
                        "feedback_mode": bool(feedback_mode),
                        "enforce_blank": bool(enforce_blank),
                        "questions": q_df.to_dict(orient="records"),
                        "q_idx": 0,
                        "answers": {},
                        "confidences": {},
                        "error_tags": {},
                        "flagged": [],
                        "q_times": {},
                        "start_ts": time.time(),
                        "q_enter_ts": time.time(),
                        "submitted": False,
                        "summary": None,
                    }

            @st.fragment
            def _render_pyq_quiz_fragment():
                qstate = st.session_state.get("wp30_quiz")
                if not qstate:
                    st.info("Configure your session above and click **Start New Session** to begin.")
                    return

                qs = qstate["questions"]
                n_tot = len(qs)
                idx = int(qstate["q_idx"])
                cur = qs[idx]
                qid = str(cur["question_id"])

                now_t = time.time()
                elapsed = now_t - float(qstate["start_ts"])
                timer_txt = f"Elapsed: {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
                if qstate["mode"] == "FULL_MOCK":
                    rem = max(0.0, 7200.0 - elapsed)
                    timer_txt += f" | Remaining: {int(rem // 60):02d}:{int(rem % 60):02d}"

                st.progress((idx + 1) / max(1, n_tot), text=f"Question {idx + 1} of {n_tot} | {timer_txt} | Answered: {len(qstate['answers'])}/{n_tot}")

                st.markdown(f"**[{cur['exam_cycle']} Q{cur['q_num']}]** `{cur['subject_id']}` / `{cur['unit_id'] or cur['eduteria_section']}`")
                st.markdown(cur["stem_en"])
                if cur.get("stem_hi"):
                    st.caption(cur["stem_hi"])

                opt_labels = {
                    "A": f"A. {cur['option_a']}",
                    "B": f"B. {cur['option_b']}",
                    "C": f"C. {cur['option_c']}",
                    "D": f"D. {cur['option_d']}",
                    "E": f"E. {cur['option_e']}",
                }
                prev_ans = qstate["answers"].get(qid)
                opt_keys = ["A", "B", "C", "D", "E"]
                sel_key = st.radio(
                    "Select Option",
                    opt_keys,
                    index=opt_keys.index(prev_ans) if prev_ans in opt_keys else None,
                    format_func=lambda k: opt_labels[k],
                    key=f"wp30_opt_{qstate['session_id']}_{qid}",
                    disabled=bool(qstate["submitted"]),
                )
                if sel_key is not None:
                    qstate["answers"][qid] = sel_key

                conf_prev = qstate["confidences"].get(qid, "NONE")
                conf_val = st.segmented_control(
                    "Confidence Tag",
                    ["NONE", "SURE", "FIFTY_FIFTY", "GUESS"],
                    default=conf_prev,
                    key=f"wp30_conf_{qstate['session_id']}_{qid}",
                    disabled=bool(qstate["submitted"]),
                )
                if conf_val:
                    qstate["confidences"][qid] = conf_val

                # Instant Feedback or Post-Test Review Card
                show_rev = bool(qstate["submitted"]) or (bool(qstate["feedback_mode"]) and qid in qstate["answers"])
                if show_rev:
                    sel_cur = qstate["answers"].get(qid, "")
                    out_lbl, delta_v = score_response(sel_cur, cur["correct_option"], qstate["enforce_blank"])
                    badge_fn = st.success if out_lbl == "CORRECT" else (st.info if out_lbl == "SKIPPED_E" else st.error)
                    badge_fn(f"Outcome: **{out_lbl}** ({delta_v:+.2f}) | Correct Answer: **{cur['correct_option']}** | Booklet: `{cur['booklet_refs']}`")
                    if cur.get("explanation_text"):
                        st.caption(f"Explanation: {cur['explanation_text']}")
                    if qstate["submitted"]:
                        cur_err = qstate["error_tags"].get(qid, "NONE")
                        new_err = st.selectbox(
                            "Post-Test Error Tag",
                            ["NONE", "FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS"],
                            index=["NONE", "FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS"].index(cur_err),
                            key=f"wp30_err_{qstate['session_id']}_{qid}",
                        )
                        if new_err != cur_err:
                            qstate["error_tags"][qid] = new_err
                            update_attempt_error_tag(SQLITE_PATH, f"{qstate['session_id']}_{idx:03d}", new_err)

                def _flush_q_time():
                    dt_q = time.time() - float(qstate.get("q_enter_ts", time.time()))
                    qstate["q_times"][qid] = qstate["q_times"].get(qid, 0.0) + max(0.0, dt_q)
                    qstate["q_enter_ts"] = time.time()

                nav1, nav2, nav3, nav4 = st.columns(4)
                if nav1.button("Previous", disabled=(idx == 0), key=f"wp30_prev_{qstate['session_id']}"):
                    _flush_q_time()
                    qstate["q_idx"] = max(0, idx - 1)
                    st.rerun(scope="fragment")
                if nav2.button("Next", disabled=(idx >= n_tot - 1), key=f"wp30_next_{qstate['session_id']}"):
                    _flush_q_time()
                    qstate["q_idx"] = min(n_tot - 1, idx + 1)
                    st.rerun(scope="fragment")
                flag_lbl = "Unflag" if qid in qstate["flagged"] else "Flag Question"
                if nav3.button(flag_lbl, key=f"wp30_flag_{qstate['session_id']}"):
                    if qid in qstate["flagged"]:
                        qstate["flagged"].remove(qid)
                    else:
                        qstate["flagged"].append(qid)
                    st.rerun(scope="fragment")
                if nav4.button("Submit Session", type="primary", disabled=bool(qstate["submitted"]), key=f"wp30_sub_{qstate['session_id']}"):
                    _flush_q_time()
                    att_rows = []
                    for i_q, qitem in enumerate(qs):
                        iqid = str(qitem["question_id"])
                        isel = qstate["answers"].get(iqid, "")
                        iout, _ = score_response(isel, qitem["correct_option"], qstate["enforce_blank"])
                        att_rows.append({
                            "attempt_id": f"{qstate['session_id']}_{i_q:03d}",
                            "question_id": iqid,
                            "exam_cycle": qitem["exam_cycle"],
                            "subject_id": qitem["subject_id"],
                            "unit_id": qitem["unit_id"],
                            "subtopic_id": qitem["subtopic_id"],
                            "selected_option": isel,
                            "correct_option": qitem["correct_option"],
                            "outcome": iout,
                            "confidence_tag": qstate["confidences"].get(iqid, "NONE"),
                            "error_tag": qstate["error_tags"].get(iqid, "NONE"),
                            "time_spent_sec": qstate["q_times"].get(iqid, 0.0),
                        })
                    qstate["summary"] = save_session_attempts(
                        SQLITE_PATH,
                        qstate["session_id"],
                        qstate["mode"],
                        att_rows,
                        duration_sec=time.time() - float(qstate["start_ts"]),
                    )
                    sync_to_mock_logs(SQLITE_PATH, MOCK_LOGS_PATH)
                    qstate["submitted"] = True
                    st.rerun(scope="fragment")

                if qstate["submitted"] and qstate.get("summary"):
                    sm = qstate["summary"]
                    st.success(
                        f"Session Saved & Synced to `mock_logs.csv`! Net Score: **{sm['net_score']:.2f} / {sm['total_questions']}** | "
                        f"Correct={sm['correct']}, Wrong={sm['wrong']}, Skipped(E)={sm['skipped_e']}, Blank Penalty={sm['blank_penalized']}"
                    )

            _render_pyq_quiz_fragment()

    # ------------------------------------------------------------------
    # TAB 8: PERSONAL PERFORMANCE ANALYZER
    # ------------------------------------------------------------------
    with tab8:
        st.subheader("Personal PYQ Performance Analyzer & Closed-Loop Sync")
        sess_df = load_sessions_df(SQLITE_PATH)
        att_df = load_attempts_df(SQLITE_PATH)

        if st.button("Sync SQLite Attempts -> `data/personal/mock_logs.csv`"):
            synced = sync_to_mock_logs(SQLITE_PATH, MOCK_LOGS_PATH)
            st.success(f"Synced {len(synced)} unit-session rows to `{MOCK_LOGS_PATH.name}`.")

        if att_df.empty:
            st.info("No practiced PYQs recorded yet. Complete a session in Tab 7 to unlock unit diagnostics, guessing EV audit, and pacing telemetry.")
        else:
            ov_sum = compute_score_summary(att_df)
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Sessions Completed", int(sess_df["completed_at"].notna().sum()) if not sess_df.empty else 0)
            k2.metric("Total PYQs Practiced", ov_sum["total_questions"])
            k3.metric("Overall Accuracy", f"{ov_sum['accuracy_pct']:.1f}%")
            k4.metric("Avg Net (Scaled 150)", f"{ov_sum['scaled_150_net']:.2f}")
            k5.metric("Negative-Marking Bleed", f"-{ov_sum['neg_marking_bleed'] + ov_sum['blank_penalty_drag']:.2f}")

            if not sess_df.empty:
                comp_s = sess_df[sess_df["completed_at"].notna()].copy()
                if not comp_s.empty:
                    comp_s["scaled_150"] = comp_s["net_score"].astype(float) * 150.0 / np.maximum(1, comp_s["total_questions"].astype(float))
                    fig_tr = go.Figure(go.Scatter(
                        x=comp_s["started_at"].astype(str).str[:16],
                        y=comp_s["scaled_150"],
                        mode="lines+markers",
                        name="Scaled Net / 150",
                        line=dict(color="#1E3A8A", width=2.5),
                    ))
                    fig_tr.add_hline(y=88.0, line_dash="dash", line_color="#D97706", annotation_text="71st UR (88.0)")
                    fig_tr.add_hline(y=91.67, line_dash="dash", line_color="#DC2626", annotation_text="Post-68th Peak (91.67)")
                    fig_tr.update_layout(title="Scaled-to-150 Net Score Trend Across Practice Sessions", height=320, yaxis_title="Scaled Net Score")
                    st.plotly_chart(fig_tr, use_container_width=True)

            udiag = compute_unit_diagnostics(att_df, master)
            tested_u = udiag[udiag["attempted"] > 0]
            st.subheader("Weakest Units Priority Fix Table (with WP22 Booklet Page Citations)")
            st.dataframe(
                tested_u[["unit_id", "subject_id", "attempted", "correct", "wrong", "accuracy_pct", "net_bleed", "avg_sec_per_q", "expected_72nd_q", "priority_fix_score", "booklet_refs"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "accuracy_pct": st.column_config.ProgressColumn("Accuracy %", min_value=0, max_value=100, format="%.1f%%"),
                    "priority_fix_score": st.column_config.NumberColumn("Priority Fix", format="%.3f"),
                },
            )

            ev_col, err_col = st.columns(2)
            with ev_col:
                st.subheader("Guessing EV Audit (vs 25.0% Breakeven)")
                ev_df = compute_confidence_ev_audit(att_df)
                st.dataframe(ev_df, use_container_width=True, hide_index=True)
            with err_col:
                st.subheader("Error-Tag Breakdown & Pacing Outliers")
                err_vc = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])]["error_tag"].value_counts().reset_index()
                err_vc.columns = ["error_tag", "count"]
                st.dataframe(err_vc, use_container_width=True, hide_index=True)

            mistakes_df = att_df[att_df["outcome"].isin(["WRONG", "BLANK_PENALTY"])].copy()
            if not mistakes_df.empty:
                st.download_button(
                    "Download Mistake Log (`mistakes_review.csv`)",
                    data=mistakes_df.to_csv(index=False).encode("utf-8"),
                    file_name="mistakes_review.csv",
                    mime="text/csv",
                )
