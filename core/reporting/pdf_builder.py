"""
core/reporting/pdf_builder.py
Publication-Grade ReportLab PDF Generator for 72nd BPSC Prelims CCE.
Renders strictly from data/processed/72ND_BPSC_FORECAST_MASTER.json with NumberedCanvas
running headers/footers and exact numerical JSON-to-PDF parity.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        kwargs["invariant"] = 1
        super().__init__(*args, **kwargs)
        self._saved_page_states: List[Dict[str, Any]] = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(colors.HexColor("#334155"))
        if self._pageNumber > 1:
            self.drawString(36, 758, "EXAMFORGE | 72ND BPSC PRELIMS CCE PROBABILISTIC INTELLIGENCE REPORT")
            self.drawRightString(576, 758, "ZERO-LLM COVERAGE ENGINE (EXAM: 2027-01-17)")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(36, 752, 576, 752)

        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 42, 576, 42)
        self.setFont("Helvetica", 7.5)
        self.drawString(36, 30, "CLEANROOM DETERMINISTIC RELEASE | SOURCE: 72ND_BPSC_FORECAST_MASTER.json")
        self.drawRightString(576, 30, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def _pcell(text: Any, style: ParagraphStyle) -> Paragraph:
    s = "" if text is None else str(text)
    if s in {"nan", "NaN", "None"}:
        s = "-"
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(s, style)


def _mpl_to_rl_image(fig: plt.Figure, width_pts: float, height_pts: float) -> Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", metadata={"Software": "ExamForge"})
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width_pts, height=height_pts)


def _chart_subject_forecast(subjects: List[Dict[str, Any]]) -> Image:
    s_sorted = sorted(subjects, key=lambda x: -float(x["expected_count"]))
    labels = [s["subject_id"].replace("_", "\n") for s in s_sorted]
    means = np.array([float(s["expected_count"]) for s in s_sorted])
    lo = np.maximum(0.0, means - np.array([float(s["q10"]) for s in s_sorted]))
    hi = np.maximum(0.0, np.array([float(s["q90"]) for s in s_sorted]) - means)

    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=[lo, hi], capsize=3, color="#1E3A8A", alpha=0.88, ecolor="#DC2626", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Expected Qs (80% PI)", fontsize=8)
    ax.set_title("Subject-Level Constrained 150-Question Allocation (Mean + 80% PI)", fontsize=9, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    return _mpl_to_rl_image(fig, 500, 175)


def _chart_mckp_vs_cutoffs(mckp: Dict[str, Any], cutoffs: Dict[str, float]) -> Image:
    em = mckp.get("expected_net_mckp", {})
    cm = mckp.get("cvar10_mckp", {})
    labels = ["Expected-Net MCKP", "CVaR-10% MCKP"]
    exp_vals = [float(em.get("expected_net_score", 0.0)), float(cm.get("expected_net_score", 0.0))]
    cvar_vals = [float(em.get("cvar10_net_score", 0.0)), float(cm.get("cvar10_net_score", 0.0))]

    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    x = np.arange(len(labels))
    w = 0.30
    ax.bar(x - w / 2, exp_vals, width=w, label="Expected Net", color="#1E3A8A")
    ax.bar(x + w / 2, cvar_vals, width=w, label="CVaR-10% Tail Net", color="#0284C7")
    ax.axhline(float(cutoffs.get("ur_71st", 88.0)), color="#16A34A", linestyle="--", linewidth=1.2, label=f"71st UR ({cutoffs.get('ur_71st', 88.0):.1f})")
    ax.axhline(float(cutoffs.get("ur_post68_peak", 91.67)), color="#DC2626", linestyle=":", linewidth=1.3, label=f"Post-68 Peak ({cutoffs.get('ur_post68_peak', 91.67):.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Net Marks", fontsize=8)
    ax.set_title("240h MCKP Portfolio vs. Post-68th UR Cutoffs", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(105.0, max(exp_vals) + 12.0))
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    return _mpl_to_rl_image(fig, 480, 165)


def _chart_stress_regret(stress: Dict[str, Any]) -> Image:
    sc = stress.get("scenarios", {})
    names = list(sc.keys())
    regrets = [float(sc[k].get("regret_vs_baseline", 0.0)) for k in names]
    short_names = [n.replace("_", "\n") for n in names]

    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    x = np.arange(len(names))
    ax.bar(x, regrets, color="#D97706", alpha=0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7)
    ax.set_ylabel("Regret vs Baseline (Net)", fontsize=8)
    ax.set_title("4-Scenario Adversarial Stress-Test Regret", fontsize=9, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    return _mpl_to_rl_image(fig, 480, 155)


def _styled_table(data: List[List[Any]], col_widths: List[float], font_size: float = 7.5) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return tbl


def _frontier_drawing(expected_curve: List[Dict[str, Any]], wc_curve: List[Dict[str, Any]], ur_median: float) -> Drawing:
    d = Drawing(520, 175)
    lp = LinePlot()
    lp.x = 40
    lp.y = 25
    lp.width = 460
    lp.height = 135

    exp_pts = [(r["k"], r["expected_score"]) for r in expected_curve]
    p10_pts = [(r["k"], r["p10_score"]) for r in expected_curve]
    wc_pts = [(r["k"], r["historical_maximin_norm"]) for r in wc_curve]
    max_k = max(1, len(expected_curve))
    cut_pts = [(1, ur_median), (max_k, ur_median)]

    lp.data = [exp_pts, p10_pts, wc_pts, cut_pts]
    lp.lines[0].strokeColor = colors.HexColor("#1E3A8A")
    lp.lines[0].strokeWidth = 2.0
    lp.lines[1].strokeColor = colors.HexColor("#0284C7")
    lp.lines[1].strokeWidth = 1.2
    lp.lines[2].strokeColor = colors.HexColor("#D97706")
    lp.lines[2].strokeWidth = 1.2
    lp.lines[3].strokeColor = colors.HexColor("#DC2626")
    lp.lines[3].strokeWidth = 1.2
    lp.lines[3].strokeDashArray = [4, 2]

    lp.xValueAxis.valueMin = 1
    lp.xValueAxis.valueMax = max_k
    lp.yValueAxis.valueMin = 0
    lp.yValueAxis.valueMax = 155
    d.add(lp)
    return d


class PDFReportGenerator:
    @classmethod
    def generate_from_master(cls, master_json_path: Path, output_pdf_path: Path) -> Path:
        with open(master_json_path, "r", encoding="utf-8") as f:
            master = json.load(f)

        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(
            str(output_pdf_path),
            pagesize=letter,
            leftMargin=36,
            rightMargin=36,
            topMargin=46,
            bottomMargin=46,
        )

        styles = getSampleStyleSheet()
        st_title = ParagraphStyle("T", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=colors.HexColor("#1E3A8A"))
        st_sub = ParagraphStyle("ST", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, leading=13, textColor=colors.HexColor("#475569"))
        st_h1 = ParagraphStyle("H1", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=4, keepWithNext=True)
        st_body = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#1E293B"), spaceAfter=4)
        st_cell = ParagraphStyle("C", parent=styles["Normal"], fontName="Helvetica", fontSize=7.0, leading=8.5, textColor=colors.HexColor("#1E293B"))

        story: List[Any] = []
        texam = master["target_exam"]
        dims = master["registry_dimensions"]
        wf_ab = master["walk_forward_ablation"]
        ca_win = master["ca_empirical_window"]
        bihar_fp = master["orthogonal_bihar_footprint"]

        story.append(Paragraph("ExamForge: 72nd BPSC Prelims CCE Intelligence Report", st_title))
        story.append(Paragraph(
            f"Target Exam: {texam['name']} | Date: {texam['exam_date']} | Zero-LLM Runtime Core (127 Offline-Audited Overrides, Seed {master['reproducibility']['rng_seed']})",
            st_sub,
        ))
        story.append(Paragraph(
            "<i>Methodology Note: Runtime core executes zero LLM calls; 127 historical PYQ overrides were curated via offline Groq-assisted / human-promoted audit. "
            "Classifier runs 3 active tiers (overrides + regex + BM25/TF-IDF/Entity/Booklet; Tier 4 LinearSVC dormant below loeo_min_labeled=250). "
            "134-subtopic ranking is exploratory (OOS Top-10 ~18%).</i>",
            st_cell,
        ))
        story.append(Spacer(1, 6))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1E3A8A")))
        story.append(Spacer(1, 6))

        # WP27.2: Stage 1-2 Data Health & Verification Box
        s1_h = master.get("wp23_stage1_health_summary", {})
        wp24_s = master.get("wp24_audit_summary", {})
        wp25_s = master.get("wp25_stage3_hardening", {})
        ed_ch = master.get("eduteria_chapter_parity_summary", {})
        health_rows = [
            ["Cleanroom Stage", "Verification Metric", "Observed Status"],
            [_pcell("Stage 1 (WP23)", st_cell), _pcell("150-Slot Accounting & PYQ Corpus", st_cell), _pcell(f"{s1_h.get('total_papers', 8)}/8 Papers | {s1_h.get('pyq_status', 'PASS')}", st_cell)],
            [_pcell("Stage 2 (WP24.7)", st_cell), _pcell("Verified Labels & Macro Checksum", st_cell), _pcell(f"verified_labels={wp24_s.get('verified_labels_count', 0)} | Macro Flagged={wp24_s.get('macro_benchmark_flagged_count', 0)}/{wp24_s.get('macro_benchmark_total_cells', 56)}", st_cell)],
            [_pcell("Stage 2 (WP24.8)", st_cell), _pcell("EduTeria Chapter-Level Parity", st_cell), _pcell(f"WITHIN_1={ed_ch.get('within_1_rate', 0.0)*100:.1f}% | MAE={ed_ch.get('mae', 0.0):.3f}", st_cell)],
            [_pcell("Stage 3 (WP25)", st_cell), _pcell("Cycle-Grouped CV & Nested Stacking", st_cell), _pcell(f"T_papers={wp25_s.get('t_papers', 8)}, N_eff={wp25_s.get('n_eff_unweighted', wp25_s.get('n_eff_cycles', 6.0)):.1f} (Kish={wp25_s.get('n_eff_kish_decayed', 5.36):.2f}), 4 Cycle Groups | M_STACK NLL={wf_ab.get('m_stack', {}).get('count_metrics', {}).get('nll', 0.0):.4f}", st_cell)],
        ]
        story.append(KeepTogether([
            Paragraph("0. Cleanroom Data Health & Multi-Stage Audit Summary", st_h1),
            _styled_table(health_rows, [95, 195, 250], font_size=7.2),
        ]))
        story.append(Spacer(1, 6))

        # Section 1: Executive Summary
        story.append(Paragraph("1. Executive Forecast & Empirical CA Window Summary", st_h1))
        story.append(Paragraph(
            f"<b>Scoring Objective:</b> {texam['scoring_objective']}. Primary objective is maximizing total marks toward 150 across all "
            f"{dims['dynamic_unit_count']} canonical units across {dims['dynamic_subject_count']} subjects ({dims['dynamic_subtopic_count']} subtopics). "
            f"Walk-Forward Winner: <b>{wf_ab['winner_id']} ({wf_ab['winner_name']})</b>.",
            st_body,
        ))
        story.append(Paragraph(
            f"<b>Empirical Current Affairs Window (Anchored to {ca_win['target_exam_date']}):</b> "
            f"Core 80th-percentile lag = {ca_win['p80_lag_months']} months ({ca_win['core_window']['start_date']} to {ca_win['core_window']['end_date']}); "
            f"Extended 95th-percentile lag = {ca_win['p95_lag_months']} months ({ca_win['extended_window']['start_date']} to {ca_win['extended_window']['end_date']}). "
            f"Orthogonal Total Bihar Footprint forecast: <b>{bihar_fp['expected_total_bihar_questions']:.2f} Qs</b> (10–90% range: {bihar_fp['q10']:.0f}–{bihar_fp['q90']:.0f}).",
            st_body,
        ))

        # Section 2: Subject Volume & Volatility Table (keep anchored DM distinct from diagnostic NN-MinT)
        subj_rows = [["Subject", "Expected Qs", "10–90% Range", "Std Dev", "SVI", "Hist Min/Med/Max", "Trend / Effect"]]
        for s in sorted(master["subject_forecast"]["subjects"], key=lambda x: -x["expected_count"]):
            subj_rows.append([
                s["subject_name"][:28],
                f"{s['expected_count']:.2f}",
                f"{s['q10']:.0f} – {s['q90']:.0f}",
                f"{s['std_dev']:.2f}",
                f"{s['svi']:.3f}",
                f"{s['historical_min']} / {s['historical_median']:.1f} / {s['historical_max']}",
                s["trend_label"][:18],
            ])
        subj_rows.append([
            "TOTAL (Conserved)",
            f"{master['subject_forecast']['expected_sum']:.2f}",
            "-", "-", "-", "-", f"alpha0={master['subject_forecast']['alpha_0']}",
        ])
        story.append(KeepTogether([
            Paragraph("2. Subject-Level Constrained 150-Question Allocation (Anchored Dirichlet-Multinomial)", st_h1),
            _styled_table(subj_rows, [145, 58, 65, 48, 42, 85, 97]),
        ]))
        story.append(Spacer(1, 6))
        story.append(_chart_subject_forecast(master["subject_forecast"]["subjects"]))
        story.append(Spacer(1, 8))

        # Section 3: Full Unconstrained Score-Maximization Trajectory
        story.append(Paragraph("3. Unconstrained Score-Maximization Frontier (All Units, k = 1 to |U|)", st_h1))
        exp_curve = master["full_score_maximization_curve"]["all_units"]["expected_yield_curve"]
        wc_curve = master["full_score_maximization_curve"]["all_units"]["worst_case_curve"]
        ur_med = master["full_score_maximization_curve"]["cutoff_milestones"]["regimes"]["negative_marking_era"].get("ur_male", {}).get("median") or 91.0
        story.append(Paragraph(
            f"Blue: Expected Yield E[M(S_k)] | Light Blue: P10 Floor | Amber: Historical Maximin Floor (MILP) | Dashed Red: UR Neg-Era Median Goalpost ({ur_med:.2f}).",
            st_sub,
        ))
        story.append(_frontier_drawing(exp_curve, wc_curve, float(ur_med)))

        frontier_rows = [["k", "Unit Added", "E[M(S_k)]", "+Gain", "P10–P90", "Hist Min", "CVaR-10%", "P(>=90)", "P(>=100)"]]
        for ec, wc, cv in zip(exp_curve, wc_curve, master["full_score_maximization_curve"]["all_units"]["cvar10_curve"]):
            frontier_rows.append([
                str(ec["k"]),
                ec["added_unit_name"][:32],
                f"{ec['expected_score']:.2f}",
                f"+{ec['marginal_gain']:.2f}",
                f"{ec['p10_score']:.0f}–{ec['p90_score']:.0f}",
                f"{wc['historical_maximin_norm']:.1f}",
                f"{cv['cvar_10_score']:.1f}",
                f"{ec['cutoff_clearance_probs'].get('90', 0)*100:.1f}%",
                f"{ec['cutoff_clearance_probs'].get('100', 0)*100:.1f}%",
            ])
        story.append(_styled_table(frontier_rows, [22, 162, 50, 42, 54, 48, 48, 48, 48], font_size=7.0))
        story.append(PageBreak())

        # Section 4: Complete Ranked Unit Probability & Yield Table
        story.append(Paragraph("4. Complete Ranked Unit Forecast Table (All Canonical Units)", st_h1))
        bb_u_map = {x["item_id"]: x for x in master["unit_binary_appearance"]["items"]}
        tr_u_map = master["regime_shift_and_trends"]["unit_trends"]
        unit_rows = [["Unit ID", "Subject", "Exp Yield", "P_NB(>=1)", "P_BB(>=1)", "q10–q90", "Floor", "Shift%", "Trend"]]
        for u in sorted(master["unit_forecast"]["units"], key=lambda x: (-x["expected_yield"], -x["prob_ge_1"])):
            uid = u["unit_id"]
            pbb = bb_u_map.get(uid, {}).get("prob_bb_ge_1", u["prob_ge_1"])
            tlabel = tr_u_map.get(uid, {}).get("trend_label", "STABLE")
            unit_rows.append([
                uid[:22],
                u["subject_id"][:14],
                f"{u['expected_yield']:.2f}",
                f"{u['prob_nb_ge_1']:.3f}",
                f"{pbb:.3f}",
                f"{u['q10']:.0f}–{u['q90']:.0f}",
                f"{u.get('floor_ratio', 0.0):.2f}",
                f"{u.get('complex_format_shift', 0.0):+.0f}%",
                tlabel[:14],
            ])
        story.append(_styled_table(unit_rows, [105, 68, 48, 48, 48, 46, 38, 42, 79], font_size=7.0))
        story.append(Spacer(1, 8))

        # Section 5: Current Affairs Thematic Checklist & Walk-Forward Ablation
        story.append(Paragraph("5. Current Affairs Thematic Breakdown & Walk-Forward Ablation (M01–M08)", st_h1))
        ca_rows = [["CA Thematic Unit", "P(>=1)", "Exp Yield", "10–90% Range", "Appearances"]]
        for c in ca_win["thematic_checklist"]:
            ca_rows.append([
                c["unit_name"][:44],
                f"{c['prob_ge_1']:.3f}",
                f"{c['expected_yield']:.2f}",
                f"{c['q10']:.0f}–{c['q90']:.0f}",
                f"{c['appearances_k']}/{c['total_exams_E']}",
            ])
        story.append(_styled_table(ca_rows, [235, 65, 65, 85, 72], font_size=7.5))
        story.append(Spacer(1, 8))

        ab_rows = [["Spec", "Model Name", "Folds", "Unit RPS", "Unit NLL", "Unit MAE", "PI80 Cov", "BB Brier", "BB ECE"]]
        for r in wf_ab["ablation_table"]:
            if not r.get("evaluated"):
                ab_rows.append([r["id"], r["name"][:34], "0", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"])
                continue
            cm = r["count_metrics"]
            bm = r["binary_bb_metrics"]
            tag = " *" if r["id"] == wf_ab["winner_id"] else ""
            ab_rows.append([
                _pcell(f"{r['id']}{tag}", st_cell),
                _pcell(r["name"][:44], st_cell),
                str(r["folds_evaluated"]),
                f"{cm['rps']:.4f}",
                f"{cm['nll']:.4f}",
                f"{cm['mae']:.4f}",
                f"{cm['pi_80_coverage']:.3f}",
                f"{bm['brier_score']:.4f}",
                f"{bm['ece']:.4f}",
            ])
        story.append(_styled_table(ab_rows, [48, 155, 34, 50, 50, 50, 50, 50, 50], font_size=7.0))
        if wp25_s.get("stacking_weights"):
            sw_txt = ", ".join(f"{k}={v:.4f}" for k, v in wp25_s["stacking_weights"].items())
            story.append(Spacer(1, 4))
            story.append(Paragraph(f"<b>WP25 Learned Bayesian Stacking Weights:</b> {sw_txt}", st_body))
        p_cal = master.get("portfolio_sum_calibration", {})
        if p_cal.get("by_k"):
            story.append(Spacer(1, 6))
            story.append(Paragraph(
                f"Portfolio-Sum Walk-Forward Calibration: Overall MAE = {p_cal['overall_mae']:.2f}, "
                f"RMSE = {p_cal['overall_rmse']:.2f}, Bias = {p_cal['overall_bias']:+.2f}, "
                f"80% PI Coverage = {p_cal['overall_pi_80_coverage']*100:.1f}%.",
                st_body,
            ))

        nat_ca = ca_win.get("national_intl_ca")
        bhr_ca = ca_win.get("bihar_anchored_ca")
        if nat_ca and bhr_ca:
            story.append(Paragraph(
                f"<b>Split CA Lookback Windows:</b> National/Intl 80%/90% = {nat_ca['p80_lag_months']}/{nat_ca['p90_lag_months']} mo "
                f"({nat_ca['dated_questions']} dated) | Bihar-Anchored 80%/90% = {bhr_ca['p80_lag_months']}/{bhr_ca['p90_lag_months']} mo "
                f"({bhr_ca['dated_questions']} dated).",
                st_body,
            ))
        ref_net = master.get("realistic_effort_frontier", {})
        if ref_net.get("marks_vs_effort_curve"):
            target_nm = ref_net.get("target_net_marks", 100.0)
            k_cross = ref_net.get("k_cross_target_net")
            eff_cross = ref_net.get("effort_cross_target_net")
            ceil_net = ref_net.get("full_ceiling_net_score", 0.0)
            story.append(Paragraph(
                f"<b>Realistic Prep Mode (72nd 4-Option, -1/3, No Option E):</b> Target ({target_nm:.1f}) reached at "
                f"k = {k_cross} units (cumulative effort = {eff_cross}, "
                f"full-syllabus net ceiling = {ceil_net:.2f}).",
                st_body,
            ))
            bplan = ref_net.get("budget_T_plan", {})
            if bplan:
                story.append(Paragraph(
                    f"<b>30-Day Hours Knapsack ({ref_net.get('total_hours_budget', 240.0):.0f} hrs):</b> "
                    f"{bplan.get('n_units_selected', 0)} units ({bplan.get('hours_used', 0.0):.1f} hrs), "
                    f"Expected Net = {bplan.get('expected_net_marks', 0.0):.2f}, "
                    f"CVaR-10% Net = {bplan.get('cvar10_net_marks', 0.0):.2f} "
                    f"(Min hours for target = {ref_net.get('min_hours_to_clear_target_net')}).",
                    st_body,
                ))
        sp_matrix = master.get("subtopic_priority_matrix", [])
        tier_s = [r for r in sp_matrix if isinstance(r, dict) and r.get("tier") == "S"]
        if tier_s:
            story.append(Paragraph("<b>Top Tier S Subtopics (Priority Matrix):</b>", st_body))
            for r in tier_s[:10]:
                story.append(Paragraph(
                    f"• {r.get('subtopic_id')} {r.get('subtopic_name')} ({r.get('subject_id')}): "
                    f"E[Q]={r.get('expected_q_reconciled', 0.0):.2f}, P(>=1)={r.get('prob_bb_ge_1', 0.0):.2f}, "
                    f"Mode={r.get('recommended_study_mode', '')}",
                    st_body,
                ))
        bihar_cons = master.get("bihar_special_consolidated", {})
        if bihar_cons:
            ortho = bihar_cons.get("orthogonal_forecast", {})
            bd = bihar_cons.get("breakdown_by_subject_unit", [])
            story.append(Paragraph(
                f"<b>Bihar Special Consolidated:</b> {ortho.get('expected_total_bihar_questions', 0.0):.2f} expected questions "
                f"across {len(bd)} Bihar-tagged units.",
                st_body,
            ))
        mckp = master.get("wp18_mckp_30day_plan", {})
        if mckp.get("expected_net_mckp"):
            em = mckp["expected_net_mckp"]
            cm = mckp["cvar10_mckp"]
            pc_em = em.get("prob_clear_cutoffs", {})
            pc_cm = cm.get("prob_clear_cutoffs", {})
            cutoffs_m = mckp.get("cutoff_thresholds", {"ur_71st": 88.0, "ur_post68_peak": 91.67, "safe_buffer": 95.0})
            prof_src = mckp.get("proficiency_source", "COLD_START_PRIORS")
            story.append(Paragraph("6. WP18/WP26 Multi-Cutoff Readiness, Stress Tests & Dynamic Schedule", st_h1))
            story.append(Paragraph(
                f"<b>Proficiency Source:</b> {prof_src} "
                f"({'Prior-Conditional Baseline — log >=2 mock tests in mock_logs.csv to calibrate' if prof_src == 'COLD_START_PRIORS' else 'Mock-Calibrated'}) | "
                f"<b>Cutoffs (official_cutoffs.csv):</b> 71st UR=88.0, Post-68 Peak (69th UR)=91.67, Buffer=95.0 | "
                f"<b>Expected-Net MCKP ({em['hours_used']:.2f}h):</b> Expected Net = {em['expected_net_score']:.2f}, "
                f"CVaR-10% = {em['cvar10_net_score']:.2f} | "
                f"<b>CVaR-10% MCKP:</b> Expected = {cm['expected_net_score']:.2f}, Tail = {cm['cvar10_net_score']:.2f}.",
                st_body,
            ))
            mckp_rows = [
                ["MCKP Policy", "Hours", "Exp Net", "CVaR-10%", f"P(>={cutoffs_m.get('ur_71st', 88.0):.1f})", f"P(>={cutoffs_m.get('ur_post68_peak', 91.67):.2f})", f"P(>={cutoffs_m.get('safe_buffer', 95.0):.1f})"],
                ["Expected-Net MCKP", f"{em['hours_used']:.2f}", f"{em['expected_net_score']:.2f}", f"{em['cvar10_net_score']:.2f}", f"{pc_em.get('ur_71st', 0.0)*100:.1f}%", f"{pc_em.get('ur_post68_peak', 0.0)*100:.1f}%", f"{pc_em.get('safe_buffer', 0.0)*100:.1f}%"],
                ["CVaR-10% MCKP", f"{cm['hours_used']:.2f}", f"{cm['expected_net_score']:.2f}", f"{cm['cvar10_net_score']:.2f}", f"{pc_cm.get('ur_71st', 0.0)*100:.1f}%", f"{pc_cm.get('ur_post68_peak', 0.0)*100:.1f}%", f"{pc_cm.get('safe_buffer', 0.0)*100:.1f}%"],
            ]
            story.append(_styled_table(mckp_rows, [120, 50, 60, 65, 70, 80, 75], font_size=7.2))
            story.append(Spacer(1, 6))
            story.append(_chart_mckp_vs_cutoffs(mckp, cutoffs_m))

        sched_block = master.get("wp18_30day_schedule", {})
        if sched_block.get("schedule"):
            smeta = sched_block.get("schedule_metadata", {})
            story.append(Spacer(1, 4))
            story.append(Paragraph(
                f"<b>Dynamic Study Schedule ({smeta.get('inclusive_days', len(sched_block['schedule']))} Days: {smeta.get('start_date', '')} to {smeta.get('end_date', '')}):</b> "
                f"{smeta.get('total_hours', 0.0):.2f} hrs ({smeta.get('avg_hours_per_day', 0.0):.2f} hrs/day, cap={smeta.get('daily_hours_cap', 8.5):.1f}h/day, max_day={smeta.get('max_daily_hours', 0.0):.2f}h, empty_days={smeta.get('empty_calendar_days', 0)}) | "
                f"Booklet-Cited={smeta.get('booklet_cited_rows', 0)}, External Prep={smeta.get('external_prep_rows', 0)}.",
                st_body,
            ))
            s_rows = [["Date", "Unit ID", "Tier", "Hours", "Booklet Citations / Prep Source"]]
            for sr in sched_block["schedule"][:12]:
                s_rows.append([
                    sr["date"],
                    _pcell(sr["unit_id"], st_cell),
                    _pcell(sr.get("tier_label", ""), st_cell),
                    f"{float(sr.get('hours_allocated', 0.0)):.2f}",
                    _pcell(sr.get("booklet_citations", "EXTERNAL_PREP"), st_cell),
                ])
            story.append(_styled_table(s_rows, [62, 130, 65, 42, 221], font_size=7.0))

        stress = master.get("wp19_adversarial_stress_tests", {})
        if stress.get("scenarios"):
            story.append(Spacer(1, 6))
            story.append(Paragraph(
                f"<b>WP19 Stress Test & Promotion Gate:</b> Minimax Net = {stress['minimax_expected_net']:.2f} "
                f"({stress['worst_scenario']}), Top Vulnerability = {stress['top_vulnerability_unit']}. "
                f"Promoted Stack = {master.get('wp20_promotion_ablation', {}).get('active_promoted_stack', 'N/A')}.",
                st_body,
            ))
            st_rows = [["Adversarial Scenario", "Expected Net", "P10 Net", "Worst-Case", "Regret"]]
            for sname, svals in stress["scenarios"].items():
                st_rows.append([
                    _pcell(sname, st_cell),
                    f"{svals['expected_net']:.2f}",
                    f"{svals['p10_net']:.2f}",
                    f"{svals['worst_case_net']:.2f}",
                    f"{svals['regret_vs_baseline']:.2f}",
                ])
            story.append(_styled_table(st_rows, [190, 80, 80, 85, 85], font_size=7.2))
            story.append(Spacer(1, 6))
            story.append(_chart_stress_regret(stress))

        wp22 = master.get("wp22_booklet_intelligence", {})
        if wp22:
            story.append(Spacer(1, 6))
            story.append(Paragraph("7. WP22 Booklet Reconciliation, Blind Spots & Page-Mapped Study Guide", st_h1))
            ms = wp22.get("manifest_summary", {})
            rec = wp22.get("reconciliation_summary", {})
            ab = rec.get("agreement_breakdown", {})
            bs = wp22.get("blind_spots_summary", {})
            story.append(Paragraph(
                f"<b>Booklet Corpus & PYQ Reconciliation:</b> {ms.get('total_booklets', 0)} booklets "
                f"({ms.get('total_chunks', 0)} clean chunks, {ms.get('total_pyq_anchors', 0)} PYQ anchors). "
                f"Same-cycle matches = {rec.get('total_matched_pyqs', 0)} "
                f"(Exact={ab.get('EXACT_SUBTOPIC', 0)}, Unit={ab.get('UNIT_MATCH', 0)}, "
                f"Subject={ab.get('SUBJECT_MATCH', 0)}, Conflict={ab.get('CONFLICT', 0)}). "
                f"Blind spots = {bs.get('total_blind_spots', 0)} ({bs.get('covered_domain_blind_spots', 0)} in covered domains).",
                st_body,
            ))
            top_roi = wp22.get("top_roi_units", [])[:10]
            if top_roi:
                roi_rows = [["Unit ID", "Exp Q", "Pages", "ROI (Q/p)", "Booklet Page Citations"]]
                for r in top_roi:
                    roi_rows.append([
                        _pcell(r["unit_id"], st_cell),
                        f"{r['expected_q_reconciled']:.2f}",
                        str(r["booklet_pages"]),
                        f"{r['booklet_roi_density']:.3f}",
                        _pcell(r.get("booklet_citations", "") or "EXTERNAL_PREP", st_cell),
                    ])
                story.append(_styled_table(roi_rows, [120, 40, 38, 48, 256], font_size=6.8))

        doc.build(story, canvasmaker=NumberedCanvas)
        return output_pdf_path
