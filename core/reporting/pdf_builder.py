"""
core/reporting/pdf_builder.py
Publication-Grade ReportLab PDF Generator for 72nd BPSC Prelims CCE.
Renders strictly from data/processed/72ND_BPSC_FORECAST_MASTER.json with NumberedCanvas
running headers/footers and exact numerical JSON-to-PDF parity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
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

        story: List[Any] = []
        texam = master["target_exam"]
        dims = master["registry_dimensions"]
        wf_ab = master["walk_forward_ablation"]
        ca_win = master["ca_empirical_window"]
        bihar_fp = master["orthogonal_bihar_footprint"]

        story.append(Paragraph("ExamForge: 72nd BPSC Prelims CCE Intelligence Report", st_title))
        story.append(Paragraph(
            f"Target Exam: {texam['name']} | Date: {texam['exam_date']} | Zero-LLM Cleanroom Deterministic Pipeline (Seed {master['reproducibility']['rng_seed']})",
            st_sub,
        ))
        story.append(Spacer(1, 6))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1E3A8A")))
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

        # Section 2: Subject Volume & Volatility Table
        story.append(Paragraph("2. Subject-Level Constrained 150-Question Allocation (Dirichlet-Multinomial)", st_h1))
        subj_rows = [["Subject", "Expected Qs", "10–90% Range", "Std Dev", "SVI", "Hist Min/Med/Max", "FDR Trend"]]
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
        story.append(_styled_table(subj_rows, [145, 58, 65, 48, 42, 85, 97]))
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
                f"{r['id']}{tag}",
                r["name"][:34],
                str(r["folds_evaluated"]),
                f"{cm['rps']:.4f}",
                f"{cm['nll']:.4f}",
                f"{cm['mae']:.4f}",
                f"{cm['pi_80_coverage']:.3f}",
                f"{bm['brier_score']:.4f}",
                f"{bm['ece']:.4f}",
            ])
        story.append(_styled_table(ab_rows, [38, 165, 34, 50, 50, 50, 50, 50, 50], font_size=7.0))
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
            story.append(Paragraph(
                f"<b>WP18 Multi-Tier MCKP (240h):</b> Expected Net = {em['expected_net_score']:.2f}, "
                f"CVaR-10% = {em['cvar10_net_score']:.2f}, Hours = {em['hours_used']:.1f}h "
                f"(Gain vs Binary = {mckp.get('gain_over_binary_knapsack')}).",
                st_body,
            ))
        stress = master.get("wp19_adversarial_stress_tests", {})
        if stress.get("scenarios"):
            story.append(Paragraph(
                f"<b>WP19 Stress Test & Promotion Gate:</b> Minimax Net = {stress['minimax_expected_net']:.2f} "
                f"({stress['worst_scenario']}), Top Vulnerability = {stress['top_vulnerability_unit']}. "
                f"Promoted Stack = {master.get('wp20_promotion_ablation', {}).get('active_promoted_stack', 'N/A')}.",
                st_body,
            ))

        doc.build(story, canvasmaker=NumberedCanvas)
        return output_pdf_path
