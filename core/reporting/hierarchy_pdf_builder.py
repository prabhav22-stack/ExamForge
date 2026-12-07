"""
core/reporting/hierarchy_pdf_builder.py
Generates outputs/72ND_BPSC_SUBJECT_UNIT_SUBTOPIC_RANKING.pdf strictly from
data/processed/72ND_BPSC_FORECAST_MASTER.json.
Every Subject -> Ranked Units -> Ranked Subtopics within each Unit, with Booklet Page Citations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


class HierarchyCanvas(canvas.Canvas):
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
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(colors.HexColor("#334155"))
        if self._pageNumber > 1:
            self.drawString(36, 758, "EXAMFORGE | 72ND BPSC SUBJECT -> UNIT -> SUBTOPIC WEIGHTING & RANKING")
            self.drawRightString(576, 758, "SOURCE: 72ND_BPSC_FORECAST_MASTER.json")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(36, 752, 576, 752)
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 42, 576, 42)
        self.setFont("Helvetica", 7.5)
        self.drawString(36, 30, "CLEANROOM DETERMINISTIC SYLLABUS WEIGHTING | ZERO-LLM RUNTIME CORE")
        self.drawRightString(576, 30, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def _largest_remainder_round(values: List[float], target_sum: float, decimals: int = 2) -> List[float]:
    """Deterministic Hamilton largest-remainder rounding so displayed 2-dp values sum to target_sum."""
    if not values:
        return []
    scale = 10 ** decimals
    target_int = int(round(float(target_sum) * scale))
    scaled = [float(v) * scale for v in values]
    floors = [int(math.floor(x + 1e-12)) for x in scaled]
    rem = target_int - sum(floors)
    if rem > 0:
        order = sorted(range(len(values)), key=lambda i: (-(scaled[i] - floors[i]), i))
        for i in order[:rem]:
            floors[i] += 1
    elif rem < 0:
        order = sorted(range(len(values)), key=lambda i: ((scaled[i] - floors[i]), i))
        for i in order[:(-rem)]:
            floors[i] -= 1
    return [f / scale for f in floors]


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    s = "" if text is None else str(text)
    if s.strip() in {"", "nan", "NaN", "None"}:
        s = "-"
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(s, style)


def _styled_tbl(data: List[List[Any]], col_widths: List[float], header_bg: str = "#1E3A8A") -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def generate_hierarchy_ranking_pdf(master_json_path: Path, output_pdf_path: Path) -> Path:
    master = json.loads(master_json_path.read_text(encoding="utf-8"))
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=46,
        bottomMargin=46,
        invariant=1,
    )

    styles = getSampleStyleSheet()
    st_title = ParagraphStyle("T", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=colors.HexColor("#1E3A8A"))
    st_sub = ParagraphStyle("ST", parent=styles["Normal"], fontName="Helvetica", fontSize=9.0, leading=12.5, textColor=colors.HexColor("#475569"))
    st_subj = ParagraphStyle("SJ", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.0, leading=15, textColor=colors.HexColor("#1E3A8A"), spaceBefore=8, spaceAfter=4, keepWithNext=True)
    st_unit = ParagraphStyle("UN", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#0F172A"), spaceBefore=5, spaceAfter=2, keepWithNext=True)
    st_cell = ParagraphStyle("CL", parent=styles["Normal"], fontName="Helvetica", fontSize=7.0, leading=8.8, textColor=colors.HexColor("#1E293B"))
    st_cell_bold = ParagraphStyle("CLB", parent=st_cell, fontName="Helvetica-Bold")

    story: List[Any] = []
    texam = master["target_exam"]
    dims = master["registry_dimensions"]
    wp25 = master.get("wp25_stage3_hardening", {})
    n_eff_unw = float(wp25.get("n_eff_unweighted", wp25.get("n_eff_cycles", 6.0)))
    n_eff_kish = float(wp25.get("n_eff_kish_decayed", n_eff_unw))

    # Optional Round 3 classification / CI / subtopic BSS metadata (if present on disk)
    r3_path = master_json_path.parent / "round3_audit_report.json"
    r3_meta = json.loads(r3_path.read_text(encoding="utf-8")) if r3_path.exists() else {}
    r3_unit_map = {u["unit_id"]: u for u in r3_meta.get("p3_unit_classifications", [])}
    r3_st_map = {s["subtopic_id"]: s for s in r3_meta.get("p3_subtopic_classifications", [])}

    story.append(Paragraph("72nd BPSC Prelims: Subject, Unit & Subtopic Weighting Guide", st_title))
    story.append(Paragraph(
        f"Target Exam: {texam['name']} ({texam['exam_date']}) | "
        f"{dims['dynamic_subject_count']} Subjects -> {dims['dynamic_unit_count']} Units -> {dims['dynamic_subtopic_count']} Subtopics | "
        f"Conserved Qs: {master['subject_forecast']['expected_sum']:.2f} | "
        f"N_eff={n_eff_unw:.1f} (Kish ESS={n_eff_kish:.4f})",
        st_sub,
    ))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1E3A8A")))
    story.append(Spacer(1, 8))

    # Page 1: Subject-Level Overview Table (D2: Largest-Remainder Display Rounding to 150.00)
    subjects_sorted = sorted(master["subject_forecast"]["subjects"], key=lambda x: -float(x["expected_count"]))
    subj_disp_qs = _largest_remainder_round([float(s["expected_count"]) for s in subjects_sorted], 150.0, 2)
    subj_disp_map = {str(s["subject_id"]): qd for s, qd in zip(subjects_sorted, subj_disp_qs)}

    subj_rows: List[List[Any]] = [["Rank", "Subject", "Expected Qs", "Share (%)", "80% Range [Q10, Q90]", "Std Dev", "Units"]]
    units_by_subj: Dict[str, List[Dict[str, Any]]] = {}
    for u in master["unit_forecast"]["units"]:
        units_by_subj.setdefault(str(u["subject_id"]), []).append(u)

    for idx_s, s in enumerate(subjects_sorted, 1):
        sid = str(s["subject_id"])
        eq = subj_disp_map[sid]
        n_u = len(units_by_subj.get(sid, []))
        subj_rows.append([
            _p(str(idx_s), st_cell_bold),
            _p(f"{s['subject_name']} ({sid})", st_cell_bold),
            _p(f"{eq:.2f}", st_cell_bold),
            _p(f"{eq / 1.5:.2f}%", st_cell),
            _p(f"[{s['q10']:.0f}, {s['q90']:.0f}]", st_cell),
            _p(f"{s['std_dev']:.2f}", st_cell),
            _p(str(n_u), st_cell),
        ])
    subj_rows.append([
        _p("-", st_cell_bold),
        _p("TOTAL (Conserved)", st_cell_bold),
        _p(f"{sum(subj_disp_qs):.2f}", st_cell_bold),
        _p("100.00%", st_cell_bold),
        _p("-", st_cell),
        _p("-", st_cell),
        _p(str(dims["dynamic_unit_count"]), st_cell_bold),
    ])
    story.append(_styled_tbl(subj_rows, [32, 205, 65, 58, 85, 50, 45]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Display Policy (D2/P7): Expected Qs at Subject, Unit, and Subtopic levels use deterministic hierarchical largest-remainder rounding at 2 dp so every level sums to exactly 150.00.",
        st_cell,
    ))
    story.append(Paragraph(
        "Tier Cutoffs (P7): Tier S (>=1.25 Q), Tier A (0.95-1.25 Q), Tier B (0.70-0.95 Q), Tier C (<0.70 Q). Boundaries are heuristic thresholds vs +/-0.4 Q sampling noise; '*' marks subtopics whose 80% bootstrap CI crosses a cutoff.",
        st_cell,
    ))
    story.append(Paragraph(
        "Calibration & Precision Notes (P5/P6): Subtopic P(>=1) Brier Skill Score <= 0 (near coin-flip); guide displays coarse Presence buckets (Likely >=0.70 / Possible >=0.40 / Unlikely <0.40), keeping exploratory probabilities in JSON only. Under overdispersion/paired noise, empirical 80% NegBin PI coverage drops below 70% (treat [Q10, Q90] as lower bounds). Units ranked #2-#13 have overlapping rank intervals and are statistical ties; only INFORMATIVE-ROBUST units are reliable anchors.",
        st_cell,
    ))
    story.append(Spacer(1, 6))

    # Lookup helpers for units and subtopics
    unit_brief_map = {b["unit_id"]: b for b in master.get("unit_intelligence_briefs", [])}
    subtopics_by_unit: Dict[str, List[Dict[str, Any]]] = {}
    for st_row in master.get("subtopic_priority_matrix", []):
        subtopics_by_unit.setdefault(str(st_row["unit_id"]), []).append(st_row)

    # Per-Subject Sections: Subject -> Ranked Units -> Ranked Subtopics
    for idx_s, s in enumerate(subjects_sorted, 1):
        story.append(PageBreak())
        sid = str(s["subject_id"])
        eq_s = subj_disp_map[sid]
        story.append(Paragraph(
            f"{idx_s}. {s['subject_name']} ({sid}) — {eq_s:.2f} Qs ({eq_s / 1.5:.2f}%) | 80% PI [{s['q10']:.0f}, {s['q90']:.0f}]",
            st_subj,
        ))
        story.append(HRFlowable(width="100%", thickness=0.7, color=colors.HexColor("#94A3B8")))
        story.append(Spacer(1, 4))

        s_units = sorted(units_by_subj.get(sid, []), key=lambda x: (-float(x["expected_q_reconciled"]), str(x["unit_id"])))
        unit_disp_qs = _largest_remainder_round([float(u["expected_q_reconciled"]) for u in s_units], eq_s, 2)
        unit_disp_map = {str(u["unit_id"]): uqd for u, uqd in zip(s_units, unit_disp_qs)}

        # Compact Subject-Level Unit Ranking Table
        u_ov_rows: List[List[Any]] = [["#", "Unit ID", "Unit Name", "Exp Q", "Share", "Rank [Q10,Q90]", "P(Top15)", "P(>=1)", "Reliability", "Booklet Refs"]]
        for u_rank, u in enumerate(s_units, 1):
            uid = str(u["unit_id"])
            br = unit_brief_map.get(uid, {})
            u_name = br.get("unit_name", uid)
            brefs = br.get("booklet_refs", [])
            cite_str = "; ".join(r["citation"] for r in brefs) if brefs else "EXTERNAL_PREP"
            uq = unit_disp_map[uid]
            rk_band = f"[{u.get('rank_q10', '-')}, {u.get('rank_q90', '-')}]" if "rank_q10" in u else f"[{u['q10']:.0f}, {u['q90']:.0f}]"
            p_t15 = f"{float(u.get('prob_top_15', 0.0)):.2f}" if "prob_top_15" in u else "-"
            r3_u = r3_unit_map.get(uid, {})
            rel_lbl = str(r3_u.get("reliability_class", "INFO-ROBUST" if float(u.get("data_weight", 0.0)) >= 0.7 else "PRIOR-DRIVEN"))
            rel_lbl = rel_lbl.replace("INFORMATIVE-ROBUST", "INFO-ROBUST")
            u_ov_rows.append([
                _p(str(u_rank), st_cell_bold),
                _p(uid, st_cell),
                _p(u_name, st_cell),
                _p(f"{uq:.2f}", st_cell_bold),
                _p(f"{uq / 1.5:.2f}%", st_cell),
                _p(rk_band, st_cell),
                _p(p_t15, st_cell),
                _p(f"{u['prob_ge_1']:.2f}", st_cell),
                _p(rel_lbl, st_cell),
                _p(cite_str, st_cell),
            ])
        story.append(_styled_tbl(u_ov_rows, [16, 86, 102, 32, 32, 48, 34, 34, 52, 104], header_bg="#1E3A8A"))
        story.append(Spacer(1, 8))

        # Within each Unit: Ranked Subtopics Table
        for u_rank, u in enumerate(s_units, 1):
            uid = str(u["unit_id"])
            br = unit_brief_map.get(uid, {})
            u_name = br.get("unit_name", uid)
            uq = unit_disp_map[uid]
            brefs = br.get("booklet_refs", [])
            cite_str = "; ".join(r["citation"] for r in brefs) if brefs else "EXTERNAL_PREP"

            u_header = Paragraph(
                f"Unit #{u_rank}: {u_name} ({uid}) — {uq:.2f} Qs ({uq / 1.5:.2f}%) | P(>=1)={u['prob_ge_1']:.2f} | Refs: {cite_str}",
                st_unit,
            )

            sts = sorted(
                subtopics_by_unit.get(uid, []),
                key=lambda x: (-float(x["expected_q_reconciled"]), -float(x["prob_bb_ge_1"]), str(x["subtopic_id"])),
            )
            st_disp_qs = _largest_remainder_round([float(r["expected_q_reconciled"]) for r in sts], uq, 2)
            st_rows: List[List[Any]] = [["#", "Subtopic ID", "Subtopic Name", "Tier", "Exp Q", "Presence", "Booklet Citations / Prep"]]
            for st_rank, (r, eq_st_disp) in enumerate(zip(sts, st_disp_qs), 1):
                eq_st_raw = float(r["expected_q_reconciled"])
                if eq_st_raw >= 1.25:
                    tier_short = "Tier S"
                elif eq_st_raw >= 0.95:
                    tier_short = "Tier A"
                elif eq_st_raw >= 0.70:
                    tier_short = "Tier B"
                else:
                    tier_short = "Tier C"
                r3_st = r3_st_map.get(str(r["subtopic_id"]), {})
                if r3_st.get("is_tier_boundary", False):
                    tier_short = f"{tier_short}*"
                p_val = float(r["prob_bb_ge_1"])
                pres_bucket = str(r.get("prob_bb_bucket") or ("Likely" if p_val >= 0.70 else ("Possible" if p_val >= 0.40 else "Unlikely")))
                st_name = str(r["subtopic_name"])
                if int(r.get("raw_total_count_all", 0)) == 0:
                    st_name = f"{st_name} [Prior-driven, no data]"
                st_cite = str(r.get("booklet_citations", "") or "").strip()
                if st_cite in {"", "nan", "NaN", "None"}:
                    st_cite = "EXTERNAL_PREP"
                st_rows.append([
                    _p(str(st_rank), st_cell_bold),
                    _p(r["subtopic_id"], st_cell),
                    _p(st_name, st_cell),
                    _p(tier_short, st_cell),
                    _p(f"{eq_st_disp:.2f}", st_cell_bold),
                    _p(pres_bucket, st_cell),
                    _p(st_cite, st_cell),
                ])

            st_tbl = _styled_tbl(st_rows, [20, 108, 152, 42, 36, 40, 142], header_bg="#334155")
            story.append(KeepTogether([u_header, st_tbl, Spacer(1, 5)]))

    doc.build(story, canvasmaker=HierarchyCanvas)
    return output_pdf_path
