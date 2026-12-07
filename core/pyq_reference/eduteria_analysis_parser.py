"""
core/pyq_reference/eduteria_analysis_parser.py
WP24.8.1: Coordinate-Exact Parser for EduTeria BPSC PYQ analysis.pdf (pp. I-VIII).
Extracts 63rd-71st cutoffs, subject-wise totals, and 11 chapter-wise count tables (~120 tags),
validates row/column sums & cutoff parity against data/registry/official_cutoffs.csv,
and exports data/registry/eduteria_chapter_analysis.yaml.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pdfplumber
import yaml


CYCLE_COLS = ["63rd", "64th", "65th", "66th", "67th_reexam", "68th", "69th", "70th", "70th_reexam", "71st"]

# Expected table order across pp. 3..8 (0-based pages 2..7)
PAGE_SECTION_ORDER: List[Tuple[int, int, str, str]] = [
    (2, 0, "Modern India", "HISTORY"),
    (2, 1, "Medieval India", "HISTORY"),
    (3, 0, "Ancient India", "HISTORY"),
    (3, 1, "Indian Constitution and Polity", "POLITY"),
    (4, 0, "Bihar Special", "BIHAR_SPECIAL"),
    (4, 1, "Indian Economy", "ECONOMY"),
    (5, 0, "Geography of India and the World", "GEOGRAPHY"),
    (5, 1, "Physics", "SCIENCE"),
    (6, 0, "Chemistry", "SCIENCE"),
    (6, 1, "Biology", "SCIENCE"),
    (7, 0, "Current Affairs", "CURRENT_AFFAIRS"),
]

CONTINUATION_PREFIXES = (
    "companies in india", "political, economic", "administrative)", "movements",
    "and related facts", "harappan civilization", "suf", "their books/works",
    "and related personalities", "indian constitution", "policy",
    "and constitutional amendments", "of the indian constitution", "budget",
    "plans, planning commission", "niti aayog", "programmes", "organisation, trade",
    "payments", "deserts/straits", "structure", "instruments and their functions",
    "and their uses", "plants", "carbohydrates, fats, proteins", "etc",
    "international events", "economic, political", "international",
    "awards and honours", "policies", "authors", "international meetings",
    "conferences", "defence system", "program", "and modern india)", "biology)",
)


def _clean_cell(val: Any) -> str:
    s = re.sub(r"\s+", " ", str(val or "")).strip()
    # Strip stray watermark fragments like "dfs", "@A", "apdfs"
    s = re.sub(r"\b(?:dfs|apdfs)\b", "", s, flags=re.I).strip()
    return s


def _parse_int_cell(val: Any) -> int:
    s = _clean_cell(val)
    m = re.search(r"\b(\d{1,2})\b", s)
    return int(m.group(1)) if m else 0


def _merge_wrapped_table_rows(raw_rows: List[List[Any]]) -> List[Dict[str, Any]]:
    """
    Merges multi-line wrapped rows from pdfplumber's 11-column chapter tables
    into clean logical {tag, counts} records.
    """
    # Skip header rows until after 'Chapters'
    start_idx = 0
    for idx, r in enumerate(raw_rows):
        c0 = _clean_cell(r[0]).lower()
        if "chapters" in c0 or "subjects" in c0:
            start_idx = idx + 1
            # Skip any immediate continuation header row like '(Re)'
            while start_idx < len(raw_rows) and any("(re)" in _clean_cell(x).lower() for x in raw_rows[start_idx]):
                start_idx += 1
            break

    merged: List[Dict[str, Any]] = []
    cur_label_parts: List[str] = []
    cur_nums: List[int] = [0] * 10
    has_any_num = False

    def _flush() -> None:
        nonlocal cur_label_parts, cur_nums, has_any_num
        lbl = re.sub(r"\s+", " ", " ".join(cur_label_parts)).strip()
        # Normalize minor typos in PDF labels
        lbl = lbl.replace("Isthumus", "Isthmus").replace("ItsTerritory", "Its Territory").replace("political, economic, (", "political, economic, administrative)")
        lbl = re.sub(r"\)\s*administrative\)", ")", lbl)
        if lbl and not lbl.startswith("*"):
            merged.append({
                "tag": lbl,
                "counts": {cyc: cur_nums[i] for i, cyc in enumerate(CYCLE_COLS)},
            })
        cur_label_parts = []
        cur_nums = [0] * 10
        has_any_num = False

    for r in raw_rows[start_idx:]:
        cells = [_clean_cell(c) for c in r[:11]]
        if len(cells) < 11:
            cells += [""] * (11 - len(cells))
        c0 = cells[0]
        if c0.startswith("*"):
            continue
        row_nums = [_parse_int_cell(c) for c in cells[1:11]]
        row_has_num = any(n > 0 for n in row_nums)

        if not c0 and not row_has_num:
            if cur_label_parts and has_any_num:
                _flush()
            continue

        c0_low = c0.lower()
        is_cont = (
            (not c0 and row_has_num)
            or any(c0_low.startswith(p) for p in CONTINUATION_PREFIXES)
            or (c0 and c0[0].islower())
        )

        if is_cont and cur_label_parts:
            if c0:
                cur_label_parts.append(c0)
            for i in range(10):
                if row_nums[i] > 0:
                    cur_nums[i] = row_nums[i]
            if row_has_num:
                has_any_num = True
        else:
            if cur_label_parts:
                _flush()
            if c0:
                cur_label_parts.append(c0)
            cur_nums = list(row_nums)
            has_any_num = row_has_num

    if cur_label_parts:
        _flush()
    return merged


def parse_eduteria_analysis_pdf(
    pdf_path: Path,
    official_cutoffs_csv: Path,
    out_yaml_path: Path,
) -> Dict[str, Any]:
    """
    Parses EduTeria BPSC PYQ analysis.pdf (pp. I-VIII), cross-verifies cutoffs
    against `official_cutoffs.csv`, checks row/column sums, and exports
    `data/registry/eduteria_chapter_analysis.yaml`.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"EduTeria analysis PDF not found: {pdf_path}")

    cutoffs_extracted: Dict[str, Dict[str, float]] = {}
    subject_totals: Dict[str, Dict[str, int]] = {}
    sections_data: Dict[str, Any] = {}

    with pdfplumber.open(str(pdf_path)) as doc:
        # 1. Pages 1-2 (0-based 0, 1): Cutoffs
        for pno in (0, 1):
            tbl = doc.pages[pno].extract_tables()[0]
            hdr = [_clean_cell(c) for c in tbl[1]]
            col_map: Dict[int, str] = {}
            for ci, h in enumerate(hdr):
                hl = h.lower()
                if "71st" in hl: col_map[ci] = "71st"
                elif "70th" in hl: col_map[ci] = "70th"
                elif "69th" in hl: col_map[ci] = "69th"
                elif "68th" in hl: col_map[ci] = "68th"
                elif "67th" in hl: col_map[ci] = "67th_reexam"
                elif "66" in hl: col_map[ci] = "66th"
                elif "65th" in hl: col_map[ci] = "65th"
                elif "64th" in hl: col_map[ci] = "64th"
                elif "63rd" in hl: col_map[ci] = "63rd"

            for r in tbl[2:]:
                cat = _clean_cell(r[0]) or _clean_cell(r[1])
                if not cat:
                    continue
                for ci, cyc in col_map.items():
                    val_s = _clean_cell(r[ci] if ci < len(r) else "")
                    m = re.search(r"(\d{2,3}(?:\.\d{1,2})?)", val_s)
                    if m:
                        cutoffs_extracted.setdefault(cyc, {})[cat] = float(m.group(1))

        # 2. Page 2 Table 2: Subject Totals
        subj_tbl = doc.pages[1].extract_tables()[1]
        subj_rows = _merge_wrapped_table_rows(subj_tbl)
        for sr in subj_rows:
            subject_totals[sr["tag"]] = sr["counts"]

        # 3. Pages 3-8: 11 Chapter-Wise Tables
        page_tables_cache: Dict[int, List[List[List[Any]]]] = {}
        for pno in range(2, 8):
            page_tables_cache[pno] = doc.pages[pno].extract_tables()

        for pno, tbl_idx, sec_name, parent_subj in PAGE_SECTION_ORDER:
            raw_t = page_tables_cache[pno][tbl_idx]
            ch_rows = _merge_wrapped_table_rows(raw_t)
            col_sums = {
                cyc: sum(r["counts"][cyc] for r in ch_rows)
                for cyc in CYCLE_COLS
            }
            sections_data[sec_name] = {
                "parent_subject": parent_subj,
                "tag_count": len(ch_rows),
                "column_sums": col_sums,
                "chapters": ch_rows,
            }

    # Verify cutoffs parity against official_cutoffs.csv (66th-71st UR Male)
    cutoff_parity: List[Dict[str, Any]] = []
    if official_cutoffs_csv.exists():
        oc_df = pd.read_csv(official_cutoffs_csv)
        for _, r in oc_df.iterrows():
            cyc = str(r["cycle"]).strip()
            if cyc in cutoffs_extracted and pd.notna(r.get("ur_male")):
                csv_ur = float(r["ur_male"])
                pdf_ur = cutoffs_extracted[cyc].get("Unreserved")
                cutoff_parity.append({
                    "cycle": cyc,
                    "csv_ur_male": csv_ur,
                    "pdf_unreserved": pdf_ur,
                    "exact_match": (pdf_ur == csv_ur),
                })

    # Row/Column sum sanity checks (History = Modern+Medieval+Ancient, Science = Phy+Chem+Bio)
    sum_checks: Dict[str, Any] = {}
    for cyc in ["66th", "67th_reexam", "68th", "69th", "70th", "70th_reexam", "71st"]:
        hist_sum = (
            sections_data["Modern India"]["column_sums"][cyc]
            + sections_data["Medieval India"]["column_sums"][cyc]
            + sections_data["Ancient India"]["column_sums"][cyc]
        )
        sci_sum = (
            sections_data["Physics"]["column_sums"][cyc]
            + sections_data["Chemistry"]["column_sums"][cyc]
            + sections_data["Biology"]["column_sums"][cyc]
        )
        sum_checks[cyc] = {
            "history_chapter_sum": hist_sum,
            "science_chapter_sum": sci_sum,
            "polity_chapter_sum": sections_data["Indian Constitution and Polity"]["column_sums"][cyc],
            "economy_chapter_sum": sections_data["Indian Economy"]["column_sums"][cyc],
            "geography_chapter_sum": sections_data["Geography of India and the World"]["column_sums"][cyc],
            "bihar_special_chapter_sum": sections_data["Bihar Special"]["column_sums"][cyc],
            "ca_chapter_sum": sections_data["Current Affairs"]["column_sums"][cyc],
        }

    total_tags = sum(s["tag_count"] for s in sections_data.values())
    payload = {
        "version": "1.0",
        "source_pdf": pdf_path.name,
        "total_chapter_tags": total_tags,
        "cutoff_parity_ur_male": cutoff_parity,
        "subject_totals_p_ii": subject_totals,
        "column_sum_sanity_checks": sum_checks,
        "sections": sections_data,
    }
    out_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)

    return {
        "total_sections": len(sections_data),
        "total_chapter_tags": total_tags,
        "cutoff_parity_all_exact": all(c["exact_match"] for c in cutoff_parity),
        "cutoff_parity": cutoff_parity,
        "out_yaml": str(out_yaml_path),
    }
