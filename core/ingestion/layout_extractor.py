"""
core/ingestion/layout_extractor.py
WP23.1: Layout-Exact Multi-Column Reading Order, Span-Level Watermark Filtering & Table Extraction.
Uses PyMuPDF (fitz) + pdfplumber deterministically (zero LLMs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf


def column_boxes(
    page: pymupdf.Page,
    header_margin: float = 0.0,
    footer_margin: float = 0.925,
    no_image_text: bool = True,
) -> List[Dict[str, Any]]:
    """
    Extracts text lines/blocks in natural column-by-column reading order while
    filtering rotated/diagonal watermark spans and header/footer zones at span level.

    Returns a list of ordered column/block dicts:
      [{"col_idx": int, "x0": float, "y0": float, "x1": float, "y1": float, "lines": [str, ...]}]
    """
    W = float(page.rect.width or 595.0)
    H = float(page.rect.height or 842.0)
    mid_x = W * 0.5

    flags = getattr(pymupdf, "TEXT_DEHYPHENATE", 0)
    pdict = page.get_text("dict", flags=flags)

    # Collect span-filtered text blocks
    clean_blocks: List[Dict[str, Any]] = []
    for blk in pdict.get("blocks", []):
        btype = int(blk.get("type", 0))
        if no_image_text and btype != 0:
            continue
        if btype != 0:
            continue

        bx0, by0, bx1, by1 = [float(v) for v in blk.get("bbox", (0, 0, 0, 0))]
        if by1 <= header_margin * H or by0 >= footer_margin * H:
            continue

        blk_lines: List[str] = []
        for line in blk.get("lines", []):
            # Span-level rotated/diagonal watermark filter
            dir_vec = line.get("dir", (1.0, 0.0))
            if abs(float(dir_vec[0]) - 1.0) > 1e-2 or abs(float(dir_vec[1])) > 1e-2:
                continue

            lx0, ly0, lx1, ly1 = [float(v) for v in line.get("bbox", (0, 0, 0, 0))]
            if ly1 <= header_margin * H or ly0 >= footer_margin * H:
                continue

            span_texts: List[str] = []
            for sp in line.get("spans", []):
                stxt = str(sp.get("text", ""))
                if stxt:
                    span_texts.append(stxt)
            joined = "".join(span_texts).strip()
            if joined:
                blk_lines.append(joined)

        if blk_lines:
            clean_blocks.append({
                "x0": bx0,
                "y0": by0,
                "x1": bx1,
                "y1": by1,
                "lines": blk_lines,
            })

    if not clean_blocks:
        return []

    # Detect 2-column layout vs single-column layout via vertical gutter check
    # A block strictly in left column has x1 <= mid_x + 14; strictly right has x0 >= mid_x - 14.
    left_only = [b for b in clean_blocks if b["x1"] <= mid_x + 14.0]
    right_only = [b for b in clean_blocks if b["x0"] >= mid_x - 14.0 and b["x1"] > mid_x + 14.0]
    spanning = [b for b in clean_blocks if b["x0"] < mid_x - 14.0 and b["x1"] > mid_x + 14.0]

    is_two_col = (len(left_only) >= 2 and len(right_only) >= 2 and len(spanning) <= max(2, len(clean_blocks) // 4))

    if is_two_col:
        # Order spanning headers at top if above columns, then left column top-to-bottom, then right column
        col_top_y = min(
            [b["y0"] for b in left_only + right_only],
            default=0.0,
        )
        top_spans = sorted([b for b in spanning if b["y1"] <= col_top_y + 18.0], key=lambda b: (round(b["y0"], 1), b["x0"]))
        other_spans = [b for b in spanning if b not in top_spans]
        left_all = sorted(left_only + [b for b in other_spans if b["x0"] < mid_x], key=lambda b: (round(b["y0"], 1), b["x0"]))
        right_all = sorted(right_only + [b for b in other_spans if b["x0"] >= mid_x], key=lambda b: (round(b["y0"], 1), b["x0"]))

        ordered: List[Dict[str, Any]] = []
        for b in top_spans:
            ordered.append({"col_idx": 0, **b})
        for b in left_all:
            ordered.append({"col_idx": 1, **b})
        for b in right_all:
            ordered.append({"col_idx": 2, **b})
        return ordered

    # Single-column reading order
    single = sorted(clean_blocks, key=lambda b: (round(b["y0"], 1), b["x0"]))
    return [{"col_idx": 0, **b} for b in single]


def _page_has_table_lines(page: pymupdf.Page) -> bool:
    try:
        drawings = page.get_drawings()
        h_lines = sum(1 for d in drawings if d.get("rect") and abs(d["rect"].height) < 3.0 and d["rect"].width > 80.0)
        return h_lines >= 4
    except Exception:
        return False


def extract_structured_tables(
    page: pymupdf.Page,
    pdf_path: Optional[Path] = None,
    page_index: Optional[int] = None,
) -> List[List[str]]:
    """
    Extracts structured tables from a PDF page via PyMuPDF `find_tables()` with
    `pdfplumber` fallback when ruling lines are partial.
    Returns a list of tables, where each table is a list of pipe-delimited row strings.
    """
    if not _page_has_table_lines(page):
        return []

    formatted_tables: List[List[str]] = []
    try:
        tf = page.find_tables()
        for tbl in getattr(tf, "tables", []) or []:
            rows_raw = tbl.extract() or []
            row_strs: List[str] = []
            for row in rows_raw:
                cells = [str(c or "").replace("\n", " ").strip() for c in row]
                if any(cells):
                    row_strs.append(" | ".join(cells))
            if len(row_strs) >= 2:
                formatted_tables.append(row_strs)
    except Exception:
        formatted_tables = []

    if formatted_tables or pdf_path is None or page_index is None:
        return formatted_tables

    # Fallback to pdfplumber when PyMuPDF finds no complete ruled table
    try:
        import pdfplumber

        with pdfplumber.open(str(pdf_path)) as pdoc:
            if 0 <= page_index < len(pdoc.pages):
                ptbls = pdoc.pages[page_index].extract_tables() or []
                for pt in ptbls:
                    row_strs = []
                    for row in pt:
                        cells = [str(c or "").replace("\n", " ").strip() for c in row]
                        if any(cells):
                            row_strs.append(" | ".join(cells))
                    if len(row_strs) >= 2:
                        formatted_tables.append(row_strs)
    except Exception:
        pass

    return formatted_tables
