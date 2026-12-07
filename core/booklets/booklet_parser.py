"""
core/booklets/booklet_parser.py
WP22.1: Deterministic Cleanroom Booklet Parser & Dual-Stream Extractor.

Extracts:
  - Stream A (data/processed/booklet_index.parquet): Clean curriculum chunks
    stripped of watermarks, running footers/headers, inline PYQ tags, boxed PYQs,
    and Bihar Special Ch. 10 (PYQs at a Glance).
  - Stream B (data/processed/booklet_pyq_anchors.parquet): Extracted PYQ mentions
    with canonicalized exam_cycle tags for same-cycle weak-supervision reconciliation.
  - Manifest (data/processed/booklet_manifest.json): SHA-256 hashes of all ingested PDFs.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pymupdf

from core.ingestion.layout_extractor import column_boxes, extract_structured_tables
from core.ingestion.schemas import BOOKLET_INDEX_CONTRACT, BOOKLET_PYQ_ANCHORS_CONTRACT
from core.ingestion.text_hygiene import audit_pdf_fonts, normalize_english_text


BOOKLET_ID_MAP: Dict[str, str] = {
    "6.72nd BPSC Geography Prelims QRB (English).pdf": "GEOGRAPHY_QRB",
    "7.72nd BPSC Bihar Special Prelims QRB (English).pdf": "BIHAR_SPECIAL_QRB",
    "8.72nd BPSC Economy Prelims QRB (English).pdf": "ECONOMY_QRB",
    "72nd BPSC UDAAN - Ancient (English).pdf": "ANCIENT_UDAAN",
    "72nd BPSC UDAAN - General Science (English).pdf": "GENERAL_SCIENCE_UDAAN",
    "72nd BPSC UDAAN - Medieval (English).pdf": "MEDIEVAL_UDAAN",
    "72nd BPSC UDAAN - Polity (English).pdf": "POLITY_UDAAN",
    "72nd BPSC UDAAN- Modern (English).pdf": "MODERN_UDAAN",
}

WATERMARK_LINE_RE = re.compile(
    r"(?:"
    r"Join\s*PSC\s*Notes\s*4[\.\s]*[0O]"
    r"|Join\s*PSC"
    r"|Notes\s*4[\.\s]*[0O]"
    r"|PSC\s*Notes(?:\s*4[\.\s]*[0O])?"
    r"|^\s*PSC\s*No\s*$"
    r"|^\s*BPSC\s*WALLAH\s*$"
    r"|^\s*PW\s*ONLYIAS\s*$"
    r"|^\s*PRELIMS\s*WALLAH\s*$"
    r"|^\s*WALLAH\s*$"
    r"|^\s*BPSC\s*$"
    r"|^\s*UDAAN\s*$"
    r")",
    re.I,
)

WATERMARK_INLINE_RE = re.compile(
    r"(?:Join\s*PSC\s*Notes\s*4[\.\s]*[0O]|PW\s*ONLYIAS|BPSC\s*WALLAH|PRELIMS\s*WALLAH)",
    re.I,
)

NON_CONTENT_PAGE_RE = re.compile(
    r"(?:"
    r"EDITION\s*:\s*(?:First|Second|Third|Fourth)"
    r"|Published\s+By\s*:\s*Physicswallah"
    r"|69th\s+BPSC\s+RESULTS"
    r"|BIHAR\s+CURRENT\s+WALLAH"
    r"|SCAN\s+TO\s+BUY"
    r"|\bBKP\d{6,}\b"
    r")",
    re.I,
)

# Inline BPSC PYQ tag matcher: (67th BPSC Prelims Re-Exam, 2022), (69h BPSC Prelims, 2024), [64th, 66th, 70th BPSC], (60-62nd BPSC)
INLINE_PYQ_TAG_RE = re.compile(
    r"[\(\[]\s*"
    r"((?:\d{2}(?:st|nd|rd|th|h)?(?:\s*[-–]\s*\d{2}(?:st|nd|rd|th|h)?)?(?:\s*,\s*)?)+)"
    r"\s*BPSC"
    r"([^\)\]]{0,60})"
    r"[\)\]]",
    re.I,
)

CYCLE_NUM_RE = re.compile(r"(\d{2})(?:st|nd|rd|th|h)?(?:\s*[-–]\s*(\d{2})(?:st|nd|rd|th|h)?)?", re.I)

BOXED_PYQ_START_RE = re.compile(r"Answer\s+the\s+following\s+question\s*:", re.I)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify_booklet_id(filename: str) -> str:
    if filename in BOOKLET_ID_MAP:
        return BOOKLET_ID_MAP[filename]
    stem = Path(filename).stem.upper()
    stem = re.sub(r"[^A-Z0-9]+", "_", stem).strip("_")
    return stem or "BOOKLET"


def parse_cycle_tokens(num_part: str, suffix_part: str) -> List[str]:
    """Converts extracted cycle numbers + suffix into canonical exam_cycle strings."""
    suf_low = str(suffix_part or "").lower()
    is_reexam = bool(re.search(r"re[\-\s]*exam", suf_low))
    is_cancelled = bool(re.search(r"cancel", suf_low))

    cycles: List[str] = []
    for m in CYCLE_NUM_RE.finditer(str(num_part or "")):
        n1 = m.group(1)
        n2 = m.group(2)
        if n2:
            cycles.append(f"{n1}-{n2}nd" if n2 == "62" else f"{n1}-{n2}th")
            continue
        num = int(n1)
        if num == 61 or num == 62:
            cycles.append("60-62nd")
            continue
        ord_map = {63: "63rd", 64: "64th", 65: "65th", 66: "66th", 67: "67th", 68: "68th", 69: "69th", 70: "70th", 71: "71st", 72: "72nd"}
        base = ord_map.get(num, f"{num}th")
        if is_reexam and num in (67, 70):
            cycles.append(f"{base}_reexam")
        elif is_cancelled and num == 67:
            cycles.append("67th_cancelled")
        else:
            cycles.append(base)
    return list(dict.fromkeys(cycles))


def _is_toc_page(text: str) -> bool:
    dot_leaders = len(re.findall(r"\.{4,}", text))
    has_contents = "CONTENTS" in text.upper()
    numbered_chapters = len(re.findall(r"(?m)^\s*\d{1,2}\.\s+[A-Z]", text))
    return dot_leaders >= 3 or (has_contents and numbered_chapters >= 2)


def _is_front_or_back_noncontent(text: str, page_idx: int) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if NON_CONTENT_PAGE_RE.search(stripped):
        return True
    if page_idx < 5 and len(stripped.split()) < 80:
        return True
    if page_idx < 9 and ("PREFACE" in stripped.upper() or _is_toc_page(stripped)):
        return True
    return False


def _parse_toc_chapters(doc: pymupdf.Document, booklet_id: str) -> List[Dict[str, Any]]:
    """Extracts ordered (chapter_num, chapter_title, printed_start_page) from printed TOC pages."""
    toc_lines: List[str] = []
    for idx in range(min(10, len(doc))):
        txt = doc[idx].get_text("text")
        if _is_toc_page(txt) or (idx in (5, 6, 7, 8) and re.search(r"(?m)^\s*\d{1,2}\.\s+[A-Z]", txt)):
            for raw_l in txt.splitlines():
                s = raw_l.strip()
                if not s or WATERMARK_LINE_RE.search(s):
                    continue
                if s.upper() in {"CONTENTS", "VI", "VIVI"} or re.fullmatch(r"[ivxIVX]+", s):
                    continue
                toc_lines.append(s)

    chapters: List[Dict[str, Any]] = []
    i = 0
    while i < len(toc_lines):
        line = toc_lines[i]
        m = re.match(r"^(\d{1,2})\.\s+(.+)$", line)
        if m:
            ch_num = int(m.group(1))
            rest = m.group(2).strip()
            # Check if printed start page is at the end of this line
            pm = re.search(r"(\d{1,3})\s*$", rest)
            title_parts = []
            start_p: Optional[int] = None
            if pm and not re.search(r"(1[89]\d{2}|20[0-2]\d)\s*$", rest):
                start_p = int(pm.group(1))
                title_parts.append(rest[: pm.start()].strip())
            else:
                title_parts.append(rest)
                # Look ahead up to 3 lines for wrapped title & page number
                j = i + 1
                while j < len(toc_lines) and j <= i + 3:
                    nxt = toc_lines[j]
                    if re.match(r"^\d{1,2}\.\s+[A-Z]", nxt) or nxt.startswith("z"):
                        break
                    if re.fullmatch(r"\d{1,3}", nxt):
                        start_p = int(nxt)
                        i = j
                        break
                    pm2 = re.search(r"^(.*?)\s+(\d{1,3})\s*$", nxt)
                    if pm2 and not re.search(r"(1[89]\d{2}|20[0-2]\d)\s*$", nxt):
                        title_parts.append(pm2.group(1).strip())
                        start_p = int(pm2.group(2))
                        i = j
                        break
                    title_parts.append(nxt)
                    i = j
                    j += 1

            title = re.sub(r"\s+", " ", " ".join(p for p in title_parts if p)).strip(" .:-")
            # Known Economy TOC typo: "19. INDUSTRY AND INFRASTRUCTURE" -> Ch. 9
            if booklet_id == "ECONOMY_QRB" and ch_num == 19 and len(chapters) >= 7 and chapters[-1]["chapter_num"] == 8:
                ch_num = 9
            if title and start_p is not None:
                chapters.append({
                    "chapter_num": ch_num,
                    "chapter_title": title,
                    "printed_start_page": start_p,
                })
        i += 1

    # Deduplicate by chapter_num preserving order
    seen = set()
    unique_chapters: List[Dict[str, Any]] = []
    for ch in chapters:
        key = (ch["chapter_num"], ch["printed_start_page"])
        if key not in seen:
            seen.add(key)
            unique_chapters.append(ch)
    return unique_chapters


def _classify_noncontent_page(text: str, page_idx: int) -> Optional[str]:
    stripped = text.strip()
    if not stripped:
        return "EMPTY"
    if _is_toc_page(stripped) and page_idx < 10:
        return "TOC"
    if page_idx < 9 and ("PREFACE" in stripped.upper() or "EDITION" in stripped.upper() or "PUBLISHED BY" in stripped.upper()):
        return "FRONT_MATTER"
    if NON_CONTENT_PAGE_RE.search(stripped):
        return "FRONT_MATTER" if page_idx < 6 else "PROMO"
    if page_idx < 5 and len(stripped.split()) < 80:
        return "FRONT_MATTER"
    return None


def _extract_clean_page_lines(
    page: pymupdf.Page,
    pdf_path: Optional[Path] = None,
    page_index: Optional[int] = None,
) -> Tuple[List[str], int]:
    """Extracts body lines in column-exact reading order, stripping rotated watermarks, footers, and tables cleanly."""
    ordered_blocks = column_boxes(page, header_margin=0.0, footer_margin=0.925, no_image_text=True)
    clean_lines: List[str] = []
    for b in ordered_blocks:
        for raw_line in b["lines"]:
            line = WATERMARK_INLINE_RE.sub("", normalize_english_text(raw_line)).strip()
            if not line or WATERMARK_LINE_RE.search(line):
                continue
            clean_lines.append(line)

    tables = extract_structured_tables(page, pdf_path=pdf_path, page_index=page_index)
    table_count = len(tables)
    for tbl in tables:
        clean_lines.extend(tbl)

    return clean_lines, table_count


def _strip_boxed_pyqs(lines: List[str], page_num: int, booklet_id: str, chapter_title: str, section_heading: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Separates General Science boxed 'Answer the following question:' PYQ blocks into Stream B anchors
    and removes them from Stream A lines.
    """
    out_lines: List[str] = []
    anchors: List[Dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if BOXED_PYQ_START_RE.search(line):
            block_lines = [line]
            j = i + 1
            # Capture until options (d)/(D) or next ALL-CAPS heading or 14 lines max
            while j < len(lines) and j < i + 16:
                nxt = lines[j]
                if j > i + 2 and re.match(r"^[A-Z][A-Z\s\-/&]{5,}$", nxt) and not re.match(r"^\([A-Da-d]\)", nxt):
                    break
                block_lines.append(nxt)
                j += 1
                if re.match(r"^\([dDeE]\)", nxt) or re.match(r"^Ans\.?\s*[:\-]", nxt, re.I):
                    # Include one more line if answer key follows immediately
                    if j < len(lines) and re.match(r"^Ans", lines[j], re.I):
                        block_lines.append(lines[j])
                        j += 1
                    break
            block_text = " ".join(block_lines)
            cycles: List[str] = []
            for m in INLINE_PYQ_TAG_RE.finditer(block_text):
                cycles.extend(parse_cycle_tokens(m.group(1), m.group(2)))
            cycles = list(dict.fromkeys(cycles))
            if not cycles and re.search(r"71st\s+BPSC", block_text, re.I):
                cycles = ["71st"]
            if cycles:
                anchors.append({
                    "booklet_id": booklet_id,
                    "chapter_title": chapter_title,
                    "section_heading": section_heading,
                    "page_num": page_num,
                    "parsed_cycles": cycles,
                    "anchor_type": "BOXED_MCQ",
                    "anchor_snippet": block_text[:450],
                })
            i = j
            continue
        out_lines.append(line)
        i += 1
    return out_lines, anchors


def _extract_inline_pyqs_and_clean(
    lines: List[str],
    page_num: int,
    booklet_id: str,
    chapter_title: str,
    section_heading: str,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Strips inline PYQ tags (including multiline wrapped tags) and emits Stream B anchor records."""
    joined = "\n".join(lines)
    anchors: List[Dict[str, Any]] = []
    for m in INLINE_PYQ_TAG_RE.finditer(joined):
        cycles = parse_cycle_tokens(m.group(1), m.group(2))
        if cycles:
            ctx_start = max(0, m.start() - 200)
            ctx_end = min(len(joined), m.end() + 140)
            ctx_text = INLINE_PYQ_TAG_RE.sub("", joined[ctx_start:ctx_end])
            ctx_text = re.sub(r"\s+", " ", ctx_text).strip()
            anchors.append({
                "booklet_id": booklet_id,
                "chapter_title": chapter_title,
                "section_heading": section_heading,
                "page_num": page_num,
                "parsed_cycles": cycles,
                "anchor_type": "INLINE_TAG",
                "anchor_snippet": ctx_text[:450],
            })
    cleaned_joined = INLINE_PYQ_TAG_RE.sub("", joined)
    cleaned_lines: List[str] = []
    for raw_l in cleaned_joined.splitlines():
        s = re.sub(r"[ \t]{2,}", " ", raw_l).strip()
        if s:
            cleaned_lines.append(s)
    return cleaned_lines, anchors


def _extract_bihar_ch10_anchors(
    lines: List[str],
    page_num: int,
    booklet_id: str,
    chapter_title: str,
) -> List[Dict[str, Any]]:
    """Extracts PYQ entries from Bihar Special Ch. 10 (PYQs at a Glance) strictly for Stream B."""
    anchors: List[Dict[str, Any]] = []
    full = "\n".join(lines)
    # Split on numbered items or inline BPSC tags
    for idx, line in enumerate(lines):
        matches = list(INLINE_PYQ_TAG_RE.finditer(line))
        if matches:
            ctx_lo = max(0, idx - 2)
            ctx_hi = min(len(lines), idx + 2)
            ctx_text = " ".join(lines[ctx_lo:ctx_hi])
            for m in matches:
                cycles = parse_cycle_tokens(m.group(1), m.group(2))
                if cycles:
                    anchors.append({
                        "booklet_id": booklet_id,
                        "chapter_title": chapter_title,
                        "section_heading": "PYQs at a Glance",
                        "page_num": page_num,
                        "parsed_cycles": cycles,
                        "anchor_type": "CH10_PYQ_GLANCE",
                        "anchor_snippet": INLINE_PYQ_TAG_RE.sub("", ctx_text).strip()[:450],
                    })
    if not anchors and full.strip():
        # Fallback if cycle tags are formatted as e.g. "70th BPSC" without parens
        for m in re.finditer(r"(\d{2}(?:st|nd|rd|th))\s+BPSC(?:\s+(Re-?Exam|Cancelled))?", full, re.I):
            cycles = parse_cycle_tokens(m.group(1), m.group(2) or "")
            if cycles:
                start = max(0, m.start() - 180)
                end = min(len(full), m.end() + 120)
                anchors.append({
                    "booklet_id": booklet_id,
                    "chapter_title": chapter_title,
                    "section_heading": "PYQs at a Glance",
                    "page_num": page_num,
                    "parsed_cycles": cycles,
                    "anchor_type": "CH10_PYQ_GLANCE",
                    "anchor_snippet": re.sub(r"\s+", " ", full[start:end]).strip()[:450],
                })
    return anchors


def parse_all_booklets(
    booklets_dir: Path,
    out_index_path: Path,
    out_anchors_path: Path,
    out_manifest_path: Path,
) -> Dict[str, Any]:
    """
    Ingests all PDFs in `booklets_dir` deterministically into Stream A (`booklet_index.parquet`),
    Stream B (`booklet_pyq_anchors.parquet`), and `booklet_manifest.json`.
    """
    if not booklets_dir.exists():
        raise FileNotFoundError(f"Booklets directory not found: {booklets_dir}")

    # WP24 Invariant 1: Strictly ingest ONLY the 8 declared UDAAN/QRB booklets; NEVER EduTeria.
    pdf_paths = sorted(
        [p for p in booklets_dir.glob("*.pdf") if p.name in BOOKLET_ID_MAP],
        key=lambda p: p.name,
    )
    if not pdf_paths:
        raise FileNotFoundError(f"No declared UDAAN/QRB PDF files found in {booklets_dir}")

    manifest_entries: List[Dict[str, Any]] = []
    chunk_rows: List[Dict[str, Any]] = []
    anchor_rows: List[Dict[str, Any]] = []

    for pdf_path in pdf_paths:
        booklet_id = slugify_booklet_id(pdf_path.name)
        sha256 = compute_file_sha256(pdf_path)
        doc = pymupdf.open(pdf_path)
        n_pages = len(doc)

        doc = pymupdf.open(pdf_path)
        n_pages = len(doc)
        font_audit = audit_pdf_fonts(pdf_path)
        page_accounting = {
            "INDEXED": 0,
            "FRONT_MATTER": 0,
            "TOC": 0,
            "PROMO": 0,
            "PYQ_SECTION": 0,
            "EMPTY": 0,
        }

        toc_chapters = _parse_toc_chapters(doc, booklet_id)
        # Find first content PDF page (0-based index)
        first_content_idx = 0
        for idx in range(min(15, n_pages)):
            txt = doc[idx].get_text("text")
            nc_kind = _classify_noncontent_page(txt, idx)
            if nc_kind is None:
                first_content_idx = idx
                break
            page_accounting[nc_kind] += 1

        # printed_page = (pdf_page_1based) - first_content_idx
        def _resolve_chapter(printed_page: int) -> Tuple[int, str]:
            if not toc_chapters:
                return (1, booklet_id)
            chosen = toc_chapters[0]
            for ch in toc_chapters:
                if ch["printed_start_page"] <= printed_page:
                    chosen = ch
                else:
                    break
            return (int(chosen["chapter_num"]), str(chosen["chapter_title"]))

        current_section = "Overview"
        cur_chunk: Optional[Dict[str, Any]] = None

        def _flush_chunk() -> None:
            nonlocal cur_chunk
            if cur_chunk is None:
                return
            txt = "\n".join(cur_chunk["lines"]).strip()
            if txt:
                chunk_rows.append({
                    "chunk_id": f"{booklet_id}_C{cur_chunk['chapter_num']:02d}_P{cur_chunk['page_start']:03d}_{len(chunk_rows):04d}",
                    "booklet_id": booklet_id,
                    "pdf_name": pdf_path.name,
                    "chapter_num": cur_chunk["chapter_num"],
                    "chapter_title": cur_chunk["chapter_title"],
                    "section_heading": cur_chunk["section_heading"],
                    "page_start": cur_chunk["page_start"],
                    "page_end": cur_chunk["page_end"],
                    "printed_page_start": cur_chunk["printed_page_start"],
                    "printed_page_end": cur_chunk["printed_page_end"],
                    "token_count": len(txt.split()),
                    "table_count": cur_chunk["table_count"],
                    "clean_text": txt,
                })
            cur_chunk = None

        for p_idx in range(first_content_idx, n_pages):
            raw_txt = doc[p_idx].get_text("text")
            nc_kind = _classify_noncontent_page(raw_txt, p_idx)
            if nc_kind is not None:
                page_accounting[nc_kind] += 1
                continue

            pdf_page_1 = p_idx + 1
            printed_page = pdf_page_1 - first_content_idx
            ch_num, ch_title = _resolve_chapter(printed_page)

            lines, tbl_cnt = _extract_clean_page_lines(doc[p_idx], pdf_path=pdf_path, page_index=p_idx)

            # Leakage Isolation: Bihar Special Ch. 10 (PYQs at a Glance) -> Stream B ONLY
            if booklet_id == "BIHAR_SPECIAL_QRB" and ch_num == 10:
                _flush_chunk()
                page_accounting["PYQ_SECTION"] += 1
                ch10_anchors = _extract_bihar_ch10_anchors(lines, pdf_page_1, booklet_id, ch_title)
                for a in ch10_anchors:
                    a["chapter_num"] = ch_num
                    a["anchor_id"] = f"{booklet_id}_A{len(anchor_rows):05d}"
                    anchor_rows.append(a)
                continue

            if not lines:
                page_accounting["EMPTY"] += 1
                continue
            page_accounting["INDEXED"] += 1

            # Separate General Science boxed MCQs into Stream B
            lines, boxed_anchors = _strip_boxed_pyqs(lines, pdf_page_1, booklet_id, ch_title, current_section)
            for a in boxed_anchors:
                a["chapter_num"] = ch_num
                a["anchor_id"] = f"{booklet_id}_A{len(anchor_rows):05d}"
                anchor_rows.append(a)

            # Strip inline PYQ tags into Stream B
            lines, inline_anchors = _extract_inline_pyqs_and_clean(lines, pdf_page_1, booklet_id, ch_title, current_section)
            for a in inline_anchors:
                a["chapter_num"] = ch_num
                a["anchor_id"] = f"{booklet_id}_A{len(anchor_rows):05d}"
                anchor_rows.append(a)

            # Detect structural section headings (ALL-CAPS lines 4..80 chars)
            for line in lines:
                is_heading = (
                    4 <= len(line) <= 80
                    and re.match(r"^[A-Z][A-Z0-9\s\-/,&\(\):'\.]+$", line)
                    and not re.match(r"^\d+$", line)
                    and len(line.split()) <= 10
                )
                if is_heading:
                    new_sec = re.sub(r"\s+", " ", line).strip(" .:-")
                    if cur_chunk is not None and (
                        cur_chunk["chapter_num"] != ch_num
                        or (new_sec != cur_chunk["section_heading"] and len(" ".join(cur_chunk["lines"]).split()) >= 120)
                    ):
                        _flush_chunk()
                    current_section = new_sec

                if cur_chunk is None or cur_chunk["chapter_num"] != ch_num:
                    _flush_chunk()
                    cur_chunk = {
                        "chapter_num": ch_num,
                        "chapter_title": ch_title,
                        "section_heading": current_section,
                        "page_start": pdf_page_1,
                        "page_end": pdf_page_1,
                        "printed_page_start": printed_page,
                        "printed_page_end": printed_page,
                        "table_count": 0,
                        "lines": [],
                    }
                cur_chunk["page_end"] = pdf_page_1
                cur_chunk["printed_page_end"] = printed_page
                cur_chunk["lines"].append(line)

            if cur_chunk is not None:
                cur_chunk["table_count"] += tbl_cnt

        _flush_chunk()
        doc.close()
        assert sum(page_accounting.values()) == n_pages, (
            f"100%-page accounting mismatch for {pdf_path.name}: {sum(page_accounting.values())} != {n_pages}"
        )
        manifest_entries.append({
            "booklet_id": booklet_id,
            "pdf_name": pdf_path.name,
            "total_pdf_pages": n_pages,
            "bytes": pdf_path.stat().st_size,
            "sha256": sha256,
            "page_accounting": page_accounting,
            "font_audit": font_audit,
        })

    df_index = pd.DataFrame(chunk_rows)
    df_anchors = pd.DataFrame(anchor_rows)
    if not df_anchors.empty:
        df_anchors["parsed_cycles_str"] = df_anchors["parsed_cycles"].apply(lambda cs: ";".join(cs))

    # WP23.5: Strict Data-Contract Schema Validation before Parquet write
    BOOKLET_INDEX_CONTRACT.validate(df_index, lazy=True)
    if not df_anchors.empty:
        BOOKLET_PYQ_ANCHORS_CONTRACT.validate(df_anchors, lazy=True)

    out_index_path.parent.mkdir(parents=True, exist_ok=True)
    df_index.to_parquet(out_index_path, index=False)
    df_anchors.to_parquet(out_anchors_path, index=False)

    manifest = {
        "booklets_dir": str(booklets_dir),
        "total_booklets": len(manifest_entries),
        "total_chunks": int(len(df_index)),
        "total_pyq_anchors": int(len(df_anchors)),
        "booklets": manifest_entries,
    }
    out_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
