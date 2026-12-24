"""PyMuPDF-based PDF page extractor with provenance and SHA-256 checksums."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
import yaml

from content_engine.ingestion.clean_text import clean_extracted_text, detect_printed_page

DEFAULT_SOURCES_CFG = Path(__file__).resolve().parent.parent / "config" / "sources.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def extract_pdf_pages(pdf_path: Path, metadata: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
    """Extract cleaned text and page provenance from a PDF."""
    meta = metadata or {}
    checksum = sha256_file(pdf_path)
    doc_id = str(meta.get("document_id") or pdf_path.stem.upper().replace(" ", "_"))
    subject = str(meta.get("subject") or "GENERAL")
    subsubject = str(meta.get("subsubject") or "")
    tier = int(meta.get("tier", 3))

    engine = meta.get("engine", "native")
    if engine == "docling":
        from docling.document_converter import DocumentConverter
        document = DocumentConverter().convert(pdf_path).document
    elif engine == "paddle":
        import numpy as np
        from paddleocr import PaddleOCR
        ocr = PaddleOCR(lang=meta.get("lang", "en"), use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_textline_orientation=False)
    elif engine != "native":
        raise ValueError(f"Unknown extraction engine: {engine}")

    pages: List[Dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            if engine == "docling":
                raw = document.export_to_markdown(page_no=idx)
            elif engine == "paddle":
                pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csRGB, alpha=False)
                image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                raw = "\n".join(line for block in ocr.predict(image[:, :, ::-1].copy())
                                for line in block["rec_texts"])
            else:
                raw = page.get_text("text") or ""
            cleaned = clean_extracted_text(raw)
            if not cleaned:
                continue
            pages.append(
                {
                    "document_id": doc_id,
                    "subject": subject,
                    "subsubject": subsubject,
                    "chapter": "",
                    "section": "",
                    "pdf_page": idx,
                    "printed_page": detect_printed_page(cleaned),
                    "text": cleaned,
                    "source_type": "revision_booklet",
                    "extraction_engine": engine,
                    "tier": tier,
                    "checksum": checksum,
                    "source_file": pdf_path.name,
                }
            )
    return pages


def ingest_booklets_directory(
    booklets_dir: Path,
    sources_cfg_path: Path = DEFAULT_SOURCES_CFG,
) -> List[Dict[str, Any]]:
    """Extract all registered PDFs in Prelims revision booklets/."""
    with sources_cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    meta_map = cfg.get("booklet_metadata", {})
    all_pages: List[Dict[str, Any]] = []
    if not booklets_dir.exists():
        return all_pages
    for pdf_path in sorted(booklets_dir.glob("*.pdf")):
        meta = meta_map.get(pdf_path.name)
        if not meta:
            continue
        all_pages.extend(extract_pdf_pages(pdf_path, meta))
    return all_pages
