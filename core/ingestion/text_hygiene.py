"""
core/ingestion/text_hygiene.py
WP23.2: Bilingual Unicode Hygiene, Devanagari Font-Encoding Audit & Deterministic OCR Repair.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf
import yaml


DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
LEGACY_KRUTI_RE = re.compile(r"(?:[‡Òß›©µ]|H\$|Am°|Ho\$|go\s+H|‡ÌZ|dks|esa|gSa|vkSj)")
STANDALONE_MATRA_START_RE = re.compile(r"(?:^|\s)[\u093E-\u094D\u0902\u0903]")
REPEATED_SYLLABLE_RE = re.compile(r"([\u0900-\u097F]{2,4})\1{3,}")

LEGACY_HINDI_FONT_RE = re.compile(
    r"(?:shree[\-_ ]?dev|kruti|chanakya|devlys|kundli|aps[\-_ ]?dv|walkman)",
    re.I,
)
UNICODE_HINDI_FONT_RE = re.compile(
    r"(?:devanagari|mangal|aparajita|kokila|utsaah|lohit|nirmala)",
    re.I,
)

LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
}


def normalize_english_text(text: str) -> str:
    """Expands Latin ligatures, strips soft hyphens/zero-width spaces, and normalizes whitespace."""
    if not text:
        return ""
    s = str(text)
    for lig, rep in LIGATURE_MAP.items():
        s = s.replace(lig, rep)
    s = s.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def normalize_devanagari_text(text: str) -> str:
    """Applies Unicode NFC normalization while preserving ZWJ/ZWNJ in conjuncts."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = s.replace("\u00ad", "").replace("\ufeff", "")
    # Canonicalize chandrabindu/nukta whitespace
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def audit_pdf_fonts(pdf_path: Path, max_pages: int = 12) -> Dict[str, Any]:
    """
    Inspects `page.get_fonts(full=True)` across a PDF to detect legacy/WinAnsi
    Devanagari fonts or fonts missing ToUnicode mappings.
    """
    flagged_fonts: List[Dict[str, Any]] = []
    all_font_names: set[str] = set()
    seen_flags: set[Tuple[str, str]] = set()

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        return {"pdf_name": pdf_path.name, "error": str(exc), "has_corrupted_hindi_fonts": False, "flagged_fonts": []}

    try:
        n_check = min(max_pages, len(doc))
        for pno in range(n_check):
            for f in doc[pno].get_fonts(full=True):
                # PyMuPDF get_fonts(full=True): (xref, ext, type, basefont, name, encoding, ...)
                basefont = str(f[3] if len(f) > 3 else "")
                encoding = str(f[5] if len(f) > 5 else "")
                all_font_names.add(basefont)

                is_legacy_hindi = bool(LEGACY_HINDI_FONT_RE.search(basefont))
                is_winansi_hindi = bool(UNICODE_HINDI_FONT_RE.search(basefont)) and (
                    "winansi" in encoding.lower() or encoding.strip() == ""
                )
                if is_legacy_hindi or is_winansi_hindi:
                    key = (basefont, encoding)
                    if key not in seen_flags:
                        seen_flags.add(key)
                        reason = "LEGACY_NON_UNICODE_HINDI_FONT" if is_legacy_hindi else "WINANSI_OR_MISSING_TOUNICODE"
                        flagged_fonts.append({
                            "font_name": basefont,
                            "encoding": encoding or "MISSING",
                            "reason": reason,
                        })
    finally:
        doc.close()

    return {
        "pdf_name": pdf_path.name,
        "total_unique_fonts_sampled": len(all_font_names),
        "has_corrupted_hindi_fonts": len(flagged_fonts) > 0,
        "flagged_fonts": flagged_fonts,
    }


def evaluate_hindi_sanity(text: str) -> Dict[str, Any]:
    """
    Computes deterministic `hindi_quality_score` (0.0..1.0) and `hindi_text_valid` bool.
    Checks Devanagari codepoint share, absence of KrutiDev/ShreeDev artifacts, and
    absence of malformed matra/halant sequences.
    """
    s = normalize_devanagari_text(text)
    if not s:
        return {"hindi_quality_score": 0.0, "hindi_text_valid": False, "reason": "EMPTY"}

    non_ws = len(re.sub(r"\s+", "", s))
    dev_chars = len(DEVANAGARI_CHAR_RE.findall(s))
    dev_share = dev_chars / max(1, non_ws)

    kruti_hits = len(LEGACY_KRUTI_RE.findall(s))
    if kruti_hits >= 2:
        return {"hindi_quality_score": 0.0, "hindi_text_valid": False, "reason": "LEGACY_KRUTI_ARTIFACTS"}

    if dev_chars < 8 or dev_share < 0.35:
        return {"hindi_quality_score": round(dev_share * 0.5, 4), "hindi_text_valid": False, "reason": "LOW_DEVANAGARI_SHARE"}

    bad_matra = len(STANDALONE_MATRA_START_RE.findall(s))
    rep_syl = len(REPEATED_SYLLABLE_RE.findall(s))
    penalty = min(0.8, 0.15 * bad_matra + 0.25 * rep_syl)
    score = max(0.0, min(1.0, dev_share - penalty))
    valid = (score >= 0.45) and (bad_matra <= 2) and (rep_syl == 0)
    return {
        "hindi_quality_score": round(score, 4),
        "hindi_text_valid": bool(valid),
        "reason": "OK" if valid else "MALFORMED_MATRA_OR_REPETITION",
    }


def load_ocr_repair_rules(yaml_path: Path) -> List[Dict[str, str]]:
    if not yaml_path.exists():
        return []
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return list(data.get("repairs", []) or [])


def apply_ocr_repair_rules(
    text: str,
    rules: List[Dict[str, str]],
    question_id: str = "",
    cycle: str = "",
) -> Tuple[str, List[Dict[str, str]]]:
    """
    Applies declarative OCR repair rules deterministically and returns
    (repaired_text, list_of_applied_repair_audit_records).
    """
    if not text or not rules:
        return text, []
    out = text
    applied: List[Dict[str, str]] = []
    for r in rules:
        pat = str(r.get("pattern", ""))
        rep = str(r.get("replacement", ""))
        if not pat:
            continue
        regex = re.compile(r"\b" + re.escape(pat) + r"\b", re.I) if bool(r.get("word_boundary", True)) else re.compile(re.escape(pat), re.I)
        if regex.search(out):
            out = regex.sub(rep, out)
            applied.append({
                "question_id": question_id,
                "cycle": cycle,
                "original": pat,
                "repaired": rep,
            })
    return out, applied
