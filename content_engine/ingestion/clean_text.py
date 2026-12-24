"""Clean extracted PDF/web text while preserving tables and formulas."""

from __future__ import annotations

import re
import unicodedata


def clean_extracted_text(text: str) -> str:
    """Normalize ligatures, whitespace, and stray control chars without stripping tables/formulas."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Remove trailing spaces per line, collapse 3+ blank lines to 2
    lines = [re.sub(r"[ \t]+", " ", ln).rstrip() for ln in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def detect_printed_page(text: str) -> int | None:
    """Heuristically extract printed page number from header/footer lines."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return None
    for candidate in (lines[-1], lines[0]):
        m = re.fullmatch(r"(?:Page\s*)?(\d{1,4})", candidate, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None
