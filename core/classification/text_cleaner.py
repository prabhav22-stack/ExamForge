"""
core/classification/text_cleaner.py
Zero-LLM deterministic text normalization, Devanagari stripping, alias canonicalization,
and tokenization utilities for BPSC Prelims MCQs.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List


from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+")
WHITESPACE_RE = re.compile(r"\s+")
NON_WORD_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*|[+\-*/=^%√÷×∑]")
# Strip leaked BPSC exam booklet page footers/headers (e.g., 24/FG-AC/CC/PT-2022/2-B 10, 11/GA/CC/PT-2025-E 2)
BOOKLET_WATERMARK_RE = re.compile(
    r"(?:(?:[•\dA-Za-z]+\s+)?[•\w/]*?(?:GA|FG-?AC)\s*/\s*CC\s*/\s*PT-\d{4}[^\s]*(?:\s+\d+)?|"
    r"[^\n]{0,45}\bis printed on the first page of this booklet[^\n]*)",
    re.I,
)
OCR_VERB_NUM_GLUE_RE = re.compile(r"\b(walks|goes|moves|runs|travels)(\d+)\b", re.I)
OCR_TURN_GLUE_RE = re.compile(r"\bturns?(?:st)?(left|right)\b", re.I)
OCR_BOOKSON_GLUE_RE = re.compile(r"\bbookson\b", re.I)

# Math symbol normalization preserving quantitative operators for Mental Ability detection
MATH_SYMBOL_MAP = {
    "²": "^2",
    "³": "^3",
    "°": " deg ",
    "÷": " / ",
    "×": " * ",
    "√": " sqrt ",
    "∑": " sum ",
}

MCQ_BOILERPLATE_STOPWORDS = frozenset({
    "following", "consider", "statement", "statements", "correct", "incorrect",
    "select", "answer", "code", "codes", "given", "above", "below", "none",
    "more", "one", "match", "list", "which", "who", "what", "where", "when",
    "whom", "whose", "whose", "among", "between", "related", "associated",
    "known", "called", "used", "respectively", "india", "indian", "state",
})
DOMAIN_STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | MCQ_BOILERPLATE_STOPWORDS


def strip_devanagari(text: str) -> str:
    return WHITESPACE_RE.sub(" ", DEVANAGARI_RE.sub(" ", str(text or ""))).strip()


def extract_devanagari(text: str) -> str:
    """Extracts original Hindi/Devanagari runs for manual audit disambiguation."""
    runs = DEVANAGARI_RE.findall(str(text or ""))
    return WHITESPACE_RE.sub(" ", " ".join(runs)).strip()


def normalize_text(text: str) -> str:
    t = strip_devanagari(str(text or ""))
    t = BOOKLET_WATERMARK_RE.sub(" ", t)
    for sym, rep in MATH_SYMBOL_MAP.items():
        t = t.replace(sym, rep)
    t = unicodedata.normalize("NFKC", t)
    t = t.replace("–", "-").replace("—", "-").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = OCR_VERB_NUM_GLUE_RE.sub(r"\1 \2", t)
    t = OCR_TURN_GLUE_RE.sub(r"turns \1", t)
    t = OCR_BOOKSON_GLUE_RE.sub("books on", t)
    t = WHITESPACE_RE.sub(" ", t).strip()
    return t


def canonicalize_with_aliases(text: str, aliases: List[Dict[str, str]]) -> str:
    norm = normalize_text(text).lower()
    for row in aliases:
        pat = str(row.get("alias_pattern", "")).strip().lower()
        rep = str(row.get("canonical_term", "")).strip().lower()
        if pat and rep:
            norm = re.sub(rf"\b{re.escape(pat)}\b", rep, norm)
    return norm


def build_weighted_question_text(
    question_text: str,
    option_a: str = "",
    option_b: str = "",
    option_c: str = "",
    option_d: str = "",
    aliases: Optional[List[Dict[str, str]]] = None,
    stem_weight: float = 1.0,
    options_weight: float = 0.35,
) -> Dict[str, str]:
    """
    Constructs clean stem and option texts with alias normalization.
    Uses integer token repetition proportional to stem_weight vs options_weight
    for classical BM25/TF-IDF matching without letting distractors overwhelm the stem.
    """
    aliases = aliases or []
    stem = canonicalize_with_aliases(question_text, aliases)
    opts = canonicalize_with_aliases(" ".join([option_a, option_b, option_c, option_d]), aliases)
    stem_rep = max(1, int(round(stem_weight / max(0.05, options_weight))))
    combined = " ".join([stem] * stem_rep + ([opts] if opts else []))
    return {
        "stem_norm": stem,
        "options_norm": opts,
        "full_norm": f"{stem} {opts}".strip(),
        "weighted_norm": combined.strip(),
    }


OPTION_BOILERPLATE_RE = re.compile(
    r"\b(?:none\s+of\s+the\s+above|more\s+than\s+one\s+of\s+the\s+above|all\s+of\s+the\s+above|"
    r"neither\s+1\s+nor\s+2|both\s+1\s+and\s+2|none\s+of\s+these)\b",
    re.I,
)


def strip_option_boilerplate(opt_text: str) -> str:
    cleaned = OPTION_BOILERPLATE_RE.sub(" ", str(opt_text or ""))
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def extract_stem_and_options(
    question_text: str,
    option_a: str = "",
    option_b: str = "",
    option_c: str = "",
    option_d: str = "",
    correct_answer: str = "",
    aliases: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, str]:
    """WP14: Separates stem_clean, options_clean (boilerplate-stripped), and correct_option_clean."""
    aliases = aliases or []
    stem_clean = canonicalize_with_aliases(question_text, aliases)
    opts_map = {"A": option_a, "B": option_b, "C": option_c, "D": option_d}
    clean_opts = [canonicalize_with_aliases(strip_option_boilerplate(v), aliases) for v in opts_map.values()]
    options_clean = WHITESPACE_RE.sub(" ", " ".join([o for o in clean_opts if o])).strip()
    ca_key = str(correct_answer or "").strip().upper()
    correct_raw = opts_map.get(ca_key, "")
    correct_clean = canonicalize_with_aliases(strip_option_boilerplate(correct_raw), aliases) if correct_raw else ""
    return {
        "stem_clean": stem_clean,
        "options_clean": options_clean,
        "correct_option_clean": correct_clean,
    }


def tokenize_bm25(text: str, drop_stopwords: bool = True) -> List[str]:
    toks = NON_WORD_TOKEN_RE.findall(str(text or "").lower())
    if not drop_stopwords:
        return toks
    return [t for t in toks if t not in DOMAIN_STOPWORDS and len(t) >= 2]


# Needed for Optional type annotation above without importing inside function
from typing import Optional
