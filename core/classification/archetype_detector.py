"""
core/classification/archetype_detector.py
Zero-LLM Deterministic Structural MCQ Archetype Classifier (7 Non-Overlapping Formats).
"""

from __future__ import annotations

import re
from core.classification.text_cleaner import normalize_text


ARCHETYPES = [
    "COUNTING_PAIRS",
    "MULTI_STATEMENT",
    "ASSERTION_REASON",
    "MATCH_LISTS",
    "CHRONOLOGICAL",
    "NEGATIVE_EXCEPT",
    "QUANT_REASONING",
    "DIRECT_FACTUAL",
]

COUNTING_PAIRS_RE = re.compile(
    r"(?:how many of the (?:above|following)|only one pair|only two pairs|only three pairs|"
    r"only one of the above|only two of the above|all three|none of the pairs)",
    re.I,
)

ASSERTION_RE = re.compile(r"(?:assertion\s*\(a\)|reason\s*\(r\)|both\s*\(a\)\s*and\s*\(r\))", re.I)
MATCH_RE = re.compile(r"(?:match\s+list|list[\s–—-]+i\b.*list[\s–—-]+ii\b|\bcode:\s*a\s+b\s+c\s+d\b)", re.I)
MULTI_STMT_RE = re.compile(
    r"(?:consider the following statements|which of the (?:above|following) statements|"
    r"select the correct answer using the code|\b1\.\s+.*\b2\.\s+)",
    re.I,
)
CHRONO_RE = re.compile(
    r"(?:chronological order|arrange the following.*(?:order|sequence)|"
    r"from\s+(?:north to south|south to north|east to west|west to east|earliest to latest))",
    re.I,
)
NEGATIVE_RE = re.compile(
    r"(?:\bnot\s+correct\b|\bincorrect(?:ly)?\b|\bnot\s+true\b|\bdoes\s+not\s+belong\b|"
    r"\bwrongly\s+matched\b|\bexcept\b|\bnot\s+a\s+part\b|\bnot\s+associated\b)",
    re.I,
)
QUANT_PAT_RE = re.compile(
    r"(?:complete the series|find the missing|next term|missing number|wrong number in the series|"
    r"in a certain code|coded as|choose the group of letters.*different|simple interest|compound interest|\bper annum\b|\bselling price\b|\bcost price\b|"
    r"\bmarked price\b|profit\s*(?:percent|%)|percentage (?:increase|decrease)|\bratio of\b|\bin the ratio\b|"
    r"time and work|days to complete|pipes and cisterns|fills a tank|speed of .* train|km/hr|m/sec|"
    r"upstream|downstream|present age|(?:mixture\s+of\s+.*(?:milk|water|alcohol|acid|ratio)|\balligation\b)|\bpartnership\b|"
    r"solve for\s+[xy]|find the value of|then the value\b.*\bof\s+[a-z]\s+is|if x\s*[\+\-\*/=]|\d+\s*[xy]\s*[+\-]\s*\d+\s*[xy]\s*=|then\s+x\s+and\s+y|^\s*[-+]?\s*\d+\s*[x*+\-/]\s*\d+|quadratic|roots of the equation|"
    r"(?:\d+(?:st|nd|rd|th)\s+term\s+of\s+(?:the\s+)?sequence|term\s+of\s+(?:the\s+)?(?:ap|gp|series|sequence))|"
    r"arithmetic progression|geometric progression|sum of first \d+|\blcm\b|\bhcf\b|remainder when divided|"
    r"area of (?:a|the) (?:circle|triangle|rectangle|square|trapezium|rhombus)|\bperimeter\b|volume of|"
    r"how many ways|how many words.*can be formed|probability that|\bpermutation\b|\bcombination\b|venn diagram|blood relation|"
    r"is\s+related\s+to\s+.*\s+in\s+the\s+same\s+way\s+as|"
    r"point(?:ing)? to a|(?:daughter|son|wife|husband|brother|sister) of my (?:sister|brother|father|mother|uncle|aunt|son|daughter)|"
    r"(?:walks?|goes?|moves?|travels?)\s*\d+\s*(?:m|km|met(?:re|er)s?)|turns?\s*(?:left|right)|how far is .* original position|facing (?:north|south|east|west)|angle between the hands|"
    r"day of the week|what\s+day\s+is\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)|"
    r"odd one out|circular table|logical and meaningful order|\bsyllogism\b|conclusions follow)",
    re.I,
)


def detect_mcq_archetype(
    question_text: str,
    option_a: str = "",
    option_b: str = "",
    option_c: str = "",
    option_d: str = "",
) -> str:
    stem = normalize_text(question_text)
    full = normalize_text(f"{question_text} {option_a} {option_b} {option_c} {option_d}")

    if COUNTING_PAIRS_RE.search(full):
        return "COUNTING_PAIRS"
    if ASSERTION_RE.search(full):
        return "ASSERTION_REASON"
    if MATCH_RE.search(full):
        return "MATCH_LISTS"
    if MULTI_STMT_RE.search(stem):
        return "MULTI_STATEMENT"
    if CHRONO_RE.search(stem):
        return "CHRONOLOGICAL"
    if NEGATIVE_RE.search(stem):
        return "NEGATIVE_EXCEPT"
    if QUANT_PAT_RE.search(stem):
        return "QUANT_REASONING"
    return "DIRECT_FACTUAL"


ARCHETYPE_QCI_WEIGHTS = {
    "DIRECT_FACTUAL": 1.0,
    "QUANT_REASONING": 1.1,
    "NEGATIVE_EXCEPT": 1.15,
    "MATCH_LISTS": 1.2,
    "CHRONOLOGICAL": 1.4,
    "ASSERTION_REASON": 1.5,
    "MULTI_STATEMENT": 1.7,
    "COUNTING_PAIRS": 2.1,
}


def compute_qci_score(
    question_text: str,
    option_a: str = "",
    option_b: str = "",
    option_c: str = "",
    option_d: str = "",
    is_deleted: bool = False,
    archetype: str | None = None,
) -> float:
    """WP17: Deterministic Question Complexity Index (QCI) combining archetype, stem length, negation trap, and deletion flag."""
    arch = archetype or detect_mcq_archetype(question_text, option_a, option_b, option_c, option_d)
    base = float(ARCHETYPE_QCI_WEIGHTS.get(arch, 1.0))
    stem = normalize_text(question_text)
    word_cnt = len(stem.split())
    len_factor = min(0.45, max(0.0, (word_cnt - 15) / 80.0))
    neg_bonus = 0.15 if NEGATIVE_RE.search(stem) else 0.0
    del_bonus = 0.20 if is_deleted else 0.0
    return round(base + len_factor + neg_bonus + del_bonus, 4)
