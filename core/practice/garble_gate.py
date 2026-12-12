"""WP43.1: strict deterministic garble gate for the practice bank.

Zero-LLM, zero-network. Runs at bank load (question_bank._sanitize_bank_text)
so hard-fail rows are quarantined from playable tests automatically, and
offline in tools/wp43_repair_and_explain (Pass 0 audit) to drive the
reconstruction queue. A row is playable only when it has zero hard errors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Sequence

_OPTION_COLS = ("option_a", "option_b", "option_c", "option_d", "option_e")

_BLEED_MARKERS = (
    "match list-i with list-ii",
    "match list-1 with list-2",
    "select the correct answer using the codes",
    "consider the following statements",
    "which of the following statements is/are correct",
)

_REF_CODES = "skip / unattempted"


def _norm_option(text: Any) -> str:
    """Duplicate-comparison form: case/whitespace-insensitive, but internal
    signs and decimals are preserved ('-5 and -7' != '5 and 7', '1.5' != '15')."""
    s = str(text or "").strip().lower()
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" \t\"'()[]{}.,;:")
    return s.strip()


def _is_substantive_e(text: Any) -> bool:
    s = str(text or "").strip().lower()
    return bool(s) and not s.startswith(("skip", "unattempted"))


def _option_texts(row: Mapping[str, Any]) -> List[str]:
    return [str(row.get(c) or "") for c in _OPTION_COLS]


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0


@dataclass
class GateResult:
    hard_errors: List[str] = field(default_factory=list)
    soft_flags: List[str] = field(default_factory=list)

    @property
    def is_playable(self) -> bool:
        return not self.hard_errors


def _has_list_pair(stem: str) -> bool:
    has_i = bool(re.search(r"\blist\s*[-–—]?\s*(?:i|1)\b", stem, re.IGNORECASE))
    has_ii = bool(re.search(r"\blist\s*[-–—]?\s*(?:ii|2)\b", stem, re.IGNORECASE))
    has_pairs = bool(re.search(r"\ba\s*\.", stem, re.IGNORECASE)) and bool(
        re.search(r"(?:^|\s)1\s*\.", stem)
    )
    return bool((has_i and has_ii) or has_pairs)


def _is_mangled_code_string(text: str) -> bool:
    """Collapsed grid like 'a b c d 3 1 4 2' (all single-char tokens)."""
    toks = re.findall(r"[A-Za-z0-9]", text or "")
    words = str(text or "").split()
    if len(words) < 6:
        return False
    return all(len(w.strip(".,")) == 1 for w in words) and len(toks) >= 6


def evaluate_question(row: Mapping[str, Any]) -> GateResult:
    """Hard-fail rules for one bank row (stem + options A–E)."""
    res = GateResult()
    stem = str(row.get("stem_en") or "")
    stem_low_norm = re.sub(r"\s+", " ", stem.lower())
    opts = _option_texts(row)
    substantive_e = _is_substantive_e(opts[4]) if len(opts) > 4 else False
    active_opts = opts[:4] + ([opts[4]] if substantive_e else [])
    if not stem.strip():
        res.hard_errors.append("missing_stem")
    answer = str(row.get("correct_option") or "").strip().upper()
    if answer not in list("ABCDE"[:len(active_opts)]):
        res.hard_errors.append("invalid_key")
    for label, value in zip("ABCDE", active_opts):
        if value.strip().casefold() in {"", "nan", "null", "<na>"}:
            res.hard_errors.append(f"missing_option_{label}")
        if re.search(r"@apnapdfs|printed on the first page|\bcontd\b|GA-502|/CC/PT-|of the above\s+\d+$", value, re.I):
            res.hard_errors.append(f"page_debris_{label}")
    if re.search(r"\b(?:following|given) (?:figure|diagram)\b", stem, re.I) and not row.get("figure_url"):
        res.hard_errors.append("check_missing_figure")

    # These glyphs represent lost characters or PDF math delimiters decoded
    # as Ethiopic letters in the English exam exports.
    displayed = [stem, *active_opts, str(row.get("explanation_text") or ""),
                 str(row.get("explanation_structured_json") or "")]
    if any(re.search(r"[�ቀ-ቃቚ]", text) for text in displayed):
        res.hard_errors.append("damaged_text_encoding")

    # --- Duplicate options (A–D, plus substantive E) ---
    seen: dict = {}
    for label, txt in zip("ABCDE", active_opts):
        key = _norm_option(txt)
        if not key or key.startswith(_REF_CODES):
            continue
        if key in seen:
            res.hard_errors.append(f"duplicate_options:{seen[key]}={label}")
        else:
            seen[key] = label

    # --- Multi-question bleed inside options ---
    for label, txt in zip("ABCDE", active_opts):
        low = re.sub(r"\s+", " ", txt.lower())
        for marker in _BLEED_MARKERS:
            if marker in low:
                res.hard_errors.append(f"bleed_marker_in_option_{label}:{marker[:24]}")
                break
    lengths = [len(o.strip()) for o in opts[:4]]
    med = _median([float(x) for x in lengths if x > 0])
    for label, txt in zip("ABCD", opts[:4]):
        n = len(txt.strip())
        if n > 260 and med > 0 and n > 3.5 * med:
            res.hard_errors.append(f"oversized_option_{label}:{n}chars_vs_median{med:.0f}")

    # --- Bleed marker repeated in stem ---
    if stem_low_norm.count("select the correct answer using the codes") > 1:
        res.hard_errors.append("bleed_marker_repeated_in_stem")

    # --- Mangled code strings ---
    for label, txt in zip("ABCDE", active_opts):
        if _is_mangled_code_string(txt):
            res.hard_errors.append(f"mangled_code_string_{label}")

    # --- Orphaned Match stems ---
    mentions_match = bool(re.search(r"\bmatch\s+list\b", stem, re.IGNORECASE)) or (
        "using the codes given below" in stem_low_norm
    )
    numbered = all(re.search(rf"(?:^|\s){n}\.\s", stem) for n in (1, 2))
    if mentions_match and not _has_list_pair(stem) and not numbered:
        res.hard_errors.append("orphaned_match_stem")

    # --- Orphaned statement stems ---
    if "consider the following statements" in stem_low_norm:
        has_1 = bool(re.search(r"(?:^|\s)(?:\(\s*1\s*\)|1\s*\.)", stem))
        has_2 = bool(re.search(r"(?:^|\s)(?:\(\s*2\s*\)|2\s*\.)", stem))
        if not (has_1 and has_2):
            res.hard_errors.append("orphaned_statement_stem")

    # --- Truncated text ---
    stripped = stem.strip()
    if len(stripped) < 20:
        res.hard_errors.append("truncated_stem_short")
    if re.search(r"(?:^|\s)(?:\d{1,2}|[a-d])\.\s*$", stripped, re.IGNORECASE):
        res.hard_errors.append("truncated_stem_bare_marker")
    if stripped.endswith("—") or stripped.endswith("--"):
        res.hard_errors.append("truncated_stem_dash")
    for label, txt in zip("ABCD", opts[:4]):
        t = txt.strip()
        if t and re.search(r"(?:^|\s)(?:\d{1,2}|[a-d])\.\s*$", t, re.IGNORECASE):
            res.hard_errors.append(f"truncated_option_{label}")

    # --- Soft flags (informational; never block alone) ---
    if re.search(r"[A-Za-z]-\s+[a-z]", stem):
        res.soft_flags.append("hyphen_break_in_stem")
    if _is_mangled_code_string(stem):
        res.soft_flags.append("mangled_code_string_stem")

    return res


def hard_fail_reasons(row: Mapping[str, Any]) -> List[str]:
    return evaluate_question(row).hard_errors


def is_playable_row(row: Mapping[str, Any]) -> bool:
    return evaluate_question(row).is_playable


def explanation_garble_flags(row: Mapping[str, Any]) -> List[str]:
    """Flag explanations needing the WP43.3 upgrade (not a playability gate)."""
    flags: List[str] = []
    text = str(row.get("explanation_text") or "").strip()
    if len(text) < 35:
        flags.append("explanation_too_short")
    if re.search(r"[A-Za-z]-\s+[a-z]", text):
        flags.append("explanation_hyphen_breaks")
    low = text.lower()
    if sum(low.count(m) for m in _BLEED_MARKERS) >= 1 and len(text) > 200:
        flags.append("explanation_bleed")
    if re.fullmatch(r"answer is \(?[a-e]\)?\.?", low.strip()):
        flags.append("explanation_answer_only")
    words = re.findall(r"[A-Za-z]+", text)
    merged = [w for w in words if len(w) >= 19]
    if merged:
        flags.append("explanation_merged_words")
    return flags
