"""
tools/wp40_verifier/structural_checks.py
WP40 Pass 0: Zero-Token Structural & Deterministic Gate on 100% of Question Bank.

Checks:
- Invalid or cross-wired (subject_id, unit_id, subtopic_id) triples
- Answer vs. explanation regex contradictions
- Duplicate or empty options (A-D) and invalid correct_option
- Option-A stem leaks
- Broken List-I / List-II match-the-following structures
- Invalid post-67th 4-option answers (e.g. 'E' when Option E is not substantive)
- Stale temporal CA leaks (2018-2024 in active non-evergreen CA or is_72nd_ca_counterpart=True)
"""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import pandas as pd

from tools.wp40_verifier import load_taxonomy_lookup

VALID_ANSWERS = {"A", "B", "C", "D", "E"}
VALID_ABCD = {"A", "B", "C", "D"}

ANSWER_EXPL_CONTRADICTION_RE = re.compile(
    r"(?:"
    r"\b(?:correct\s+(?:answer|option)|ans|answer)\s*(?:\.\s*|[:=\-]\s*|\s+is\s+)\(?([A-E])\)?"
    r"|\b(?:correct\s+(?:answer|option)|ans|answer)\s*\(([A-E])\)"
    r"|\boption\s*\(?([A-E])\)?\s+is\s+(?:the\s+)?(?:correct|right|true)\b"
    r")(?=$|[\s.,;):])",
    re.IGNORECASE,
)

STALE_CA_RE = re.compile(
    r"\b20(?:1[89]|2[0-4])\b"
    r"|\b(?:Union\s+Budget|Economic\s+Survey|Padma\s+Awards?|Nobel\s+Prize)\s+202[0-4]\b",
    re.IGNORECASE,
)

EVERGREEN_CA_UNITS = {"CA_MISC_STATIC", "CA_SCHEMES_EVERGREEN"}

LIST_I_RE = re.compile(r"\bList\s*[-–]?\s*(?:I|1)\b", re.IGNORECASE)
LIST_II_RE = re.compile(r"\bList\s*[-–]?\s*(?:II|2)\b", re.IGNORECASE)
OPTION_A_LEAK_RE = re.compile(
    r"(?:\(\s*a\s*\)\s*.{3,}\(\s*b\s*\)|\bOption\s*A\s*[:\-])",
    re.IGNORECASE | re.DOTALL,
)
CYCLE_NUM_RE = re.compile(r"(\d+)")


def is_valid_http_url(url: str) -> bool:
    s = str(url or "").strip()
    if not s:
        return False
    try:
        parsed = urlparse(s)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def _is_substantive_option_e(val: Any) -> bool:
    s = str(val or "").strip().lower()
    return bool(s) and s not in {"nan", "none", "null", "n/a", "-", "na"}


def _extract_cycle_number(exam_cycle: Any) -> Optional[int]:
    m = CYCLE_NUM_RE.search(str(exam_cycle or ""))
    return int(m.group(1)) if m else None


def validate_row_taxonomy(
    row: Dict[str, Any],
    taxonomy: Dict[str, Any],
) -> Tuple[List[str], Optional[Dict[str, str]]]:
    """Validates (subject_id, unit_id, subtopic_id) existence & parent-child hierarchy."""
    is_pre = bool(row.get("is_pre_66th", False))
    sid = str(row.get("subject_id", "") or "").strip()
    uid = str(row.get("unit_id", "") or "").strip()
    stid = str(row.get("subtopic_id", "") or "").strip()

    valid_subjects = taxonomy["valid_subjects"]
    valid_units = taxonomy["valid_units"]
    valid_subtopics = taxonomy["valid_subtopics"]
    unit_to_subject = taxonomy["unit_to_subject"]
    subtopic_to_unit = taxonomy["subtopic_to_unit"]

    violations: List[str] = []
    suggested_fix: Optional[Dict[str, str]] = None

    if is_pre:
        if sid not in valid_subjects and sid != "GENERAL":
            violations.append("INVALID_PRE66_SUBJECT")
        return violations, None

    if sid not in valid_subjects:
        violations.append("INVALID_SUBJECT")
    if uid not in valid_units:
        violations.append("INVALID_UNIT")
    elif unit_to_subject.get(uid) != sid:
        violations.append("UNIT_SUBJECT_MISMATCH")

    if stid not in valid_subtopics:
        violations.append("INVALID_SUBTOPIC")
    elif subtopic_to_unit.get(stid) != uid:
        violations.append("SUBTOPIC_UNIT_MISMATCH")

    if violations:
        if stid in valid_subtopics:
            true_uid = subtopic_to_unit[stid]
            true_sid = unit_to_subject.get(true_uid, sid)
            if true_sid in valid_subjects:
                suggested_fix = {
                    "subject_id": true_sid,
                    "unit_id": true_uid,
                    "subtopic_id": stid,
                }
        elif uid in valid_units:
            true_sid = unit_to_subject[uid]
            if true_sid in valid_subjects and stid in valid_subtopics and subtopic_to_unit.get(stid) == uid:
                suggested_fix = {
                    "subject_id": true_sid,
                    "unit_id": uid,
                    "subtopic_id": stid,
                }
    return violations, suggested_fix


def detect_answer_explanation_contradiction(
    correct_option: str,
    explanation_text: str,
) -> Optional[Dict[str, str]]:
    """Detects explicit answer statements in explanation_text contradicting correct_option."""
    ans = str(correct_option or "").strip().upper()
    expl = str(explanation_text or "").strip()
    if not ans or not expl:
        return None
    m = ANSWER_EXPL_CONTRADICTION_RE.search(expl)
    if not m:
        return None
    stated = next((g for g in m.groups() if g), "").upper()
    if stated and stated != ans:
        return {"stated_option": stated, "matched_phrase": m.group(0).strip()}
    return None


def detect_stale_ca_leak(stem_en: str) -> List[str]:
    """Detects stale temporal markers (2018-2024, old Budgets/Survey/Padma/Nobel) in CA stems."""
    s = str(stem_en or "")
    if not s:
        return []
    return sorted({m.group(0).strip() for m in STALE_CA_RE.finditer(s)})


def detect_duplicate_options(opts: Dict[str, str]) -> List[str]:
    """Detects exact or near-duplicate options among A-D without false-positive numeric diffs."""
    letters = ["A", "B", "C", "D"]
    norm: Dict[str, str] = {}
    punc_stripped: Dict[str, str] = {}
    num_tokens: Dict[str, List[str]] = {}
    for k in letters:
        raw = str(opts.get(k, "") or "")
        n = re.sub(r"\s+", " ", raw.lower().strip())
        norm[k] = n
        punc_stripped[k] = re.sub(r"[\s.,;:()'\"`]+", "", n)
        num_tokens[k] = re.findall(r"[+-]?\d+(?:\.\d+)?", n)

    dups: List[str] = []
    for i in range(len(letters)):
        for j in range(i + 1, len(letters)):
            a, b = letters[i], letters[j]
            na, nb = norm[a], norm[b]
            if not na or not nb:
                continue
            if na == nb or (punc_stripped[a] and punc_stripped[a] == punc_stripped[b]):
                dups.append(f"{a}~{b}")
            elif (
                num_tokens[a] == num_tokens[b]
                and min(len(na), len(nb)) >= 10
                and SequenceMatcher(None, na, nb).ratio() >= 0.95
            ):
                dups.append(f"{a}~{b}")
    return dups


def detect_option_a_stem_leak(stem_en: str, option_a: str) -> bool:
    """Detects Option-A text or inline (a)...(b)... option block leaked into stem_en."""
    stem = str(stem_en or "").strip()
    opt_a = str(option_a or "").strip()
    if not stem:
        return False
    if OPTION_A_LEAK_RE.search(stem):
        return True
    if opt_a and len(opt_a) >= 12 and f"(a) {opt_a.lower()}" in stem.lower():
        return True
    return False


def detect_broken_list_match(stem_en: str) -> bool:
    """Detects List-I / List-II mismatch (e.g. mentions List-I without List-II or vice versa)."""
    stem = str(stem_en or "")
    has_l1 = bool(LIST_I_RE.search(stem))
    has_l2 = bool(LIST_II_RE.search(stem))
    return has_l1 != has_l2


def check_row_structural(
    row: Dict[str, Any],
    taxonomy: Dict[str, Any],
) -> Dict[str, Any]:
    """Runs all zero-token Pass 0 structural checks on a single question row."""
    qid = str(row.get("question_id", "") or "")
    flags: List[str] = []

    tax_violations, suggested_fix = validate_row_taxonomy(row, taxonomy)
    flags.extend(tax_violations)

    stem_en = str(row.get("stem_en", "") or "").strip()
    if not stem_en:
        flags.append("EMPTY_STEM")

    opts = {
        "A": str(row.get("option_a", "") or "").strip(),
        "B": str(row.get("option_b", "") or "").strip(),
        "C": str(row.get("option_c", "") or "").strip(),
        "D": str(row.get("option_d", "") or "").strip(),
    }
    empty_opts = [k for k, v in opts.items() if not v or v.lower() in {"nan", "none", "null"}]
    if empty_opts:
        flags.append(f"EMPTY_OPTIONS:{','.join(empty_opts)}")

    dups = detect_duplicate_options(opts)
    if dups:
        flags.append(f"DUPLICATE_OPTIONS:{','.join(dups)}")

    if detect_option_a_stem_leak(stem_en, opts["A"]):
        flags.append("OPTION_A_STEM_LEAK")

    if detect_broken_list_match(stem_en):
        flags.append("BROKEN_LIST_MATCH")

    ans = str(row.get("correct_option", "") or "").strip().upper()
    has_opt_e = _is_substantive_option_e(row.get("option_e", ""))
    cycle_num = _extract_cycle_number(row.get("exam_cycle", ""))
    is_post_67 = (cycle_num is not None and cycle_num >= 68) or bool(row.get("is_72nd_ca_counterpart", False))

    if ans not in VALID_ANSWERS:
        flags.append("INVALID_CORRECT_OPTION")
    elif is_post_67 and not has_opt_e and ans not in VALID_ABCD:
        flags.append("INVALID_POST67_4OPT_ANSWER")
    elif not has_opt_e and ans == "E":
        flags.append("MISSING_OPTION_E_FOR_ANS_E")

    expl = str(row.get("explanation_text", "") or "").strip()
    if not expl:
        flags.append("EMPTY_EXPLANATION")
    else:
        contra = detect_answer_explanation_contradiction(ans, expl)
        if contra:
            flags.append(f"ANSWER_EXPL_CONTRADICTION:{contra['stated_option']}")

    is_active = bool(row.get("is_active_practice", True))
    sid = str(row.get("subject_id", "") or "").strip()
    uid = str(row.get("unit_id", "") or "").strip()
    is_ca_counterpart = bool(row.get("is_72nd_ca_counterpart", False))
    if (is_active and sid == "CURRENT_AFFAIRS" and uid not in EVERGREEN_CA_UNITS) or is_ca_counterpart:
        stale_markers = detect_stale_ca_leak(stem_en)
        if stale_markers:
            flags.append(f"STALE_CA_LEAK:{','.join(stale_markers[:3])}")

    if is_ca_counterpart:
        ca_url = str(row.get("ca_source_url", "") or "").strip()
        if not is_valid_http_url(ca_url):
            flags.append("MALFORMED_CA_SOURCE_URL")

    return {
        "question_id": qid,
        "flags": flags,
        "has_hard_violation": any(
            f.startswith(("INVALID_", "UNIT_SUBJECT_MISMATCH", "SUBTOPIC_UNIT_MISMATCH", "EMPTY_STEM", "EMPTY_OPTIONS", "DUPLICATE_OPTIONS", "ANSWER_EXPL_CONTRADICTION", "STALE_CA_LEAK", "BROKEN_LIST_MATCH", "OPTION_A_STEM_LEAK"))
            for f in flags
        ),
        "suggested_taxonomy_fix": suggested_fix,
    }


def run_pass0_structural_checks(
    df: pd.DataFrame,
    taxonomy: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Runs Pass 0 deterministic structural checks across 100% of rows in df."""
    tax = taxonomy or load_taxonomy_lookup()
    per_question: Dict[str, Dict[str, Any]] = {}
    flag_counts: Dict[str, int] = {}
    flagged_ids: List[str] = []

    for row in df.to_dict(orient="records"):
        res = check_row_structural(row, tax)
        qid = res["question_id"]
        per_question[qid] = res
        if res["flags"]:
            flagged_ids.append(qid)
            for fl in res["flags"]:
                prefix = fl.split(":", 1)[0]
                flag_counts[prefix] = flag_counts.get(prefix, 0) + 1

    return {
        "total_rows": len(df),
        "flagged_rows": len(flagged_ids),
        "clean_rows": len(df) - len(flagged_ids),
        "flag_counts": dict(sorted(flag_counts.items())),
        "flagged_question_ids": flagged_ids,
        "per_question": per_question,
    }
