"""
ui/labels.py
Human-readable display labels for taxonomy IDs.

The bank stores machine IDs such as ``HIS_PEASANT_TRIBAL_BIHAR`` or
``72nd_CA_2027``. Those IDs are excellent keys and terrible UI. This module
is the single place that turns them into the words a candidate actually
reads on a laptop or tablet. Internal IDs are never mutated — only the
display string changes.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

# Preferred display names keyed by canonical subject_id. Anything not listed
# falls back to the generic title-caser below.
SUBJECT_LABELS: Dict[str, str] = {
    "HISTORY": "History",
    "POLITY": "Polity",
    "GEOGRAPHY": "Geography",
    "ECONOMY": "Economy",
    "SCIENCE": "Science & Technology",
    "CURRENT_AFFAIRS": "Current Affairs",
    "BIHAR_SPECIAL": "Bihar Special",
    "MENTAL_ABILITY": "Mental Ability",
}

# Leading subject prefixes used inside unit/subtopic IDs.
_UNIT_PREFIXES = (
    "HIS_", "POL_", "GEO_", "ECO_", "SCI_", "CA_", "BST_", "MEN_",
    "HISTORY_", "POLITY_", "GEOGRAPHY_", "ECONOMY_", "SCIENCE_",
)

_WORD_FIXES = {
    "&": "&",
    "And": "&",
    "Ii": "II",
    "Iii": "III",
    "Iv": "IV",
    "Vi": "VI",
    "Vii": "VII",
    "Viii": "VIII",
    "Upa": "UPA",
    "Bjp": "BJP",
    "Gst": "GST",
    "Rbi": "RBI",
    "Unesco": "UNESCO",
    "Niti": "NITI",
    "Aayog": "Aayog",
}


def _title_words(raw: str) -> str:
    words = [w for w in re.split(r"[_\-\s]+", str(raw or "").strip()) if w]
    out = []
    for w in words:
        titled = w.capitalize()
        out.append(_WORD_FIXES.get(titled, titled))
    return " ".join(out)


def subject_label(subject_id: Any, master: Optional[Dict[str, Any]] = None) -> str:
    """Human name for a subject_id, preferring the master forecast's own name."""
    sid = str(subject_id or "").strip()
    if not sid or sid.upper() == "ALL":
        return "All subjects" if sid else "General"
    if master:
        for s in (master.get("subject_forecast") or {}).get("subjects") or []:
            if str(s.get("subject_id")) == sid and s.get("subject_name"):
                return str(s["subject_name"])
    return SUBJECT_LABELS.get(sid.upper(), _title_words(sid))


def unit_label(unit_id: Any, briefs_by_unit: Optional[Dict[str, Any]] = None) -> str:
    """Human name for a unit_id (e.g. HIS_PEASANT_TRIBAL_BIHAR -> 'Peasant Tribal Bihar')."""
    uid = str(unit_id or "").strip()
    if not uid:
        return "General"
    if briefs_by_unit:
        brief = briefs_by_unit.get(uid) or {}
        if brief.get("unit_name"):
            return str(brief["unit_name"])
    core = uid.upper()
    for pfx in _UNIT_PREFIXES:
        if core.startswith(pfx):
            core = core[len(pfx):]
            break
    return _title_words(core) or uid


def subtopic_label(subtopic_id: Any) -> str:
    """Human name for a subtopic_id."""
    sid = str(subtopic_id or "").strip()
    if not sid:
        return "General"
    core = sid.upper()
    # Strip a leading subject-code token (HIS_/POL_/GEO_/ECO_/SCI_/CA_ + 3 chars).
    m = re.match(r"^(?:HIS|POL|GEO|ECO|SCI|BST|MEN|CA)_[A-Z]{2,4}_(.+)$", core)
    if m:
        core = m.group(1)
    else:
        for pfx in _UNIT_PREFIXES:
            if core.startswith(pfx):
                core = core[len(pfx):]
                break
    return _title_words(core) or sid


def cycle_label(exam_cycle: Any) -> str:
    """'71st' -> '71st BPSC'; '72nd_CA_2027' -> '72nd BPSC (2027 CA)'."""
    cyc = str(exam_cycle or "").strip()
    if not cyc:
        return ""
    if "_CA_" in cyc.upper():
        head, _, year = cyc.partition("_CA_")
        return f"{head} BPSC ({year} CA)"
    return f"{cyc} BPSC"


def booklet_label(booklet_refs: Any) -> str:
    """'WP22: …' -> 'Booklet: …' (refs themselves are kept verbatim)."""
    refs = str(booklet_refs or "").strip()
    if not refs or refs.upper() == "EXTERNAL_PREP":
        return "External prep"
    refs = re.sub(r"^WP22\s*:\s*", "", refs)
    return f"Booklet: {refs}"


def clean_caption(text: str) -> str:
    """Strip internal work-package codes and acronym soup from a UI string."""
    out = str(text or "")
    out = re.sub(r"\bWP\d{2}\b\s*:?-?\s*", "", out)
    out = out.replace("Scaled-150", "Scaled to 150")
    out = out.replace("scaled_150", "scaled to 150")
    out = out.replace("Shrunk Mastery", "Adjusted mastery*")
    out = out.replace("shrunk_mastery_pct", "adjusted mastery*")
    out = out.replace("shrunk_mastery", "adjusted mastery")
    out = out.replace("-1/3 Bleed", "Marks lost to negative marking")
    out = out.replace("net_bleed", "marks lost")
    out = out.replace("Bleed", "Negative-marking loss")
    out = out.replace("bleed", "negative-marking loss")
    return out.strip()


# One-line explanations shown via help= tooltips on first use of a term.
GLOSSARY: Dict[str, str] = {
    "scaled": "Your session score rescaled to a 150-question paper, so short drills compare fairly with a full mock.",
    "adjusted_mastery": "Accuracy estimate that shrinks small samples toward the average, so 2/3 correct doesn't read as 67% mastery. *Adjusted mastery is exploratory until you've attempted more questions.",
    "ci80": "80% confidence interval: the range the true value most likely falls in.",
    "option_e": "Option E means 'leave unattempted' on 4-option papers (0 marks, avoids the -1/3 penalty). On 5-option papers E is a real answer choice.",
    "confidence": "Optional self-rating (Sure / 50-50 / Guess). It powers your guessing-quality audit in Diagnostics.",
    "palette": "Same colours as the real BPSC CBT: green = answered, red = seen but blank, purple = marked for review, grey = not visited.",
}
