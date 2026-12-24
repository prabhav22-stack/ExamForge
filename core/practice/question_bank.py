"""
core/practice/question_bank.py
WP30.1: Unified Zero-LLM PYQ Bank Loader.
Loads 66th-71st verified classified PYQs (bpsc_classified_corpus.csv) + EduTeria
reference answers/explanations (eduteria_pyq_reference.parquet) + WP22 booklet
page citations (72ND_BPSC_FORECAST_MASTER.json), plus pre-66th EduTeria drills.
"""

from __future__ import annotations

import json
import gzip
from functools import lru_cache
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from ftfy import fix_text
except ImportError:
    fix_text = None

import numpy as np
import pandas as pd


VALID_OPTIONS = {"A", "B", "C", "D", "E"}


def _clean_text(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in {"nan", "none", "nat"} else s


def _norm_answer(val: Any) -> str:
    s = _clean_text(val).upper()
    if not s:
        return ""
    m = re.match(r"^\(?([A-E])\)?\.?$", s)
    if m:
        return m.group(1)
    return s[0] if s[0] in VALID_OPTIONS else ""


def _clean_display_text(s: str) -> str:
    """Conservative cleanup of PDF-extraction artifacts in stems/options.

    Only unambiguous artifacts are touched: digit•digit decimals ("12•77"),
    standalone @ / ± characters, "[ Contd" continuation tags, intra-word
    underscore splits ("Nalan_ ya"), and collapsed algebra formatting
    ("x2" -> "x²", "ycm" -> "y cm"). Word-level OCR garble is left alone —
    it cannot be repaired safely without the source page.
    """
    import unicodedata

    # Fold mathematical alphanumeric symbols (𝟓, 𝐀…) to ASCII equivalents.
    # Compatibility folding must not turn 10⁸ into 108 or CO₂ into CO2.
    out = re.sub(
        r"[^¹²³\u2070-\u209f]+",
        lambda match: unicodedata.normalize("NFKC", match[0]),
        s or "",
    )
    out = re.sub(r"(\d)\s*•\s*(\d)", r"\1.\2", out)
    out = re.sub(r"(?<=\w)±(?=\w)", "", out)
    out = re.sub(r"\s*@+\s*", " ", out)
    out = re.sub(r"\s*±\s*", " ", out)
    out = re.sub(r"\s*\[\s*Contd.*$", "", out)
    out = re.sub(r"(\w)_\s+(\w)", r"\1\2", out)
    # WP43 soft-fixes (before scoring): ftfy if available, then dehyphenate
    # line-break word splits — lowercase+lowercase joins without the hyphen
    # ("state- ments" -> "statements"); capitalised compounds keep it
    # ("Space- flight" -> "Space-flight").
    if fix_text is not None:
        try:
            out = fix_text(out)
        except Exception:
            pass

    def _dehyphenate(m):
        word, rest = m.group(1), m.group(2)
        return f"{word}-{rest}" if word[:1].isupper() else f"{word}{rest}"

    out = re.sub(r"([A-Za-z]+)-\s+([a-z]+)", _dehyphenate, out)
    # Algebra formatting lost in PDF extraction: powers collapse to
    # "x2"/"y3" and units fuse to variables ("ycm"). Restore only the
    # unambiguous single-variable cases (x/y/z + 2|3, variable + cm/mm/km)
    # — bank-wide these match 4 genuine algebra stems and nothing else.
    out = re.sub(r"\b([xyz])([23])\b", lambda m: m.group(1) + {"2": "²", "3": "³"}[m.group(2)], out)
    out = re.sub(r"\b([xyz])(cm|mm|km)\b", r"\1 \2", out)
    out = re.sub(r"\s+•\s+", " ", out)
    out = re.sub(r"\s+([:?])", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


_EXPL_STOPWORDS = {
    "what", "which", "when", "where", "who", "does", "did", "the", "and", "for",
    "with", "from", "this", "that", "these", "those", "following", "correct",
    "statement", "statements", "given", "below", "among", "about",
}


def _content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{5,}", str(text or "").lower()) if w not in _EXPL_STOPWORDS}


def _explanation_is_off_topic(
    stem: str, expl: str, answer_text: str = "", idf_map: Optional[Dict[str, float]] = None
) -> bool:
    """True when a non-math question's explanation is about something else.

    With an IDF map (built from the bank's own explanations), overlap is
    weighted: rare stem words (female, literacy) matter far more than common
    ones (india, census) that a wrong-chunk explanation may share by chance.
    Without a map, falls back to a zero-overlap test.
    """
    if len(expl or "") < 80:
        return False
    stem_words = _content_words(stem)
    if len(stem_words) < 4:  # math/symbolic stems legitimately have few words
        return False
    expl_words = _content_words(expl)
    target = stem_words | _content_words(answer_text)
    if not idf_map:
        return not target & expl_words
    import math as _math

    default_idf = _math.log(50.0)
    # Rare stem/answer words are the actual topic entities; a relevant
    # explanation almost always mentions at least one of them. (Answer words
    # included: booklet explanations often discuss the answer entity —
    # e.g. "Shahi Lychee" — without repeating stem verbs like "produces".)
    rare_target = {
        w for w in (stem_words | _content_words(answer_text))
        if idf_map.get(w, default_idf) >= 4.0
    }
    if rare_target and not (rare_target & expl_words):
        return True
    denom = sum(idf_map.get(w, default_idf) for w in target)
    if denom <= 0:
        return False
    numer = sum(idf_map.get(w, default_idf) for w in (target & expl_words))
    return (numer / denom) < 0.20


def _extract_explanation_segment(
    stem: str, expl: str, answer_text: str = "", idf_map: Optional[Dict[str, float]] = None
) -> str:
    """Trim whole-chapter explanation blobs to this question's own segment.

    Some EduTeria explanations are entire booklet chunks (4k-18k chars)
    containing many numbered Q&As. When the stem text is locatable inside
    the blob, slice from just before it to the next numbered item. When it
    is not locatable (mismatched chunk), leave the text untouched and let
    the UI preview handle display length.
    """
    text = (expl or "").strip()
    if _explanation_is_off_topic(stem, text, answer_text, idf_map=idf_map):
        return ""
    if len(text) <= 1500 or not stem:
        return text
    flat = re.sub(r"\s+", " ", text)
    flat_stem = re.sub(r"\s+", " ", stem.strip())
    # Apostrophe-insensitive search space ("India's" vs chunk's "india"):
    # indices may drift by a few chars, which the boundary searches absorb.
    flat_n = flat.replace("'", "").lower()
    stem_n = flat_stem.replace("'", "").lower()
    idx = -1
    for _plen in (50, 40, 30, 20):
        probe_n = stem_n[:_plen]
        if len(probe_n) >= 12:
            idx = flat_n.find(probe_n)
            if idx >= 0:
                break
    if idx < 0:
        words = stem_n.split()[:6]
        if len(words) >= 4:
            idx = flat_n.find(" ".join(words))
    if idx < 0:
        # Stem wording drifted too far for a substring match: pick the
        # numbered segment with the strongest content-word overlap instead.
        stop = {"what", "which", "when", "where", "who", "does", "did", "the", "and", "of", "in", "is", "are", "was", "were", "following"}
        stem_words = {w for w in re.findall(r"[a-z]{4,}", stem_n) if w not in stop}
        if stem_words:
            bounds = [m.start() for m in re.finditer(r"(?:^|\.\s)\d{1,2}\.\s", flat)]
            if len(bounds) >= 2:
                best_seg, best_hits = "", 0
                for i, b in enumerate(bounds):
                    e = bounds[i + 1] if i + 1 < len(bounds) else len(flat)
                    seg_text = flat[b:e]
                    hits = sum(1 for w in stem_words if w in seg_text.lower())
                    if hits > best_hits:
                        best_hits, best_seg = hits, seg_text.strip()
                if best_hits >= 3 and len(best_seg) >= 80:
                    return best_seg
        return text
    probe = flat_stem[:50]
    start = max(0, idx - 20)
    # Back up to a sentence boundary so the segment starts cleanly.
    boundary = flat.rfind(". ", 0, idx)
    if boundary > start - 20 and boundary + 2 <= idx:
        start = boundary + 2
    tail = flat[idx + len(probe):] if probe else flat[idx:]
    m = re.search(r"\s\d{1,2}\.\s+(?=[A-Z])", tail)
    end = idx + len(probe) + m.start() if m else len(flat)
    segment = flat[start:end].strip()
    # Polish: if the numbered-item marker sits in the first 40 chars, start there.
    _num = re.search(r"\d{1,2}\.\s", segment[:40])
    if _num and _num.start() > 0:
        segment = segment[_num.start():].strip()
    return segment if len(segment) >= 120 else text


_GARBLE_ARTIFACT_RES = [
    (re.compile(r"@"), 3.0),
    (re.compile(r"±"), 3.0),
    (re.compile(r"\[\s*Contd", re.IGNORECASE), 2.0),
    (re.compile(r"\d\s*•\s*\d"), 2.0),
    (re.compile(r"\w_\s+\w"), 2.0),
    (re.compile(r"[ÂÃ�]"), 3.0),
    (re.compile(r"\s•\s"), 1.0),
]


def garble_score_text(text: Any) -> float:
    """Heuristic OCR-garble score for one text field (higher = more garbled).

    Artifact characters above catch classic OCR junk, but column-interleaved
    PDF text (e.g. "Who wasnnrdQdw ehoisüngffenational Qam flag…") contains
    none of them — it scores 0 while being unreadable. Token-level signals
    catch that damage class: Latin-1 letters inside English tokens (ü, æ),
    a letter*letter join, implausibly long tokens, and long tokens with
    almost no vowels. Weights are calibrated so a single signal never
    quarantines (threshold 6.0 at load): bank-wide they newly quarantine
    only genuinely interleaved rows.
    """
    s = str(text or "")
    if not s:
        return 0.0
    score = 0.0
    for pat, weight in _GARBLE_ARTIFACT_RES:
        if pat.search(s):
            score += weight
    tokens = re.findall(r"[A-Za-zÀ-ÿ]+", s)
    if any(any("à" <= ch <= "ÿ" and ch not in "×÷" for ch in tok) for tok in tokens):
        score += 1.5
    if re.search(r"[A-Za-z]\*[A-Za-z]", s):
        score += 3.0
    for tok in tokens:
        low = tok.lower()
        if len(low) >= 19:
            score += 2.0
        elif len(low) >= 9 and sum(ch in "aeiouy" for ch in low) / len(low) < 0.22:
            score += 2.0
    return score


def compute_garble_scores(df: pd.DataFrame) -> pd.Series:
    """Per-row garble score across stem + options (explanation excluded)."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    cols = [c for c in ("stem_en", "option_a", "option_b", "option_c", "option_d", "option_e") if c in df.columns]
    scores = pd.Series(0.0, index=df.index)
    for c in cols:
        scores = scores + df[c].fillna("").astype(str).map(garble_score_text)
    # Unknown-token signal: rare long tokens not seen elsewhere in the bank.
    return scores


def _repair_percent_options(stem: str, options: List[str]) -> List[str]:
    """Repair mangled percentage options at the question level.

    Patterns (all require set-consistency so legitimate ranges/years survive):
    - options like "51-50%" / "50-500/0" (separators eaten into the digits)
      -> digits re-divided as DD.DD%
    - bare 3-digit options ("727") beside decimal siblings ("12.77") in a
      percent question -> X.YZ (decimal before the last two digits)
    """
    opts = [str(o or "") for o in options]
    stem_l = (stem or "").lower()
    pct_siblings = sum(1 for o in opts if re.search(r"\d[•.]\d+%?$", o.strip()))
    hyphen_pct = [bool(re.fullmatch(r"[\d\-/]+%", o.strip())) and ("-" in o or "/" in o) for o in opts]
    if sum(hyphen_pct) >= 2 and ("percent" in stem_l or "%" in " ".join(opts) or sum(hyphen_pct) >= 3):
        fixed = []
        for o in opts:
            t = o.strip()
            digits = re.sub(r"\D", "", t)
            if t.endswith("%") and ("-" in t or "/" in t) and len(digits) == 4:
                fixed.append(f"{digits[:2]}.{digits[2:]}%")
            elif re.fullmatch(r"[\d\-/]+", t) and "-" in t and "/" in t and len(digits) >= 4:
                # e.g. "50-500/0" -> first four digits are the value, rest is junk
                fixed.append(f"{digits[:2]}.{digits[2:4]}%")
            else:
                fixed.append(o)
        return fixed
    if "percent" in stem_l and pct_siblings >= 1:
        has_pct_sign = any(o.strip().endswith("%") for o in opts)
        fixed = []
        for o in opts:
            t = o.strip()
            if re.fullmatch(r"\d{3}", t):
                fixed.append(f"{t[0]}.{t[1:]}" + ("%" if has_pct_sign else ""))
            else:
                fixed.append(o)
        return fixed
    return opts


def _build_vocab(df: pd.DataFrame) -> Dict[str, int]:
    from collections import Counter

    counter: Counter = Counter()
    cols = [c for c in ("stem_en", "option_a", "option_b", "option_c", "option_d", "option_e") if c in df.columns]
    for c in cols:
        for text in df[c].fillna("").astype(str):
            for tok in re.findall(r"[A-Za-z]{3,}", text):
                counter[tok.lower()] += 1
    return {w: n for w, n in counter.items() if n >= 4}


def _fuzzy_fix_flagged_tokens(text: str, vocab: Dict[str, int]) -> str:
    """Replace likely-OCR-garbled tokens in one field using bank vocabulary.

    Only called for rows already flagged by artifact characters, so runtime
    stays negligible. A token is replaced only with a unique close match
    (difflib ratio >= 0.85); capitalization pattern is preserved.
    """
    import difflib

    vocab_words = list(vocab.keys())

    def _repl(m: re.Match) -> str:
        tok = m.group(0)
        low = tok.lower()
        if low in vocab or len(tok) < 4:
            return tok
        matches = difflib.get_close_matches(low, vocab_words, n=1, cutoff=0.85)
        if not matches:
            return tok
        best = matches[0]
        if tok.isupper():
            return best.upper()
        if tok[:1].isupper():
            return best.capitalize()
        return best

    return re.sub(r"[A-Za-z]{4,}", _repl, text)


def _sanitize_bank_text(df: pd.DataFrame) -> pd.DataFrame:
    """Apply display-text cleanup + repairs + explanation segmentation.

    Repairs (never deletions): artifact cleanup, question-level percent
    option fixes, vocabulary fuzzy-fixes on artifact-flagged rows, and
    explanation segmentation. Every row also gains `garble_score` and
    `garble_quarantined` (score >= 6 after repair) columns — flagged rows
    stay in the bank for manual review via the WP42 garble report.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    text_cols = [c for c in ("stem_en", "stem_hi", "option_a", "option_b", "option_c", "option_d", "option_e") if c in out.columns]
    opt_cols = [c for c in ("option_a", "option_b", "option_c", "option_d") if c in out.columns]

    # Pre-repair scores (for flagging which rows get fuzzy treatment)
    pre_scores = compute_garble_scores(out)

    for col in text_cols:
        out[col] = out[col].fillna("").astype(str).map(_clean_display_text)

    # Question-level percent-option repairs
    if opt_cols and "stem_en" in out.columns:
        for idx in out.index:
            fixed = _repair_percent_options(str(out.at[idx, "stem_en"]), [str(out.at[idx, c]) for c in opt_cols])
            for c, v in zip(opt_cols, fixed):
                out.at[idx, c] = v

    # Vocabulary fuzzy-fix, restricted to artifact-flagged rows (fast)
    flagged_idx = pre_scores[pre_scores >= 2.0].index
    if len(flagged_idx):
        vocab = _build_vocab(out)
        for idx in flagged_idx:
            for col in text_cols:
                if col == "stem_hi":
                    continue
                out.at[idx, col] = _fuzzy_fix_flagged_tokens(str(out.at[idx, col]), vocab)

    if "explanation_text" in out.columns:
        # IDF over explanation content words (for off-topic detection)
        import math as _math
        from collections import Counter

        _dfreq: Counter = Counter()
        for _ex in out["explanation_text"].fillna("").astype(str):
            for _w in _content_words(_ex):
                _dfreq[_w] += 1
        _ndocs = max(1, len(out))
        _idf = {w: _math.log(1.0 + _ndocs / (1.0 + c)) for w, c in _dfreq.items()}
        stems = out["stem_en"].fillna("").astype(str) if "stem_en" in out.columns else pd.Series([""] * len(out))
        _answers = []
        for _, _row in out.iterrows():
            _co = str(_row.get("correct_option") or "").strip().upper()
            _acol = f"option_{_co.lower()}" if _co in {"A", "B", "C", "D", "E"} else None
            _answers.append(str(_row.get(_acol) or "") if _acol and _acol in out.columns else "")
        _pre_segmentation = out["explanation_text"].fillna("").astype(str)
        out["explanation_text"] = [
            _extract_explanation_segment(st, ex, ans, idf_map=_idf)
            for st, ex, ans in zip(stems, _pre_segmentation, _answers)
        ]
        # WP43 structured explanations are already segmented Markdown; the
        # off-topic blanker must not eat them (UI renders the JSON, but the
        # text fallback/flags depend on explanation_text surviving load).
        if "explanation_structured_json" in out.columns:
            _has_structured = out["explanation_structured_json"].fillna("").astype(str).str.strip().ne("")
            out.loc[_has_structured, "explanation_text"] = _pre_segmentation[_has_structured]

    out["garble_score"] = compute_garble_scores(out).round(1)
    out["garble_quarantined"] = out["garble_score"] >= 6.0
    # WP43.1: strict deterministic hard-fail gate (duplicates, bleed,
    # orphaned match/statement stems, mangled codes, truncation). Rows
    # failing here stay in the bank for repair but never reach tests.
    try:
        from core.practice.garble_gate import evaluate_question

        hard_fail = out.apply(
            lambda r: bool(evaluate_question(r.to_dict()).hard_errors), axis=1
        )
        out["garble_hard_fail"] = hard_fail
        out["garble_quarantined"] = out["garble_quarantined"] | hard_fail
    except Exception:
        out["garble_hard_fail"] = False
    if "wp43_quarantined" in out.columns:
        out["garble_quarantined"] = out["garble_quarantined"] | (
            out["wp43_quarantined"].fillna(False).astype(bool)
        )
    return out


def _clean_leaked_option_from_stem(stem: str, option_a: str) -> str:
    """Strips duplicated trailing Option-A text leaked onto the end of a question stem."""
    s = re.sub(r"[ \t]{2,}", " ", (stem or "").strip())
    opt = re.sub(r"[ \t]{2,}", " ", (option_a or "").strip())
    if not s or len(opt) < 4:
        return s
    pattern = re.compile(r"(?:(?<=[?.:])|\s+)" + re.escape(opt) + r"\s*$")
    cleaned = pattern.sub("", s).strip()
    return re.sub(r"[ \t]{2,}", " ", cleaned)


_WP40_DEFAULTS: Tuple[Tuple[str, Any], ...] = (
    ("question_format", "SINGLE_FACT"),
    ("repeat_cluster_id", ""),
    ("repeat_cycle_count", 1),
    ("repeat_cycles", ""),
    ("ml_unit_prob", 0.0),
    ("wp40_verified_status", ""),
    ("booklet_refs", ""),
)


def _ensure_wp40_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure WP40 enriched columns exist with safe defaults on older parquet/CSV banks."""
    for col, default in _WP40_DEFAULTS:
        if col not in df.columns:
            df[col] = default
        elif isinstance(default, str):
            df[col] = df[col].fillna(default).astype(str)
        elif isinstance(default, int):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default).astype(int)
        elif isinstance(default, float):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default).astype(float)
    return df


def _load_booklet_citations(master_json_path: Optional[Path]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build WP22 unit_id and subtopic_id -> booklet citation lookups from master JSON."""
    unit_cites: Dict[str, str] = {}
    st_cites: Dict[str, str] = {}
    if master_json_path is not None and master_json_path.exists():
        master = json.loads(master_json_path.read_text(encoding="utf-8"))
        for b in master.get("unit_intelligence_briefs", []):
            refs = [r["citation"] for r in b.get("booklet_refs", []) if r.get("citation")]
            unit_cites[str(b["unit_id"])] = "; ".join(refs) if refs else "EXTERNAL_PREP"
        for s in master.get("subtopic_priority_matrix", []):
            c = _clean_text(s.get("booklet_citations", ""))
            st_cites[str(s["subtopic_id"])] = c if c else unit_cites.get(str(s["unit_id"]), "EXTERNAL_PREP")
    return unit_cites, st_cites


def _apply_classification_overrides(
    df: pd.DataFrame,
    classification_overrides: Optional[Dict[str, Dict[str, Any]]],
    master_json_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Validate and apply user taxonomy overrides, updating booklet_refs when unit_id changes."""
    if df.empty or not classification_overrides:
        return df

    from core.practice.taxonomy_ontology import validate_triple

    unit_cites, st_cites = _load_booklet_citations(master_json_path)
    has_master_cites = bool(unit_cites or st_cites)

    qids_series = df["question_id"].astype(str)
    for qid_key, ov in classification_overrides.items():
        if not isinstance(ov, dict):
            continue
        qid = str(ov.get("question_id") or qid_key).strip()
        sid = str(ov.get("subject_id") or "").strip()
        uid = str(ov.get("unit_id") or "").strip()
        stid = str(ov.get("subtopic_id") or "").strip()
        if not qid or not validate_triple(sid, uid, stid):
            continue
        idxs = df.index[qids_series == qid]
        for idx in idxs:
            old_uid = _clean_text(df.at[idx, "unit_id"])
            df.at[idx, "subject_id"] = sid
            df.at[idx, "unit_id"] = uid
            df.at[idx, "subtopic_id"] = stid
            if uid != old_uid and has_master_cites:
                df.at[idx, "booklet_refs"] = st_cites.get(stid) or unit_cites.get(uid) or "EXTERNAL_PREP"
    return df


def load_unified_question_bank(
    corpus_csv_path: Path,
    eduteria_parquet_path: Path,
    master_json_path: Optional[Path] = None,
    include_pre66: bool = True,
    watchlist_csv_path: Optional[Path] = None,
    curated_parquet_path: Optional[Path] = None,
    include_obsolete_ca: bool = False,
    classification_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """
    Returns a clean, deterministic DataFrame of active PYQs with valid answer keys
    (A/B/C/D/E), non-empty options, taxonomy IDs, EduTeria explanations, and WP22 booklet citations.
    If practice_bank_curated.parquet exists, loads the WP37 curated overlay automatically.
    """
    overlay_p = curated_parquet_path
    if overlay_p is None and corpus_csv_path is not None:
        candidate = corpus_csv_path.parent / "practice_bank_curated.parquet"
        if candidate.exists():
            overlay_p = candidate

    if overlay_p is not None and overlay_p.exists():
        from core.pyq_labels import apply_practice_labels

        cur_df = pd.read_parquet(overlay_p)
        cur_df = apply_practice_labels(cur_df, overlay_p.parents[2], *_load_booklet_citations(master_json_path))
        if not include_pre66 and "is_pre_66th" in cur_df.columns:
            cur_df = cur_df[~cur_df["is_pre_66th"].astype(bool)].copy()
        for col, default in [
            ("is_active_practice", True),
            ("is_72nd_ca_counterpart", False),
            ("replaced_question_id", ""),
            ("ca_source_url", ""),
            ("qa_patched", False),
            ("qa_disposition", "CLEAN"),
            ("verified_as_of", ""),
        ]:
            if col not in cur_df.columns:
                cur_df[col] = default
        if not include_obsolete_ca:
            cur_df = cur_df[cur_df["is_active_practice"].astype(bool)].copy()
        else:
            cur_df = cur_df[cur_df["qa_disposition"].astype(str) != "QUARANTINE"].copy()
        cur_df = _ensure_wp40_columns(cur_df)
        cur_df = _apply_classification_overrides(cur_df, classification_overrides, master_json_path)
        cur_df = _sanitize_bank_text(cur_df)
        return cur_df.reset_index(drop=True)
    df_cls = pd.read_csv(corpus_csv_path)
    active_cls = df_cls[~df_cls["is_deleted"].astype(bool)].copy()

    df_edu = pd.read_parquet(eduteria_parquet_path) if eduteria_parquet_path.exists() else pd.DataFrame()
    if not df_edu.empty and "is_deleted_by_bpsc" in df_edu.columns:
        df_edu = df_edu[~df_edu["is_deleted_by_bpsc"].astype(bool)].copy()

    # Build WP22 booklet citation lookup from master JSON
    unit_cites, st_cites = _load_booklet_citations(master_json_path)

    # Pre-index EduTeria 66th-71st rows by cycle for deterministic TF-IDF stem matching
    edu_by_cycle: Dict[str, pd.DataFrame] = {}
    edu_vecs_by_cycle: Dict[str, Any] = {}
    if not df_edu.empty:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        df_edu_post = df_edu[~df_edu["is_pre_66th"].astype(bool)].copy()
        for cyc, sub_e in df_edu_post.groupby("cycle_label"):
            sub_e = sub_e.reset_index(drop=True)
            stems = sub_e["stem_en"].fillna("").astype(str).tolist()
            if stems:
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
                mat = vec.fit_transform(stems)
                edu_by_cycle[str(cyc)] = sub_e
                edu_vecs_by_cycle[str(cyc)] = (vec, mat)

    rows: List[Dict[str, Any]] = []
    for _, r in active_cls.iterrows():
        cyc = _clean_text(r["exam_cycle"])
        qn = int(r["q_num"])
        stem_en = _clean_text(r.get("question_text", ""))
        stem_hi = _clean_text(r.get("raw_hi", ""))
        opt_a = _clean_text(r.get("option_a", ""))
        opt_b = _clean_text(r.get("option_b", ""))
        opt_c = _clean_text(r.get("option_c", ""))
        opt_d = _clean_text(r.get("option_d", ""))
        opt_e = _clean_text(r.get("option_e", "")) or "Skip / Unattempted (0 marks)"

        ans = _norm_answer(r.get("correct_answer", ""))
        expl = ""
        edu_sec = _clean_text(r.get("eduteria_chapter_tag", ""))

        # Match against EduTeria same-cycle stem for missing answers and/or explanations
        if cyc in edu_by_cycle and stem_en:
            vec, mat = edu_vecs_by_cycle[cyc]
            sims = cosine_similarity(vec.transform([stem_en]), mat)[0]
            best_i = int(np.argmax(sims))
            if float(sims[best_i]) >= 0.25:
                er = edu_by_cycle[cyc].iloc[best_i]
                edu_ans = _norm_answer(er.get("official_answer", ""))
                if not ans and edu_ans:
                    ans = edu_ans
                expl = _clean_text(er.get("explanation_text", ""))
                if not edu_sec:
                    edu_sec = _clean_text(er.get("eduteria_section", ""))
                # Fill missing options from EduTeria if corpus row had blank options
                if not opt_a:
                    opt_a = _clean_text(er.get("option_a", ""))
                if not opt_b:
                    opt_b = _clean_text(er.get("option_b", ""))
                if not opt_c:
                    opt_c = _clean_text(er.get("option_c", ""))
                if not opt_d:
                    opt_d = _clean_text(er.get("option_d", ""))

        if ans not in VALID_OPTIONS:
            continue
        if not stem_en or not any([opt_a, opt_b, opt_c, opt_d]):
            continue
        stem_en = _clean_leaked_option_from_stem(stem_en, opt_a)

        uid = _clean_text(r["unit_id"])
        stid = _clean_text(r["subtopic_id"])
        bk_ref = st_cites.get(stid) or unit_cites.get(uid) or "EXTERNAL_PREP"

        rows.append({
            "question_id": f"{cyc}_Q{qn}",
            "exam_cycle": cyc,
            "q_num": qn,
            "is_pre_66th": False,
            "subject_id": _clean_text(r["subject_id"]),
            "unit_id": uid,
            "subtopic_id": stid,
            "eduteria_section": edu_sec,
            "is_bihar_context": bool(r.get("is_bihar_context", False)),
            "stem_en": stem_en,
            "stem_hi": stem_hi,
            "option_a": opt_a,
            "option_b": opt_b,
            "option_c": opt_c,
            "option_d": opt_d,
            "option_e": opt_e,
            "correct_option": ans,
            "explanation_text": expl,
            "booklet_refs": bk_ref,
        })

    # Pre-66th EduTeria extra practice drills (47th-65th + CDPO)
    if include_pre66 and not df_edu.empty:
        pre_df = df_edu[df_edu["is_pre_66th"].astype(bool)].copy()
        for _, er in pre_df.iterrows():
            ans = _norm_answer(er.get("official_answer", ""))
            stem_en = _clean_text(er.get("stem_en", ""))
            opt_a = _clean_text(er.get("option_a", ""))
            opt_b = _clean_text(er.get("option_b", ""))
            opt_c = _clean_text(er.get("option_c", ""))
            opt_d = _clean_text(er.get("option_d", ""))
            opt_e = _clean_text(er.get("option_e", "")) or "Skip / Unattempted (0 marks)"
            if ans not in VALID_OPTIONS or not stem_en or not any([opt_a, opt_b, opt_c, opt_d]):
                continue
            stem_en = _clean_leaked_option_from_stem(stem_en, opt_a)
            sid = _clean_text(er.get("canonical_subject_hint", "")) or "GENERAL"
            sec = _clean_text(er.get("eduteria_section", ""))
            rows.append({
                "question_id": f"EDU_{_clean_text(er['eduteria_id'])}",
                "exam_cycle": _clean_text(er["cycle_label"]),
                "q_num": int(er.get("q_num", 0) or 0),
                "is_pre_66th": True,
                "subject_id": sid,
                "unit_id": "",
                "subtopic_id": "",
                "eduteria_section": sec,
                "is_bihar_context": "bihar" in sec.lower(),
                "stem_en": stem_en,
                "stem_hi": "",
                "option_a": opt_a,
                "option_b": opt_b,
                "option_c": opt_c,
                "option_d": opt_d,
                "option_e": opt_e,
                "correct_option": ans,
                "explanation_text": _clean_text(er.get("explanation_text", "")),
                "booklet_refs": "EDUTERIA_PRE66_DRILL",
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.drop_duplicates(subset=["question_id"]).reset_index(drop=True)
        # WP31.1.4: Tag high-frequency distractor watchlist items
        wl_q_keys = set()
        wl_entities: List[str] = []
        if watchlist_csv_path is not None and watchlist_csv_path.exists():
            dw_df = pd.read_csv(watchlist_csv_path)
            for _, wr in dw_df.iterrows():
                ec = _clean_text(wr.get("exam_cycle", ""))
                qn_w = wr.get("q_num")
                if ec and pd.notna(qn_w):
                    wl_q_keys.add((ec, int(qn_w)))
                ent = _clean_text(wr.get("entity", "")).lower()
                if len(ent) >= 4 and ent != "morethanon":
                    wl_entities.append(ent)
        wl_ent_set = sorted(set(wl_entities))
        wl_pat = re.compile(r"\b(?:" + "|".join(re.escape(e) for e in wl_ent_set[:150]) + r")\b", re.I) if wl_ent_set else None

        flags: List[bool] = []
        for _, qr in out.iterrows():
            hit = (str(qr["exam_cycle"]), int(qr["q_num"])) in wl_q_keys
            if not hit and wl_pat is not None:
                blob = f"{qr['stem_en']} {qr['option_a']} {qr['option_b']} {qr['option_c']} {qr['option_d']}"
                hit = bool(wl_pat.search(blob))
            flags.append(hit)
        out["is_distractor_watchlist"] = flags
        out["is_active_practice"] = True
        out["qa_disposition"] = "CLEAN"
        out["qa_patched"] = False
        out["is_72nd_ca_counterpart"] = False
        out["replaced_question_id"] = ""
        out["ca_source_url"] = ""
        out["verified_as_of"] = ""
    out = _ensure_wp40_columns(out)
    out = _apply_classification_overrides(out, classification_overrides, master_json_path)
    out = _sanitize_bank_text(out)
    return out


def load_bank_quality_summary(root_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Read outputs/wp40_verification_report.json if present; return None if absent."""
    base = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parents[2]
    report_path = base / "outputs" / "wp40_verification_report.json"
    if not report_path.exists():
        return None
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


_QB_PRACTICE_COLUMNS: Tuple[str, ...] = (
    "question_id",
    "exam_cycle",
    "q_num",
    "is_pre_66th",
    "subject_id",
    "unit_id",
    "subtopic_id",
    "stem_en",
    "stem_hi",
    "option_a",
    "option_b",
    "option_c",
    "option_d",
    "option_e",
    "correct_option",
    "explanation_text",
    "explanation_structured_json",
    "explanation_source",
    "verified_as_of",
    "booklet_refs",
    "difficulty",
    "is_bihar_relevant",
    "is_active_practice",
)

_STAGING_EXPL_COLUMNS: Tuple[str, ...] = (
    "question_id",
    "explanation_text",
    "explanation_structured_json",
    "explanation_source",
    "provider",
    "model",
    "verified_as_of",
    "status",
    "qa_disposition",
    "verified",
)


def _has_nonempty_structured_json(val: Any) -> bool:
    if isinstance(val, dict):
        return bool(str(val.get("core_answer") or "").strip()) or bool(val)
    s = _clean_text(val)
    if not s or s == "{}":
        return False
    try:
        parsed = json.loads(s)
        return isinstance(parsed, dict) and (bool(str(parsed.get("core_answer") or "").strip()) or bool(parsed))
    except Exception:
        return False


def _normalize_staging_source(raw_source: Any, provider: Any = "", model: Any = "") -> str:
    src = _clean_text(raw_source).lower()
    if src in {"staging_gemini", "staging_groq", "structured_wp43", "eduteria", "qb_inline"}:
        return src
    blob = f"{src} {_clean_text(provider)} {_clean_text(model)}".lower()
    if "groq" in blob:
        return "staging_groq"
    return "staging_gemini"


def _apply_staging_explanations(df: pd.DataFrame, root_dir: Optional[Path] = None) -> pd.DataFrame:
    """Overlay verified staging explanations (if present) without mutating source Parquets."""
    if df is None or df.empty or "question_id" not in df.columns:
        return df
    base = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parents[2]
    env_staging = os.environ.get("EXAMFORGE_EXPLANATIONS_STAGING_PATH", "").strip()
    staging_path = Path(env_staging) if env_staging else (base / "data" / "processed" / "question_explanations_staging.parquet")
    if not staging_path.is_file():
        return df
    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(staging_path)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in _STAGING_EXPL_COLUMNS if c in avail]
        if "question_id" not in cols:
            return df
        st_df = pf.read(columns=cols).to_pandas()
    except Exception:
        return df

    if st_df.empty:
        return df

    # Filter out rejected/unverified staging rows
    if "verified" in st_df.columns:
        st_df = st_df[st_df["verified"].fillna(True).astype(bool)]
    for col in ("status", "qa_disposition"):
        if col in st_df.columns:
            bad = {"REJECTED", "FAILED", "QUARANTINE", "ERROR", "INVALID"}
            st_df = st_df[~st_df[col].fillna("").astype(str).str.upper().isin(bad)]
    if st_df.empty:
        return df

    st_df = st_df.drop_duplicates(subset=["question_id"], keep="last")
    st_map = {str(r["question_id"]): r for _, r in st_df.iterrows()}

    out = df.copy()
    if "explanation_structured_json" not in out.columns:
        out["explanation_structured_json"] = ""
    if "explanation_source" not in out.columns:
        out["explanation_source"] = ""

    qids = out["question_id"].astype(str)
    matched = qids.isin(st_map)
    if not matched.any():
        return out

    for idx in out.index[matched]:
        qid = str(out.at[idx, "question_id"])
        sr = st_map[qid]
        st_text = _clean_text(sr.get("explanation_text", ""))
        st_struct = _clean_text(sr.get("explanation_structured_json", ""))
        if st_struct and not _has_nonempty_structured_json(out.at[idx, "explanation_structured_json"]):
            out.at[idx, "explanation_structured_json"] = st_struct
        if st_text and not _clean_text(out.at[idx, "explanation_text"] if "explanation_text" in out.columns else ""):
            out.at[idx, "explanation_text"] = st_text
        if st_text or st_struct:
            out.at[idx, "explanation_source"] = _normalize_staging_source(
                sr.get("explanation_source", ""),
                sr.get("provider", ""),
                sr.get("model", ""),
            )
            if "verified_as_of" in out.columns and _clean_text(sr.get("verified_as_of", "")):
                if not _clean_text(out.at[idx, "verified_as_of"]):
                    out.at[idx, "verified_as_of"] = _clean_text(sr.get("verified_as_of", ""))
    return out


def _annotate_explanation_metadata(df: pd.DataFrame, default_inline_source: str = "eduteria") -> pd.DataFrame:
    """Populate `explanation_source` and `has_verified_explanation` deterministically."""
    if df is None or df.empty:
        return df
    out = df.copy()
    if "explanation_text" not in out.columns:
        out["explanation_text"] = ""
    if "explanation_structured_json" not in out.columns:
        out["explanation_structured_json"] = ""
    if "explanation_source" not in out.columns:
        out["explanation_source"] = ""

    sources: List[str] = []
    verified_flags: List[bool] = []
    for _, row in out.iterrows():
        explicit_src = _clean_text(row.get("explanation_source", ""))
        has_struct = _has_nonempty_structured_json(row.get("explanation_structured_json"))
        has_text = bool(_clean_text(row.get("explanation_text", "")))
        if explicit_src in {"staging_gemini", "staging_groq", "structured_wp43", "eduteria", "qb_inline", "bihar_pdf", "qb_master", "pib"} and (has_struct or has_text):
            src = explicit_src
            has_ver = True
        elif has_struct:
            src = "structured_wp43"
            has_ver = True
        elif has_text:
            src = default_inline_source
            has_ver = True
        else:
            src = "none"
            has_ver = False
        sources.append(src)
        verified_flags.append(has_ver)

    out["explanation_source"] = sources
    out["has_verified_explanation"] = verified_flags
    return out


def load_question_bank(
    root_dir: Optional[Path] = None,
    include_pre66: bool = True,
    include_obsolete_ca: bool = False,
    classification_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Convenience loader for the unified/curated PYQ practice bank."""
    from core.practice.current_72 import additions
    base = root_dir or Path(__file__).resolve().parents[2]
    proc = base / "data" / "processed"
    wl_p = base / "outputs" / "72nd_distractor_watchlist.csv"
    if include_pre66 and not include_obsolete_ca:
        from core.practice.precompiled_bank import read_precompiled_bank

        prepared = read_precompiled_bank(base)
        if prepared is not None:
            prepared = _apply_classification_overrides(
                prepared, classification_overrides, proc / "72ND_BPSC_FORECAST_MASTER.json"
            )
            prepared = _apply_staging_explanations(prepared, base)
            return _annotate_explanation_metadata(additions(prepared), default_inline_source="eduteria")
    df = load_unified_question_bank(
        corpus_csv_path=proc / "bpsc_classified_corpus.csv",
        eduteria_parquet_path=proc / "eduteria_pyq_reference.parquet",
        master_json_path=proc / "72ND_BPSC_FORECAST_MASTER.json",
        include_pre66=include_pre66,
        watchlist_csv_path=wl_p if wl_p.exists() else None,
        curated_parquet_path=proc / "practice_bank_curated.parquet",
        include_obsolete_ca=include_obsolete_ca,
        classification_overrides=classification_overrides,
    )
    df = _apply_staging_explanations(df, base)
    return _annotate_explanation_metadata(additions(df), default_inline_source="eduteria")


@lru_cache(maxsize=1)
def qb_master():
    """Corrections keyed by source ID, independent of draw and answer order."""
    with gzip.open(Path(__file__).with_name("qb_master.json.gz"), "rt", encoding="utf8") as f:
        master = json.load(f)
    # The original edition is reproducible. Only separately sourced replacements
    # can release its held rows. Independent release_holds still apply.
    reviewed = json.loads(Path(__file__).with_name("qb_review.json").read_text(encoding="utf8"))
    if not reviewed.keys() <= set(master["held"]):
        raise ValueError("Unexpected question ID in QB review")
    for qid, replacement in reviewed.items():
        fields = dict(replacement)
        url = fields.pop("source")
        if not url.startswith("https://") or fields["correct_option"] not in list("ABCD"):
            raise ValueError(f"Incomplete QB review for {qid}")
        master["rows"][qid] = fields
    master["sources"] = {qid: row["source"] for qid, row in reviewed.items()}
    master["held"] = [qid for qid in master["held"] if qid not in reviewed]
    audited = json.loads(Path(__file__).with_name("qb_audited.json").read_text(encoding="utf8"))
    if not audited.keys() <= master["rows"].keys() - reviewed.keys():
        raise ValueError("Unexpected or overlapping audited QB IDs")
    for qid, entry in audited.items():
        fields = dict(entry)
        url = fields.pop("source")
        choices = [fields["option_" + key].strip() for key in "abcd"]
        if (not url.startswith("https://") or fields["correct_option"] not in list("ABCD")
                or not all(choices) or len(set(choices)) != 4
                or not fields["stem_en"].strip() or not fields["explanation_text"].strip()):
            raise ValueError(f"Incomplete QB audit for {qid}")
        master["rows"][qid].update(fields)
        master["sources"][qid] = url
    return master


def apply_qb_master(df):
    if df.empty:
        return df
    edits = qb_master()["rows"]
    selected = df.question_id.isin(edits)
    if not selected.any():
        return df
    patch = pd.DataFrame.from_dict(edits, orient="index")
    for field in patch:
        values = df.question_id.map(patch[field])
        df.loc[values.notna(), field] = values.dropna()
    df.loc[selected, "explanation_structured_json"] = ""
    df.loc[selected, "explanation_source"] = "qb_master"
    return df


def load_qb_practice_bank(root_dir: Optional[Path] = None) -> pd.DataFrame:
    """EduTeria QB practice bank (non-PYQ), kept separate from the PYQ bank so
    pacing/coverage/diagnostics denominators stay PYQ-only. Built by
    scripts/ingest_qb_practice_bank.py; empty frame if not ingested yet."""
    base = root_dir or Path(__file__).resolve().parents[2]
    path = base / "data" / "processed" / "qb_practice_bank.parquet"
    if not path.exists():
        return pd.DataFrame()
    import pyarrow.parquet as pq
    from core.practice.analytics import eligible_questions

    pf = pq.ParquetFile(path)
    avail = set(pf.schema_arrow.names)
    cols = [c for c in _QB_PRACTICE_COLUMNS if c in avail]
    df = pf.read(columns=cols).to_pandas() if cols else pf.read().to_pandas()
    df = eligible_questions(df).reset_index(drop=True)
    df = _apply_staging_explanations(df, base)
    df = apply_qb_master(df)
    return _annotate_explanation_metadata(df, default_inline_source="qb_inline")


def load_qb_facts(root_dir: Optional[Path] = None) -> pd.DataFrame:
    """Facts-to-remember reference list companion to the QB practice bank."""
    base = root_dir or Path(__file__).resolve().parents[2]
    path = base / "data" / "processed" / "qb_facts.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_practice_bundle(
    root_dir: Path,
    ledger_path: Optional[Path] = None,
    mock_logs_path: Optional[Path] = None,
    local_only: bool = False,
) -> Dict[str, Any]:
    """Headless-safe loader for the practice studio and dual-backend AttemptStore.

    ``ledger_path``/``mock_logs_path`` default to ``data/personal/``; preview
    mode passes an isolated path under ``scratch/preview/`` (``local_only``
    disables GitHub sync so a preview can never touch the real ledger).
    """
    from core.practice.attempt_store import AttemptStore

    proc = root_dir / "data" / "processed"
    corpus_p = proc / "bpsc_classified_corpus.csv"
    edu_p = proc / "eduteria_pyq_reference.parquet"
    master_p = proc / "72ND_BPSC_FORECAST_MASTER.json"
    wl_p = root_dir / "outputs" / "72nd_distractor_watchlist.csv"
    ledger_p = ledger_path or (root_dir / "data" / "personal" / "pyq_ledger.json")
    mock_logs_p = mock_logs_path or (root_dir / "data" / "personal" / "mock_logs.csv")

    if not corpus_p.exists():
        return {"ready": False, "bank_df": pd.DataFrame(), "sessions_df": pd.DataFrame(), "attempts_df": pd.DataFrame(), "vault_df": pd.DataFrame()}

    if local_only:
        store = AttemptStore(json_path=ledger_p, github_token="", github_repo="", database_url="")
    else:
        store = AttemptStore(json_path=ledger_p)
    overrides = store.get_classification_overrides()
    bank_df = load_unified_question_bank(
        corpus_p,
        edu_p,
        master_p,
        include_pre66=True,
        watchlist_csv_path=wl_p if wl_p.exists() else None,
        curated_parquet_path=proc / "practice_bank_curated.parquet",
        include_obsolete_ca=False,
        classification_overrides=overrides,
    )
    sessions_df = store.load_sessions_df()
    attempts_df = store.load_attempts_df()
    vault_df = store.load_vault_df()
    return {
        "ready": True,
        "bank_df": bank_df,
        "sessions_df": sessions_df,
        "attempts_df": attempts_df,
        "vault_df": vault_df,
        "store": store,
        "ledger_path": ledger_p,
        "mock_logs_path": mock_logs_p,
    }
