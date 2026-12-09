"""
tools/verify_bank_against_booklets.py
WP42 Booklet Verification: verify the practice bank against the official
PYQ compilation PDF (Prelims revision booklets/EduTeria BPSC PYQ (Prelims)
English.pdf — reproduces official BPSC prelims papers with answer keys).

For every bank question, TF-IDF-match the closest booklet question and
compare stem / options / answer key (by VALUE, not letter — booklet sets
permute options) / explanation segment. Dry-run (default) writes a report
CSV; --apply writes high-confidence corrections into
practice_bank_curated.parquet (backup .bak first). Nothing is deleted;
rows without a confident match are reported and left untouched.

Usage:
  python tools/verify_bank_against_booklets.py            # report only
  python tools/verify_bank_against_booklets.py --apply    # apply corrections
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.practice.question_bank import garble_score_text  # noqa: E402

PARQUET = REPO_ROOT / "data" / "processed" / "practice_bank_curated.parquet"
PDF = REPO_ROOT / "Prelims revision booklets" / "EduTeria BPSC PYQ (Prelims) English.pdf"
REPORT = REPO_ROOT / "outputs" / "wp42_booklet_verification.csv"

MATCH_THRESHOLD = 0.82


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


_SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_ALIASES = {
    "usa": "united states",
    "united states of america": "united states",
    "america": "united states",
    "uae": "united arab emirates",
    "uk": "united kingdom",
    "u k": "united kingdom",
}


def _norm_key(s: str) -> str:
    t = str(s or "").translate(_SUBSCRIPT_DIGITS).lower()
    t = re.sub(r"[^a-z0-9.%]+", " ", t).strip()
    return _ALIASES.get(t, t)


def _text_similarity(a: str, b: str) -> float:
    """Token-jaccard blended with char-level ratio (handles OCR-garbled options).

    Guards: short strings (<5 chars, e.g. chemical formulas CO vs CO2) and
    digit-heavy strings only match exactly/by digit sequence — char fuzzy
    matching on those is treacherous (prefix similarity).
    """
    import difflib

    na, nb = _norm_key(a), _norm_key(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if len(na) < 5 or len(nb) < 5:
        return 0.0
    da = sum(ch.isdigit() for ch in na) / max(1, len(na))
    db = sum(ch.isdigit() for ch in nb) / max(1, len(nb))
    if da > 0.4 or db > 0.4:
        # Numeric options: token jaccard only (exact numeric tokens)
        ta, tb = set(na.split()), set(nb.split())
        return len(ta & tb) / max(1, len(ta | tb))
    ta, tb = set(na.split()), set(nb.split())
    jacc = len(ta & tb) / max(1, len(ta | tb))
    char = difflib.SequenceMatcher(None, na, nb).ratio()
    return max(jacc, char)


def parse_booklet_blocks(pdf_path: Path) -> List[Dict[str, str]]:
    """Split the compilation PDF text into question blocks with options/answers."""
    import pymupdf

    doc = pymupdf.open(pdf_path)
    full = "\n".join(page.get_text() for page in doc)

    # Split on numbered-question starts at line beginnings.
    starts = [m.start() for m in re.finditer(r"(?m)^\s*\d{1,3}\.\s+(?=[A-Z(])", full)]
    blocks: List[Dict[str, str]] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(full)
        chunk = full[start:end]
        if "(A)" not in chunk or "Answer" not in chunk:
            continue
        m_ans = re.search(r"Answer\s*[-–—]\s*(?:\(\s*([A-E*])\s*\)\s*)?(.*)", chunk, flags=re.DOTALL)
        if not m_ans:
            continue
        stem_part = chunk[: chunk.find("(A)")]
        m_num = re.match(r"\s*(\d{1,3})\.\s+", stem_part)
        stem = _norm_text(stem_part[m_num.end():] if m_num else stem_part)
        # Drop trailing statement numbering artifacts at stem tail
        stem = re.sub(r"\s*\((?:A|B|C|D|E)\)\s*$", "", stem).strip()

        seg = chunk[chunk.find("(A)"): m_ans.start()]
        opts: Dict[str, str] = {}
        opt_matches = list(re.finditer(r"\(([A-E])\)\s*", seg))
        for j, om in enumerate(opt_matches):
            o_start = om.end()
            o_end = opt_matches[j + 1].start() if j + 1 < len(opt_matches) else len(seg)
            opts[om.group(1)] = _norm_text(seg[o_start:o_end])
        if not any(opts.values()):
            continue

        expl_raw = _norm_text(m_ans.group(2) or "")
        # Strip publisher watermark lines from the compilation PDF
        expl_raw = re.sub(r"CLICK HERE.*?JOIN\s*@?\w+", "", expl_raw, flags=re.IGNORECASE)
        expl_raw = re.sub(r"@Apnapdfs", "", expl_raw, flags=re.IGNORECASE)
        # Explanation follows the answer text; keep up to ~1500 chars, cut at
        # a following numbered-question remnant if present.
        expl = expl_raw[:1800].strip()

        blocks.append({
            "stem": stem,
            "options": opts,
            "answer_letter": (m_ans.group(1) or "").strip().upper(),
            "answer_text": _norm_text(m_ans.group(2) or "")[:160],
            "explanation": expl,
        })
    return blocks


def _value_match(a: str, b: str) -> bool:
    """True when two option texts denote the same value (numeric-aware)."""
    na, nb = _norm_key(a), _norm_key(b)
    if na and na == nb:
        return True
    da, db = re.sub(r"\D", "", na), re.sub(r"\D", "", nb)
    if da and da == db and ("%" in str(a) or "%" in str(b)):
        return True
    return False


def verify(bank: pd.DataFrame, blocks: List[Dict[str, str]]) -> pd.DataFrame:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    bank_stems = bank["stem_en"].fillna("").astype(str).tolist()
    block_stems = [b["stem"] for b in blocks]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
    mat = vec.fit_transform(bank_stems + block_stems)
    sims = cosine_similarity(mat[: len(bank_stems)], mat[len(bank_stems):])

    rows = []
    for i, (_, r) in enumerate(bank.iterrows()):
        j = int(sims[i].argmax()) if sims.shape[1] else -1
        score = float(sims[i, j]) if j >= 0 else 0.0
        rec: Dict[str, object] = {
            "question_id": str(r.get("question_id")),
            "match_score": round(score, 3),
            "matched": score >= MATCH_THRESHOLD,
        }
        if rec["matched"]:
            blk = blocks[j]
            rec["booklet_stem"] = blk["stem"][:200]
            # Key comparison by value
            off_letter = blk["answer_letter"]
            off_text = blk["options"].get(off_letter, "") if off_letter in "ABCDE" else ""
            if not off_text:
                off_text = blk["answer_text"]
            bank_opts = {L: str(r.get(f"option_{L.lower()}") or "") for L in "ABCDE"}
            matched_letter = ""
            for L in "ABCDE":
                if _value_match(bank_opts.get(L, ""), off_text) or _norm_key(bank_opts.get(L, "")) == _norm_key(off_text):
                    matched_letter = L
                    break
            if not matched_letter and off_text:
                _best_j, _best_l = 0.0, ""
                for L in "ABCDE":
                    if not str(bank_opts.get(L, "")).strip():
                        continue
                    _j = _text_similarity(bank_opts.get(L, ""), off_text)
                    if _j > _best_j:
                        _best_j, _best_l = _j, L
                if _best_j >= 0.6:
                    matched_letter = _best_l
            rec["official_answer_text"] = off_text[:120]
            rec["official_key_letter_in_booklet"] = off_letter
            rec["bank_key"] = str(r.get("correct_option") or "")
            rec["key_match"] = bool(matched_letter and matched_letter == rec["bank_key"])
            rec["key_suggested"] = matched_letter
            rec["stem_garble_bank"] = garble_score_text(str(r.get("stem_en") or ""))
            rec["stem_garble_booklet"] = garble_score_text(blk["stem"])
            rec["options_booklet"] = " | ".join(blk["options"].get(L, "") for L in "ABCD")[:300]
            rec["explanation_booklet_len"] = len(blk["explanation"])
        rows.append(rec)
    return pd.DataFrame(rows)


def apply_corrections(bank_in: pd.DataFrame, blocks: List[Dict[str, str]], report: pd.DataFrame):
    """Apply high-confidence corrections; returns (corrected_frame, n_changed)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    bank = bank_in.copy()
    bank_stems = bank["stem_en"].fillna("").astype(str).tolist()
    block_stems = [b["stem"] for b in blocks]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
    mat = vec.fit_transform(bank_stems + block_stems)
    sims = cosine_similarity(mat[: len(bank_stems)], mat[len(bank_stems):])

    report_by_qid = {str(r["question_id"]): r for _, r in report.iterrows()} if not report.empty else {}
    changed = 0
    bank["question_id"] = bank["question_id"].astype(str)
    for i, idx in enumerate(bank.index):
        qid = str(bank.at[idx, "question_id"])
        rep = report_by_qid.get(qid)
        if rep is None or not bool(rep.get("matched")):
            continue
        j = int(sims[i].argmax()) if sims.shape[1] else -1
        if j < 0 or float(sims[i, j]) < MATCH_THRESHOLD:
            continue
        blk = blocks[j]
        row_changed = False

        # Stem: adopt booklet version when it is cleaner (or bank is garbled)
        bank_stem = str(bank.at[idx, "stem_en"] or "")
        if blk["stem"] and garble_score_text(blk["stem"]) <= garble_score_text(bank_stem):
            if _norm_text(blk["stem"]) != _norm_text(bank_stem):
                bank.at[idx, "stem_en"] = blk["stem"]
                row_changed = True

        # Options A-D: replace with booklet text matched by similarity/value
        for L in "ABCD":
            col = f"option_{L.lower()}"
            if col not in bank.columns:
                continue
            cur = str(bank.at[idx, col] or "")
            best_text, best_sim = "", 0.0
            for off_text in blk["options"].values():
                if _value_match(cur, off_text):
                    best_text, best_sim = off_text, 1.0
                    break
                sim = _text_similarity(cur, off_text)
                if sim > best_sim:
                    best_text, best_sim = off_text, sim
            if best_text and best_sim >= 0.5 and _norm_text(best_text) != _norm_text(cur):
                bank.at[idx, col] = best_text
                row_changed = True

        # Answer key: by value against final options
        off_letter = blk["answer_letter"]
        off_text = blk["options"].get(off_letter, "") if off_letter in "ABCDE" else blk["answer_text"]
        suggested = str(rep.get("key_suggested") or "")
        if suggested and suggested in "ABCDE" and "correct_option" in bank.columns:
            if str(bank.at[idx, "correct_option"] or "") != suggested:
                bank.at[idx, "correct_option"] = suggested
                row_changed = True

        # Explanation: booklet segment is relevant by construction
        expl = blk["explanation"].strip()
        # Strip a leading repeat of the answer option text if present
        expl = re.sub(r"^\(?[A-E]\)?\s*", "", expl).strip()
        if expl and len(expl) >= 40 and "explanation_text" in bank.columns:
            if _norm_text(expl) != _norm_text(str(bank.at[idx, "explanation_text"] or "")):
                bank.at[idx, "explanation_text"] = expl[:1800]
                row_changed = True

        if row_changed:
            if "qa_patched" in bank.columns:
                bank.at[idx, "qa_patched"] = True
            changed += 1
    return bank, changed


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify bank against official booklet compilation PDF")
    parser.add_argument("--apply", action="store_true", help="Write high-confidence corrections into the curated parquet")
    args = parser.parse_args()

    if not PARQUET.exists():
        print(f"ERROR: bank parquet not found at {PARQUET}")
        return 1
    if not PDF.exists():
        print(f"ERROR: booklet PDF not found at {PDF}")
        return 1

    bank = pd.read_parquet(PARQUET)
    print(f"Parsing booklet blocks from {PDF.name} ...")
    blocks = parse_booklet_blocks(PDF)
    print(f"Booklet question blocks parsed: {len(blocks)}")

    report = verify(bank, blocks)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT, index=False)
    matched = report[report["matched"] == True] if not report.empty else report  # noqa: E712
    n_key_mismatch = int(((matched.get("key_match") == False)).sum()) if not matched.empty else 0
    print(f"Bank rows: {len(bank)} | matched>={MATCH_THRESHOLD}: {len(matched)} | key mismatches: {n_key_mismatch}")
    print(f"Report: {REPORT}")
    if not matched.empty and "key_match" in matched.columns:
        bad = matched[matched["key_match"] == False]
        for _, r in bad.head(20).iterrows():
            print(f"  KEY MISMATCH {r['question_id']}: bank={r.get('bank_key')} suggested={r.get('key_suggested')} official='{str(r.get('official_answer_text'))[:60]}'")

    if args.apply:
        backup = PARQUET.with_suffix(".parquet.bak2")
        bank.to_parquet(backup, index=False)
        print(f"Backup: {backup}")
        corrected, changed = apply_corrections(bank, blocks, report)
        corrected.to_parquet(PARQUET, index=False)
        print(f"Applied corrections to {changed} row(s) in {PARQUET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
