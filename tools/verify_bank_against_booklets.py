"""
tools/verify_bank_against_booklets.py
WP42 Booklet Verification (v2): individually verify EVERY bank question
against the official PYQ compilation PDF (Prelims revision booklets/
EduTeria BPSC PYQ (Prelims) English.pdf — reproduces official BPSC prelims
papers with answer keys and explanations).

Matching: word + char_wb TF-IDF combined cosine, soft cycle boost from the
compilation's per-page cycle footers, ambiguity margin detection.
Per-question verdicts: VERIFIED_CLEAN / STEM_FIXED / OPTIONS_FIXED /
KEY_FIXED / EXPLANATION_REPLACED / KEY_UNRESOLVED / AMBIGUOUS /
NO_BOOKLET_MATCH. Dry-run (default) writes the full report CSV;
--apply writes high-confidence corrections into the curated parquet
(backup .bak2 first). Nothing is deleted; unmatched/ambiguous rows are
listed for manual review, never silently changed.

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

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.practice.question_bank import garble_score_text  # noqa: E402

PARQUET = REPO_ROOT / "data" / "processed" / "practice_bank_curated.parquet"
PDF = REPO_ROOT / "Prelims revision booklets" / "EduTeria BPSC PYQ (Prelims) English.pdf"
REPORT = REPO_ROOT / "outputs" / "wp42_booklet_verification.csv"
MANUAL_QUEUE = REPO_ROOT / "outputs" / "wp42_booklet_manual_queue.csv"

CONFIDENT_SCORE = 0.55
CONFIDENT_MARGIN = 0.03


def _is_confident(best: float, second: float) -> bool:
    margin = best - second
    return (best >= CONFIDENT_SCORE and margin >= CONFIDENT_MARGIN) or (best >= 0.48 and margin >= 0.10)

_SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_ALIASES = {
    "usa": "united states",
    "united states of america": "united states",
    "america": "united states",
    "uae": "united arab emirates",
    "uk": "united kingdom",
    "u k": "united kingdom",
}
_HEADER_RE = re.compile(
    r"(?m)^\s*(\d{1,2}(?:st|nd|rd|th)(?:\s+(?:RE-EXAM|CANCELLED))?)\s+BPSC\s*$"
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _norm_key(s: str) -> str:
    t = str(s or "").translate(_SUBSCRIPT_DIGITS).lower()
    t = re.sub(r"[^a-z0-9.%]+", " ", t).strip()
    # 0/O OCR confusion in alphanumeric tokens (C02 <-> CO2): canonicalize
    # zeros to 'o' inside tokens that also contain a letter.
    toks = []
    for tok in t.split():
        if any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
            tok = tok.replace("0", "o")
        toks.append(tok)
    t = " ".join(toks)
    return _ALIASES.get(t, t)


def _norm_cycle(c: Any) -> str:
    s = re.sub(r"[^a-z0-9]", "", str(c or "").lower())
    s = s.replace("reexam", "reexam").replace("cancelled", "cancelled")
    return s


def _text_similarity(a: str, b: str) -> float:
    """Token-jaccard blended with char ratio; short/numeric strings exact-only."""
    import difflib

    na, nb = _norm_key(a), _norm_key(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if len(na) < 5 or len(nb) < 5:
        # Short strings: allow fuzzy only when first AND last chars align
        # (blocks prefix traps like CO vs CO2, allows Eypt/Egypt, soul/Soil)
        if len(na) >= 3 and len(nb) >= 3 and na[0] == nb[0] and na[-1] == nb[-1]:
            import difflib as _dl

            return _dl.SequenceMatcher(None, na, nb).ratio()
        return 0.0
    da = sum(ch.isdigit() for ch in na) / max(1, len(na))
    db = sum(ch.isdigit() for ch in nb) / max(1, len(nb))
    if da > 0.4 or db > 0.4:
        ta, tb = set(na.split()), set(nb.split())
        return len(ta & tb) / max(1, len(ta | tb))
    ta, tb = set(na.split()), set(nb.split())
    jacc = len(ta & tb) / max(1, len(ta | tb))
    char = difflib.SequenceMatcher(None, na, nb).ratio()
    return max(jacc, char)


def _value_match(a: str, b: str) -> bool:
    na, nb = _norm_key(a), _norm_key(b)
    if na and na == nb:
        return True
    da, db = re.sub(r"\D", "", str(a or "")), re.sub(r"\D", "", str(b or ""))
    if da and da == db and ("%" in str(a) or "%" in str(b)):
        return True
    # Long options: identical digit sequences are a strong value signal
    # (e.g. "77 in previous year to 63rd position" vs "77th to 63rd place")
    if len(da) >= 4 and da == db and max(len(str(a)), len(str(b))) >= 18:
        return True
    return False


def parse_booklet_blocks(pdf_path: Path) -> List[Dict[str, str]]:
    """Split compilation PDF into question blocks with page/cycle provenance."""
    import pymupdf

    doc = pymupdf.open(pdf_path)
    pages = [(i + 1, page.get_text()) for i, page in enumerate(doc)]

    # Page offsets in the joined text + per-page cycle headers (footers)
    joined_parts: List[str] = []
    page_offsets: List[Tuple[int, int, int]] = []  # (page_no, start, end)
    headers: List[Tuple[int, int, str]] = []  # (offset, page_no, cycle_raw)
    offset = 0
    for pno, text in pages:
        page_start = offset
        joined_parts.append(text)
        for hm in _HEADER_RE.finditer(text):
            headers.append((page_start + hm.start(), pno, hm.group(1).strip()))
        offset += len(text) + 1
        page_offsets.append((pno, page_start, offset))

    full = "\n".join(joined_parts)

    def cycle_for_offset(off: int, page_no: int) -> str:
        same_page = [c for (o, p, c) in headers if p == page_no]
        if len(same_page) == 1:
            return same_page[0]
        prior = [c for (o, p, c) in headers if o <= off]
        return prior[-1] if prior else ""

    def page_for_offset(off: int) -> int:
        for pno, s, e in page_offsets:
            if s <= off < e:
                return pno
        return 0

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
        expl_raw = re.sub(r"CLICK HERE.*?JOIN\s*@?\w+", "", expl_raw, flags=re.IGNORECASE)
        expl_raw = re.sub(r"@Apnapdfs", "", expl_raw, flags=re.IGNORECASE)
        expl = expl_raw[:1800].strip()

        pno = page_for_offset(start)
        blocks.append({
            "stem": stem,
            "options": opts,
            "answer_letter": (m_ans.group(1) or "").strip().upper(),
            "answer_text": re.split(
                r"\s+(?:CLICK HERE|Join @|Join\s|@Apnapdfs|\d{2}(?:st|nd|rd|th)\s+(?:RE-EXAM\s+|CANCELLED\s+)?BPSC)\b",
                _norm_text(m_ans.group(2) or ""),
            )[0][:160],
            "explanation": expl,
            "page": str(pno),
            "number": m_num.group(1) if m_num else "",
            "cycle": cycle_for_offset(start, pno),
        })
    return blocks


def _match(bank: pd.DataFrame, blocks: List[Dict[str, str]]):
    """Combined word+char TF-IDF matching with soft cycle boost.

    Returns per-bank-row (best_idx, best_score, second_score).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    bank_stems = bank["stem_en"].fillna("").astype(str).tolist()
    block_stems = [b["stem"] for b in blocks]
    nb = len(bank_stems)

    wvec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
    wmat = wvec.fit_transform(bank_stems + block_stems)
    wsim = cosine_similarity(wmat[:nb], wmat[nb:])

    cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    cmat = cvec.fit_transform(bank_stems + block_stems)
    csim = cosine_similarity(cmat[:nb], cmat[nb:])

    combined = 0.5 * wsim + 0.5 * csim

    bank_cycles = [_norm_cycle(c) for c in bank["exam_cycle"].fillna("").astype(str)] if "exam_cycle" in bank.columns else [""] * nb
    block_cycles = [_norm_cycle(b.get("cycle", "")) for b in blocks]
    for i in range(nb):
        bc = bank_cycles[i]
        if not bc:
            continue
        for j, kc in enumerate(block_cycles):
            if not kc:
                continue
            if kc == bc:
                combined[i, j] = min(1.0, combined[i, j] + 0.05)
            elif kc[:2] == bc[:2] and kc[-6:] != bc[-6:]:
                combined[i, j] = max(0.0, combined[i, j] - 0.05)

    results = []
    for i in range(nb):
        row = combined[i]
        if row.size == 0:
            results.append((-1, -1, 0.0, 0.0))
            continue
        j = int(row.argmax())
        best = float(row[j])
        if row.size > 1:
            j2 = int(np.argpartition(row, -2)[-2])
            second = float(row[j2])
        else:
            j2, second = -1, 0.0
        results.append((j, j2, best, second))
    return results


def _suggest_key(bank_opts: Dict[str, str], off_text: str) -> str:
    if not off_text:
        return ""
    for L in "ABCDE":
        if _value_match(bank_opts.get(L, ""), off_text) or _norm_key(bank_opts.get(L, "")) == _norm_key(off_text):
            return L
    best_j, best_l = 0.0, ""
    for L in "ABCDE":
        if not str(bank_opts.get(L, "")).strip():
            continue
        j = _text_similarity(bank_opts.get(L, ""), off_text)
        if j > best_j:
            best_j, best_l = j, L
    return best_l if best_j >= 0.6 else ""


def verify(bank: pd.DataFrame, blocks: List[Dict[str, str]]) -> pd.DataFrame:
    matches = _match(bank, blocks)
    rows = []
    for i, (_, r) in enumerate(bank.iterrows()):
        j, j2, best, second = matches[i]
        rec: Dict[str, object] = {
            "question_id": str(r.get("question_id")),
            "exam_cycle": str(r.get("exam_cycle") or ""),
            "match_score": round(best, 3),
            "second_score": round(second, 3),
            "margin": round(best - second, 3),
            "bank_key": str(r.get("correct_option") or ""),
        }
        if j < 0 or best < 0.48:
            rec["verdict"] = "NO_BOOKLET_MATCH"
            rows.append(rec)
            continue
        if not _is_confident(best, second):
            # Consensus check: do the top-2 booklet blocks agree on the answer?
            bank_opts_c = {L: str(r.get(f"option_{L.lower()}") or "") for L in "ABCDE"}
            sugg = []
            for jj in (j, j2):
                if jj is not None and jj >= 0:
                    b2 = blocks[jj]
                    ot = b2["options"].get(b2["answer_letter"], "") if b2["answer_letter"] in "ABCDE" else b2["answer_text"]
                    sugg.append(_suggest_key(bank_opts_c, ot))
            if len(sugg) == 2 and sugg[0] and sugg[0] == sugg[1]:
                rec["verdict"] = "MATCHED"
                rec["consensus"] = True
                # fall through to matched handling below with sugg[0]
                blk_c = blocks[j]
                rec.update({
                    "booklet_page": blk_c.get("page", ""),
                    "booklet_cycle": blk_c.get("cycle", ""),
                    "booklet_number": blk_c.get("number", ""),
                    "official_answer_text": (blk_c["options"].get(blk_c["answer_letter"], "") if blk_c["answer_letter"] in "ABCDE" else blk_c["answer_text"])[:140],
                    "official_key_letter_in_booklet": blk_c["answer_letter"],
                    "key_suggested": sugg[0],
                    "key_match": bool(sugg[0] == rec["bank_key"]),
                    "stem_garble_bank": garble_score_text(str(r.get("stem_en") or "")),
                    "stem_garble_booklet": garble_score_text(blk_c["stem"]),
                    "booklet_stem": blk_c["stem"][:200],
                    "options_booklet": " | ".join(blk_c["options"].get(L, "") for L in "ABCD")[:320],
                    "explanation_booklet_len": len(blk_c["explanation"]),
                })
                rows.append(rec)
                continue
            rec["verdict"] = "AMBIGUOUS"
            rec["candidate_block_page"] = blocks[j].get("page", "")
            rec["candidate_stem"] = blocks[j]["stem"][:160]
            rows.append(rec)
            continue
        blk = blocks[j]
        off_letter = blk["answer_letter"]
        off_text = blk["options"].get(off_letter, "") if off_letter in "ABCDE" else blk["answer_text"]
        bank_opts = {L: str(r.get(f"option_{L.lower()}") or "") for L in "ABCDE"}
        suggested = _suggest_key(bank_opts, off_text)
        rec.update({
            "verdict": "KEY_UNRESOLVED" if not suggested else "MATCHED",
            "booklet_page": blk.get("page", ""),
            "booklet_cycle": blk.get("cycle", ""),
            "booklet_number": blk.get("number", ""),
            "official_answer_text": off_text[:140],
            "official_key_letter_in_booklet": off_letter,
            "key_suggested": suggested,
            "key_match": bool(suggested and suggested == rec["bank_key"]),
            "stem_garble_bank": garble_score_text(str(r.get("stem_en") or "")),
            "stem_garble_booklet": garble_score_text(blk["stem"]),
            "booklet_stem": blk["stem"][:200],
            "options_booklet": " | ".join(blk["options"].get(L, "") for L in "ABCD")[:320],
            "explanation_booklet_len": len(blk["explanation"]),
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def apply_corrections(bank_in: pd.DataFrame, blocks: List[Dict[str, str]], report: pd.DataFrame):
    """Apply high-confidence corrections; returns (corrected_frame, n_changed, verdict_counts)."""
    bank = bank_in.copy()
    bank["question_id"] = bank["question_id"].astype(str)
    matches = _match(bank, blocks)
    report_by_qid = {str(r["question_id"]): r for _, r in report.iterrows()} if not report.empty else {}
    verdicts: Dict[str, int] = {}
    changed = 0
    for i, idx in enumerate(bank.index):
        qid = str(bank.at[idx, "question_id"])
        rep = report_by_qid.get(qid)
        if rep is None or str(rep.get("verdict")) != "MATCHED":
            if rep is not None:
                v = str(rep.get("verdict") or "NO_BOOKLET_MATCH")
                verdicts[v] = verdicts.get(v, 0) + 1
            continue
        j, j2, best, second = matches[i]
        if j < 0 or not (_is_confident(best, second) or bool(rep.get("consensus"))):
            continue
        blk = blocks[j]
        row_changed = False
        flags = []

        bank_stem = str(bank.at[idx, "stem_en"] or "")
        if blk["stem"] and garble_score_text(blk["stem"]) <= garble_score_text(bank_stem):
            if _norm_text(blk["stem"]) != _norm_text(bank_stem):
                bank.at[idx, "stem_en"] = blk["stem"]
                row_changed = True
                flags.append("STEM_FIXED")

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
                flags.append("OPTIONS_FIXED")

        suggested = str(rep.get("key_suggested") or "")
        key_now = str(bank.at[idx, "correct_option"] or "") if "correct_option" in bank.columns else ""
        # Re-derive suggestion against CURRENT (post-replacement) options
        off_letter = blk["answer_letter"]
        off_text = blk["options"].get(off_letter, "") if off_letter in "ABCDE" else blk["answer_text"]
        cur_opts = {L: str(bank.at[idx, f"option_{L.lower()}"] or "") for L in "ABCDE"}
        suggested_now = _suggest_key(cur_opts, off_text) or suggested
        if suggested_now and suggested_now in list("ABCDE") and key_now != suggested_now and "correct_option" in bank.columns:
            bank.at[idx, "correct_option"] = suggested_now
            row_changed = True
            flags.append("KEY_FIXED")

        expl = blk["explanation"].strip()
        expl = re.sub(r"^\(?[A-E]\)?\s*", "", expl).strip()
        if expl and len(expl) >= 40 and "explanation_text" in bank.columns:
            if _norm_text(expl) != _norm_text(str(bank.at[idx, "explanation_text"] or "")):
                bank.at[idx, "explanation_text"] = expl[:1800]
                row_changed = True
                flags.append("EXPLANATION_REPLACED")

        if row_changed:
            if "qa_patched" in bank.columns:
                bank.at[idx, "qa_patched"] = True
            changed += 1
            verdicts["CORRECTED:" + "+".join(sorted(set(flags)))] = verdicts.get("CORRECTED:" + "+".join(sorted(set(flags))), 0) + 1
        else:
            verdicts["VERIFIED_CLEAN"] = verdicts.get("VERIFIED_CLEAN", 0) + 1
    return bank, changed, verdicts


def main() -> int:
    parser = argparse.ArgumentParser(description="Individually verify every bank question against booklet compilation")
    parser.add_argument("--apply", action="store_true", help="Write high-confidence corrections into the curated parquet")
    args = parser.parse_args()

    if not PARQUET.exists() or not PDF.exists():
        print(f"ERROR: missing parquet={PARQUET.exists()} pdf={PDF.exists()}")
        return 1

    bank = pd.read_parquet(PARQUET)
    print(f"Parsing booklet blocks from {PDF.name} ...")
    blocks = parse_booklet_blocks(PDF)
    print(f"Booklet blocks parsed: {len(blocks)}")

    report = verify(bank, blocks)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT, index=False)

    queue_mask = report["verdict"].isin(["AMBIGUOUS", "NO_BOOKLET_MATCH", "KEY_UNRESOLVED"]) if not report.empty else pd.Series(dtype=bool)
    queue = report[queue_mask] if not report.empty else report
    queue.to_csv(MANUAL_QUEUE, index=False)

    vc = report["verdict"].value_counts().to_dict() if not report.empty else {}
    print(f"Bank rows: {len(bank)} | verdicts: {vc}")
    print(f"Full report: {REPORT}")
    print(f"Manual-review queue: {MANUAL_QUEUE} ({len(queue)} rows)")

    if args.apply:
        backup = PARQUET.with_suffix(".parquet.bak2")
        bank.to_parquet(backup, index=False)
        print(f"Backup: {backup}")
        corrected, changed, verdicts = apply_corrections(bank, blocks, report)
        corrected.to_parquet(PARQUET, index=False)
        print(f"Applied corrections to {changed} row(s)")
        print(f"Outcome verdicts: {verdicts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
