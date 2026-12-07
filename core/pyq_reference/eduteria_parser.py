"""
core/pyq_reference/eduteria_parser.py
WP24.1: EduTeria Stream-C Parser & OCR Cross-Check.

Strictly isolated from Stream A (booklet_index.parquet) and Master Forecaster counts.
Extracts:
  - 71st Sequential Paper (printed pp. 1-34, PDF pp. 15-48)
  - Subject-Partitioned Archive (printed pp. 35-530, PDF pp. 49-544)
Persists to data/processed/eduteria_pyq_reference.parquet.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pymupdf
import yaml

from core.ingestion.layout_extractor import column_boxes
from core.ingestion.schemas import EDUTERIA_PYQ_CONTRACT
from core.ingestion.text_hygiene import normalize_english_text


EDUTERIA_PDF_NAME = "EduTeria BPSC PYQ (Prelims) English.pdf"

EDUTERIA_WATERMARK_RE = re.compile(
    r"(?:CLICK\s+HERE\s*[-–]?\s*JOIN\s*@APNAPDFS|Join\s*@Apnapdfs|@APNAPDFS|एक\s+पेड़\s+EDU\s+TERIA\s+के\s+नाम)",
    re.I,
)

# Printed page ranges from EduTeria TOC (p.5): printed_page = pdf_page_1 - 14
EDUTERIA_SECTIONS: List[Tuple[int, int, str, str]] = [
    (1, 34, "71ST_SEQUENTIAL", "MIXED"),
    (35, 55, "ANCIENT_HISTORY", "HISTORY"),
    (56, 69, "MEDIEVAL_HISTORY", "HISTORY"),
    (70, 130, "MODERN_HISTORY", "HISTORY"),
    (131, 191, "BIHAR_SPECIAL", "BIHAR_SPECIAL"),
    (192, 229, "POLITY", "POLITY"),
    (230, 256, "INDIAN_GEOGRAPHY", "GEOGRAPHY"),
    (257, 275, "WORLD_GEOGRAPHY", "GEOGRAPHY"),
    (276, 314, "ECONOMY", "ECONOMY"),
    (315, 337, "PHYSICS", "SCIENCE"),
    (338, 360, "CHEMISTRY", "SCIENCE"),
    (361, 388, "BIOLOGY_ENV", "SCIENCE"),
    (389, 498, "CURRENT_AFFAIRS", "CURRENT_AFFAIRS"),
    (499, 530, "MATHS_MENTAL_ABILITY", "MENTAL_ABILITY"),
]

PRE_66TH_CYCLES = {
    "65th", "64th", "63rd", "60-62nd", "56-59th", "53-55th", "48-52nd", "47th",
    "CDPO_2022", "CDPO_2018", "CDPO_2005",
}

CYCLE_HEADER_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b71st\b.*BPSC", re.I), "71st"),
    (re.compile(r"\b70th\s+RE[\-\s]*EXAM\b", re.I), "70th_reexam"),
    (re.compile(r"\b70th\s+BPSC\b", re.I), "70th"),
    (re.compile(r"\b69th\s+BPSC\b", re.I), "69th"),
    (re.compile(r"\b68th\s+BPSC\b", re.I), "68th"),
    (re.compile(r"\b67th\s+RE[\-\s]*EXAM\b", re.I), "67th_reexam"),
    (re.compile(r"\b67th\s+CANCELLED\b", re.I), "67th_cancelled"),
    (re.compile(r"\b66th\s+RE[\-\s]*EXAM\b", re.I), "66th_reexam"),
    (re.compile(r"\b66th\s+BPSC\b", re.I), "66th"),
    (re.compile(r"\b65th\s+BPSC\b", re.I), "65th"),
    (re.compile(r"\b64th\s+BPSC\b", re.I), "64th"),
    (re.compile(r"\b63rd\s+BPSC\b", re.I), "63rd"),
    (re.compile(r"\b60(?:th)?\s*[-–to]+\s*62nd\s+BPSC\b", re.I), "60-62nd"),
    (re.compile(r"\b56(?:th)?\s*[-–to]+\s*59th\s+BPSC\b", re.I), "56-59th"),
    (re.compile(r"\b53(?:rd)?\s*[-–to]+\s*55th\s+BPSC\b", re.I), "53-55th"),
    (re.compile(r"\b48(?:th)?\s*[-–to]+\s*52nd\s+BPSC\b", re.I), "48-52nd"),
    (re.compile(r"\b47th\s+BPSC\b", re.I), "47th"),
    (re.compile(r"\bCDPO\b.*2022", re.I), "CDPO_2022"),
    (re.compile(r"\bCDPO\b.*2018", re.I), "CDPO_2018"),
    (re.compile(r"\bCDPO\b.*2005", re.I), "CDPO_2005"),
]

ANS_LINE_RE = re.compile(r"^\s*Answer\s*[-–:]\s*\(?([A-Ea-e\*]|Deleted|Cancelled)\)?(.*)$", re.I)
Q_HDR_RE = re.compile(r"^\s*(\d{1,3})\.\s+(.*)$")
OPT_LINE_RE = re.compile(r"\(([A-Ea-e])\)\s*")


def _resolve_section(printed_page: int) -> Tuple[str, str]:
    for p_lo, p_hi, sec_name, subj_hint in EDUTERIA_SECTIONS:
        if p_lo <= printed_page <= p_hi:
            return sec_name, subj_hint
    return "ARCHIVE_OTHER", "MIXED"


def _detect_cycle_header(line: str) -> Optional[str]:
    if len(line) > 70 or re.match(r"^\d{1,3}\.\s+", line):
        return None
    for pat, label in CYCLE_HEADER_PATTERNS:
        if pat.search(line):
            return label
    return None


def _parse_options_from_block(opt_text: str) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"A": "", "B": "", "C": "", "D": "", "E": None}
    matches = list(OPT_LINE_RE.finditer(opt_text))
    for i, m in enumerate(matches):
        letter = m.group(1).upper()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(opt_text)
        val = re.sub(r"\s+", " ", opt_text[start:end]).strip()
        if letter in out:
            out[letter] = val
    return out


def parse_eduteria_pdf(
    pdf_path: Path,
    out_parquet_path: Path,
) -> Dict[str, Any]:
    """
    Parses EduTeria BPSC PYQ (Prelims) English.pdf into `eduteria_pyq_reference.parquet`.
    Strictly isolated from Stream A (booklet_index.parquet).
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"EduTeria PDF not found: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    n_pages = len(doc)

    records: List[Dict[str, Any]] = []
    cur_section = "71ST_SEQUENTIAL"
    cur_subj_hint = "MIXED"
    cur_cycle = "71st"
    cur_q: Optional[Dict[str, Any]] = None
    in_explanation = False
    seen_q_ids: set[str] = set()

    def _flush_q() -> None:
        nonlocal cur_q
        if cur_q is None:
            return
        stem = normalize_english_text(" ".join(cur_q["stem_lines"]))
        if len(stem) >= 8:
            opts = _parse_options_from_block(" ".join(cur_q["opt_lines"]))
            expl = normalize_english_text(" ".join(cur_q["expl_lines"]))
            ans = cur_q["official_answer"]
            is_del = bool(cur_q["is_deleted"]) or (str(ans or "").upper() in {"DELETED", "CANCELLED", "*"})
            if is_del:
                ans = None
            base_id = f"EDU_{cur_q['section']}_{cur_q['cycle']}_Q{cur_q['q_num']:03d}"
            eid = base_id
            suffix = 1
            while eid in seen_q_ids:
                suffix += 1
                eid = f"{base_id}_{suffix}"
            seen_q_ids.add(eid)
            records.append({
                "eduteria_id": eid,
                "eduteria_section": cur_q["section"],
                "canonical_subject_hint": cur_q["subj_hint"],
                "cycle_label": cur_q["cycle"],
                "is_pre_66th": cur_q["cycle"] in PRE_66TH_CYCLES,
                "q_num": int(cur_q["q_num"]),
                "pdf_page": int(cur_q["pdf_page"]),
                "stem_en": stem,
                "option_a": opts["A"] or "",
                "option_b": opts["B"] or "",
                "option_c": opts["C"] or "",
                "option_d": opts["D"] or "",
                "option_e": opts["E"],
                "official_answer": ans,
                "is_deleted_by_bpsc": is_del,
                "explanation_text": expl,
            })
        cur_q = None

    # Printed page 1 starts at PDF page index 14 (pdf_page_1 = 15)
    for p_idx in range(14, n_pages):
        pdf_page_1 = p_idx + 1
        printed_page = pdf_page_1 - 14
        sec_name, subj_hint = _resolve_section(printed_page)
        if sec_name != cur_section:
            _flush_q()
            cur_section = sec_name
            cur_subj_hint = subj_hint
            cur_cycle = "71st" if sec_name == "71ST_SEQUENTIAL" else "70th_reexam"
            in_explanation = False

        ordered_blocks = column_boxes(doc[p_idx], header_margin=0.04, footer_margin=0.935, no_image_text=True)
        for blk in ordered_blocks:
            for raw_line in blk["lines"]:
                line = EDUTERIA_WATERMARK_RE.sub("", normalize_english_text(raw_line)).strip()
                if not line or re.fullmatch(r"\d{1,3}", line):
                    continue

                cyc_hdr = _detect_cycle_header(line)
                if cyc_hdr is not None and cur_section != "71ST_SEQUENTIAL":
                    _flush_q()
                    cur_cycle = cyc_hdr
                    in_explanation = False
                    continue

                qm = Q_HDR_RE.match(line)
                if qm and not in_explanation:
                    qn = int(qm.group(1))
                    if 1 <= qn <= 150:
                        _flush_q()
                        cur_q = {
                            "section": cur_section,
                            "subj_hint": cur_subj_hint,
                            "cycle": cur_cycle,
                            "q_num": qn,
                            "pdf_page": pdf_page_1,
                            "stem_lines": [qm.group(2).strip()] if qm.group(2).strip() else [],
                            "opt_lines": [],
                            "expl_lines": [],
                            "official_answer": None,
                            "is_deleted": False,
                        }
                        in_explanation = False
                        continue
                elif qm and in_explanation:
                    # Inside explanation, only start a new question if qn == prev + 1 or (qn == 1 and new cycle)
                    qn = int(qm.group(1))
                    if cur_q is not None and (qn == cur_q["q_num"] + 1 or qn == 1) and len(qm.group(2).strip()) >= 12:
                        _flush_q()
                        cur_q = {
                            "section": cur_section,
                            "subj_hint": cur_subj_hint,
                            "cycle": cur_cycle,
                            "q_num": qn,
                            "pdf_page": pdf_page_1,
                            "stem_lines": [qm.group(2).strip()],
                            "opt_lines": [],
                            "expl_lines": [],
                            "official_answer": None,
                            "is_deleted": False,
                        }
                        in_explanation = False
                        continue

                if cur_q is None:
                    continue

                am = ANS_LINE_RE.match(line)
                if am:
                    ans_tok = am.group(1).strip().upper()
                    if ans_tok in {"DELETED", "CANCELLED", "*"}:
                        cur_q["is_deleted"] = True
                        cur_q["official_answer"] = None
                    elif ans_tok in {"A", "B", "C", "D", "E"}:
                        cur_q["official_answer"] = ans_tok
                    in_explanation = True
                    tail = am.group(2).strip()
                    if tail:
                        cur_q["expl_lines"].append(tail)
                    continue

                if in_explanation:
                    cur_q["expl_lines"].append(line)
                elif OPT_LINE_RE.search(line) or cur_q["opt_lines"]:
                    cur_q["opt_lines"].append(line)
                else:
                    cur_q["stem_lines"].append(line)

    _flush_q()
    doc.close()

    df_edu = pd.DataFrame(records)
    EDUTERIA_PYQ_CONTRACT.validate(df_edu, lazy=True)
    out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df_edu.to_parquet(out_parquet_path, index=False)

    pre66 = int(df_edu["is_pre_66th"].astype(bool).sum())
    return {
        "total_questions": int(len(df_edu)),
        "pre_66th_questions": pre66,
        "post_66th_questions": int(len(df_edu) - pre66),
        "sections": df_edu["eduteria_section"].value_counts().to_dict(),
        "path": str(out_parquet_path),
    }


def cross_check_eduteria_ocr(
    raw_df: pd.DataFrame,
    eduteria_df: pd.DataFrame,
    out_candidates_yaml: Path,
) -> Dict[str, Any]:
    """
    Cross-matches 66th-71st rows in `raw_df` against same-cycle EduTeria stems to:
      1. Check recovery of any EMPTY_UNRECOVERABLE quarantined slots in 71st.
      2. Propose high-confidence OCR typo fixes into `ocr_repair_candidates.yaml`.
    """
    if eduteria_df.empty or raw_df.empty:
        return {"quarantined_recovered": [], "ocr_candidates_count": 0}

    # 1. Check 71st quarantined slot(s) against EduTeria 71ST_SEQUENTIAL
    quarantined = raw_df[
        (raw_df["exam_cycle"] == "71st") & (raw_df["parse_status"] == "EMPTY_UNRECOVERABLE")
    ]
    edu_71 = eduteria_df[eduteria_df["cycle_label"] == "71st"]
    recovered_info: List[Dict[str, Any]] = []
    for _, qr in quarantined.iterrows():
        qn = int(qr["q_num"])
        match_71 = edu_71[edu_71["q_num"] == qn]
        if not match_71.empty:
            er = match_71.iloc[0]
            recovered_info.append({
                "cycle": "71st",
                "q_num": qn,
                "eduteria_stem_preview": str(er["stem_en"])[:160],
                "eduteria_answer": er["official_answer"],
                "status": "AVAILABLE_IN_EDUTERIA_71ST",
            })

    # 2. Propose OCR typo candidates on matched 66th-70th_reexam stems
    candidates: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[str, str]] = set()
    for cyc in ["66th", "67th_cancelled", "67th_reexam", "68th", "69th", "70th", "70th_reexam", "71st"]:
        r_sub = raw_df[(raw_df["exam_cycle"] == cyc) & (~raw_df["is_deleted"].astype(bool))]
        e_sub = eduteria_df[eduteria_df["cycle_label"] == cyc]
        if r_sub.empty or e_sub.empty:
            continue
        e_stems = e_sub["stem_en"].astype(str).tolist()
        e_toks_list = [set(re.findall(r"[a-z]{4,}", s.lower())) for s in e_stems]
        for _, rr in r_sub.iterrows():
            r_stem = str(rr["question_text"])
            r_toks = set(re.findall(r"[a-z]{4,}", r_stem.lower()))
            if len(r_toks) < 3:
                continue
            best_j, best_idx = 0.0, -1
            for idx, et in enumerate(e_toks_list):
                j = len(r_toks & et) / max(1, len(r_toks | et))
                if j > best_j:
                    best_j, best_idx = j, idx
            if best_j >= 0.55 and best_idx >= 0:
                e_stem = e_stems[best_idx]
                r_words = re.findall(r"\b[A-Za-z]{5,}\b", r_stem)
                e_words = re.findall(r"\b[A-Za-z]{5,}\b", e_stem)
                e_set_low = {w.lower() for w in e_words}
                for rw in r_words:
                    if rw.lower() in e_set_low:
                        continue
                    close = difflib.get_close_matches(rw.lower(), list(e_set_low), n=1, cutoff=0.82)
                    if close and close[0] != rw.lower():
                        pair = (rw, close[0])
                        if pair not in seen_pairs:
                            seen_pairs.add(pair)
                            candidates.append({
                                "question_id": f"{cyc}_Q{int(rr['q_num']):03d}",
                                "raw_token": rw,
                                "suggested_token": close[0],
                            })

    out_candidates_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(out_candidates_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump({
            "note": "PROPOSE-ONLY WP24.1 EduTeria OCR repair candidates.",
            "candidates_count": len(candidates),
            "candidates": candidates[:80],
        }, f, sort_keys=False)

    return {
        "quarantined_recovered": recovered_info,
        "ocr_candidates_count": len(candidates),
        "path": str(out_candidates_yaml),
    }
