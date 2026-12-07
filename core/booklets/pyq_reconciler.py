"""
core/booklets/pyq_reconciler.py
WP22.3: Same-Cycle Weak-Supervision PYQ Reconciliation & Bihar Bridge Audit.

Matches Stream B extracted PYQ anchors (booklet_pyq_anchors.parquet) strictly
against same-cycle questions in the classified corpus using TF-IDF cosine +
rare-entity Jaccard overlap, exports booklet_reconciliation_audit.csv, and
cross-validates BiharContextTagger / WP21 bridge agreement.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.syllabus.registry import CanonicalBPSCRegistry


TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
STOP_TOKENS = {
    "the", "and", "for", "with", "from", "that", "this", "which", "who", "what",
    "where", "when", "was", "were", "are", "is", "has", "have", "had", "been",
    "not", "all", "one", "two", "three", "four", "following", "statements",
    "consider", "correct", "incorrect", "india", "indian", "bihar", "bpsc",
}


def _rare_tokens(text: str) -> Set[str]:
    toks = {t for t in TOKEN_RE.findall(str(text or "").lower()) if t not in STOP_TOKENS}
    return toks


def _resolve_anchor_taxonomy(
    row: pd.Series,
    chapter_map: Dict[str, Any],
    registry: CanonicalBPSCRegistry,
) -> Optional[Dict[str, Any]]:
    bid = str(row.get("booklet_id", ""))
    ch_num = int(row.get("chapter_num", 0)) if pd.notna(row.get("chapter_num")) else 0
    snippet = str(row.get("anchor_snippet", "")).lower()
    sec_head = str(row.get("section_heading", "")).lower()
    text_low = f"{sec_head} {snippet}"

    booklets_cfg = (chapter_map or {}).get("booklets", {})
    b_cfg = booklets_cfg.get(bid, {})
    chapters_cfg = b_cfg.get("chapters", {})

    # Special case: Bihar Special Ch. 10 (PYQs at a Glance) spans Bihar domains
    if bid == "BIHAR_SPECIAL_QRB" and ch_num == 10:
        if any(k in text_low for k in ["1857", "kunwar singh", "champaran", "kisan", "azad dasta", "santhal", "munda", "quit india"]):
            return {"subject_id": "HISTORY", "unit_id": "HIS_PEASANT_TRIBAL_BIHAR", "subtopic_id": "HIS_BHR_CHAMPARAN_KISAN", "implies_bihar_context": True}
        if any(k in text_low for k in ["maurya", "ashoka", "pataliputra", "buddha", "mahavira", "gupta", "nalanda"]):
            return {"subject_id": "HISTORY", "unit_id": "HIS_ANCIENT", "subtopic_id": "HIS_ANC_MAURYA_GUPTA", "implies_bihar_context": True}
        if any(k in text_low for k in ["sher shah", "sultanate", "mughal", "akbar", "bakhtiyar"]):
            return {"subject_id": "HISTORY", "unit_id": "HIS_MEDIEVAL", "subtopic_id": "HIS_MED_MUGHAL_SHER", "implies_bihar_context": True}
        if any(k in text_low for k in ["river", "kosi", "gandak", "soil", "pyrite", "amjhore", "makhana", "valmiki", "kabar"]):
            return {"subject_id": "BIHAR_SPECIAL", "unit_id": "BHR_GEO_AGRO_MINERALS", "subtopic_id": "BHR_GEO_RIVERS_LAKES_RESERVES", "implies_bihar_context": True}
        if any(k in text_low for k in ["census", "literacy", "sex ratio", "district", "division", "assembly", "legislative"]):
            return {"subject_id": "BIHAR_SPECIAL", "unit_id": "BHR_CENSUS_DISTRICTS_ADMIN", "subtopic_id": "BHR_CEN_DEMOGRAPHICS_2011", "implies_bihar_context": True}
        if any(k in text_low for k in ["budget", "economic survey", "gsdp", "per capita"]):
            return {"subject_id": "CURRENT_AFFAIRS", "unit_id": "CA_BUDGET_SURVEY", "subtopic_id": "CA_BUD_BIHAR_BUDGET_SURVEY", "implies_bihar_context": True}
        return {"subject_id": "BIHAR_SPECIAL", "unit_id": "BHR_HISTORY_CULTURE", "subtopic_id": "BHR_HC_ART_ARCH", "implies_bihar_context": True}

    c_cfg = chapters_cfg.get(ch_num) or chapters_cfg.get(str(ch_num))
    if not c_cfg:
        return None

    sid = str(c_cfg["subject_id"])
    uid = str(c_cfg["unit_id"])
    st_ids = list(c_cfg.get("subtopic_ids", []) or [])
    implies_bhr = bool(c_cfg.get("implies_bihar_context", False))

    # Pick best subtopic within mapped subtopic_ids by keyword overlap
    best_st = st_ids[0] if st_ids else ""
    if len(st_ids) > 1:
        best_hits = -1
        for stid in st_ids:
            try:
                st_meta = registry.get_subtopic(stid)
                kws = [k.strip().lower() for k in str(st_meta.get("keywords_positive", "")).split(";") if k.strip()]
                hits = sum(1 for k in kws if k in text_low)
                if hits > best_hits:
                    best_hits = hits
                    best_st = stid
            except Exception:
                continue

    return {
        "subject_id": sid,
        "unit_id": uid,
        "subtopic_id": best_st,
        "implies_bihar_context": implies_bhr,
    }


def reconcile_pyq_anchors(
    anchors_df: pd.DataFrame,
    classified_df: pd.DataFrame,
    registry: CanonicalBPSCRegistry,
    out_audit_csv: Path,
    min_sim: float = 0.28,
    min_margin: float = 0.04,
) -> Dict[str, Any]:
    """
    Matches Stream B PYQ anchors strictly against same-cycle questions in `classified_df`,
    exports `booklet_reconciliation_audit.csv`, and returns summary + Bihar bridge stats.
    """
    chapter_map = registry.get_booklet_chapter_map()
    active = classified_df[~classified_df["is_deleted"].astype(bool)].copy()

    def _q_text(r: pd.Series) -> str:
        return " ".join(
            str(r.get(c, "") or "")
            for c in ["question_text", "option_a", "option_b", "option_c", "option_d"]
        )

    active["_full_text"] = active.apply(_q_text, axis=1)
    active["_tokens"] = active["_full_text"].apply(_rare_tokens)

    # Pre-index TF-IDF per cycle for strict same-cycle matching
    cycle_indices: Dict[str, Dict[str, Any]] = {}
    for cyc, grp in active.groupby("exam_cycle", sort=False):
        grp_reset = grp.reset_index(drop=True)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
        X = vec.fit_transform(grp_reset["_full_text"].tolist())
        cycle_indices[str(cyc)] = {"df": grp_reset, "vec": vec, "X": X}

    matched_by_qid: Dict[str, Dict[str, Any]] = {}
    total_anchors_checked = 0

    if not anchors_df.empty:
        for _, arow in anchors_df.iterrows():
            tax = _resolve_anchor_taxonomy(arow, chapter_map, registry)
            if tax is None:
                continue
            cycles_raw = arow.get("parsed_cycles", [])
            if isinstance(cycles_raw, str):
                cycles = [c.strip() for c in cycles_raw.split(";") if c.strip()]
            elif hasattr(cycles_raw, "__iter__"):
                cycles = [str(c).strip() for c in cycles_raw if str(c).strip()]
            else:
                cycles = []

            snippet = str(arow.get("anchor_snippet", "") or "")
            a_toks = _rare_tokens(snippet)
            if len(a_toks) < 3:
                continue

            for cyc in cycles:
                if cyc not in cycle_indices:
                    continue
                total_anchors_checked += 1
                c_idx = cycle_indices[cyc]
                c_df = c_idx["df"]
                q_vec = c_idx["vec"].transform([snippet])
                cos_scores = cosine_similarity(q_vec, c_idx["X"]).ravel()

                jacc_scores = np.array([
                    len(a_toks & q_toks) / max(1, len(a_toks | q_toks))
                    for q_toks in c_df["_tokens"]
                ], dtype=float)

                comb = 0.75 * cos_scores + 0.25 * jacc_scores
                if len(comb) == 0:
                    continue
                order = np.argsort(-comb)
                best_i = int(order[0])
                best_s = float(comb[best_i])
                second_s = float(comb[int(order[1])]) if len(order) > 1 else 0.0
                margin = best_s - second_s

                if best_s < min_sim or margin < min_margin:
                    continue

                qrow = c_df.iloc[best_i]
                qid = f"{cyc}_Q{int(qrow['q_num']):03d}"

                eng_sub = str(qrow["subject_id"])
                eng_unit = str(qrow["unit_id"])
                eng_st = str(qrow["subtopic_id"])
                eng_bhr = bool(qrow.get("is_bihar_context", False))

                bk_sub = tax["subject_id"]
                bk_unit = tax["unit_id"]
                bk_st = tax["subtopic_id"]
                bk_bhr = bool(tax["implies_bihar_context"])

                if eng_sub == bk_sub and eng_unit == bk_unit and eng_st == bk_st:
                    agree = "EXACT_SUBTOPIC"
                elif eng_sub == bk_sub and eng_unit == bk_unit:
                    agree = "UNIT_MATCH"
                elif eng_sub == bk_sub:
                    agree = "SUBJECT_MATCH"
                else:
                    agree = "CONFLICT"

                rec = {
                    "question_id": qid,
                    "cycle": cyc,
                    "q_num": int(qrow["q_num"]),
                    "engine_subject": eng_sub,
                    "engine_unit": eng_unit,
                    "engine_subtopic": eng_st,
                    "engine_margin": round(float(qrow.get("confidence_margin", 0.0)), 4),
                    "engine_is_bihar": eng_bhr,
                    "booklet_id": str(arow.get("booklet_id", "")),
                    "booklet_pdf": str(arow.get("booklet_id", "")),
                    "booklet_chapter": str(arow.get("chapter_title", "")),
                    "booklet_page": int(arow.get("page_num", 0)),
                    "booklet_subject": bk_sub,
                    "booklet_unit": bk_unit,
                    "booklet_subtopic": bk_st,
                    "implies_bihar_context": bk_bhr,
                    "agreement_level": agree,
                    "bihar_tag_agreement": (eng_bhr == bk_bhr) if bk_bhr else True,
                    "match_score": round(best_s, 4),
                    "match_margin": round(margin, 4),
                }
                prev = matched_by_qid.get(qid)
                if prev is None or rec["match_score"] > prev["match_score"]:
                    matched_by_qid[qid] = rec

    audit_rows = sorted(matched_by_qid.values(), key=lambda r: (r["cycle"], r["q_num"]))
    audit_df = pd.DataFrame(audit_rows)
    out_audit_csv.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(out_audit_csv, index=False)

    n_matched = len(audit_df)
    counts_by_level = (
        audit_df["agreement_level"].value_counts().to_dict() if n_matched > 0 else {}
    )
    exact_n = int(counts_by_level.get("EXACT_SUBTOPIC", 0))
    unit_n = int(counts_by_level.get("UNIT_MATCH", 0))
    subj_n = int(counts_by_level.get("SUBJECT_MATCH", 0))
    conf_n = int(counts_by_level.get("CONFLICT", 0))

    # Bihar bridge cross-validation (BIHAR_SPECIAL_QRB matches vs is_bihar_context)
    bhr_matches = audit_df[audit_df["booklet_id"] == "BIHAR_SPECIAL_QRB"] if n_matched > 0 else pd.DataFrame()
    if len(bhr_matches) > 0:
        bhr_recall = round(float(bhr_matches["engine_is_bihar"].astype(bool).mean()), 4)
        bhr_agree_n = int(bhr_matches["engine_is_bihar"].astype(bool).sum())
    else:
        bhr_recall = 0.0
        bhr_agree_n = 0

    return {
        "total_anchors_checked": int(total_anchors_checked),
        "total_matched_pyqs": int(n_matched),
        "agreement_breakdown": {
            "EXACT_SUBTOPIC": exact_n,
            "UNIT_MATCH": unit_n,
            "SUBJECT_MATCH": subj_n,
            "CONFLICT": conf_n,
        },
        "unit_or_better_rate": round((exact_n + unit_n) / max(1, n_matched), 4),
        "subject_or_better_rate": round((exact_n + unit_n + subj_n) / max(1, n_matched), 4),
        "conflict_rate": round(conf_n / max(1, n_matched), 4),
        "bihar_qrb_cross_validation": {
            "bihar_qrb_matched_pyqs": int(len(bhr_matches)),
            "engine_bihar_tag_agreed": bhr_agree_n,
            "bihar_tag_recall_on_qrb": bhr_recall,
        },
        "audit_csv_path": str(out_audit_csv),
    }
