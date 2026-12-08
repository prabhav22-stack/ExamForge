"""
core/practice/question_bank.py
WP30.1: Unified Zero-LLM PYQ Bank Loader.
Loads 66th-71st verified classified PYQs (bpsc_classified_corpus.csv) + EduTeria
reference answers/explanations (eduteria_pyq_reference.parquet) + WP22 booklet
page citations (72ND_BPSC_FORECAST_MASTER.json), plus pre-66th EduTeria drills.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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


def _clean_leaked_option_from_stem(stem: str, option_a: str) -> str:
    """Strips duplicated trailing Option-A text leaked onto the end of a question stem."""
    s = re.sub(r"[ \t]{2,}", " ", (stem or "").strip())
    opt = re.sub(r"[ \t]{2,}", " ", (option_a or "").strip())
    if not s or len(opt) < 4:
        return s
    pattern = re.compile(r"(?:(?<=[?.:])|\s+)" + re.escape(opt) + r"\s*$")
    cleaned = pattern.sub("", s).strip()
    return re.sub(r"[ \t]{2,}", " ", cleaned)


def load_unified_question_bank(
    corpus_csv_path: Path,
    eduteria_parquet_path: Path,
    master_json_path: Optional[Path] = None,
    include_pre66: bool = True,
    watchlist_csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Returns a clean, deterministic DataFrame of active PYQs with valid answer keys
    (A/B/C/D/E), non-empty options, taxonomy IDs, EduTeria explanations, and WP22 booklet citations.
    """
    df_cls = pd.read_csv(corpus_csv_path)
    active_cls = df_cls[~df_cls["is_deleted"].astype(bool)].copy()

    df_edu = pd.read_parquet(eduteria_parquet_path) if eduteria_parquet_path.exists() else pd.DataFrame()
    if not df_edu.empty and "is_deleted_by_bpsc" in df_edu.columns:
        df_edu = df_edu[~df_edu["is_deleted_by_bpsc"].astype(bool)].copy()

    # Build WP22 booklet citation lookup from master JSON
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

    # Pre-index EduTeria 66th-71st rows by cycle for deterministic TF-IDF stem matching
    edu_by_cycle: Dict[str, pd.DataFrame] = {}
    edu_vecs_by_cycle: Dict[str, tuple[TfidfVectorizer, Any]] = {}
    if not df_edu.empty:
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
    return out


def load_practice_bundle(root_dir: Path) -> Dict[str, Any]:
    """Headless-safe loader for 4-page practice studio and dual-backend AttemptStore."""
    from core.practice.attempt_store import AttemptStore

    proc = root_dir / "data" / "processed"
    corpus_p = proc / "bpsc_classified_corpus.csv"
    edu_p = proc / "eduteria_pyq_reference.parquet"
    master_p = proc / "72ND_BPSC_FORECAST_MASTER.json"
    wl_p = root_dir / "outputs" / "72nd_distractor_watchlist.csv"
    ledger_p = root_dir / "data" / "personal" / "pyq_ledger.json"

    if not corpus_p.exists():
        return {"ready": False, "bank_df": pd.DataFrame(), "sessions_df": pd.DataFrame(), "attempts_df": pd.DataFrame(), "vault_df": pd.DataFrame()}

    bank_df = load_unified_question_bank(corpus_p, edu_p, master_p, include_pre66=True, watchlist_csv_path=wl_p if wl_p.exists() else None)
    store = AttemptStore(json_path=ledger_p)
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
        "mock_logs_path": root_dir / "data" / "personal" / "mock_logs.csv",
    }
