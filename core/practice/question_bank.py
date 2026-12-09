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
from typing import Any, Dict, List, Optional, Tuple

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


def _clean_display_text(s: str) -> str:
    """Conservative cleanup of PDF-extraction artifacts in stems/options.

    Only unambiguous artifacts are touched: digit•digit decimals ("12•77"),
    standalone @ / ± characters, "[ Contd" continuation tags, and intra-word
    underscore splits ("Nalan_ ya"). Word-level OCR garble is left alone —
    it cannot be repaired safely without the source page.
    """
    out = re.sub(r"(\d)\s*•\s*(\d)", r"\1.\2", s or "")
    out = re.sub(r"\s*@+\s*", " ", out)
    out = re.sub(r"\s*±\s*", " ", out)
    out = re.sub(r"\s*\[\s*Contd.*$", "", out)
    out = re.sub(r"(\w)_\s+(\w)", r"\1\2", out)
    out = re.sub(r"\s+•\s+", " ", out)
    out = re.sub(r"\s+([:?])", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


def _extract_explanation_segment(stem: str, expl: str) -> str:
    """Trim whole-chapter explanation blobs to this question's own segment.

    Some EduTeria explanations are entire booklet chunks (4k-18k chars)
    containing many numbered Q&As. When the stem text is locatable inside
    the blob, slice from just before it to the next numbered item. When it
    is not locatable (mismatched chunk), leave the text untouched and let
    the UI preview handle display length.
    """
    text = (expl or "").strip()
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


def _sanitize_bank_text(df: pd.DataFrame) -> pd.DataFrame:
    """Apply display-text cleanup + explanation segmentation to a bank frame."""
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in ("stem_en", "stem_hi", "option_a", "option_b", "option_c", "option_d", "option_e"):
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str).map(_clean_display_text)
    if "explanation_text" in out.columns:
        stems = out["stem_en"].fillna("").astype(str) if "stem_en" in out.columns else pd.Series([""] * len(out))
        out["explanation_text"] = [
            _extract_explanation_segment(st, ex)
            for st, ex in zip(stems, out["explanation_text"].fillna("").astype(str))
        ]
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
        cur_df = pd.read_parquet(overlay_p)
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


def load_question_bank(
    root_dir: Optional[Path] = None,
    include_pre66: bool = True,
    include_obsolete_ca: bool = False,
    classification_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Convenience loader for the unified/curated PYQ practice bank."""
    base = root_dir or Path(__file__).resolve().parents[2]
    proc = base / "data" / "processed"
    wl_p = base / "outputs" / "72nd_distractor_watchlist.csv"
    return load_unified_question_bank(
        corpus_csv_path=proc / "bpsc_classified_corpus.csv",
        eduteria_parquet_path=proc / "eduteria_pyq_reference.parquet",
        master_json_path=proc / "72ND_BPSC_FORECAST_MASTER.json",
        include_pre66=include_pre66,
        watchlist_csv_path=wl_p if wl_p.exists() else None,
        curated_parquet_path=proc / "practice_bank_curated.parquet",
        include_obsolete_ca=include_obsolete_ca,
        classification_overrides=classification_overrides,
    )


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
        "mock_logs_path": root_dir / "data" / "personal" / "mock_logs.csv",
    }
