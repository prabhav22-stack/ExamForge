"""
core/practice/question_enricher.py
WP40: Zero-LLM Question Enricher adding question_format, TF-IDF repeat clusters,
WP22 booklet_refs backfill from 72ND_BPSC_FORECAST_MASTER.json, and gazetteer-verified is_bihar_context.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.practice.taxonomy_ontology import get_ontology, normalize_bpsc_text

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FORECAST_MASTER_PATH = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"

# ---------------------------------------------------------------------------
# Question Format Classifier (7 deterministic formats)
# ---------------------------------------------------------------------------

_ASSERTION_REASON_RE = re.compile(
    r"\b(assertion\s*\(?a\)?|reason\s*\(?r\)?|both a and r|r is the correct explanation)\b",
    re.IGNORECASE,
)
_MATCH_LIST_RE = re.compile(
    r"\b(match\s+list[\s\-]*i|list[\s\-]*i\b.*\blist[\s\-]*ii|match the following)\b",
    re.IGNORECASE | re.DOTALL,
)
_STATEMENT_EVAL_RE = re.compile(
    r"\b(consider the following statements|which of the statements? given above|"
    r"statement[\s\-]*(i|1)\b.*\bstatement[\s\-]*(ii|2)\b|both 1 and 2|1 and 2 only)\b",
    re.IGNORECASE | re.DOTALL,
)
_CHRONOLOGY_RE = re.compile(
    r"\b(chronological order|arrange the following.*order|correct chronological|"
    r"sequence of.*events|earliest to latest)\b",
    re.IGNORECASE,
)
_NEGATIVE_STEM_RE = re.compile(
    r"\b(which (?:one )?of the following is not|not correct|incorrect statement|"
    r"not true|is false|except which|not a feature|not among|not related to|"
    r"not correctly matched)\b",
    re.IGNORECASE,
)
_NUMERICAL_RE = re.compile(
    r"(\d+\s*[\+\-\*/=\^%]\s*\d+)|"
    r"\b(missing number|number series|compound interest|simple interest|"
    r"profit and loss|time and work|ratio and proportion|find the value of|solve for)\b",
    re.IGNORECASE,
)


def detect_question_format(
    stem_text: str,
    options_text: str = "",
    subject_id: str = "",
) -> str:
    """Classify a BPSC question into one of 7 deterministic structural formats."""
    combined = f"{stem_text} {options_text}".strip()
    if _ASSERTION_REASON_RE.search(combined):
        return "ASSERTION_REASON"
    if _MATCH_LIST_RE.search(combined):
        return "MATCH_LIST"
    if _STATEMENT_EVAL_RE.search(combined):
        return "STATEMENT_EVAL"
    if _CHRONOLOGY_RE.search(combined):
        return "CHRONOLOGY"
    if _NEGATIVE_STEM_RE.search(stem_text):
        return "NEGATIVE_STEM"
    if subject_id == "MENTAL_ABILITY" or _NUMERICAL_RE.search(combined):
        return "NUMERICAL_ABILITY"
    return "SINGLE_FACT"


# ---------------------------------------------------------------------------
# WP22 Booklet Refs Lookup
# ---------------------------------------------------------------------------


def load_unit_booklet_refs(forecast_master_path: Optional[Path] = None) -> Dict[str, str]:
    """Load unit_id -> citation string mapping from 72ND_BPSC_FORECAST_MASTER.json."""
    path = Path(forecast_master_path) if forecast_master_path else FORECAST_MASTER_PATH
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    units = (data.get("unit_forecast") or {}).get("units") or []
    mapping: Dict[str, str] = {}
    items = units if isinstance(units, list) else list(units.values())
    for item in items:
        if not isinstance(item, dict):
            continue
        uid = str(item.get("unit_id", "")).strip()
        refs = item.get("booklet_refs") or []
        citations = [str(r.get("citation", "")).strip() for r in refs if isinstance(r, dict) and r.get("citation")]
        if uid and citations:
            # Keep up to 3 concise citations to match practice_bank_curated convention
            mapping[uid] = "; ".join(citations[:3])
    return mapping


# ---------------------------------------------------------------------------
# TF-IDF Repeat Clustering (cosine >= 0.72 within same subject)
# ---------------------------------------------------------------------------


def compute_repeat_clusters(
    df: pd.DataFrame,
    similarity_threshold: float = 0.72,
) -> Tuple[List[str], List[int], List[str]]:
    """
    Cluster near-duplicate questions within each subject_id using TF-IDF cosine >= 0.72.
    Returns (repeat_cluster_id, repeat_cycle_count, repeat_cycles) aligned to df.index.
    """
    n = len(df)
    cluster_ids = [""] * n
    cycle_counts = [1] * n
    cycles_str = [""] * n

    if n == 0:
        return cluster_ids, cycle_counts, cycles_str

    subjects = df["subject_id"].fillna("").astype(str).tolist()
    exam_cycles = df["exam_cycle"].fillna("").astype(str).tolist() if "exam_cycle" in df.columns else [""] * n
    stems = [
        normalize_bpsc_text(str(r.get("stem_en") or r.get("question_text") or ""))
        for _, r in df.iterrows()
    ]

    by_subject: Dict[str, List[int]] = defaultdict(list)
    for pos, sid in enumerate(subjects):
        by_subject[sid].append(pos)

    for sid, positions in by_subject.items():
        if len(positions) < 2:
            for pos in positions:
                cyc = exam_cycles[pos].strip()
                cycles_str[pos] = cyc
                cycle_counts[pos] = 1 if cyc else 0
            continue

        sub_texts = [stems[p] for p in positions]
        if not any(sub_texts):
            continue

        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        mat = vec.fit_transform(sub_texts)
        sim = cosine_similarity(mat)

        # Union-Find for connected components with sim >= threshold
        m = len(positions)
        parent = list(range(m))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        rows_i, cols_j = np.where(np.triu(sim, k=1) >= similarity_threshold)
        for i, j in zip(rows_i.tolist(), cols_j.tolist()):
            union(i, j)

        comp_members: Dict[int, List[int]] = defaultdict(list)
        for local_idx in range(m):
            comp_members[find(local_idx)].append(positions[local_idx])

        cluster_seq = 0
        # Sort components deterministically by smallest original row index
        for _, members in sorted(comp_members.items(), key=lambda kv: min(kv[1])):
            distinct_cycles = sorted({exam_cycles[p].strip() for p in members if exam_cycles[p].strip()})
            c_str = ", ".join(distinct_cycles)
            c_count = len(distinct_cycles) if distinct_cycles else len(members)
            if len(members) >= 2:
                cluster_seq += 1
                cid = f"{sid or 'UNK'}_CL_{cluster_seq:04d}"
            else:
                cid = ""
            for p in members:
                cluster_ids[p] = cid
                cycle_counts[p] = c_count
                cycles_str[p] = c_str

    return cluster_ids, cycle_counts, cycles_str


# ---------------------------------------------------------------------------
# Main Enricher Entrypoint
# ---------------------------------------------------------------------------


def enrich_questions(
    df: pd.DataFrame,
    forecast_master_path: Optional[Path] = None,
    similarity_threshold: float = 0.72,
    registry_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Enrich question DataFrame with format, repeat clusters, booklet_refs, and is_bihar_context."""
    out = df.copy().reset_index(drop=True)
    ont = get_ontology(registry_dir)
    unit_booklets = load_unit_booklet_refs(forecast_master_path)

    formats: List[str] = []
    bihar_flags: List[bool] = []
    backfilled_refs: List[str] = []

    for _, row in out.iterrows():
        stem = str(row.get("stem_en") or row.get("question_text") or "").strip()
        opts = " ".join(
            str(row.get(c) or "").strip()
            for c in ("option_a", "option_b", "option_c", "option_d", "option_e")
            if str(row.get(c) or "").strip()
        )
        sid = str(row.get("subject_id") or "").strip()
        uid = str(row.get("unit_id") or "").strip()

        formats.append(detect_question_format(stem, opts, sid))

        gaz_hit, _ = ont.has_bihar_gazetteer_hit(f"{stem} {opts}")
        is_bihar = bool(
            gaz_hit
            or sid == "BIHAR_SPECIAL"
            or uid.startswith("BHR_")
            or uid == "CA_BIHAR_STATE"
        )
        bihar_flags.append(is_bihar)

        existing_ref = str(row.get("booklet_refs") or "").strip()
        if existing_ref and existing_ref.lower() != "nan":
            backfilled_refs.append(existing_ref)
        else:
            backfilled_refs.append(unit_booklets.get(uid, ""))

    c_ids, c_counts, c_cycles = compute_repeat_clusters(out, similarity_threshold=similarity_threshold)

    out["question_format"] = formats
    out["is_bihar_context"] = bihar_flags
    out["booklet_refs"] = backfilled_refs
    out["repeat_cluster_id"] = c_ids
    out["repeat_cycle_count"] = c_counts
    out["repeat_cycles"] = c_cycles

    return out
