"""
core/booklets/lexicon_miner.py
WP22.5 + WP24.3: Monroe et al. (2008) "Fightin' Words" Z-Scored Log-Odds Lexicon
& Negative-Collision Miner (Stream A Booklets + Pre-66th EduTeria ONLY).
Exports propose-only candidates to data/processed/lexicon_enrichment_candidates.yaml.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

from core.syllabus.registry import CanonicalBPSCRegistry


GENERIC_DRIFT_STOPWORDS = {
    "state", "states", "maximum", "minimum", "first", "second", "third", "cycle",
    "india", "indian", "bihar", "following", "correct", "incorrect", "which",
    "between", "among", "under", "percent", "number", "known", "called", "used",
    "based", "major", "important", "system", "period", "year", "years",
}

EDUTERIA_SECTION_TO_UNIT_FALLBACK: Dict[str, str] = {
    "ANCIENT_HISTORY": "HIS_ANCIENT",
    "MEDIEVAL_HISTORY": "HIS_MEDIEVAL",
    "MODERN_HISTORY": "HIS_GANDHIAN_MASS_MOVEMENTS",
    "BIHAR_SPECIAL": "BHR_HISTORY_CULTURE",
    "POLITY": "POL_CONSTITUTION_RIGHTS",
    "INDIAN_GEOGRAPHY": "GEO_INDIAN",
    "WORLD_GEOGRAPHY": "GEO_WORLD_MAPPING",
    "ECONOMY": "ECO_MACRO_MONETARY",
    "PHYSICS": "SCI_PHY_MECHANICS_HEAT_SOUND",
    "CHEMISTRY": "SCI_CHEM_ATOMIC_PHYSICAL",
    "BIOLOGY_ENV": "SCI_BIO_HUMAN_PHYS_NUTRITION",
}


def mine_lexicon_candidates(
    booklet_index_path: Path,
    registry: CanonicalBPSCRegistry,
    out_yaml_path: Path,
    top_k_per_unit: int = 12,
    eduteria_parquet_path: Optional[Path] = None,
) -> Dict[str, Any]:
    unit_docs: Dict[str, List[str]] = {}
    unit_subjects: Dict[str, str] = {}

    if booklet_index_path.exists():
        df_idx = pd.read_parquet(booklet_index_path)
        chapter_map = registry.get_booklet_chapter_map().get("booklets", {})
        for _, row in df_idx.iterrows():
            bid = str(row.get("booklet_id", ""))
            ch_num = int(row.get("chapter_num", 0))
            c_cfg = (chapter_map.get(bid, {}).get("chapters", {}) or {}).get(ch_num)
            if not c_cfg:
                c_cfg = (chapter_map.get(bid, {}).get("chapters", {}) or {}).get(str(ch_num))
            if not c_cfg:
                continue
            uid = str(c_cfg.get("unit_id", "")).strip()
            sid = str(c_cfg.get("subject_id", "")).strip()
            txt = str(row.get("clean_text", "") or "").strip()
            if uid and txt:
                unit_docs.setdefault(uid, []).append(txt)
                unit_subjects[uid] = sid

    # WP24.3: Optionally enrich with strictly pre-66th EduTeria questions (cycle < 66th)
    if eduteria_parquet_path is not None and eduteria_parquet_path.exists():
        df_edu = pd.read_parquet(eduteria_parquet_path)
        pre66 = df_edu[df_edu["is_pre_66th"].astype(bool)]
        for _, er in pre66.iterrows():
            sec = str(er.get("eduteria_section", ""))
            uid = EDUTERIA_SECTION_TO_UNIT_FALLBACK.get(sec)
            if uid and uid in registry.units_by_id:
                txt = f"{er.get('stem_en', '')} {er.get('explanation_text', '')}".strip()
                if txt:
                    unit_docs.setdefault(uid, []).append(txt)
                    unit_subjects[uid] = registry.units_by_id[uid]["subject_id"]

    if not unit_docs:
        return {"units_mined": 0, "collision_count": 0, "path": str(out_yaml_path)}

    uids = sorted(unit_docs.keys())
    corpus = ["\n".join(unit_docs[u]) for u in uids]

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=25000,
        sublinear_tf=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b",
    )
    vec.fit(corpus)
    vocab = list(vec.get_feature_names_out())
    analyzer = vec.build_analyzer()

    unit_counters: List[Counter] = [Counter(analyzer(doc)) for doc in corpus]
    bg_counter: Counter = Counter()
    for c in unit_counters:
        bg_counter.update(c)

    # Informative Dirichlet prior alpha_w proportional to background frequency
    bg_total = max(1, sum(bg_counter.values()))
    alpha_0 = 500.0
    alpha_map = {w: max(0.05, alpha_0 * (bg_counter[w] / bg_total)) for w in vocab}
    alpha_sum = sum(alpha_map.values())

    existing_by_unit: Dict[str, Set[str]] = {}
    for u in registry.get_units(include_ca=True):
        uid = u["unit_id"]
        kws = set()
        for col in ("keywords_positive", "canonical_entities", "keywords_negative"):
            for t in str(u.get(col, "")).split(";"):
                s = t.strip().lower()
                if s:
                    kws.add(s)
        existing_by_unit[uid] = kws

    unit_candidates: Dict[str, List[Dict[str, Any]]] = {}
    term_subjects: Dict[str, Set[str]] = {}

    for u_idx, uid in enumerate(uids):
        c_u = unit_counters[u_idx]
        n_i = sum(c_u.values())
        n_not_i = max(1, bg_total - n_i)
        ex_set = existing_by_unit.get(uid, set())

        scored: List[Dict[str, Any]] = []
        for term, y_iw in c_u.items():
            if y_iw < 3 or len(term) < 4 or term in ex_set:
                continue
            tok_parts = term.split()
            if all(p in GENERIC_DRIFT_STOPWORDS for p in tok_parts):
                continue
            a_w = alpha_map.get(term, 0.05)
            y_not = max(0, bg_counter.get(term, 0) - y_iw)

            num1 = y_iw + a_w
            den1 = max(1e-6, (n_i + alpha_sum) - num1)
            num2 = y_not + a_w
            den2 = max(1e-6, (n_not_i + alpha_sum) - num2)

            delta = math.log(num1 / den1) - math.log(num2 / den2)
            var = (1.0 / num1) + (1.0 / num2)
            z_score = delta / math.sqrt(var)
            if z_score >= 2.0:
                scored.append({"term": term, "z_score": round(z_score, 4), "freq": int(y_iw)})

        scored.sort(key=lambda x: (-x["z_score"], x["term"]))
        unit_candidates[uid] = scored[:top_k_per_unit]

        for item in scored[:35]:
            term_subjects.setdefault(item["term"], set()).add(unit_subjects[uid])

    collision_terms = sorted(
        [t for t, sids in term_subjects.items() if len(sids) >= 3]
    )[:60]

    payload = {
        "note": "PROPOSE-ONLY WP24.3 Monroe Fightin' Words candidates (Stream A + Pre-66th EduTeria).",
        "units_mined": len(unit_candidates),
        "candidate_negative_collisions": collision_terms,
        "unit_positive_candidates": unit_candidates,
    }
    out_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)

    return {
        "units_mined": len(unit_candidates),
        "collision_count": len(collision_terms),
        "path": str(out_yaml_path),
    }
