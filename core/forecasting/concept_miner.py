"""
core/forecasting/concept_miner.py
Zero-LLM Domain-Entity-Anchored & Boilerplate-Filtered Recurring Concept Miner
using TF-IDF (1,3)-grams + TruncatedSVD + Agglomerative Clustering (cosine/average).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances
from sklearn.pipeline import FeatureUnion

BOILERPLATE_PHRASES_RE = re.compile(
    r"\b(?:which of the following|consider the following statements|consider the following|"
    r"statements given above|select the correct answer|using the code given below|code given below|codes given below|"
    r"none of the above|more than one of the above|is/are not correct|is/are correct|are correct|is correct|"
    r"not correct|incorrectly matched|correctly matched|incorrect|correct answer|"
    r"match list|list[\s–—-]*i+|among the following|given below|"
    r"assertion\s*\(a\)|reason\s*\(r\)|with reference to|in the context of)\b",
    re.I,
)

ENTITY_ANCHOR_RE = re.compile(
    r"\b(?:article\s+\d+[a-z]?|\d+(?:st|nd|rd|th)\s+amendment|vitamin\s+[a-ek]\d*|"
    r"kosi|gandak|son|punpun|phalgu|ganga|brahmaputra|godavari|narmada|kaveri|damodar|"
    r"curzon|dalhousie|cornwallis|wellesley|lytton|ripon|mountbatten|linlithgow|irwin|"
    r"inc\s+session|buddhist\s+council|jain\s+council|finance\s+commission|"
    r"election\s+commission|niti\s+aayog|gst\s+council|panchayati\s+raj|"
    r"champaran|non-cooperation|civil\s+disobedience|quit\s+india|1857|swadeshi|"
    r"insulin|thyroxine|adrenaline|hemoglobin|mitochondria|chloroplast|"
    r"plaster\s+of\s+paris|baking\s+soda|washing\s+soda|bleaching\s+powder|"
    r"aqua\s+regia|brass|bronze|repo\s+rate|crr|slr|fiscal\s+deficit|cpi|wpi|"
    r"isro|chandrayaan|aditya-l1|gaganyaan|ramsar|g20|brics|nobel|padma)\b",
    re.I,
)


def _clean_concept_text(stem: str) -> str:
    cleaned = BOILERPLATE_PHRASES_RE.sub(" ", str(stem or ""))
    anchors = [re.sub(r"\s+", "_", m.group(0).lower().strip()) for m in ENTITY_ANCHOR_RE.finditer(cleaned)]
    # Repeat domain anchors twice so clustering binds tightly to testable concepts
    anchor_str = " ".join(anchors + anchors)
    return re.sub(r"\s+", " ", f"{cleaned} {anchor_str}").strip()


def mine_unit_repeat_clusters(
    classified_df: pd.DataFrame,
    unit_ids: List[str],
    distance_threshold: float = 0.58,
    seed: int = 42,
    cycle_groups_by_cycle: Optional[Dict[str, str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Groups boilerplate-filtered, entity-anchored static/contemporary-static stems within each unit
    via FeatureUnion(word (1,2)-gram + char_wb (3,5)-gram) + SVD + AgglomerativeClustering.
    Requires >= 2 distinct cycle_groups (so paired re-exams alone do not count as multi-cycle repeats).
    """
    from typing import Optional as _Opt  # noqa: F401

    active = classified_df[~classified_df["is_deleted"].astype(bool)].copy()
    if "temporality_class" in active.columns:
        active = active[active["temporality_class"].astype(str) != "PURE_CURRENT_AFFAIRS"].copy()
    cg_map = cycle_groups_by_cycle or {}
    active["_cycle_group"] = active["exam_cycle"].astype(str).map(lambda c: cg_map.get(c, c))
    clusters_by_unit: Dict[str, List[Dict[str, Any]]] = {uid: [] for uid in unit_ids}

    for uid in unit_ids:
        u_df = active[active["unit_id"] == uid].copy()
        if len(u_df) < 2 or u_df["_cycle_group"].nunique() < 2:
            continue

        raw_stems = u_df["stem_norm"].fillna("").astype(str).tolist()
        stems = [_clean_concept_text(s) for s in raw_stems]
        non_empty = [s for s in stems if len(s.strip()) >= 5]
        if len(non_empty) < 2:
            continue

        word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        union = FeatureUnion([("word", word_vec), ("char", char_vec)])
        X = union.fit_transform(stems)
        terms = word_vec.get_feature_names_out()
        X_word = X[:, : len(terms)]

        if X.shape[0] >= 4 and X.shape[1] >= 4:
            n_comp = min(20, X.shape[0] - 1, X.shape[1] - 1)
            if n_comp >= 2:
                svd = TruncatedSVD(n_components=n_comp, random_state=seed)
                Z = svd.fit_transform(X)
            else:
                Z = X.toarray()
        else:
            Z = X.toarray()

        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        Z_safe = np.where(norms > 1e-9, Z / np.maximum(norms, 1e-9), 0.0)
        dist_mat = np.clip(cosine_distances(Z_safe), 0.0, 2.0)

        model = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=distance_threshold,
        )
        labels = model.fit_predict(dist_mat)
        u_df["cluster_label"] = labels

        repeat_list: List[Dict[str, Any]] = []
        for clabel, grp in u_df.groupby("cluster_label"):
            cycle_groups_list = sorted(grp["_cycle_group"].unique().tolist())
            cycles = sorted(grp["exam_cycle"].unique().tolist())
            if len(cycle_groups_list) < 2:
                continue

            idxs = np.where(labels == clabel)[0]
            mean_tfidf = np.asarray(X_word[idxs].mean(axis=0)).ravel()
            top_k = np.argsort(-mean_tfidf)[:18]
            noise_toks = {
                "correct", "statement", "statements", "following", "according", "did",
                "held", "declared", "year", "written", "used", "known", "place",
                "respectively", "pairs", "ong", "ofthe", "state", "states", "sute",
                "pmporfion", "farnous", "lis",
            }
            clean_labels: List[str] = []
            seen_tokens = set()
            for ti in top_k:
                if mean_tfidf[ti] <= 0:
                    continue
                t_str = str(terms[ti]).replace("_", " ").strip()
                if BOILERPLATE_PHRASES_RE.search(t_str):
                    continue
                toks = t_str.split()
                if not toks or any(len(tok) > 22 for tok in toks):
                    continue
                if len(set(toks)) < len(toks):
                    continue
                if all(tok in noise_toks for tok in toks):
                    continue
                if len(toks) == 1 and toks[0].isdigit() and not (1700 <= int(toks[0]) <= 2035):
                    continue
                if all(tok in seen_tokens or tok in noise_toks for tok in toks):
                    continue
                if t_str not in clean_labels:
                    clean_labels.append(t_str)
                    seen_tokens.update(tok for tok in toks if tok not in noise_toks)
                if len(clean_labels) >= 3:
                    break
            theme_label = ", ".join(clean_labels) or "Recurring Concept"
            matched_st = str(grp["subtopic_id"].value_counts().index[0]) if "subtopic_id" in grp.columns else ""

            member_pyqs = [
                {
                    "exam_cycle": str(r["exam_cycle"]),
                    "q_num": int(r["q_num"]),
                    "question_text": str(r["question_text"])[:240],
                    "correct_answer": (str(r["correct_answer"]) if pd.notna(r.get("correct_answer")) and str(r.get("correct_answer")).strip() else None),
                    "subtopic_id": str(r.get("subtopic_id", "")),
                }
                for _, r in grp.iterrows()
            ]
            repeat_list.append({
                "cluster_id": f"{uid}_C{int(clabel):02d}",
                "theme_label": theme_label,
                "matched_subtopic_id": matched_st,
                "repeat_cycle_count": len(cycle_groups_list),
                "total_questions": int(len(grp)),
                "exam_cycles_list": cycles,
                "cycle_groups_list": cycle_groups_list,
                "member_pyqs": member_pyqs,
            })

        repeat_list.sort(key=lambda c: (-c["repeat_cycle_count"], -c["total_questions"], c["theme_label"]))
        clusters_by_unit[uid] = repeat_list

    return clusters_by_unit


def compute_repeatability_stats(
    classified_df: pd.DataFrame,
    clusters_by_unit: Dict[str, List[Dict[str, Any]]],
    unit_ids: List[str],
    subtopic_ids: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Computes repeat_cluster_rate, repeat_cluster_count, and top_recurring_anchors per unit and subtopic."""
    active = classified_df[~classified_df["is_deleted"].astype(bool)].copy()
    if "temporality_class" in active.columns:
        non_ca = active[active["temporality_class"].astype(str) != "PURE_CURRENT_AFFAIRS"]
    else:
        non_ca = active

    unit_stats: Dict[str, Dict[str, Any]] = {}
    st_anchors: Dict[str, List[str]] = {st: [] for st in subtopic_ids}
    st_rep_qs: Dict[str, set] = {st: set() for st in subtopic_ids}
    st_cl_cnt: Dict[str, int] = {st: 0 for st in subtopic_ids}

    for uid in unit_ids:
        u_non_ca = non_ca[non_ca["unit_id"] == uid]
        cls = clusters_by_unit.get(uid, [])
        rep_keys = set()
        anchors = []
        for cl in cls:
            anchors.append(f"{cl['theme_label']} ({','.join(cl.get('cycle_groups_list', cl['exam_cycles_list']))})")
            for mq in cl.get("member_pyqs", []):
                qk = (mq["exam_cycle"], mq["q_num"])
                rep_keys.add(qk)
                mst = str(mq.get("subtopic_id", ""))
                if mst in st_rep_qs:
                    st_rep_qs[mst].add(qk)
            mst0 = str(cl.get("matched_subtopic_id", ""))
            if mst0 in st_cl_cnt:
                st_cl_cnt[mst0] += 1
                st_anchors[mst0].append(f"{cl['theme_label']} ({','.join(cl.get('cycle_groups_list', cl['exam_cycles_list']))})")
        unit_stats[uid] = {
            "repeat_cluster_count": len(cls),
            "repeat_cluster_rate": round(len(rep_keys) / max(1, len(u_non_ca)), 4),
            "top_recurring_anchors": anchors[:4],
        }

    subtopic_stats: Dict[str, Dict[str, Any]] = {}
    for st in subtopic_ids:
        st_non_ca = non_ca[non_ca["subtopic_id"] == st]
        subtopic_stats[st] = {
            "repeat_cluster_count": st_cl_cnt.get(st, 0),
            "repeat_cluster_rate": round(len(st_rep_qs.get(st, set())) / max(1, len(st_non_ca)), 4),
            "top_recurring_anchors": st_anchors.get(st, [])[:3],
        }

    return {"units": unit_stats, "subtopics": subtopic_stats}
