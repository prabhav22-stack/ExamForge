"""
core/booklets/booklet_indexer.py
WP22.4: Coverage-Masked Deterministic BookletScorer over Stream A (clean_text only).

Aggregates clean curriculum chunks (zero PYQ tags, zero watermarks) to canonical
unit_id profiles using BM25 + sublinear word/char_wb TF-IDF, strictly masked by
booklet coverage from booklet_chapter_map.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.classification.text_cleaner import tokenize_bm25
from core.syllabus.registry import CanonicalBPSCRegistry


class BookletScorer:
    """
    Deterministic retrieval scorer over Stream A (clean_text only).
    Uncovered units (e.g. MENTAL_ABILITY, National/Intl CA) always receive 0.0.
    """

    def __init__(
        self,
        booklet_index_path: Path,
        registry: CanonicalBPSCRegistry,
    ):
        self.registry = registry
        self.unit_ids = [u["unit_id"] for u in registry.get_units(include_ca=True)]
        self.unit_to_idx = {uid: i for i, uid in enumerate(self.unit_ids)}
        self.covered_units: Set[str] = registry.get_booklet_covered_units()
        self.covered_mask = np.array([uid in self.covered_units for uid in self.unit_ids], dtype=bool)
        self.ready = False

        if not booklet_index_path.exists():
            return

        df_idx = pd.read_parquet(booklet_index_path)
        if df_idx.empty:
            return

        chapter_map = registry.get_booklet_chapter_map().get("booklets", {})
        unit_texts: Dict[str, List[str]] = {uid: [] for uid in self.unit_ids}

        for _, row in df_idx.iterrows():
            bid = str(row.get("booklet_id", ""))
            ch_num = int(row.get("chapter_num", 0))
            c_cfg = (chapter_map.get(bid, {}).get("chapters", {}) or {}).get(ch_num)
            if not c_cfg:
                c_cfg = (chapter_map.get(bid, {}).get("chapters", {}) or {}).get(str(ch_num))
            if not c_cfg:
                continue
            uid = str(c_cfg.get("unit_id", "")).strip()
            if uid in unit_texts:
                txt = str(row.get("clean_text", "") or "").strip()
                if txt:
                    unit_texts[uid].append(txt)

        # Build aligned unit corpus (only covered units have non-empty docs)
        self.unit_docs: List[str] = []
        self.unit_tokens: List[List[str]] = []
        for uid in self.unit_ids:
            doc = "\n".join(unit_texts[uid]) if uid in self.covered_units else ""
            self.unit_docs.append(doc)
            toks = tokenize_bm25(doc) if doc else ["__uncovered_placeholder__"]
            self.unit_tokens.append(toks)

        if not any(self.covered_mask):
            return

        self.bm25 = BM25Okapi(self.unit_tokens)
        self.vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_features=25000,
            stop_words="english",
        )
        self.X_units = self.vec.fit_transform([d if d else " " for d in self.unit_docs])
        self.ready = True

    def score_units(self, query_text: str, allowed_unit_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Returns a [0, 1]-normalized score vector over `self.unit_ids`.
        Uncovered units ALWAYS get 0.0.
        """
        n_u = len(self.unit_ids)
        if not self.ready or not query_text or not query_text.strip():
            return np.zeros(n_u, dtype=float)

        mask = self.covered_mask.copy()
        if allowed_unit_mask is not None:
            mask = mask & allowed_unit_mask

        if not np.any(mask):
            return np.zeros(n_u, dtype=float)

        q_toks = tokenize_bm25(query_text)
        bm25_raw = np.array(self.bm25.get_scores(q_toks), dtype=float)
        bm25_masked = np.where(mask, bm25_raw, 0.0)
        max_b = float(np.max(bm25_masked))
        bm25_norm = bm25_masked / max_b if max_b > 0 else np.zeros(n_u, dtype=float)

        q_vec = self.vec.transform([query_text])
        cos_raw = cosine_similarity(q_vec, self.X_units).ravel()
        cos_masked = np.where(mask, cos_raw, 0.0)
        max_c = float(np.max(cos_masked))
        cos_norm = cos_masked / max_c if max_c > 0 else np.zeros(n_u, dtype=float)

        combined = 0.45 * bm25_norm + 0.55 * cos_norm
        return np.where(mask, combined, 0.0)
