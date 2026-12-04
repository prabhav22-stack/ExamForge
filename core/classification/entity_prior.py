"""
core/classification/entity_prior.py
WP14: Deterministic Entity-to-Unit/Subtopic Lookup Prior.
Loads data/overrides/entity_subtopic_priors.yaml and provides bounded additive prior boosts.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml


class EntityPriorMatcher:
    def __init__(self, priors_path: Optional[Path] = None):
        self.rules: List[Tuple[re.Pattern, str, str, float]] = []
        if priors_path and priors_path.exists():
            with open(priors_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            for r in data.get("rules", []):
                pat = str(r.get("pattern", "")).strip()
                uid = str(r.get("unit_id", "")).strip()
                stid = str(r.get("subtopic_id", "")).strip()
                wt = float(r.get("weight", 1.0))
                if pat and (uid or stid):
                    self.rules.append((re.compile(pat, re.I), uid, stid, wt))

    def score_units(self, text: str, unit_ids: List[str], max_boost: float = 0.22) -> np.ndarray:
        scores = np.zeros(len(unit_ids), dtype=float)
        if not self.rules or not text:
            return scores
        uid_map = {u: i for i, u in enumerate(unit_ids)}
        for pat, uid, _, wt in self.rules:
            if uid in uid_map and pat.search(text):
                idx = uid_map[uid]
                scores[idx] = min(max_boost, scores[idx] + max_boost * min(1.0, wt))
        return scores

    def score_subtopics(self, text: str, subtopic_ids: List[str], max_boost: float = 0.22) -> np.ndarray:
        scores = np.zeros(len(subtopic_ids), dtype=float)
        if not self.rules or not text:
            return scores
        st_map = {s: i for i, s in enumerate(subtopic_ids)}
        for pat, _, stid, wt in self.rules:
            if stid and stid in st_map and pat.search(text):
                idx = st_map[stid]
                scores[idx] = min(max_boost, scores[idx] + max_boost * min(1.0, wt))
        return scores
