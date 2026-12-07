"""
core/classification/bihar_tagger.py
Orthogonal Bihar Context & Dimension Tagger using data/registry/bihar_gazetteer.yaml.
Never alters primary_subject_id; prevents double-counting while quantifying Total Bihar Footprint.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from core.classification.text_cleaner import normalize_text


DIMENSION_ORDER = [
    "HISTORY",
    "GEOGRAPHY",
    "ECONOMY_BUDGET",
    "POLITY",
    "CULTURE_PERSONALITIES",
]


class BiharContextTagger:
    def __init__(self, bihar_gazetteer: Dict[str, Any]):
        self.gaz = bihar_gazetteer or {}
        self.districts = [str(d).lower() for d in self.gaz.get("districts_38", [])]
        self.dimensions: Dict[str, List[str]] = {
            k: [str(v).lower() for v in vals]
            for k, vals in (self.gaz.get("dimensions", {}) or {}).items()
        }

    @staticmethod
    def _matches(text_low: str, terms: List[str]) -> List[str]:
        hits = []
        for t in terms:
            if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text_low):
                hits.append(t)
        return hits

    def tag(
        self,
        question_text: str,
        option_a: str,
        option_b: str,
        option_c: str,
        option_d: str,
        primary_subject_id: str,
        is_current_affairs: bool,
    ) -> Dict[str, Any]:
        full_low = normalize_text(f"{question_text} {option_a} {option_b} {option_c} {option_d}").lower()

        dim_scores: Dict[str, int] = {}
        matched_terms: List[str] = []
        for dim, terms in self.dimensions.items():
            hits = self._matches(full_low, terms)
            if hits:
                dim_scores[dim] = len(hits)
                matched_terms.extend(hits)

        district_hits = self._matches(full_low, self.districts)
        matched_terms.extend(district_hits)

        # WP24.2: Trans-boundary river guard for national Geography questions without Bihar scope
        transboundary_rivers = {"son river", "sone river", "damodar", "ghaghara", "gandak", "karmanasa"}
        if (
            primary_subject_id == "GEOGRAPHY"
            and not district_hits
            and "bihar" not in full_low
            and set(matched_terms).issubset(transboundary_rivers)
        ):
            matched_terms = []
            dim_scores = {}

        is_bihar = bool(dim_scores or district_hits or primary_subject_id == "BIHAR_SPECIAL")

        if not is_bihar:
            return {
                "is_bihar_context": False,
                "bihar_dimension": "NONE",
                "bihar_matched_terms": [],
            }

        if is_current_affairs:
            chosen_dim = "CURRENT_AFFAIRS"
        elif primary_subject_id in {"HISTORY", "GEOGRAPHY", "POLITY"}:
            chosen_dim = primary_subject_id
        elif primary_subject_id == "ECONOMY":
            chosen_dim = "ECONOMY_BUDGET"
        else:
            specific = {k: v for k, v in dim_scores.items() if k in DIMENSION_ORDER}
            if specific:
                chosen_dim = max(specific.keys(), key=lambda d: specific[d])
            elif primary_subject_id == "BIHAR_SPECIAL":
                chosen_dim = "CULTURE_PERSONALITIES"
            else:
                chosen_dim = "CURRENT_AFFAIRS" if is_current_affairs else "GEOGRAPHY"

        return {
            "is_bihar_context": True,
            "bihar_dimension": chosen_dim,
            "bihar_matched_terms": sorted(set(matched_terms)),
        }
