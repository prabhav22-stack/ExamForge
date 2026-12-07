"""
core/classification/eduteria_tagger.py
WP24.8.2: Deterministic, Zero-LLM EduTeria Chapter-Tag Classifier.
Assigns `eduteria_chapter_tag` (and `eduteria_bihar_tag` when `is_bihar_context=True`)
to every active question in `bpsc_classified_corpus.csv` using canonical
`(subject_id, unit_id, subtopic_id)` + lexical/entity disambiguators from
`data/registry/eduteria_tag_map.yaml`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from core.syllabus.registry import CanonicalBPSCRegistry


class EduTeriaChapterTagger:
    """100% deterministic secondary chapter-tag classifier aligned to EduTeria's 120 tags."""

    def __init__(self, registry: CanonicalBPSCRegistry):
        self.registry = registry
        self.tag_map = registry.eduteria_tag_map or {}
        self.chapters: Dict[str, Dict[str, Any]] = self.tag_map.get("chapters", {}) or {}
        self.bihar_slices: List[Dict[str, Any]] = self.tag_map.get("bihar_special_slices", []) or []
        self.ma_tag = str((self.tag_map.get("mental_ability_tag") or {}).get("tag", "Mathematics and Reasoning"))

        # Pre-index eligible tags by subtopic_id, unit_id, and subject_id
        self.tags_by_subtopic: Dict[str, List[str]] = {}
        self.tags_by_unit: Dict[str, List[str]] = {}
        self.tags_by_subject: Dict[str, List[str]] = {}

        for tag_name, info in self.chapters.items():
            sid = str(info.get("subject_id", "")).strip()
            self.tags_by_subject.setdefault(sid, []).append(tag_name)
            for uid in info.get("unit_ids", []) or []:
                self.tags_by_unit.setdefault(str(uid).strip(), []).append(tag_name)
            for stid in info.get("subtopic_ids", []) or []:
                self.tags_by_subtopic.setdefault(str(stid).strip(), []).append(tag_name)

    @staticmethod
    def _score_cues(text_low: str, cues: List[str]) -> int:
        hits = 0
        for c in cues:
            cl = str(c).strip().lower()
            if not cl:
                continue
            if cl in text_low:
                hits += 2 if len(cl.split()) >= 2 else 1
        return hits

    def assign_bihar_slice(
        self,
        subject_id: str,
        unit_id: str,
        text_low: str,
    ) -> str:
        if subject_id == "CURRENT_AFFAIRS":
            if unit_id == "CA_BUDGET_SURVEY" or "budget" in text_low or "economic survey" in text_low:
                return "Bihar Economic Survey and Budget"
            return "Bihar Current Affairs"
        if subject_id == "HISTORY" or unit_id == "BHR_HISTORY_CULTURE":
            return "History of Bihar"
        if unit_id == "BHR_GEO_AGRO_MINERALS" or subject_id == "GEOGRAPHY":
            return "Geography of Bihar"
        if unit_id == "BHR_CENSUS_DISTRICTS_ADMIN":
            if any(k in text_low for k in ["census", "literacy", "sex ratio", "population density", "decadal"]):
                return "Census of Bihar"
            return "Polity of Bihar"
        if subject_id == "POLITY":
            return "Polity of Bihar"
        if subject_id == "ECONOMY":
            return "Bihar Economic Survey and Budget"
        return "History of Bihar"

    def assign_tag(
        self,
        subject_id: str,
        unit_id: str,
        subtopic_id: str,
        full_text: str,
        is_bihar_context: bool = False,
    ) -> Tuple[str, str]:
        """Returns `(eduteria_chapter_tag, eduteria_bihar_tag)`."""
        text_low = str(full_text or "").lower()
        bihar_tag = self.assign_bihar_slice(subject_id, unit_id, text_low) if is_bihar_context else ""

        if subject_id == "MENTAL_ABILITY":
            return self.ma_tag, bihar_tag

        # For pure BIHAR_SPECIAL static units, map to the matching Bihar Special slice
        if subject_id == "BIHAR_SPECIAL":
            return bihar_tag or "History of Bihar", bihar_tag or "History of Bihar"

        # Candidate tags: subtopic matches first, then unit matches, then subject matches
        cands = list(dict.fromkeys(
            self.tags_by_subtopic.get(subtopic_id, [])
            + self.tags_by_unit.get(unit_id, [])
        ))
        if not cands:
            cands = list(self.tags_by_subject.get(subject_id, []))
        if not cands:
            return "Miscellaneous", bihar_tag

        if len(cands) == 1:
            return cands[0], bihar_tag

        best_tag = cands[0]
        best_score = -1
        for tag_name in cands:
            info = self.chapters.get(tag_name, {})
            cues = info.get("cues", []) or []
            sc = self._score_cues(text_low, cues)
            # Small bonus if subtopic matches directly
            if subtopic_id in (info.get("subtopic_ids", []) or []):
                sc += 1
            # Slight penalty on catch-all Miscellaneous unless no specific cue matches
            if tag_name.startswith("Miscellaneous") and sc == 0:
                sc = -1
            if sc > best_score:
                best_score = sc
                best_tag = tag_name

        return best_tag, bihar_tag

    def tag_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        tags: List[str] = []
        bhr_tags: List[str] = []
        for _, r in out.iterrows():
            if bool(r.get("is_deleted", False)):
                tags.append("")
                bhr_tags.append("")
                continue
            full_txt = " ".join(
                str(r.get(c, "") or "")
                for c in ["question_text", "option_a", "option_b", "option_c", "option_d"]
            )
            t, bt = self.assign_tag(
                subject_id=str(r.get("subject_id", "")),
                unit_id=str(r.get("unit_id", "")),
                subtopic_id=str(r.get("subtopic_id", "")),
                full_text=full_txt,
                is_bihar_context=bool(r.get("is_bihar_context", False)),
            )
            tags.append(t)
            bhr_tags.append(bt)
        out["eduteria_chapter_tag"] = tags
        out["eduteria_bihar_tag"] = bhr_tags
        return out
