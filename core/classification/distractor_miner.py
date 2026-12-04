"""
core/classification/distractor_miner.py
WP17: Distractor / Wrong-Option Entity Mining & Distractor-to-Stem Promotion Telemetry.
Isolates wrong options on 70th/70th_reexam/71st via official final answer keys.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import yaml


ENTITY_PATTERNS = [
    re.compile(r"\bArticle\s+\d+[A-Z]?\b", re.I),
    re.compile(r"\b(?:42nd|44th|52nd|61st|73rd|74th|86th|91st|101st|102nd|103rd|104th|105th|106th)\s+Amendment\b", re.I),
    re.compile(r"\bVitamin\s+[A-EK][0-9]*\b", re.I),
    re.compile(r"\b(?:Regulating|Charter|Government of India|Indian Councils)\s+Act\b", re.I),
    re.compile(r"\b(?:Sarkaria|Punchhi|Mandal|Swaran Singh|Verma|Kothari|Balwant Rai|Ashok Mehta|Narasimham|Kelkar)\s+Committee\b", re.I),
    re.compile(r"\b(?:Gandak|Kosi|Bagmati|Kamla|Mahananda|Son|Punpun|Phalgu|Karmanasa|Ghaghara|Damodar|Subarnarekha)\b", re.I),
    re.compile(r"\b(?:Bauxite|Mica|Pyrite|Limestone|Quartzite|Dolomite|Coal|Uranium)\b", re.I),
    re.compile(r"\b(?:Newton|Joule|Watt|Pascal|Hertz|Ohm|Ampere|Volt|Coulomb|Decibel|Dioptre|Tesla|Weber)\b", re.I),
    re.compile(r"\b(?:Beri-?beri|Scurvy|Rickets|Pellagra|Goitre|Anaemia|Night blindness)\b", re.I),
]

PROPER_ENTITY_RE = re.compile(r"\b([A-Z][a-z]{3,}(?:\s+[A-Z][a-z]{3,}){0,2})\b")
STOP_PROPER = frozenset({
    "None", "More", "Both", "Neither", "Only", "Which", "Following", "Statement", "Statements",
    "Correct", "Incorrect", "Above", "Below", "India", "Indian", "Bihar", "State", "Given", "Select",
})


def _load_extra_entities(priors_path: Optional[Path], gazetteer_path: Optional[Path]) -> List[re.Pattern]:
    pats: List[re.Pattern] = []
    if priors_path and priors_path.exists():
        with open(priors_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        for r in data.get("rules", []):
            p = str(r.get("pattern", "")).strip()
            if p:
                pats.append(re.compile(p, re.I))
    if gazetteer_path and gazetteer_path.exists():
        with open(gazetteer_path, "r", encoding="utf-8") as f:
            g = yaml.safe_load(f) or {}
        for key in ("districts", "rivers", "freedom_fighters", "schemes"):
            for val in g.get(key, []):
                s = str(val).strip()
                if len(s) >= 4:
                    pats.append(re.compile(rf"\b{re.escape(s)}\b", re.I))
    return pats


def extract_entities(text: str, extra_pats: Optional[List[re.Pattern]] = None) -> Set[str]:
    if not text:
        return set()
    found: Set[str] = set()
    for pat in ENTITY_PATTERNS + (extra_pats or []):
        for m in pat.findall(text):
            val = re.sub(r"\s+", " ", str(m)).strip()
            if len(val) >= 3:
                found.add(val.lower())
    for m in PROPER_ENTITY_RE.findall(text):
        if m.split()[0] not in STOP_PROPER and len(m) >= 5:
            found.add(m.lower())
    return found


def mine_distractor_watchlist(
    classified_df: pd.DataFrame,
    subtopic_tiers: Dict[str, str],
    cycle_groups_by_cycle: Dict[str, str],
    ordered_cycle_groups: List[str],
    priors_path: Optional[Path] = None,
    gazetteer_path: Optional[Path] = None,
) -> Dict[str, Any]:
    extra_pats = _load_extra_entities(priors_path, gazetteer_path)
    df = classified_df[~classified_df["is_deleted"].astype(bool)].copy()

    stem_ents_by_group: Dict[str, Set[str]] = {g: set() for g in ordered_cycle_groups}
    opt_only_ents_by_group: Dict[str, Set[str]] = {g: set() for g in ordered_cycle_groups}
    all_asked_stems: Set[str] = set()
    wrong_opt_records: List[Dict[str, Any]] = []

    opt_cols = {"A": "option_a", "B": "option_b", "C": "option_c", "D": "option_d"}
    recent_cycles = {"70th", "70th_reexam", "71st"}

    for _, row in df.iterrows():
        cyc = str(row.get("exam_cycle", ""))
        grp = cycle_groups_by_cycle.get(cyc, cyc)
        stem = str(row.get("question_text", "") or "")
        s_ents = extract_entities(stem, extra_pats)
        all_asked_stems |= s_ents
        if grp in stem_ents_by_group:
            stem_ents_by_group[grp] |= s_ents

        ca = str(row.get("correct_answer") or "").strip().upper()
        # Isolate wrong options cleanly when official key is available
        if ca in opt_cols:
            wrong_texts = [str(row.get(col) or "") for k, col in opt_cols.items() if k != ca]
        else:
            wrong_texts = [str(row.get(col) or "") for col in opt_cols.values()]

        w_ents: Set[str] = set()
        for wt in wrong_texts:
            w_ents |= extract_entities(wt, extra_pats)
        w_only = w_ents - s_ents
        if grp in opt_only_ents_by_group:
            opt_only_ents_by_group[grp] |= w_only

        if cyc in recent_cycles:
            stid = str(row.get("subtopic_id", ""))
            tier = subtopic_tiers.get(stid, "C")
            for ent in sorted(w_only):
                wrong_opt_records.append({
                    "entity": ent,
                    "exam_cycle": cyc,
                    "q_num": int(row.get("q_num", 0)),
                    "subject_id": str(row.get("subject_id", "")),
                    "unit_id": str(row.get("unit_id", "")),
                    "subtopic_id": stid,
                    "subtopic_tier": tier,
                })

    # Empirical Distractor-to-Stem Promotion Rate across 68th..71st
    promo_rates: List[float] = []
    for gi in range(2, len(ordered_cycle_groups)):
        g_curr = ordered_cycle_groups[gi]
        prev_opt_only = (opt_only_ents_by_group[ordered_cycle_groups[gi - 1]] | opt_only_ents_by_group[ordered_cycle_groups[gi - 2]]) - (
            stem_ents_by_group[ordered_cycle_groups[gi - 1]] | stem_ents_by_group[ordered_cycle_groups[gi - 2]]
        )
        if prev_opt_only:
            promoted = len(prev_opt_only & stem_ents_by_group[g_curr])
            promo_rates.append(promoted / float(len(prev_opt_only)))
    avg_promo_rate = float(sum(promo_rates) / len(promo_rates)) if promo_rates else 0.0

    # Keep ONLY unasked wrong-option entities (never appeared in any historical main stem)
    watchlist: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in wrong_opt_records:
        ent = rec["entity"]
        if ent in all_asked_stems:
            continue
        key = (ent, rec["subtopic_id"])
        if key not in watchlist:
            watchlist[key] = {
                **rec,
                "distractor_appearances": 1,
                "cycles_seen": [rec["exam_cycle"]],
            }
        else:
            watchlist[key]["distractor_appearances"] += 1
            if rec["exam_cycle"] not in watchlist[key]["cycles_seen"]:
                watchlist[key]["cycles_seen"].append(rec["exam_cycle"])

    tier_order = {"S": 0, "A": 1, "B": 2, "C": 3}
    rows_out = sorted(
        watchlist.values(),
        key=lambda r: (tier_order.get(r["subtopic_tier"], 3), -r["distractor_appearances"], r["entity"]),
    )
    for r in rows_out:
        r["cycles_seen"] = ",".join(r["cycles_seen"])

    return {
        "distractor_to_stem_promotion_rate": round(avg_promo_rate, 4),
        "total_unasked_watchlist_entities": len(rows_out),
        "watchlist": rows_out,
    }
