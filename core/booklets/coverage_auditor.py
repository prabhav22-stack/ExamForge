"""
core/booklets/coverage_auditor.py
WP22.5: Booklet Blind-Spot Auditor & Page-Mapped ROI Density Calculator.

Cross-references distractor watchlist (distractor_miner.py) & repeat-concept
clusters (concept_miner.py) against Stream A (booklet_index.parquet) to export
data/processed/booklet_blind_spots.csv, and computes exact booklet_refs +
ROI density (forecasted_72nd_mean / booklet_pages) per unit & subtopic.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from core.syllabus.registry import CanonicalBPSCRegistry


def compute_booklet_page_map_and_roi(
    booklet_index_path: Path,
    registry: CanonicalBPSCRegistry,
    unit_forecast_units: List[Dict[str, Any]],
    subtopic_matrix: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Computes exact PDF page-range citations (`booklet_refs`) and ROI density
    (`expected_q_reconciled / total_pages`) per canonical unit & subtopic.
    """
    if not booklet_index_path.exists():
        return {"unit_refs": {}, "subtopic_refs": {}, "unit_roi_table": [], "covered_units": []}

    df_idx = pd.read_parquet(booklet_index_path)
    if df_idx.empty:
        return {"unit_refs": {}, "subtopic_refs": {}, "unit_roi_table": [], "covered_units": []}

    chapter_map = registry.get_booklet_chapter_map().get("booklets", {})

    # Aggregate chapter page spans from Stream A
    ch_spans: Dict[tuple, Dict[str, Any]] = {}
    for _, row in df_idx.iterrows():
        bid = str(row.get("booklet_id", ""))
        ch_num = int(row.get("chapter_num", 0))
        key = (bid, ch_num)
        p_s = int(row.get("printed_page_start", row.get("page_start", 1)))
        p_e = int(row.get("printed_page_end", row.get("page_end", p_s)))
        pdf_p_s = int(row.get("page_start", p_s))
        pdf_p_e = int(row.get("page_end", p_e))
        if key not in ch_spans:
            ch_spans[key] = {
                "booklet_id": bid,
                "pdf_name": str(row.get("pdf_name", bid)),
                "chapter_num": ch_num,
                "chapter_title": str(row.get("chapter_title", "")),
                "page_start": p_s,
                "page_end": p_e,
                "pdf_page_start": pdf_p_s,
                "pdf_page_end": pdf_p_e,
            }
        else:
            ch_spans[key]["page_start"] = min(ch_spans[key]["page_start"], p_s)
            ch_spans[key]["page_end"] = max(ch_spans[key]["page_end"], p_e)
            ch_spans[key]["pdf_page_start"] = min(ch_spans[key]["pdf_page_start"], pdf_p_s)
            ch_spans[key]["pdf_page_end"] = max(ch_spans[key]["pdf_page_end"], pdf_p_e)

    unit_refs: Dict[str, List[Dict[str, Any]]] = {}
    subtopic_refs: Dict[str, List[Dict[str, Any]]] = {}

    for (bid, ch_num), span in sorted(ch_spans.items()):
        c_cfg = (chapter_map.get(bid, {}).get("chapters", {}) or {}).get(ch_num)
        if not c_cfg:
            c_cfg = (chapter_map.get(bid, {}).get("chapters", {}) or {}).get(str(ch_num))
        if not c_cfg:
            continue
        pages = max(1, span["page_end"] - span["page_start"] + 1)
        short_label = bid.replace("_UDAAN", "").replace("_QRB", "").replace("_", " ").title()
        ref = {
            "booklet_id": bid,
            "booklet_label": short_label,
            "pdf_name": span["pdf_name"],
            "chapter_num": ch_num,
            "chapter_title": span["chapter_title"],
            "page_start": span["page_start"],
            "page_end": span["page_end"],
            "pdf_page_start": span["pdf_page_start"],
            "pdf_page_end": span["pdf_page_end"],
            "pages": pages,
            "citation": f"{short_label} Ch.{ch_num} pp.{span['page_start']}–{span['page_end']}",
        }
        uid = str(c_cfg.get("unit_id", "")).strip()
        if uid:
            unit_refs.setdefault(uid, []).append(ref)
        for stid in c_cfg.get("subtopic_ids", []) or []:
            subtopic_refs.setdefault(str(stid).strip(), []).append(ref)

    # WP29.1.3: Automatically compute every parent unit's Booklet Refs as deterministic sorted union
    # of its direct refs and all child subtopics' booklet citations.
    for _, st_row in registry.df_subtopics.iterrows():
        stid = str(st_row["subtopic_id"]).strip()
        p_uid = str(st_row["unit_id"]).strip()
        for ref in subtopic_refs.get(stid, []):
            unit_refs.setdefault(p_uid, []).append(ref)

    def _dedup_sort_refs(refs_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen: Dict[tuple, Dict[str, Any]] = {}
        for r in refs_list:
            k = (str(r["booklet_id"]), int(r["chapter_num"]))
            if k not in seen:
                seen[k] = r
        return [seen[k] for k in sorted(seen.keys())]

    unit_refs = {uid: _dedup_sort_refs(rlist) for uid, rlist in unit_refs.items()}
    subtopic_refs = {stid: _dedup_sort_refs(rlist) for stid, rlist in subtopic_refs.items()}

    unit_roi_table: List[Dict[str, Any]] = []
    for u in unit_forecast_units:
        uid = u["unit_id"]
        refs = unit_refs.get(uid, [])
        tot_pages = sum(r["pages"] for r in refs)
        exp_q = float(u.get("expected_q_reconciled", u.get("expected_yield", 0.0)))
        roi = round(exp_q / tot_pages, 4) if tot_pages > 0 else 0.0
        unit_roi_table.append({
            "unit_id": uid,
            "subject_id": u["subject_id"],
            "expected_q_reconciled": round(exp_q, 4),
            "booklet_pages": int(tot_pages),
            "booklet_roi_density": roi,
            "booklet_citations": "; ".join(r["citation"] for r in refs[:4]),
            "is_booklet_covered": tot_pages > 0,
        })
    unit_roi_table.sort(key=lambda x: (-x["booklet_roi_density"], -x["expected_q_reconciled"]))

    return {
        "unit_refs": unit_refs,
        "subtopic_refs": subtopic_refs,
        "unit_roi_table": unit_roi_table,
        "covered_units": sorted(unit_refs.keys()),
    }


def audit_booklet_blind_spots(
    booklet_index_path: Path,
    registry: CanonicalBPSCRegistry,
    distractor_watchlist: List[Dict[str, Any]],
    repeat_clusters: Dict[str, List[Dict[str, Any]]],
    out_csv_path: Path,
) -> Dict[str, Any]:
    """
    Identifies high-yield distractors and repeat-concept themes absent from the 8 booklets.
    """
    covered_units = registry.get_booklet_covered_units()
    all_text_low = ""
    if booklet_index_path.exists():
        df_idx = pd.read_parquet(booklet_index_path)
        all_text_low = "\n".join(df_idx["clean_text"].fillna("").astype(str).tolist()).lower()

    blind_rows: List[Dict[str, Any]] = []

    # 1. Check distractor watchlist entities
    for d in distractor_watchlist:
        ent = str(d.get("entity", "")).strip()
        if len(ent) < 3:
            continue
        pat = re.compile(r"\b" + re.escape(ent.lower()) + r"\b")
        hits = len(pat.findall(all_text_low)) if all_text_low else 0
        if hits == 0:
            uid = str(d.get("unit_id", ""))
            blind_rows.append({
                "item_type": "UNASKED_DISTRACTOR",
                "entity_or_theme": ent,
                "unit_id": uid,
                "subject_id": str(d.get("subject_id", "")),
                "signal_strength": int(d.get("distractor_freq", 1)),
                "booklet_mentions": 0,
                "is_covered_domain": uid in covered_units,
            })

    # 2. Check top repeat-concept clusters
    for uid, clusters in repeat_clusters.items():
        for cl in clusters[:5]:
            theme = str(cl.get("theme_label", "")).strip()
            toks = [t.lower() for t in re.findall(r"[a-zA-Z]{4,}", theme)][:3]
            if not toks:
                continue
            hits = sum(all_text_low.count(t) for t in toks) if all_text_low else 0
            if hits <= 1:
                blind_rows.append({
                    "item_type": "REPEAT_CONCEPT_CLUSTER",
                    "entity_or_theme": theme,
                    "unit_id": uid,
                    "subject_id": registry.get_unit(uid)["subject_id"] if uid in registry.units_by_id else "",
                    "signal_strength": int(cl.get("repeat_cycle_count", 1)),
                    "booklet_mentions": int(hits),
                    "is_covered_domain": uid in covered_units,
                })

    blind_rows.sort(key=lambda r: (-int(r["is_covered_domain"]), -r["signal_strength"], r["entity_or_theme"]))
    df_blind = pd.DataFrame(blind_rows)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_blind.to_csv(out_csv_path, index=False)

    return {
        "total_blind_spots": int(len(df_blind)),
        "covered_domain_blind_spots": int(df_blind["is_covered_domain"].sum()) if not df_blind.empty else 0,
        "top_10_blind_spots": blind_rows[:10],
        "path": str(out_csv_path),
    }
