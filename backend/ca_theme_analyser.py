"""
backend/ca_theme_analyser.py
WP42.3: Deterministic Current Affairs Theme Error Analyser (100% zero-LLM).

Aggregates personal CA mistakes across the 10 canonical CA themes, ranks them
with a recency/severity/bleed/vault/bank-weight priority score, surfaces
untouched high-weight themes as BLINDSPOT_UNTOUCHED, and splits CA performance
by Bihar-vs-National context and by era (72nd counterparts vs 69th-71st vs older).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.diagnostics import compute_shrunk_mastery
from backend.error_analyser import attach_mistake_severity, enrich_attempts
from backend.error_schemas import CAThemeAnalysisReport, CAThemeFocusRow, CASplitRow

NEG_PENALTY = 1.0 / 3.0

CA_THEME_LABELS: Dict[str, str] = {
    "CA_BIHAR_STATE": "Bihar State Affairs",
    "CA_BUDGET_SURVEY": "Budgets & Economic Survey",
    "CA_NATIONAL_SCHEMES": "National Schemes & Policy",
    "CA_AWARDS_SPORTS": "Awards, Sports & Honours",
    "CA_SUMMITS_INTL": "Summits & International Affairs",
    "CA_SCI_SPACE_DEFENCE": "Science, Space & Defence",
    "CA_INDICES_REPORTS": "Indices, Reports & Rankings",
    "CA_ENV_CONSERVATION": "Environment & Conservation",
    "CA_APPOINTMENTS_PERSONS": "Appointments & Persons",
    "CA_BOOKS_DAYS_MISC": "Books, Days & Miscellaneous",
}
CANONICAL_CA_THEMES = list(CA_THEME_LABELS.keys())

_RECENT_RE = re.compile(r"^(69|70|71)th", re.IGNORECASE)

_THEME_ACTIONS: Dict[str, str] = {
    "CA_BIHAR_STATE": "Revise Bihar 2026-27: budget highlights, cabinet decisions, schemes, awards and appointments; re-drill missed Bihar counterparts first",
    "CA_BUDGET_SURVEY": "Revise Bihar & Union Budget 2026-27 fiscal deficit, GSDP and top-5 sector allocations; drill missed/unseen counterparts",
    "CA_NATIONAL_SCHEMES": "Revise flagship scheme outlays, targets and nodal ministries; make a 1-page scheme-target table",
    "CA_AWARDS_SPORTS": "Revise 2025-26 awards and sports winners with a winners-list sprint; avoid name-confusion traps",
    "CA_SUMMITS_INTL": "Revise summit venues, hosts and joint declarations for 2026-27; map each summit to one outcome line",
    "CA_SCI_SPACE_DEFENCE": "Revise ISRO/DRDO 2026-27 missions and exercises; separate launch-vehicle facts from payload facts",
    "CA_INDICES_REPORTS": "Build a 1-page 2025-26 Global Indices & Publisher table (index, publisher, India's rank)",
    "CA_ENV_CONSERVATION": "Revise environment days, protected areas and climate summit numbers for 2026-27",
    "CA_APPOINTMENTS_PERSONS": "Revise recent appointments with predecessor/successor pairs; drill confusable names together",
    "CA_BOOKS_DAYS_MISC": "Revise book-author and important-days one-liners in a single flashcard pass",
}


def _is_quarantined(bank_row: pd.Series) -> bool:
    for col in ("qa_disposition", "wp40_verified_status"):
        if col in bank_row.index:
            v = str(bank_row.get(col) or "").upper()
            if "QUARANTIN" in v or "ELIMINATE_OBSOLETE" in v or "OBSOLETE" in v:
                return True
    return False


def _active_bank(bank_df: pd.DataFrame) -> pd.DataFrame:
    if bank_df is None or bank_df.empty:
        return pd.DataFrame(columns=getattr(bank_df, "columns", []))
    df = bank_df.copy()
    mask = pd.Series([True] * len(df), index=df.index)
    for col in ("qa_disposition", "wp40_verified_status"):
        if col in df.columns:
            v = df[col].fillna("").astype(str).str.upper()
            mask &= ~v.str.contains("QUARANTIN|OBSOLETE", regex=True)
    if "is_active_practice" in df.columns:
        act = df["is_active_practice"]
        act_bool = act.astype(bool) if act.dtype == bool else act.fillna(False).astype(str).str.lower().isin(["true", "1", "yes"])
        # Only apply the active filter when the column carries signal.
        if act_bool.any():
            mask &= act_bool
    return df[mask].copy()


def _ca_mask(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=bool)
    subj = df["subject_id"].fillna("").astype(str) if "subject_id" in df.columns else pd.Series([""] * len(df), index=df.index)
    unit = df["unit_id"].fillna("").astype(str) if "unit_id" in df.columns else pd.Series([""] * len(df), index=df.index)
    mask = (subj == "CURRENT_AFFAIRS") | unit.str.startswith("CA_")
    if "is_72nd_ca_counterpart" in df.columns:
        cp = df["is_72nd_ca_counterpart"]
        cp_bool = cp.astype(bool) if cp.dtype == bool else cp.fillna(False).astype(str).str.lower().isin(["true", "1", "yes"])
        mask = mask | cp_bool
    return mask


def _theme_of(unit_value: Any) -> str:
    u = str(unit_value or "").strip()
    return u if u in CA_THEME_LABELS else ""


def _split_row(segment: str, grp: pd.DataFrame) -> CASplitRow:
    if grp is None or grp.empty:
        return CASplitRow(segment=segment)
    out = grp["outcome"].fillna("").astype(str).str.upper() if "outcome" in grp.columns else pd.Series(dtype=str)
    cor = int((out == "CORRECT").sum())
    wrg = int((out == "WRONG").sum())
    blk = int((out == "BLANK_PENALTY").sum())
    skp = int((out == "SKIPPED_E").sum())
    att_scored = cor + wrg
    attempted = cor + wrg + blk
    return CASplitRow(
        segment=segment,
        attempted=int(attempted),
        correct=cor,
        wrong=wrg + blk,
        skipped_e=skp,
        accuracy_pct=round(100.0 * cor / float(att_scored), 1) if att_scored else 0.0,
        error_rate=round(100.0 * (wrg + blk) / float(attempted), 1) if attempted else 0.0,
        net_bleed=round(float(wrg + blk) * NEG_PENALTY, 2),
    )


def compute_ca_theme_analysis(
    attempts_df: pd.DataFrame,
    bank_df: pd.DataFrame,
    vault_df: pd.DataFrame,
    today: Optional[str] = None,
) -> CAThemeAnalysisReport:
    """Aggregate CA mistakes by theme with blindspot flagging and era splits."""
    bank_active = _active_bank(bank_df)
    ca_bank = bank_active[_ca_mask(bank_active)].copy() if not bank_active.empty else bank_active

    # Bank theme maps
    qid_to_theme: Dict[str, str] = {}
    bank72: Dict[str, int] = {t: 0 for t in CANONICAL_CA_THEMES}
    bank_recent: Dict[str, int] = {t: 0 for t in CANONICAL_CA_THEMES}
    bank_by_theme: Dict[str, List[str]] = {t: [] for t in CANONICAL_CA_THEMES}
    if not ca_bank.empty:
        for _, r in ca_bank.iterrows():
            theme = _theme_of(r.get("unit_id"))
            if not theme:
                continue
            qid = str(r.get("question_id"))
            qid_to_theme[qid] = theme
            bank_by_theme[theme].append(qid)
            if bool(r.get("is_72nd_ca_counterpart", False)) is True or str(r.get("is_72nd_ca_counterpart", "")).lower() in {"true", "1"}:
                bank72[theme] += 1
            if _RECENT_RE.search(str(r.get("exam_cycle") or "")):
                bank_recent[theme] += 1

    # Enriched CA attempts with theme column
    att = enrich_attempts(attempts_df, bank_df)
    if not att.empty:
        att = att[_ca_mask(att)].copy()
        att["_theme"] = att["unit_id"].map(_theme_of)
        # Fall back to bank theme by question_id for rows with blank units
        missing = att["_theme"] == ""
        if missing.any():
            att.loc[missing, "_theme"] = att.loc[missing, "question_id"].astype(str).map(qid_to_theme).fillna("")
    att = attach_mistake_severity(att, today=today) if not att.empty else att

    # Shrunk mastery per theme (0.5 prior cold-start)
    mastery_map: Dict[str, float] = {t: 0.5 for t in CANONICAL_CA_THEMES}
    if not att.empty:
        _att_for_mastery = att.copy()
        if "_theme" in _att_for_mastery.columns:
            _att_for_mastery["unit_id"] = _att_for_mastery["_theme"]
        stats = compute_shrunk_mastery(
            attempts_df=_att_for_mastery,
            group_col="unit_id",
            group_ids=CANONICAL_CA_THEMES,
            prior_strength=4.0,
            half_life_days=14.0,
            today=today,
        )
        mastery_map = {t: float(stats.get(t, {}).get("shrunk_mastery", 0.5)) for t in CANONICAL_CA_THEMES}

    # Vault signals per theme
    vault_unres: Dict[str, int] = {t: 0 for t in CANONICAL_CA_THEMES}
    vault_hooks: Dict[str, int] = {t: 0 for t in CANONICAL_CA_THEMES}
    if vault_df is not None and not vault_df.empty and "question_id" in vault_df.columns:
        v = vault_df.copy()
        if "review_stage" in v.columns:
            unres = v[pd.to_numeric(v["review_stage"], errors="coerce").fillna(0) < 3]
        else:
            unres = v
        for qid in unres["question_id"].astype(str):
            th = qid_to_theme.get(qid, "")
            if th:
                vault_unres[th] += 1
        hook_mask = pd.Series([False] * len(v), index=v.index)
        if "is_ca_update_hook" in v.columns:
            hv = v["is_ca_update_hook"]
            hook_mask |= hv.astype(bool) if hv.dtype == bool else hv.fillna(False).astype(str).str.lower().isin(["true", "1", "yes"])
        if "ca_update_note" in v.columns:
            hook_mask |= v["ca_update_note"].fillna("").astype(str).str.strip() != ""
        for qid in v.loc[hook_mask, "question_id"].astype(str):
            th = qid_to_theme.get(qid, "")
            if th:
                vault_hooks[th] += 1

    # Bank weight (normalized 0..1 across themes)
    raw_weights = {t: bank72[t] + 0.5 * bank_recent[t] for t in CANONICAL_CA_THEMES}
    max_w = max(raw_weights.values()) if raw_weights and max(raw_weights.values()) > 0 else 0.0
    theme_weight = {t: (raw_weights[t] / max_w if max_w else 0.0) for t in CANONICAL_CA_THEMES}

    rows: List[CAThemeFocusRow] = []
    for theme in CANONICAL_CA_THEMES:
        grp = att[att["_theme"] == theme] if not att.empty else att
        if grp is None or grp.empty:
            cor = wrg = blk = skp = 0
            severity = 0.0
            sure_misses = 0
            dom_tag = "NONE"
        else:
            out = grp["outcome"].fillna("").astype(str).str.upper()
            cor = int((out == "CORRECT").sum())
            wrg = int((out == "WRONG").sum())
            blk = int((out == "BLANK_PENALTY").sum())
            skp = int((out == "SKIPPED_E").sum())
            severity = round(float(grp["_severity"].sum()), 3) if "_severity" in grp.columns else 0.0
            sure_misses = int(((out == "WRONG") & (grp["confidence_tag"].fillna("").astype(str).str.upper() == "SURE")).sum())
            err_tags = grp.loc[out.isin(["WRONG", "BLANK_PENALTY"]), "error_tag"].fillna("").astype(str).str.upper() if "error_tag" in grp.columns else pd.Series(dtype=str)
            err_tags = err_tags[~err_tags.isin(["", "NONE"])]
            dom_tag = str(err_tags.value_counts().index[0]) if not err_tags.empty else "NONE"

        attempted = cor + wrg + blk
        net_bleed = round(float(wrg + blk) * NEG_PENALTY, 2)
        error_rate = round(100.0 * (wrg + blk) / float(attempted), 1) if attempted else 0.0
        mastery = float(mastery_map.get(theme, 0.5))

        priority = round(
            0.45 * float(severity)
            + 0.25 * float(net_bleed)
            + 0.15 * float(vault_unres[theme])
            + 0.15 * float(theme_weight[theme]) * (1.0 - mastery),
            3,
        )

        if attempted < 3 and bank72[theme] >= 3:
            tier = "BLINDSPOT_UNTOUCHED"
        elif severity >= 4.0 or priority >= 3.0:
            tier = "CRITICAL_THEME"
        elif priority >= 1.0 or (attempted >= 3 and error_rate >= 50.0):
            tier = "HIGH_FOCUS"
        else:
            tier = "ON_TRACK"

        # Drill ids: unresolved wrongs first (severity desc), then unseen 72nd, then unseen recent
        drill: List[str] = []
        seen_qids: set = set()
        if grp is not None and not grp.empty:
            wrong_grp = grp[grp["outcome"].fillna("").astype(str).str.upper().isin(["WRONG", "BLANK_PENALTY"])]
            if "_severity" in wrong_grp.columns:
                wrong_grp = wrong_grp.sort_values("_severity", ascending=False)
            _active_qids = set(ca_bank["question_id"].astype(str)) if not ca_bank.empty else set()
            for qid in wrong_grp["question_id"].astype(str):
                if qid not in seen_qids and qid in _active_qids:
                    drill.append(qid); seen_qids.add(qid)
        solved_qids = set(att["question_id"].astype(str)) if not att.empty else set()
        theme_bank = ca_bank[ca_bank["unit_id"].astype(str) == theme] if not ca_bank.empty else ca_bank
        if theme_bank is not None and not theme_bank.empty:
            cp = theme_bank[theme_bank.get("is_72nd_ca_counterpart", False).astype(bool)] if "is_72nd_ca_counterpart" in theme_bank.columns else theme_bank
            for qid in cp["question_id"].astype(str):
                if qid not in seen_qids and qid not in solved_qids:
                    drill.append(qid); seen_qids.add(qid)
            for qid in theme_bank["question_id"].astype(str):
                if qid not in seen_qids and qid not in solved_qids:
                    drill.append(qid); seen_qids.add(qid)
        drill = drill[:15]

        action = _THEME_ACTIONS[theme]
        if dom_tag == "FACT_GAP" and attempted >= 3:
            action += "; dominant gap is FACT_GAP — use vault flashcards + booklet pages first"
        elif sure_misses >= 2:
            action += f"; {sure_misses} overconfident SURE misses — re-read the source update before re-drilling"
        if tier == "BLINDSPOT_UNTOUCHED":
            action += f"; untouched high-weight theme — start with its {bank72[theme]} banked 72nd counterparts"

        rows.append(
            CAThemeFocusRow(
                theme_id=theme,
                theme_label=CA_THEME_LABELS[theme],
                attempted=int(attempted),
                correct=cor,
                wrong=wrg + blk,
                skipped_e=skp,
                error_rate=float(error_rate),
                shrunk_mastery=round(mastery, 4),
                net_bleed=float(net_bleed),
                sure_misses=int(sure_misses),
                unresolved_vault_count=int(vault_unres[theme]),
                ca_update_hooks_logged=int(vault_hooks[theme]),
                bank_72nd_counterpart_count=int(bank72[theme]),
                bank_recent_69_71_count=int(bank_recent[theme]),
                priority_score=float(priority),
                priority_tier=tier,
                recommended_action=action,
                drill_question_ids=drill,
            )
        )

    rows.sort(key=lambda r: (-r.priority_score, r.theme_id))

    # Splits over all CA attempts
    if att.empty:
        bihar_split = {"BIHAR": CASplitRow(segment="BIHAR"), "NATIONAL_INTL": CASplitRow(segment="NATIONAL_INTL")}
        era_split = {
            "72ND_COUNTERPART": CASplitRow(segment="72ND_COUNTERPART"),
            "RECENT_69_71": CASplitRow(segment="RECENT_69_71"),
            "EVERGREEN": CASplitRow(segment="EVERGREEN"),
        }
    else:
        is_bihar = att["is_bihar_context"].astype(bool) if "is_bihar_context" in att.columns else pd.Series([False] * len(att), index=att.index)
        bihar_split = {
            "BIHAR": _split_row("BIHAR", att[is_bihar]),
            "NATIONAL_INTL": _split_row("NATIONAL_INTL", att[~is_bihar]),
        }
        is_cp = att["is_72nd_ca_counterpart"].astype(bool) if "is_72nd_ca_counterpart" in att.columns else pd.Series([False] * len(att), index=att.index)
        is_recent = att["exam_cycle"].fillna("").astype(str).map(lambda c: bool(_RECENT_RE.search(c))) if "exam_cycle" in att.columns else pd.Series([False] * len(att), index=att.index)
        era_split = {
            "72ND_COUNTERPART": _split_row("72ND_COUNTERPART", att[is_cp]),
            "RECENT_69_71": _split_row("RECENT_69_71", att[~is_cp & is_recent]),
            "EVERGREEN": _split_row("EVERGREEN", att[~is_cp & ~is_recent]),
        }

    return CAThemeAnalysisReport(
        themes=rows,
        bihar_vs_national_split=bihar_split,
        era_split=era_split,
        top_ca_themes_to_focus=rows[:5],
    )
