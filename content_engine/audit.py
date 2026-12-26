"""Deterministic question-quality audit, duplicate detection, and 100-Q pilot sampler."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml
from rapidfuzz import fuzz

from core.practice.garble_gate import evaluate_question

DEFAULT_RULES_CFG = Path(__file__).resolve().parent / "config" / "verification_rules.yaml"


def normalize_stem(text: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def stem_hash(text: str) -> str:
    return hashlib.sha256(normalize_stem(text).encode("utf-8")).hexdigest()[:16]


def audit_question_row(row: Dict[str, Any]) -> List[str]:
    """Run deterministic stem, option, and garble-gate checks on a single question row."""
    issues: List[str] = []
    stem = str(row.get("stem_en", "") or "").strip()
    if len(stem) < 12:
        issues.append("missing_or_short_stem")
    if re.search(r"(?:Page\s*\d+|P\.T\.O\.|ROUGH WORK)", stem, flags=re.IGNORECASE):
        issues.append("page_or_booklet_contamination")

    opts = {}
    for k in ("a", "b", "c", "d", "e"):
        val = str(row.get(f"option_{k}", "") or "").strip()
        if val and not val.lower().startswith(("skip /", "unattempted")):
            opts[k.upper()] = val

    if len(opts) < 4:
        issues.append("fewer_than_4_options")

    # Operators, Greek letters and superscripts can distinguish answer choices.
    # Even case matters for units and chemical symbols (mW / MW, Co / CO).
    norm_vals = [" ".join(unicodedata.normalize("NFC", v).split()) for v in opts.values()]
    if len(norm_vals) != len(set(norm_vals)):
        issues.append("duplicate_options")

    key = str(row.get("correct_option", "") or "").strip().upper()
    if key not in opts:
        issues.append("key_points_to_missing_option")

    gate_res = evaluate_question(row)
    for r in gate_res.hard_errors:
        issues.append(f"garble_gate:{r}")

    return issues


def audit_bank(df: pd.DataFrame) -> pd.DataFrame:
    """Audit all rows and detect exact/near-duplicate stems (preserving opposite polarity)."""
    records = df.to_dict("records")
    hashes = [stem_hash(r.get("stem_en", "")) for r in records]
    identities = [(h, tuple(sorted(str(r.get("option_" + c, "")).strip() for c in "abcd")))
                  for h, r in zip(hashes, records)]
    hash_counts = {}
    for h in identities:
        hash_counts[h] = hash_counts.get(h, 0) + 1

    out_rows: List[Dict[str, Any]] = []
    for row, h, identity in zip(records, hashes, identities):
        issues = audit_question_row(row)
        if hash_counts[identity] > 1:
            issues.append("exact_duplicate_stem")
        out_rows.append(
            {
                "question_id": row.get("question_id", ""),
                "subject_id": row.get("subject_id", ""),
                "stem_hash": h,
                "issue_count": len(issues),
                "issues": "; ".join(issues),
                "passed_audit": len(issues) == 0,
            }
        )
    return pd.DataFrame(out_rows)


def find_near_duplicates(df: pd.DataFrame, threshold: float = 90.0, limit: int = 500) -> List[Dict[str, Any]]:
    """Find near-duplicate stems via RapidFuzz while flagging polarity mismatches (correct vs incorrect)."""
    rows = df[["question_id", "stem_en"]].head(limit).to_dict("records")
    norms = [(r["question_id"], normalize_stem(r["stem_en"])) for r in rows]
    pairs: List[Dict[str, Any]] = []
    for i in range(len(norms)):
        qid_a, text_a = norms[i]
        if not text_a:
            continue
        for j in range(i + 1, len(norms)):
            qid_b, text_b = norms[j]
            if not text_b or abs(len(text_a) - len(text_b)) > 40:
                continue
            score = fuzz.token_sort_ratio(text_a, text_b)
            if score >= threshold:
                neg_a = bool(re.search(r"\b(not|incorrect|except|false)\b", text_a))
                neg_b = bool(re.search(r"\b(not|incorrect|except|false)\b", text_b))
                pairs.append(
                    {
                        "qid_a": qid_a,
                        "qid_b": qid_b,
                        "similarity": round(score, 2),
                        "polarity_conflict": neg_a != neg_b,
                    }
                )
    return pairs


def _pilot_bucket(row: Dict[str, Any]) -> str:
    subj = str(row.get("subject_id", "") or "").upper()
    unit = str(row.get("unit_id", "") or "").upper()
    stem = str(row.get("stem_en", "") or "").lower()
    if subj == "SCIENCE":
        if "PHYS" in unit or any(w in stem for w in ("velocity", "ampere", "ohm", "lens", "force", "watt")):
            return "PHYSICS"
        if "CHEM" in unit or any(w in stem for w in ("acid", "ph", "oxide", "atom", "valency", "reaction")):
            return "CHEMISTRY"
        return "BIOLOGY"
    if subj == "HISTORY":
        if "ANCIENT" in unit or any(w in stem for w in ("harappa", "vedic", "maurya", "gupta", "ashoka")):
            return "ANCIENT_HISTORY"
        if "MEDIEVAL" in unit or any(w in stem for w in ("sultanate", "mughal", "akbar", "babur", "bhakti")):
            return "MEDIEVAL_HISTORY"
        return "MODERN_HISTORY"
    if subj in ("GEOGRAPHY", "POLITY", "ECONOMY", "BIHAR_SPECIAL", "STATIC_GK"):
        return subj
    return "STATIC_GK"


def sample_pilot_questions(
    df: pd.DataFrame,
    rules_path: Path = DEFAULT_RULES_CFG,
    count: int = 100,
) -> pd.DataFrame:
    """Build stratified 100-question pilot benchmark matching Step 25 quotas."""
    with rules_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    pilot_cfg = cfg.get("pilot", {})
    seed = int(pilot_cfg.get("seed", 42))
    quotas: Dict[str, int] = dict(pilot_cfg.get("quotas", {}))

    work = df.copy()
    if "is_active_practice" in work.columns:
        work = work[work["is_active_practice"] != False]  # noqa: E712
    if "explanation_text" in work.columns:
        missing_expl = work["explanation_text"].fillna("").astype(str).str.strip() == ""
        if missing_expl.sum() >= count:
            work = work[missing_expl]

    work["_bucket"] = [ _pilot_bucket(r) for r in work.to_dict("records") ]
    sampled_parts: List[pd.DataFrame] = []
    used_ids = set()

    scale = count / max(1, sum(quotas.values())) if quotas else 1.0
    for bucket, quota in quotas.items():
        target = max(1, int(round(quota * scale))) if count != 100 else int(quota)
        pool = work[(work["_bucket"] == bucket) & (~work["question_id"].isin(used_ids))]
        take = min(target, len(pool))
        if take > 0:
            picked = pool.sample(n=take, random_state=seed)
            used_ids.update(picked["question_id"].tolist())
            sampled_parts.append(picked)

    result = pd.concat(sampled_parts, ignore_index=True) if sampled_parts else work.head(0)
    if len(result) < count:
        rem = work[~work["question_id"].isin(used_ids)]
        need = min(count - len(result), len(rem))
        if need > 0:
            result = pd.concat([result, rem.sample(n=need, random_state=seed)], ignore_index=True)
    return result.drop(columns=["_bucket"], errors="ignore").head(count)
