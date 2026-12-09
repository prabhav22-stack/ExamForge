"""
tools/wp40_verifier/__init__.py
WP40 Hybrid Verification Pipeline (Offline CLI / Swarm Tooling).

Never imported by core/ or app.py. All LLM and Search calls live strictly
inside tools/wp40_verifier/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class VerificationRecord:
    """Unified per-question verification record across WP40 Passes 0-3."""

    question_id: str
    original_subject_id: str
    original_unit_id: str
    original_subtopic_id: str
    ml_subject_id: str = ""
    ml_unit_id: str = ""
    ml_subtopic_id: str = ""
    ml_unit_prob: float = 0.0
    ml_unit_margin: float = 0.0
    routing_bucket: str = ""
    blind_subject_id: str = ""
    blind_unit_id: str = ""
    blind_subtopic_id: str = ""
    blind_confidence: float = 0.0
    blind_model: str = ""
    consensus_status: str = ""
    final_subject_id: str = ""
    final_unit_id: str = ""
    final_subtopic_id: str = ""
    structural_flags: List[str] = field(default_factory=list)
    ca_fact_check_status: str = ""
    wp40_verified_status: str = ""
    is_active_practice: bool = True
    needs_human_review: bool = False
    notes: str = ""


def read_secret(key_name: str, root_dir: Path = REPO_ROOT) -> str:
    """Reads a secret from os.environ or .streamlit/secrets.toml without echoing/logging it."""
    val = os.environ.get(key_name, "").strip()
    if val:
        return val
    sec_path = root_dir / ".streamlit" / "secrets.toml"
    if sec_path.exists() and tomllib is not None:
        try:
            data = tomllib.loads(sec_path.read_text(encoding="utf-8"))
            v = str(data.get(key_name, "")).strip()
            if v:
                return v
        except Exception:
            pass
    return ""


def resolve_gemini_api_key(root_dir: Path = REPO_ROOT) -> str:
    """Reads GEMINI_API_KEY from os.environ or .streamlit/secrets.toml."""
    return read_secret("GEMINI_API_KEY", root_dir)


def resolve_groq_api_key(root_dir: Path = REPO_ROOT) -> str:
    """Reads GROQ_API_KEY from os.environ or .streamlit/secrets.toml."""
    return read_secret("GROQ_API_KEY", root_dir)


def load_taxonomy_lookup(root_dir: Path = REPO_ROOT) -> Dict[str, Any]:
    """Loads valid subject/unit/subtopic sets and parent mappings from data/registry/."""
    reg = root_dir / "data" / "registry"
    subj_df = pd.read_csv(reg / "subject_registry.csv")
    unit_df = pd.read_csv(reg / "unit_registry.csv")
    sub_df = pd.read_csv(reg / "subtopic_registry.csv")

    valid_subjects = set(subj_df["subject_id"].astype(str))
    valid_units = set(unit_df["unit_id"].astype(str))
    valid_subtopics = set(sub_df["subtopic_id"].astype(str))
    unit_to_subject = dict(zip(unit_df["unit_id"].astype(str), unit_df["subject_id"].astype(str)))
    subtopic_to_unit = dict(zip(sub_df["subtopic_id"].astype(str), sub_df["unit_id"].astype(str)))

    lines: List[str] = []
    for _, urow in unit_df.sort_values(["subject_id", "unit_id"]).iterrows():
        uid = str(urow["unit_id"])
        sid = str(urow["subject_id"])
        sts = sorted(sub_df[sub_df["unit_id"].astype(str) == uid]["subtopic_id"].astype(str).tolist())
        lines.append(f"{uid}({sid}): {','.join(sts)}")

    return {
        "valid_subjects": valid_subjects,
        "valid_units": valid_units,
        "valid_subtopics": valid_subtopics,
        "unit_to_subject": unit_to_subject,
        "subtopic_to_unit": subtopic_to_unit,
        "compact_lookup_text": "\n".join(lines),
    }


def validate_triple_safe(
    subject_id: str,
    unit_id: str,
    subtopic_id: str,
    taxonomy: Optional[Dict[str, Any]] = None,
) -> bool:
    """Validates (subject_id, unit_id, subtopic_id) via core.practice.taxonomy_ontology or registry fallback."""
    try:
        from core.practice.taxonomy_ontology import validate_triple  # type: ignore

        return bool(validate_triple(subject_id, unit_id, subtopic_id))
    except ImportError:
        tax = taxonomy or load_taxonomy_lookup()
        sid = str(subject_id or "").strip()
        uid = str(unit_id or "").strip()
        stid = str(subtopic_id or "").strip()
        return (
            sid in tax["valid_subjects"]
            and uid in tax["valid_units"]
            and stid in tax["valid_subtopics"]
            and tax["unit_to_subject"].get(uid) == sid
            and tax["subtopic_to_unit"].get(stid) == uid
        )


__all__ = [
    "REPO_ROOT",
    "VerificationRecord",
    "load_taxonomy_lookup",
    "read_secret",
    "resolve_gemini_api_key",
    "resolve_groq_api_key",
    "validate_triple_safe",
]
