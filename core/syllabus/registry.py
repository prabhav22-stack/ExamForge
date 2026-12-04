"""
core/syllabus/registry.py
Consolidated Fail-Loud Canonical BPSC Syllabus Registry for ExamForge.
Single Source of Truth for dynamic Subjects, Units, Subtopics, Known Aliases,
Curated Lexicons, and SHA-256 Manifest Verification.
Zero hardcoded subject/unit counts anywhere in Python.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml


class SyllabusRegistryError(Exception):
    """Base exception for all registry lookup, schema, and SHA-256 integrity errors."""


class UnitNotFoundError(SyllabusRegistryError):
    """Raised when an unknown subject, unit, or subtopic is requested."""


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CanonicalBPSCRegistry:
    """Fail-loud singleton/configurable canonical registry for 72nd BPSC Prelims CCE."""

    REQUIRED_REGISTRY_FILES = [
        "subject_registry.csv",
        "unit_registry.csv",
        "subtopic_registry.csv",
        "known_aliases.csv",
        "ca_lexicons.yaml",
        "bihar_gazetteer.yaml",
        "official_cutoffs.csv",
    ]

    def __init__(self, registry_dir: Optional[str] = None, verify_manifest: bool = True):
        if registry_dir is None:
            base_dir = Path(__file__).resolve().parent.parent.parent
            self.registry_dir = base_dir / "data" / "registry"
        else:
            self.registry_dir = Path(registry_dir).resolve()

        self.verify_manifest = verify_manifest
        self._load_all()

    def _load_all(self) -> None:
        if not self.registry_dir.exists():
            raise SyllabusRegistryError(f"Registry directory does not exist: {self.registry_dir}")

        for fname in self.REQUIRED_REGISTRY_FILES:
            fpath = self.registry_dir / fname
            if not fpath.exists():
                raise SyllabusRegistryError(f"Missing required registry file: {fpath}")

        if self.verify_manifest:
            self._verify_sha256_manifest()

        self.df_subjects = pd.read_csv(self.registry_dir / "subject_registry.csv", dtype=str).fillna("")
        self.df_subjects["is_ca_bucket"] = self.df_subjects["is_ca_bucket"].str.lower().isin(["true", "1", "yes"])

        self.df_units = pd.read_csv(self.registry_dir / "unit_registry.csv", dtype=str).fillna("")
        self.df_subtopics = pd.read_csv(self.registry_dir / "subtopic_registry.csv", dtype=str).fillna("")
        self.df_aliases = pd.read_csv(self.registry_dir / "known_aliases.csv", dtype=str).fillna("")
        self.df_cutoffs = pd.read_csv(self.registry_dir / "official_cutoffs.csv", dtype=str).fillna("NA")

        with open(self.registry_dir / "ca_lexicons.yaml", "r", encoding="utf-8") as f:
            self.ca_lexicons: Dict[str, Any] = yaml.safe_load(f) or {}

        with open(self.registry_dir / "bihar_gazetteer.yaml", "r", encoding="utf-8") as f:
            self.bihar_gazetteer: Dict[str, Any] = yaml.safe_load(f) or {}

        self._validate_referential_integrity()

        self.subjects_by_id: Dict[str, Dict[str, Any]] = {
            str(r["subject_id"]).strip(): r.to_dict() for _, r in self.df_subjects.iterrows()
        }
        self.units_by_id: Dict[str, Dict[str, Any]] = {
            str(r["unit_id"]).strip(): r.to_dict() for _, r in self.df_units.iterrows()
        }
        self.subtopics_by_id: Dict[str, Dict[str, Any]] = {
            str(r["subtopic_id"]).strip(): r.to_dict() for _, r in self.df_subtopics.iterrows()
        }

        self.units_by_subject: Dict[str, List[Dict[str, Any]]] = {sid: [] for sid in self.subjects_by_id}
        for _, r in self.df_units.iterrows():
            d = r.to_dict()
            self.units_by_subject[str(d["subject_id"]).strip()].append(d)

        self.subtopics_by_unit: Dict[str, List[Dict[str, Any]]] = {uid: [] for uid in self.units_by_id}
        for _, r in self.df_subtopics.iterrows():
            d = r.to_dict()
            self.subtopics_by_unit[str(d["unit_id"]).strip()].append(d)

    def _verify_sha256_manifest(self) -> None:
        manifest_path = self.registry_dir / "registry_manifest.json"
        if not manifest_path.exists():
            raise SyllabusRegistryError(
                f"SHA-256 registry_manifest.json missing at {manifest_path}. "
                "Generate or lock the registry manifest before running."
            )
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        files_meta = manifest.get("files", {})
        for fname in self.REQUIRED_REGISTRY_FILES:
            fpath = self.registry_dir / fname
            if fname not in files_meta:
                raise SyllabusRegistryError(f"Registry file '{fname}' missing from registry_manifest.json")
            expected_sha = files_meta[fname].get("sha256")
            actual_sha = _compute_sha256(fpath)
            if actual_sha != expected_sha:
                raise SyllabusRegistryError(
                    f"SHA-256 integrity mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
                )

    def _validate_referential_integrity(self) -> None:
        if self.df_subjects.empty:
            raise SyllabusRegistryError("subject_registry.csv cannot be empty")
        if self.df_units.empty:
            raise SyllabusRegistryError("unit_registry.csv cannot be empty")

        if self.df_subjects["subject_id"].duplicated().any():
            raise SyllabusRegistryError("Duplicate subject_id in subject_registry.csv")
        if self.df_units["unit_id"].duplicated().any():
            raise SyllabusRegistryError("Duplicate unit_id in unit_registry.csv")
        if self.df_subtopics["subtopic_id"].duplicated().any():
            raise SyllabusRegistryError("Duplicate subtopic_id in subtopic_registry.csv")

        valid_subjects = set(self.df_subjects["subject_id"].str.strip())
        valid_units = set(self.df_units["unit_id"].str.strip())

        orphan_unit_subjects = set(self.df_units["subject_id"].str.strip()) - valid_subjects
        if orphan_unit_subjects:
            raise SyllabusRegistryError(f"Orphan subject_id in unit_registry.csv: {sorted(orphan_unit_subjects)}")

        orphan_sub_units = set(self.df_subtopics["unit_id"].str.strip()) - valid_units
        if orphan_sub_units:
            raise SyllabusRegistryError(f"Orphan unit_id in subtopic_registry.csv: {sorted(orphan_sub_units)}")

        orphan_sub_subjects = set(self.df_subtopics["subject_id"].str.strip()) - valid_subjects
        if orphan_sub_subjects:
            raise SyllabusRegistryError(f"Orphan subject_id in subtopic_registry.csv: {sorted(orphan_sub_subjects)}")

        for _, row in self.df_subtopics.iterrows():
            uid = str(row["unit_id"]).strip()
            sid = str(row["subject_id"]).strip()
            expected_sid = str(self.df_units.loc[self.df_units["unit_id"] == uid, "subject_id"].iloc[0]).strip()
            if sid != expected_sid:
                raise SyllabusRegistryError(
                    f"Subtopic '{row['subtopic_id']}' subject_id '{sid}' mismatches unit '{uid}' subject_id '{expected_sid}'"
                )

        if not self.df_aliases.empty:
            bad_alias_u = set(self.df_aliases["target_unit_id"].str.strip()) - valid_units - {""}
            if bad_alias_u:
                raise SyllabusRegistryError(f"Orphan target_unit_id in known_aliases.csv: {sorted(bad_alias_u)}")

    @classmethod
    def write_manifest(cls, registry_dir: Optional[str] = None, version: str = "v1.0") -> Path:
        """Generates/updates registry_manifest.json with SHA-256 hashes of all registry files."""
        rdir = Path(registry_dir).resolve() if registry_dir else (Path(__file__).resolve().parent.parent.parent / "data" / "registry")
        reg = cls(registry_dir=str(rdir), verify_manifest=False)
        files_meta = {}
        for fname in cls.REQUIRED_REGISTRY_FILES:
            fpath = rdir / fname
            files_meta[fname] = {
                "sha256": _compute_sha256(fpath),
                "bytes": fpath.stat().st_size,
            }
        manifest = {
            "registry_name": "72ND_BPSC_PRELIMS_CANONICAL_REGISTRY",
            "registry_version": version,
            "total_subjects": len(reg.df_subjects),
            "total_units": len(reg.df_units),
            "total_subtopics": len(reg.df_subtopics),
            "files": files_meta,
        }
        out_path = rdir / "registry_manifest.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return out_path

    def get_subjects(self, include_ca: bool = True) -> List[Dict[str, Any]]:
        rows = self.df_subjects if include_ca else self.df_subjects[~self.df_subjects["is_ca_bucket"]]
        return [r.to_dict() for _, r in rows.iterrows()]

    def get_subject(self, subject_id: str) -> Dict[str, Any]:
        sid = str(subject_id).strip().upper()
        if sid not in self.subjects_by_id:
            raise UnitNotFoundError(f"Unknown subject_id '{subject_id}'")
        return self.subjects_by_id[sid]

    def get_units(self, include_ca: bool = True) -> List[Dict[str, Any]]:
        if include_ca:
            return [r.to_dict() for _, r in self.df_units.iterrows()]
        non_ca_subjects = {s["subject_id"] for s in self.get_subjects(include_ca=False)}
        return [r.to_dict() for _, r in self.df_units[self.df_units["subject_id"].isin(non_ca_subjects)].iterrows()]

    def get_unit(self, unit_id: str) -> Dict[str, Any]:
        uid = str(unit_id).strip()
        if uid not in self.units_by_id:
            raise UnitNotFoundError(f"Unknown unit_id '{unit_id}'")
        return self.units_by_id[uid]

    def get_units_by_subject(self, subject_id: str) -> List[Dict[str, Any]]:
        sid = str(subject_id).strip().upper()
        if sid not in self.subjects_by_id:
            raise UnitNotFoundError(f"Unknown subject_id '{subject_id}'")
        return list(self.units_by_subject.get(sid, []))

    def get_subtopics(self, unit_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if unit_id is None:
            return [r.to_dict() for _, r in self.df_subtopics.iterrows()]
        uid = str(unit_id).strip()
        if uid not in self.units_by_id:
            raise UnitNotFoundError(f"Unknown unit_id '{unit_id}'")
        return list(self.subtopics_by_unit.get(uid, []))

    def get_subtopic(self, subtopic_id: str) -> Dict[str, Any]:
        stid = str(subtopic_id).strip()
        if stid not in self.subtopics_by_id:
            raise UnitNotFoundError(f"Unknown subtopic_id '{subtopic_id}'")
        return self.subtopics_by_id[stid]

    def get_aliases(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for _, r in self.df_aliases.iterrows()]

    def get_cutoffs(self) -> pd.DataFrame:
        return self.df_cutoffs.copy()

    def get_ca_subject_ids(self) -> List[str]:
        return [s["subject_id"] for s in self.get_subjects(include_ca=True) if s["is_ca_bucket"]]

    def validate_classification_ids(self, subject_id: str, unit_id: str, subtopic_id: Optional[str] = None) -> None:
        subj = self.get_subject(subject_id)
        unit = self.get_unit(unit_id)
        if unit["subject_id"] != subj["subject_id"]:
            raise SyllabusRegistryError(
                f"Unit '{unit_id}' belongs to '{unit['subject_id']}', not '{subject_id}'"
            )
        if subtopic_id:
            sub = self.get_subtopic(subtopic_id)
            if sub["unit_id"] != unit["unit_id"]:
                raise SyllabusRegistryError(
                    f"Subtopic '{subtopic_id}' belongs to '{sub['unit_id']}', not '{unit_id}'"
                )


_global_registry: Optional[CanonicalBPSCRegistry] = None


def get_registry(registry_dir: Optional[str] = None, force_reload: bool = False) -> CanonicalBPSCRegistry:
    global _global_registry
    if _global_registry is None or force_reload or (registry_dir is not None):
        _global_registry = CanonicalBPSCRegistry(registry_dir=registry_dir)
    return _global_registry


def reset_registry() -> None:
    global _global_registry
    _global_registry = None
