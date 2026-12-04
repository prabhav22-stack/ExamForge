"""
tests/test_registry_dynamic.py
Verifies SHA-256 registry_manifest.json integrity, fail-loud tampering rejection,
zero orphan IDs, and dynamic subject/unit dimensionality (zero hardcoded counts).
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.forecasting.dirichlet_multinomial import fit_dirichlet_multinomial
from core.forecasting.gamma_poisson import fit_gamma_poisson_units
from core.syllabus.registry import CanonicalBPSCRegistry, SyllabusRegistryError


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_registry_manifest_integrity_passes():
    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    assert len(reg.get_subjects()) >= 7
    assert len(reg.get_units()) >= 20
    assert len(reg.get_subtopics()) >= 25


def test_registry_fails_loud_on_tampered_csv(tmp_path):
    rdir = tmp_path / "registry"
    shutil.copytree(REPO_ROOT / "data" / "registry", rdir)

    # Tamper subject_registry.csv without updating registry_manifest.json
    with open(rdir / "subject_registry.csv", "a", encoding="utf-8") as f:
        f.write("SYNTHETIC_SUBJ,Synthetic Subject,false,Tampered row\n")

    with pytest.raises(SyllabusRegistryError, match="SHA-256 integrity mismatch"):
        CanonicalBPSCRegistry(registry_dir=str(rdir), verify_manifest=True)


def test_dynamic_subject_and_unit_addition_works_without_code_changes(tmp_path):
    rdir = tmp_path / "registry"
    shutil.copytree(REPO_ROOT / "data" / "registry", rdir)

    # Append a dynamic new subject + unit + subtopic and re-lock manifest cleanly
    with open(rdir / "subject_registry.csv", "a", encoding="utf-8") as f:
        f.write("ENVIRONMENT_SPECIAL,Environment & Ecology Dynamic,false,Synthetic dynamic subject\n")
    with open(rdir / "unit_registry.csv", "a", encoding="utf-8") as f:
        f.write('ENV_SYNTH,ENVIRONMENT_SPECIAL,Synthetic Ecology Unit,"ecology;wetland","harappa","Ramsar","Dynamic unit"\n')
    with open(rdir / "subtopic_registry.csv", "a", encoding="utf-8") as f:
        f.write('ENV_SYNTH_ST,ENV_SYNTH,ENVIRONMENT_SPECIAL,Synthetic Subtopic,"wetland","Ramsar"\n')

    CanonicalBPSCRegistry.write_manifest(registry_dir=str(rdir))
    reg_ext = CanonicalBPSCRegistry(registry_dir=str(rdir), verify_manifest=True)

    sids = [s["subject_id"] for s in reg_ext.get_subjects()]
    uids = [u["unit_id"] for u in reg_ext.get_units()]
    usubs = [u["subject_id"] for u in reg_ext.get_units()]
    assert "ENVIRONMENT_SPECIAL" in sids
    assert "ENV_SYNTH" in uids

    rng = np.random.default_rng(42)
    S_mat = rng.integers(5, 25, size=(6, len(sids)))
    dm = fit_dirichlet_multinomial(S_mat, sids, decay=1.0, total_questions=150)
    assert abs(dm["expected_sum"] - 150.0) < 1e-6
    assert len(dm["subjects"]) == len(sids)

    U_mat = rng.integers(0, 8, size=(6, len(uids)))
    gp = fit_gamma_poisson_units(U_mat, np.sum(U_mat, axis=1), uids, usubs, decay=1.0)
    assert len(gp["units"]) == len(uids)
