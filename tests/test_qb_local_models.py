import json
import sys
from types import SimpleNamespace

import pytest

from tools import qb_local_models as models, qb_review, qb_stage3_judge as judge


def test_offline_setup_required(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "ROOT", tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    for engine in ["flashrank", "fastembed"]:
        with pytest.raises(FileNotFoundError):
            models.open_model(engine)


def test_no_extra_prompt_and_incremental_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(models, "open_model", lambda engine: calls.append(engine))
    monkeypatch.setattr(models, "rank", lambda model, instance, batch: (cs[-1] for _, cs in batch))
    row = dict(id="q", subject="science", original={"question": "first"},
               candidates=[], alternates=[dict(excerpt="alternative"), dict(excerpt="secret lead")])
    for _ in range(2):
        models.enrich_cached("flashrank", [row], tmp_path)
        assert row["local_lead"]["excerpt"] == "secret lead"
        assert "secret lead" not in judge.payload([row])
    row["alternates"][0]["excerpt"] = "changed"
    models.enrich_cached("flashrank", [row], tmp_path)
    models.enrich_cached("fastembed", [row], tmp_path)
    assert calls == ["flashrank", "flashrank", "fastembed"]


def test_html_fallback_and_table_preservation(monkeypatch):
    pytest.importorskip("bs4")
    monkeypatch.setitem(sys.modules, "trafilatura", SimpleNamespace(extract=lambda *a, **k: "article " * 30))
    assert qb_review.html_text(b"<p>text</p>").startswith("article")
    assert "1996" in qb_review.html_text(b"<table><tr><td>1996</td></tr></table>")
    monkeypatch.setitem(sys.modules, "trafilatura", SimpleNamespace(extract=lambda *a, **k: None))
    assert qb_review.html_text(b"<nav>junk</nav><p>text</p>") == "text"


def test_real_extraction():
    pytest.importorskip("trafilatura")
    sample = b"<article><p>" + b"The constitution sets out the powers of the state. " * 6 + b"</p></article>"
    content = qb_review.html_text(b"<html><body><nav>Login</nav>" + sample + b"</body></html>")
    assert "constitution" in content and "Login" not in content
