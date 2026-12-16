from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

pytest.importorskip("ui.styles", reason="Legacy Streamlit UI archived to archive/streamlit/")
import ui.styles


@pytest.mark.parametrize("legacy", [True, False])
def test_style_startup(tmp_path, monkeypatch, legacy):
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path))
    calls = []

    def previous(font_scale, focus_mode):
        calls.append((font_scale, focus_mode))

    def current(font_scale, focus_mode, appearance, density):
        calls.append((font_scale, focus_mode, appearance, density))

    monkeypatch.setattr(ui.styles, "inject_cockpit_css", previous if legacy else current)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert calls[0] == ((1.0, False) if legacy else (1.0, False, "System", "Comfortable"))
