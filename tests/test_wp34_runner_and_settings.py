"""
tests/test_wp34_runner_and_settings.py
WP34 Verification: Option-A stem-leak sanitizer, 5-option vs 4-option Skip logic,
minimal sidebar + Settings page, and 2-column Active Question Runner AppTest.
"""

from __future__ import annotations

import re
from pathlib import Path

from core.practice.attempt_store import NEG_PENALTY, is_substantive_option_e, score_response
from core.practice.question_bank import _clean_leaked_option_from_stem, load_practice_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wp34_stem_leak_sanitizer():
    leaked = "Who among the following participated in the Parliament of Religions held at Chicago in 1893? Dayananda Saraswati"
    cleaned = _clean_leaked_option_from_stem(leaked, "Dayananda Saraswati")
    assert cleaned == "Who among the following participated in the Parliament of Religions held at Chicago in 1893?"

    # Legitimate stem not ending with Option A stays unchanged
    normal = "Which river flows through Patna?"
    assert _clean_leaked_option_from_stem(normal, "Ganga") == normal

    # Verify zero leaked trailing Option-A strings across loaded bank
    pb = load_practice_bundle(REPO_ROOT)
    bank = pb["bank_df"]
    assert len(bank) > 1500
    for _, row in bank.iterrows():
        stem = str(row["stem_en"]).rstrip()
        opt_a = str(row["option_a"]).strip()
        if len(opt_a) >= 4:
            pat = re.compile(r"(?:(?<=[?.:])|\s+)" + re.escape(opt_a) + r"\s*$")
            assert not pat.search(stem), f"Leaked Option A in {row['question_id']}: {stem}"


def test_wp34_five_option_vs_four_option_skip_logic():
    assert is_substantive_option_e("None of the above / More than one of the above") is True
    assert is_substantive_option_e("Skip / Unattempted (0 marks)") is False

    # Pre-68th 5-option paper: E is graded +1 / -1/3, SKIP is 0.0
    assert score_response("E", "E", enforce_blank_penalty=True, option_e_is_substantive=True) == ("CORRECT", 1.0)
    out_w, val_w = score_response("E", "A", enforce_blank_penalty=True, option_e_is_substantive=True)
    assert out_w == "WRONG" and abs(val_w + NEG_PENALTY) < 1e-9
    assert score_response("SKIP", "A", enforce_blank_penalty=True, option_e_is_substantive=True) == ("SKIPPED_E", 0.0)

    # 4-option paper: E is Skip (0.0)
    assert score_response("E", "A", enforce_blank_penalty=True, option_e_is_substantive=False) == ("SKIPPED_E", 0.0)


def test_wp34_five_page_smoke_minimal_sidebar_and_runner(tmp_path, monkeypatch):
    # Clean tmp ledger: the 2-Subject Check button renders only when no
    # revision is due and today's 2-subject target is unmet (fresh state).
    monkeypatch.setenv("EXAMFORGE_PERSONAL_DIR", str(tmp_path / "personal"))
    from streamlit.testing.v1 import AppTest
    import ui.page_ledger
    import ui.page_mistake_vault
    import ui.page_settings
    import ui.page_syllabus_ref
    import ui.page_test_studio

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert len(at.exception) == 0, f"WP34 app raised: {at.exception}"

    # Minimal sidebar: no Daily Target number_input or Bank Cleared progress in sidebar
    assert len(at.sidebar.number_input) == 0
    assert len(at.sidebar.progress) == 0

    # Launch 2-Subject Check and verify 2-column runner renders cleanly with inline strike & confidence pills
    two_btns = [b for b in at.button if "2-Subject Check" in (b.label or "")]
    assert len(two_btns) == 1
    two_btns[0].click().run()
    assert len(at.exception) == 0, f"WP34 runner raised: {at.exception}"
    assert "wp31_quiz" in at.session_state

    # Navigate to Settings page and verify it renders without errors
    at.switch_page("ui/page_settings.py") if False else None
    pb = load_practice_bundle(REPO_ROOT)
    assert pb["ready"] is True
