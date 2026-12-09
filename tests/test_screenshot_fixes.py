"""
Screenshot-fix verification (from deployed-app screenshots):
- review-mode option colours must actually match container keys (CSS selectors)
- option+strike rows must not wrap
- PDF-extraction artifacts cleaned at bank load (@, • decimals, [Contd)
- whole-chapter explanation blobs segmented to the question's own segment
- UI explanation preview truncates long text for the expander
"""

from pathlib import Path

import pandas as pd

from core.practice.question_bank import (
    _clean_display_text,
    _extract_explanation_segment,
    _sanitize_bank_text,
    load_practice_bundle,
)
from ui.components.exam_runner import preview_explanation
from ui.styles import COCKPIT_CSS

ROOT = Path(__file__).resolve().parent.parent


def test_clean_display_text_artifacts():
    assert _clean_display_text("12•77") == "12.77"
    assert _clean_display_text("None of the above [ Contd") == "None of the above"
    assert "@" not in _clean_display_text("Government of India @ @ Act 1935")
    assert "India Act 1935" in _clean_display_text("Government of India @ @ Act 1935")
    assert _clean_display_text("Patna, Nalan_ ya, Siwan") == "Patna, Nalanya, Siwan"


def test_explanation_segment_extraction():
    chunk = (
        "Intro text about councils. 6. The 60.2 percent share question (A) Service (B) Industry. "
        "Service sector explanation follows here. 7. In which district is maize maximum? (A) Muzaffarpur. "
        "Muzaffarpur explanation. 13. Bihar produces 71 percent of india annual producation of which of these "
        "(A) Pineapple (B) Orange (C) Lychee (D) Mango Lychee. Shahi Lychee in Muzaffarpur has GI tag. "
        "14. In which district, wheat production is maximum? (A) Rohtas. Rohtas explanation."
    )
    assert len(chunk) > 300
    stem = "Bihar produces 71 percent of India's annual production of which of these?"
    seg = _extract_explanation_segment(stem, chunk + " x" * 800)
    assert "Lychee" in seg
    assert "60.2 percent" not in seg
    assert "wheat production is maximum" not in seg
    # Short explanations pass through untouched
    assert _extract_explanation_segment(stem, "Short explanation.") == "Short explanation."


def test_sanitize_bank_text_applies():
    df = pd.DataFrame([{
        "stem_en": "What is @ this?", "stem_hi": "", "option_a": "12•77",
        "option_b": "None of the above [ Contd", "option_c": "x", "option_d": "y", "option_e": "",
        "explanation_text": "short",
    }])
    out = _sanitize_bank_text(df)
    assert out.iloc[0]["option_a"] == "12.77"
    assert out.iloc[0]["option_b"] == "None of the above"
    assert "@" not in out.iloc[0]["stem_en"]


def test_real_bank_cleaned_at_load():
    bank = load_practice_bundle(ROOT)["bank_df"]
    opts = bank[[c for c in bank.columns if c.startswith("option")]].astype(str)
    assert not opts.apply(lambda s: s.str.contains(r"\[ Contd", regex=True)).any().any()
    assert bank["stem_en"].astype(str).str.contains("@", regex=False).sum() == 0
    q = bank[bank["question_id"] == "70th_reexam_Q34"]
    assert len(q) == 1
    expl = str(q.iloc[0]["explanation_text"])
    assert len(expl) < 1500
    assert "60.2 percent" not in expl
    assert "Lychee" in expl


def test_preview_explanation_truncates():
    long_text = "Sentence one explains. " + ("Filler explanation sentence. " * 60)
    prev, trunc = preview_explanation(long_text, limit=300)
    assert trunc is True
    assert len(prev) <= 320
    prev2, trunc2 = preview_explanation("Short one.", limit=300)
    assert trunc2 is False and prev2 == "Short one."


def test_css_review_selectors_and_nowrap():
    # Container keys are opt_row_opt_cor_<sess>_... so selectors must match
    # the token anywhere in the class attribute (the old st-key-opt_cor_
    # selectors were dead — review colours never rendered).
    assert '[class*="_opt_cor_"]' in COCKPIT_CSS
    assert '[class*="_opt_wrg_"]' in COCKPIT_CSS
    assert '[class*="_opt_sel_"]' in COCKPIT_CSS
    assert '[class*="_opt_strk_"]' in COCKPIT_CSS
    assert "st-key-opt_cor_" not in COCKPIT_CSS
    assert "flex-wrap: nowrap" in COCKPIT_CSS
