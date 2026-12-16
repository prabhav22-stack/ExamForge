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
import pytest

from core.practice.question_bank import (
    _clean_display_text,
    _extract_explanation_segment,
    _repair_percent_options,
    _sanitize_bank_text,
    compute_garble_scores,
    garble_score_text,
    load_practice_bundle,
)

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
    # WP43: explanation upgraded to structured Markdown (litchi spelling).
    assert "## Core Answer" in expl
    assert "litchi" in expl.lower()


def test_preview_explanation_truncates():
    preview_explanation = pytest.importorskip(
        "ui.components.exam_runner",
        reason="Legacy Streamlit UI archived to archive/streamlit/",
    ).preview_explanation
    long_text = "Sentence one explains. " + ("Filler explanation sentence. " * 60)
    prev, trunc = preview_explanation(long_text, limit=300)
    assert trunc is True
    assert len(prev) <= 320
    prev2, trunc2 = preview_explanation("Short one.", limit=300)
    assert trunc2 is False and prev2 == "Short one."


def test_percent_option_repairs():
    # Separator-eaten decimals: set-consistent hyphen percentages
    fixed = _repair_percent_options(
        "What is the female literacy rate?",
        ["51-50%", "61-80%", "71-25%", "50-500/0"],
    )
    assert fixed == ["51.50%", "61.80%", "71.25%", "50.50%"]
    # Bare 3-digit options beside a decimal sibling in a percent question
    fixed2 = _repair_percent_options(
        "What is the percentage of forest area?",
        ["727", "687", "321", "12•77"],
    )
    assert fixed2[:3] == ["7.27", "6.87", "3.21"]
    # Legitimate ranges/years are untouched when the set is inconsistent
    untouched = _repair_percent_options("In which year?", ["1911", "1912", "1913", "1914"])
    assert untouched == ["1911", "1912", "1913", "1914"]


def test_garble_scoring_and_sanitize_flags():
    assert garble_score_text("Government of India @ @ Act") >= 3.0
    assert garble_score_text("Clean question about Bihar rivers?") == 0.0
    # Mathematical bold digits fold to ASCII under NFKC cleanup
    assert _clean_display_text("Matrix 𝟓𝟓") == "Matrix 55"

    df = pd.DataFrame([{
        "question_id": "QX", "stem_en": "Which disfricts benefit?",
        "stem_hi": "", "option_a": "12•77", "option_b": "b", "option_c": "c", "option_d": "d", "option_e": "",
        "explanation_text": "short",
    }])
    scores = compute_garble_scores(df)
    assert float(scores.iloc[0]) >= 2.0
    out = _sanitize_bank_text(df)
    assert len(out) == 1  # nothing deleted
    assert "garble_score" in out.columns and "garble_quarantined" in out.columns
    assert out.iloc[0]["option_a"] == "12.77"


def test_collapsed_algebra_formatting_restored():
    # PDF extraction collapses powers ("x2") and fuses units ("ycm");
    # display cleanup restores only unambiguous single-variable algebra.
    assert _clean_display_text("If x2 – y2 = 7 and x – y = 1") == "If x² – y² = 7 and x – y = 1"
    assert _clean_display_text("respectively x cm and ycm will be") == "respectively x cm and y cm will be"
    assert _clean_display_text("f (x) = x2 – 3x + 2") == "f (x) = x² – 3x + 2"
    # Chemistry / other letter+digit tokens stay intact.
    assert _clean_display_text("H2O and CO2 are gases") == "H2O and CO2 are gases"


def test_interleaved_column_garble_quarantined():
    # Column-interleaved OCR text carries no classic artifact characters
    # (@, mojibake, bullets) yet is unreadable — token-level signals must
    # push it over the load-time quarantine threshold (6.0), while clean
    # text (including legitimately long words) stays at zero.
    interleaved = "Who wasnnrdQdw ehoisüngffenational Qam flag under the area Police Staüon?"
    assert garble_score_text(interleaved) >= 5.0
    assert garble_score_text("Raghunadl Narain*ampur") >= 3.0
    df = pd.DataFrame([{
        "question_id": "71st_Q84", "stem_en": interleaved, "stem_hi": "",
        "option_a": "Raghunadl Narain*ampur", "option_b": "Ram",
        "option_c": "Satyendrao o", "option_d": "None of the above",
        "option_e": "Skip / Unattempted (0 marks)", "explanation_text": "x",
    }])
    out = _sanitize_bank_text(df)
    assert bool(out.iloc[0]["garble_quarantined"]) is True
    assert garble_score_text(
        "The administrative reforms were introduced by representatives of the states."
    ) == 0.0


def test_off_topic_explanation_blanked():
    from core.practice.question_bank import _explanation_is_off_topic

    idf = {"female": 5.6, "literacy": 5.5, "bihar": 2.5, "census": 3.0, "india": 2.2}
    stem = "What is the female literacy rate of Bihar as per the Census 2011 of India?"
    wrong = (
        "Bhil is the largest tribe of India in terms of population. According to the "
        "census conducted in 2011, the population of Bhil tribe in India is 1 crore 69 lakh."
    )
    assert _explanation_is_off_topic(stem, wrong, idf_map=idf) is True
    right = "Female literacy in Bihar was 53.3% in Census 2011, lower than the national average in India."
    assert _explanation_is_off_topic(stem, right, idf_map=idf) is False
    # Math stems are exempt (few alphabetic content words)
    assert _explanation_is_off_topic(
        "The missing number in the sequence is?", "180 4, 18, 48, 100, ____, 294 explanation here",
        idf_map=idf,
    ) is False


def test_groq_repair_validation_gate():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "groq_garble_repair", ROOT / "tools" / "groq_garble_repair.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    orig = {"stem": "Which districts in Bihar will benefit?", "a": "727", "b": "687", "c": "321", "d": "12.77", "e": ""}
    good = {"stem": "Which districts in Bihar will benefit?", "a": "7.27", "b": "687", "c": "321", "d": "12.77", "e": "", "conf": 0.9, "irreparable": False}
    bad_digits = dict(good, a="9.99")
    irreparable = dict(good, irreparable=True)

    ok, _ = mod._validate(good, orig)
    assert ok is True
    ok2, reason2 = mod._validate(bad_digits, orig)
    assert ok2 is False and "digits_changed" in reason2
    ok3, reason3 = mod._validate(irreparable, orig)
    assert ok3 is False and reason3 == "llm_flagged_irreparable"


def test_booklet_matcher_guards():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "verify_bank_against_booklets", ROOT / "tools" / "verify_bank_against_booklets.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Short strings: no fuzzy credit (CO must not fuzzy-match CO2)
    assert mod._text_similarity("CO", "CO2") == 0.0
    assert mod._text_similarity("CO2", "CO2") == 1.0
    # OCR-garbled long option still matches its booklet text
    assert mod._text_similarity("sublirnation", "Sublimation") >= 0.6
    # Aliases canonicalize
    assert mod._value_match("USA", "United States") is True
    assert mod._value_match("UAE", "United Arab Emirates") is True
    # Subscript digits fold
    assert mod._norm_key("CO₂") == "co2"


def test_css_review_selectors_and_nowrap():
    COCKPIT_CSS = pytest.importorskip(
        "ui.styles",
        reason="Legacy Streamlit UI archived to archive/streamlit/",
    ).COCKPIT_CSS
    # Container keys are opt_row_opt_cor_<sess>_... so selectors must match
    # the token anywhere in the class attribute (the old st-key-opt_cor_
    # selectors were dead — review colours never rendered).
    assert '[class*="_opt_cor_"]' in COCKPIT_CSS
    assert '[class*="_opt_wrg_"]' in COCKPIT_CSS
    assert '[class*="_opt_sel_"]' in COCKPIT_CSS
    assert '[class*="_opt_strk_"]' in COCKPIT_CSS
    assert "st-key-opt_cor_" not in COCKPIT_CSS
    assert "flex-wrap: nowrap" in COCKPIT_CSS
