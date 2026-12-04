"""
tests/test_ca_temporal_classifier.py
Golden unit tests verifying exam-date-anchored Current Affairs detection (NEVER anchored to 2026),
static textbook/historical veto guards, and BUDGET_SURVEY_DATA dual domain preservation.
"""

from pathlib import Path
import pandas as pd

from core.classification.ca_detector import CurrentAffairsDetector, extract_temporal_lag
from core.classification.taxonomy_classifier import ZeroLLMTaxonomyClassifier, is_numeric_option_set
from core.syllabus.registry import CanonicalBPSCRegistry


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_temporal_anchoring_relative_to_exam_date():
    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    det = CurrentAffairsDetector(reg.ca_lexicons)

    # 1. A 2019 award / 2020-21 Budget question asked in 66th (2020-12-27) MUST be CA relative to 2020-12-27
    res_award = det.detect(
        "The Government of India conferred the Krishi Karman Award to Bihar State on 2nd January, 2020. This award was given for",
        "production of maize and wheat", "food grain", "rice", "oilseeds",
        exam_date="2020-12-27",
    )
    assert res_award["is_current_affairs"] is True

    res_budget = det.detect(
        "According to the Bihar Economic Survey 2020-21 and Union Budget, what was the fiscal deficit percentage of GSDP?",
        "2.5%", "3.0%", "4.5%", "5.1%",
        exam_date="2020-12-27",
    )
    assert res_budget["is_current_affairs"] is True
    assert res_budget["temporality_class"] == "BUDGET_SURVEY_DATA"

    # 2. Static historical/constitutional/science questions asked in 71st (2025-09-13) MUST be static
    static_samples = [
        ("Who invited Mahatma Gandhi to Champaran in 1917 during the indigo movement?", "Rajkumar Shukla", "Rajendra Prasad", "Anugrah Narayan", "J. B. Kripalani"),
        ("Under which Article of the Constitution of India can the President proclaim Emergency in a state?", "Article 352", "Article 356", "Article 360", "Article 368"),
        ("Which deficiency disease is caused by lack of Vitamin C (ascorbic acid)?", "Scurvy", "Rickets", "Beriberi", "Night blindness"),
    ]
    for q, a, b, c, d in static_samples:
        res_st = det.detect(q, a, b, c, d, exam_date="2025-09-13")
        assert res_st["is_current_affairs"] is False, f"False CA positive on static Q: {q}"


def test_budget_survey_preserves_underlying_domain(tmp_path):
    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    clf = ZeroLLMTaxonomyClassifier(registry=reg)
    sample = pd.DataFrame([{
        "exam_cycle": "70th",
        "exam_date": "2024-12-13",
        "q_num": 1,
        "question_text": "As per Union Budget 2024-25 and Economic Survey, what is the fiscal deficit GDP target?",
        "option_a": "4.9%",
        "option_b": "5.1%",
        "option_c": "4.5%",
        "option_d": "3.8%",
        "option_e": None,
        "correct_answer": None,
        "is_deleted": False,
        "source_mode": "test",
    }])
    out, _ = clf.classify_dataframe(sample, outputs_dir=tmp_path)
    row = out.iloc[0]
    assert row["is_current_affairs"] == True
    assert row["temporality_class"] == "BUDGET_SURVEY_DATA"
    assert row["subject_id"] == "CURRENT_AFFAIRS"
    assert row["underlying_domain_subject_id"] in {"ECONOMY", "BIHAR_SPECIAL"}


def test_origin_year_exclusion_contemporary_static_and_quant_options():
    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    det = CurrentAffairsDetector(reg.ca_lexicons)

    # Origin year ("launched in 2015") must be ignored in favor of 2024 assessment
    lag_res = extract_temporal_lag(
        "The mission launched in 2015 reached full saturation in August 2024.",
        exam_date="2024-12-13",
    )
    assert lag_res["event_year_referenced"] == 2024
    assert lag_res["ca_lag_months"] == 4

    # Fiscal year YYYY-YY anchors to Feb of starting year
    fy_res = extract_temporal_lag("Union Budget 2024-25 allocation for rural housing", exam_date="2024-12-13")
    assert fy_res["event_year_referenced"] == 2024
    assert fy_res["ca_lag_months"] == 10

    # Contemporary static link on timeless GST Council constitutional mechanism
    csl = det.detect(
        "Under which Constitutional Article was the GST Council constituted via 101st Amendment?",
        "Article 279A", "Article 280", "Article 246", "Article 263",
        exam_date="2025-09-13",
    )
    assert csl["temporality_class"] == "CONTEMPORARY_STATIC_LINK"

    # Numeric-option detector fires on quant set and vetoes on Census/Economy
    assert is_numeric_option_set("Rs. 400", "Rs. 450", "Rs. 500", "Rs. 550", "Find the cost price after 10% profit")
    assert not is_numeric_option_set("61.8%", "63.8%", "65.4%", "70.9%", "What is the literacy rate of Bihar as per Census 2011?")


def test_watermark_stripping_presently_veto_and_ocr_quant():
    from core.classification.archetype_detector import detect_mcq_archetype

    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    det = CurrentAffairsDetector(reg.ca_lexicons)

    # Leaked paper watermark (PT-2025-E) must never trigger 2025 CA classification
    wm = det.detect(
        "Ladang refers to",
        "Shifting agriculture", "Plantation agriculture", "Subsistence agriculture", "Dry farming 11/GA/CC/PT-2025-E 34",
        exam_date="2025-09-13",
    )
    assert wm["is_current_affairs"] is False
    assert wm["event_year_referenced"] is None

    # 'Presently in which State' for Ancient India places must remain static
    anc = det.detect(
        "Match List-I with List-II: Places in Ancient Presently in which State",
        "Maharashtra", "Gujarat", "West Bengal", "Assam",
        exam_date="2025-09-13",
    )
    assert anc["is_current_affairs"] is False

    # Generic fallback CA beat without keyword hits must set ca_beat_matched=False
    fb = det.detect(
        "Which city hosted the international conference in February 2025?",
        "Paris", "Tokyo", "Berlin", "Cairo",
        exam_date="2025-09-13",
    )
    assert fb["is_current_affairs"] is True
    assert fb["ca_beat_matched"] is False

    # OCR-glued direction-sense reasoning must be recognized cleanly
    arch = detect_mcq_archetype(
        "Gaurav walks20 metres towards North. He then turnSTleft and walks 40 metres. How far is he from his original position?",
        "20 metres", "40 metres", "30 metres", "60 metres",
    )
    assert arch == "QUANT_REASONING"
