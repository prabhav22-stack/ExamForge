from pathlib import Path

import pandas as pd

from core.practice.analytics import fresh_ca_mask, select_questions


ROOT = Path(__file__).resolve().parents[1] / "data" / "processed"
TODAY = "2026-12-12"


def test_freshness_fails_closed():
    frame = pd.read_parquet(ROOT / "practice_bank_curated.parquet")
    example = frame[frame.question_id.eq("CA72_2026_GAYA")]
    assert fresh_ca_mask(example, TODAY).all() and len(example) == 1
    for field, value in [
        ("ca_event_date", "2025-12-11"), ("ca_event_date", "2026-12-13"),
        ("verified_as_of", "2026-12-13"), ("verified_as_of", "2026-10-01"),
        ("ca_source_url", "https://pib.gov.in.invalid/test"),
        ("is_active_practice", False), ("wp43_quarantined", True),
    ]:
        assert not fresh_ca_mask(example.assign(**{field: value}), TODAY).any()
    for field in ("ca_event_date", "verified_as_of", "ca_source_url"):
        assert not fresh_ca_mask(example.drop(columns=field), TODAY).any()
    assert not fresh_ca_mask(example, "2027-03-13").any()


def test_retired_questions_stay_out_of_mocks_and_legacy_filters():
    frame = pd.read_parquet(ROOT / "practice_bank_curated.parquet")
    bank = frame[frame.is_active_practice & ~frame.wp43_quarantined]
    assert bank.set_index("question_id").at["71st_Q129", "subject_id"] == "SCIENCE"
    assert not bank[bank.subject_id.eq("CURRENT_AFFAIRS")].unit_id.eq("").any()
    assert not bank[bank.unit_id.ne("")].groupby("unit_id").subject_id.nunique().gt(1).any()

    def draw(today=TODAY, mode="CA_PATTERN_LAB", **filters):
        return select_questions(bank, pd.DataFrame(), mode=mode, filters=filters,
                                today=today, n_questions=len(bank))

    recent = draw()
    assert len(recent) >= 6 and recent.is_72nd_ca_counterpart.all()
    bihar = draw(ca_scope="Bihar")
    assert len(bihar) >= 3 and bihar.is_bihar_context.all()
    archive = draw(ca_recency="All Cycles")
    assert set(archive.question_id) == set(recent.question_id)
    assert draw("2028-01-01").empty
    assert not draw("2028-01-01", "DAILY_SUBJECT_DRILL").subject_id.eq("CURRENT_AFFAIRS").any()
    assert not draw(mode="FULL_MOCK", exam_cycle="71st").subject_id.eq("CURRENT_AFFAIRS").any()
