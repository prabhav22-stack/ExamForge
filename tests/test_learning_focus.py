import pandas as pd
import pytest

from backend.learning_focus import check_priorities, drill_ids, inventory, item_evidence, rank_topics, summarize, wilson


def attempt(q, outcome, day=1, confidence="", pick="A"):
    return dict(question_id=q, outcome=outcome, created_at=f"2026-12-{day:02d}T08:00:00Z",
                confidence_tag=confidence, selected_option=pick, time_spent_sec=22)


def bank():
    return inventory(pd.DataFrame([
        dict(question_id=topic+str(i), subject_id="SCIENCE", unit_id="SCI_PHY_A", subtopic_id=topic)
        for topic in ("A", "B", "C") for i in range(5)]))


def test_repeats_do_not_inflate_coverage_or_clear_a_miss_immediately():
    rows = [attempt("A0", "WRONG", confidence="SURE")] + [attempt("A0", "CORRECT")]*9
    records = item_evidence(pd.DataFrame(rows))
    s = summarize(["A0", "A1"], records)
    assert (s["n"], s["open"], s["sure"], s["delayed"], s["accuracy"]) == (1, 1, 1, 0, 0)
    rows.append(attempt("A0", "CORRECT", 2, "GUESS"))
    records = item_evidence(pd.DataFrame(rows))
    assert records["A0"].guessed and records["A0"].open_error
    rows.insert(0, attempt("A0", "CORRECT", 3))
    records = item_evidence(pd.DataFrame(rows))
    assert records["A0"].recovered and not records["A0"].open_error
    assert records["A0"].first == "WRONG"
    rows.append(attempt("A0", "WRONG", 4))
    records = item_evidence(pd.DataFrame(rows))
    assert not records["A0"].recovered and records["A0"].open_error


def test_blank_skip_unseen_and_unknown_timestamp():
    records = item_evidence(pd.DataFrame([attempt("A0", "SKIPPED_E", pick="E"),
        attempt("A1", "SKIPPED_E", pick=""), attempt("A2", "BLANK_PENALTY", pick="")]))
    row = rank_topics(bank(), records, {}, "subtopic")[0]
    assert row["accuracy"] is None and row["skips"] == 1 and row["blanks"] == 2
    assert drill_ids(row, records, "Fresh questions") == ["A3", "A4"]
    assert drill_ids(row, records, "Unanswered") == ["A0", "A1", "A2"]
    records = item_evidence(pd.DataFrame([dict(attempt("A1", "WRONG"), created_at="bad"),
                                           attempt("A1", "CORRECT", 3)]))
    assert records["A1"].open_error


def test_small_samples_and_optional_history():
    assert wilson(0, 0) == (None, None)
    assert wilson(1, 1)[0] == pytest.approx(.20655, abs=.0001)
    assert wilson(1, 1)[0] < wilson(4, 5)[0]
    records = item_evidence(pd.DataFrame([attempt(q, "WRONG") for q in ["A0","B1","B2","C1","C2","C3"]]))
    master = dict(subtopic=[dict(subject_id="SCIENCE", subtopic_id=t, mean=m, subtopic_name=t+" name")
                            for t, m in zip("ABC", (20, 4, 1))])
    rows = rank_topics(bank(), records, master, "subtopic", False)
    assert [r["topic"] for r in rows] == ["C","B","A"]
    assert rows[0]["name"] == "C name"
    rows = rank_topics(bank(), records, master, "subtopic", True)
    assert [r["topic"] for r in rows] == ["B","C","A"]
    assert drill_ids(rows[0], records, "Review mistakes") == ["B1", "B2"]
    master["subtopic"].pop()
    assert rank_topics(bank(), records, master, "subtopic")[0]["topic"] == "C"


def test_replay_uses_only_prior_days_and_unseen_items():
    records = pd.DataFrame([attempt("A0","WRONG"), attempt("B0","CORRECT"),
                            attempt("A0","CORRECT",2), attempt("A1","WRONG",2),
                            attempt("B1","CORRECT",2), attempt("C1","WRONG",2)])
    assert check_priorities(records, bank(), {}, "subtopic") == dict(
        days=1, focus_n=1, focus_wrong=1, other_n=1, other_wrong=0)
    assert not check_priorities(records.iloc[:2], bank(), {}, "subtopic")["days"]


def test_separate_identical_topic_names_and_missing_labels():
    i = bank()
    i.loc[0,"subject_id"] = "OTHER"
    i.loc[1,"subtopic_id"] = ""
    rows = rank_topics(i, {}, {}, "subtopic")
    assert len(rows) == 4
    assert sum(r["total"] for r in rows) == len(i)-1
    assert sum(r["total"] for r in rank_topics(i, {}, {}, "subject")) == len(i)


def test_delayed_drill_rotates_oldest_unresolved_first_and_excludes_recent_retries():
    rows = [attempt("A0", "WRONG", 3), attempt("A0", "CORRECT", 3),
            attempt("A1", "WRONG", 2), attempt("A2", "WRONG", 1),
            attempt("A3", "WRONG", 1), attempt("A3", "CORRECT", 2)]
    records = item_evidence(pd.DataFrame(rows))
    topic = rank_topics(bank(), records, {}, "subtopic")[0]
    now = pd.Timestamp("2026-12-03T08:00:00Z")
    assert drill_ids(topic, records, "Delayed retest", now=now) == ["A2", "A1"]
    assert drill_ids(topic, records, "Review mistakes", now=now) == ["A2", "A1", "A0"]
    assert drill_ids(topic, records, "Fresh questions") == ["A4"]


def test_reviewed_labels_respect_overrides_and_do_not_pollute_landform_drill():
    from backend.learning_focus import assessment_bank
    original = pd.DataFrame([
        ("70th_Q94", "GEOGRAPHY", "GEO_PHYSICAL", "GEO_PHYS_GEOMORPH"),
        ("70th_Q2", "GEOGRAPHY", "GEO_PHYSICAL", "GEO_PHYS_GEOMORPH"),
        ("69th_Q82", "GEOGRAPHY", "GEO_PHYSICAL", "GEO_PHYS_GEOMORPH"),
        ("69th_Q6", "SCIENCE", "SCI_PHY_OPTICS_MODERN", "SCI_PHY_MODERN_SEMI")
    ], columns=["question_id", "subject_id", "unit_id", "subtopic_id"])
    reviewed = assessment_bank(original)
    assert reviewed.subject_id.iloc[3] == "CURRENT_AFFAIRS"
    assert reviewed.subtopic_id.iloc[2] == "GEO_PHYS_CLIMATOLOGY"
    assert reviewed[reviewed.subtopic_id == "GEO_PHYS_GEOMORPH"].question_id.tolist() == ["70th_Q2"]
    assert assessment_bank(original, {"70th_Q94": {}}).subtopic_id.iloc[0] == original.subtopic_id.iloc[0]
    assert original.subject_id.iloc[3] == "SCIENCE"
