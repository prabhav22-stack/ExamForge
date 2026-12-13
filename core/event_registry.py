"""Dated reading records, independent from the scored CA bank."""
from datetime import date
from urllib.parse import urlsplit

from core.priorities import read_csv


def events(root, master, as_of):
    topics = {r["subtopic_id"]: r for r in master["subtopic"] if r["subject_id"] == "CURRENT_AFFAIRS"}
    seen = set()
    for r in read_csv(root/"data/registry/primary_events.csv"):
        url = urlsplit(r["url"])
        if url.scheme != "https" or url.hostname not in {"www.pib.gov.in","www.isro.gov.in","www.rbi.org.in",
                                                          "state.bihar.gov.in","asean.org"}:
            raise ValueError("Unexpected publisher")
        if r["url"] in seen or not r["summary"].strip():
            raise ValueError("Duplicate source or missing summary")
        seen.add(r["url"])
        published = date.fromisoformat(r["published"])
        event = date.fromisoformat(r["event_date"])
        if max(published, event) > as_of:
            continue
        t = topics[r["subtopic_id"]]
        yield dict(**r, publisher=url.hostname, topic=t["subtopic_name"], unit_id=t["unit_id"],
                   cycles_seen=t["appearances"], historical_mean=round(t["mean"], 3),
                   age_days=(as_of-event).days)
