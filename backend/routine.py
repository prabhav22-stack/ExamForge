"""The dated PDF schedule, subject draws and read-only views of the existing ledger."""
import json
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from backend.plan_pool import scope, select
from backend.labels import unit_label
from backend.plan_ca import dated_cards, background_cards
from core.practice.random_sampler import apply_option_order

DAYS = json.loads(Path(__file__).with_name("revision_plan.json").read_text(encoding="utf8"))
THEMES = json.loads(Path(__file__).with_name("plan_themes.json").read_text(encoding="utf8"))
START = date(2026, 12, 23)
for number in (22, 24):
    row = DAYS[number-1]
    row["slots"].append(["Mental Ability", row["recall"]])


def subject(name):
    base = name.split(" (")[0]
    return "SCIENCE" if base == "General Science" else base.upper().replace(" ", "_")


def cycle(day):
    return 1 if day <= 13 else 2 if day <= 20 else 3


def plan_day(mode):
    m = re.fullmatch(r"PLAN_(\d+)_[A-Z_]+", str(mode))
    return int(m[1]) if m else 0


def today():
    now = datetime.now(timezone(timedelta(hours=5, minutes=30))).date()
    return (now - START).days + 1


def ca_bank():
    return pd.DataFrame([*dated_cards(), *background_cards()]).fillna("")


def topic(row):
    return unit_label(row.get("unit_id") or row.get("subject_id"))


def theme_numbers(text):
    found = set(re.findall(r"(?<!\d)(\d{1,3})\.", text))
    for low, high in re.findall(r"(?<!\d)(\d{1,3})–(\d{1,3})(?!\d)", text):
        found.update(str(n) for n in range(int(low), int(high)+1))
    found.update(re.findall(r"\d+–\d+,\s*(\d+):", text))
    return sorted(found & THEMES.keys(), key=int)


def tracker():
    rows = {num: {"name": name, "dates": []} for num, name in THEMES.items()}
    for entry in DAYS:
        for name, text in entry["slots"]:
            for num in theme_numbers(text):
                rows[num]["subject"] = subject(name)
                rows[num]["dates"].append(entry["day"])
    return rows


def draw(day, slot, count, pyq, qb, attempts, sessions, exposed=()):
    if not 1 <= day <= len(DAYS) or not 0 <= slot < len(DAYS[day-1]["slots"]) or not 20 <= count <= 30:
        raise ValueError("Choose a scheduled subject and 20–30 questions.")
    entry = DAYS[day-1]
    name, themes = entry["slots"][slot]
    sid = subject(name)
    tags = scope(day, sid, theme_numbers(themes))
    selected, repeats = select(pyq, qb, sid, tags, count, attempts, exposed, day)
    timed = entry["recall"] == "Test" or (sid == "MENTAL_ABILITY" and day in (16, 22))
    return dict(ids=selected, subject=sid, timed=timed, mode=f"PLAN_{day:02}_{sid}",
                repeats=repeats, matches=len(selected))


def history(store, detail=None):
    from backend.workspace_service import _find_questions_by_ids
    sessions = store.load_sessions_df()
    attempts = store.load_attempts_df(with_order=bool(detail))
    if detail:
        attempts = attempts[attempts.session_id == detail]
        failed = attempts[attempts.outcome != "CORRECT"]
        ids = failed.question_id.tolist()
        bank = {q["question_id"]: q for q in _find_questions_by_ids(ids).to_dict("records")} if ids else {}
        result = []
        for r in failed.to_dict("records"):
            qid = r["question_id"]
            q = apply_option_order(bank[qid], str(r.get("option_order") or "ABCD")) if qid in bank else {}
            def choice(letter):
                return (letter + " · " + str(q.get("option_" + letter.lower(), ""))).rstrip(" ·") if letter else "Blank"
            result.append(dict(id=qid, subject=r["subject_id"], topic=topic(r), stem=q.get("stem_en", qid),
                               selected=choice(r["selected_option"]), correct=choice(r["correct_option"]),
                               explanation=q.get("explanation_text", ""), tag=r["error_tag"]))
        return result
    index = {s.session_id: s for s in sessions.itertuples()}
    records = []
    for (key, sid), group in attempts.groupby(["session_id", "subject_id"], sort=False):
        s = index.get(key)
        if s is None:
            continue
        day = plan_day(s.mode)
        failed = group[group.outcome != "CORRECT"]
        topics = Counter(topic(r) for r in failed.to_dict("records"))
        records.append(dict(id=key, subject=sid, date=str(s.completed_at), day=day,
                            mode=s.mode, total=len(group), correct=len(group)-len(failed),
                            wrong=int((group.outcome == "WRONG").sum()),
                            focus=topics.most_common(4)))
    return sorted(records, key=lambda x: x["date"], reverse=True)
