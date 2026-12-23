"""The dated PDF schedule, subject draws and read-only views of the existing ledger."""
import json
import random
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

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


def terms(text):
    return {x.rstrip("s") for x in re.findall(r"[a-z]{4,}|\d{4}", text.lower())
            if x not in {"with", "india", "indian", "bihar", "part", "history", "general",
                         "science", "period", "current", "affairs", "questions", "important"}}


def topic(row):
    return unit_label(row.get("unit_id") or row.get("subject_id"))


def theme_numbers(text):
    found = set(re.findall(r"(?<!\d)(\d{1,3})\.", text))
    for low, high in re.findall(r"(?<!\d)(\d{1,3})–(\d{1,3})(?!\d)", text):
        found.update(str(n) for n in range(int(low), int(high)+1))
    found.update(re.findall(r"\d+–\d+,\s*(\d+):", text))
    return sorted(found & THEMES.keys(), key=int)


def match_topics(row, keywords):
    qid = row["question_id"]
    if qid.startswith("PLAN_CA_BG_"):
        n = qid.split("_")[3]
        return {n: 5} if n in keywords else {}
    stem = terms(str(row["stem_en"]))
    labels = terms(str(row.get("unit_id"))+" "+str(row.get("subtopic_id")))
    return {n: len(stem & words)*2 + len(labels & words) for n, words in keywords.items()
            if (stem | labels) & words}


def draw(day, slot, count, pyq, qb, attempts, sessions):
    if not 1 <= day <= len(DAYS) or not 0 <= slot < len(DAYS[day-1]["slots"]) or not 20 <= count <= 30:
        raise ValueError("Choose a scheduled subject and 20–30 questions.")
    entry = DAYS[day-1]
    name, themes = entry["slots"][slot]
    sid = subject(name)
    banks = [pyq, qb]
    if sid == "CURRENT_AFFAIRS":
        banks.append(ca_bank())
    rows = [r for bank in banks if not bank.empty
            for r in bank[bank.subject_id == sid].to_dict("records")]
    seen = {}
    misses = set()
    earlier = {r.session_id for r in sessions.itertuples()
               if 0 < plan_day(r.mode) < day and cycle(plan_day(r.mode)) < cycle(day)}
    for a in attempts.itertuples():
        if a.subject_id != sid:
            continue
        seen[a.question_id] = a.outcome
        if a.outcome == "CORRECT":
            misses.discard(a.question_id)
        elif a.session_id in earlier:
            misses.add(a.question_id)
    numbers = theme_numbers(themes)
    keywords = {n: terms(THEMES[n]) for n in numbers}
    for part in themes.split(";"):
        for n in theme_numbers(part):
            keywords[n].update(terms(part))
    if "36" in keywords:
        keywords["36"].update(terms("noncooperation civil disobedience quit gandhi gandhian"))
    if "25" in keywords:
        keywords["25"].update(terms("harappan harappa mohenjo lothal"))
    if "14" in keywords:
        keywords["14"].add("history")
        if "Ancient & Medieval" in themes:
            keywords["14"].discard("modern")
    if "22" in keywords:
        keywords["22"].update(terms("maurya ashoka chandragupta"))
    random.shuffle(rows)
    matches = {r["question_id"]: match_topics(r, keywords) for r in rows}
    def rank(r):
        qid = r["question_id"]
        scores = matches[qid]
        return (bool(scores), qid in misses, not qid.startswith("PLAN_CA_BG_"),
                qid not in seen, max(scores.values(), default=0))
    ordered = sorted(rows, key=rank, reverse=True)
    # Keep the revision queue in scope. Extend to the subject only after topic matches.
    picked = {}
    def take(r):
        key = " ".join(str(r["stem_en"]).lower().split())
        picked.setdefault(key, r)
    for r in ordered:
        qid = r["question_id"]
        if qid in misses and (matches[qid] or not any(matches.values())):
            take(r)
        if len(picked) >= count//2:
            break
    # Round-robin matching themes so a large unit cannot crowd out smaller ones.
    queues = [[r for r in reversed(ordered) if n in matches[r["question_id"]]] for n in numbers]
    while any(queues) and len(picked) < count:
        for queue in queues:
            if queue and len(picked) < count:
                take(queue.pop())
    for r in ordered:
        if len(picked) == count:
            break
        take(r)
    if len(picked) < 20:
        raise ValueError("Fewer than 20 eligible questions remain for this subject.")
    selected = list(picked.values())
    random.shuffle(selected)
    timed = entry["recall"] == "Test" or (sid == "MENTAL_ABILITY" and day in (16, 22))
    return dict(ids=[r["question_id"] for r in selected], subject=sid, timed=timed,
                mode=f"PLAN_{day:02}_{sid}", repeats=sum(r["question_id"] in misses for r in selected),
                matches=sum(rank(r)[0] for r in selected))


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
