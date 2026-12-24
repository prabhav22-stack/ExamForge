"""Explicit question-to-theme index for the 24-day plan only."""
from collections import defaultdict
from functools import lru_cache
import json
import random
import re
import unicodedata

import pandas as pd

from backend.plan_extra import ROOT, associations, maths
from backend.plan_ca import dated_cards
from core.practice.current_72 import plan_tags

DATED = plan_tags()

IDS = json.loads((ROOT / "plan_ids.json").read_text(encoding="utf8"))
THEMES = json.loads((ROOT / "plan_themes.json").read_text(encoding="utf8"))
SPECIAL = {
    "series":105, "directions":105, "relations":105, "di":105, "work":104, "basic":104, "profit":104,
    "aug":0, "nov":0, "people":0, "1a":1, "1b":1, "14a":14, "14b":14,
}
MATH = {2:["series"], 5:["basic"], 11:["relations","directions","di","profit"], 15:["pyq15"],
        16:["work","pyq16"], 22:["di"], 24:["basic","profit","series","work","di"]}
MONTHS = {12:["people"],13:["nov"],19:["people","aug"],20:["nov"],24:["people","aug","nov"]}


def scope(day, sid, numbers):
    if sid == "MENTAL_ABILITY":
        return MATH[day]
    if sid == "CURRENT_AFFAIRS" and day in MONTHS:
        return MONTHS[day]
    parts = {"1":{1:["1a"],2:["1b"]}, "14":{1:["14a"],3:["14b"]}}
    return [key for n in numbers for key in (
        parts[n].get(day,[n+"a",n+"b"]) if n in parts else [n])]


def identity(stem):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(stem)).casefold())


@lru_cache(maxsize=1)
def extras():
    rows = []
    for q in (*associations(), *maths()):
        tag = q["plan_tag"]
        n = SPECIAL[tag] if tag in SPECIAL else int(tag)
        sid = next(s for end,s in [(13,"CURRENT_AFFAIRS"),(20,"BIHAR_SPECIAL"),(45,"HISTORY"),
                   (72,"SCIENCE"),(85,"POLITY"),(96,"GEOGRAPHY"),(103,"ECONOMY"),(105,"MENTAL_ABILITY")] if n<=end)
        q.update(subject_id=sid, unit_id=THEMES.get(str(n), "Aug–Oct 2026" if tag!="nov" else "Nov–Dec 2026"),
                 subtopic_id=tag)
        rows.append(q)
    return pd.DataFrame(rows).fillna("")


def eligible_rows(pyq,qb,sid,tags):
    for bank in (pyq,qb):
        if bank.empty:
            continue
        for q in bank.loc[bank.subject_id==sid, ["question_id","stem_en"]].itertuples():
            tag = next((t for t in DATED.get(q.question_id, ()) if t in tags), IDS.get(q.question_id))
            if tag in tags:
                yield q.question_id, tag, q.stem_en
    bank = extras()
    for q in bank[(bank.subject_id==sid) & bank.plan_tag.isin(tags)].itertuples():
        yield q.question_id, q.plan_tag, q.stem_en
    if sid == "CURRENT_AFFAIRS":
        for i,q in enumerate(dated_cards()):
            tag = "5" if i<2 else "7" if 3<=i<=5 else "1a" if 11<=i<=14 else None
            if tag in tags:
                yield q["question_id"],tag,q["stem_en"]


def select(pyq,qb,sid,tags,count,attempts,exposed,day):
    candidates = list(eligible_rows(pyq,qb,sid,tags))
    random.shuffle(candidates)
    status = {}
    stems = {qid:identity(stem) for qid,_,stem in candidates}
    # A duplicate ID from another source cannot reintroduce a completed stem.
    previous = set(exposed)
    if not attempts.empty:
        previous.update(attempts.question_id)
    if previous:
        for bank in (pyq,qb):
            if not bank.empty:
                for q in bank.loc[bank.question_id.isin(previous), ["question_id","stem_en"]].itertuples():
                    stems[q.question_id] = identity(q.stem_en)
        if any(str(q).startswith("PLAN_CA_BG_") for q in previous):
            from backend.plan_ca import background_cards
            for old in background_cards():
                stems[old["question_id"]] = identity(old["stem_en"])
        for qid in exposed:
            if qid in stems:
                status[stems[qid]] = "DRAWN"
        for a in attempts.itertuples():
            if a.question_id in stems:
                status[stems[a.question_id]] = a.outcome
    fresh,wrong = defaultdict(list),defaultdict(list)
    for qid,tag,stem in candidates:
        key = stems[qid]
        result = status.get(key)
        if result is None or result=="WRONG":
            (wrong if result else fresh)[tag].append((qid,key))
    # Give dated additions a place alongside existing monthly and theme questions.
    if sid == "CURRENT_AFFAIRS":
        for queue in fresh.values():
            queue.sort(key=lambda item: item[0] in DATED)
    picks = {}
    def take(queues, limit, allowed):
        while len(picks)<limit and any(queues[t] for t in allowed):
            for t in allowed:
                if queues[t] and len(picks)<limit:
                    qid,key = queues[t].pop()
                    picks.setdefault(key,qid)
    def fill(allowed,limit):
        if day>=14:
            take(wrong,min(limit,len(picks)+(limit-len(picks))//2),allowed)
        take(fresh,limit,allowed)
        take(wrong,limit,allowed)
    if day==16 and "work" in tags:
        fill(["pyq16"],10)
        fill(["work"],count)
    else:
        fill(tags,count)
    if len(picks)<20:
        raise ValueError(f"Only {len(picks)} unused or previously wrong questions remain for these topics. "
                         "At least 20 are required. Review the test ledger or select another day.")
    selected = list(picks.values())
    random.shuffle(selected)
    return selected, sum(status.get(key)=="WRONG" for key in picks)
