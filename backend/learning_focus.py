"""Item-level learning evidence. The unit of observation is one playable question ID."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt
from pathlib import Path
from statistics import median

import pandas as pd

from core.branches import branch_labels


# This legacy bucket includes unrelated questions. Use broader categories
# where the registry lacks a defensible subtopic. Never rewrite the source.
_GEOGRAPHY_REVIEW = {
    "67th_cancelled_Q83": ("GEO_PHYSICAL", "GEO_PHYS_OCEANOGRAPHY"),
    "67th_cancelled_Q90": ("", ""),  # solar system
    "67th_cancelled_Q118": ("GEO_INDIAN", ""),  # rice production
    "67th_reexam_Q112": ("", ""),  # solar system
    "67th_reexam_Q122": ("GEO_INDIAN", ""),  # paper industry
    "69th_Q82": ("GEO_PHYSICAL", "GEO_PHYS_CLIMATOLOGY"),
    "69th_Q84": ("GEO_WORLD_MAPPING", ""),  # UAE
    "70th_Q63": ("", ""),  # technopolis
    "70th_Q94": ("", ""),  # human geography
    "70th_Q112": ("", ""),  # orbits
    "70th_reexam_Q18": ("GEO_WORLD_MAPPING", "GEO_WLD_MOUNTAINS_DESERTS"),
    "70th_reexam_Q52": ("GEO_WORLD_MAPPING", ""),
    "70th_reexam_Q109": ("GEO_WORLD_MAPPING", ""),
}


@lru_cache(maxsize=1)
def _reviewed_labels():
    from core.priorities import read_csv
    reg = Path(__file__).resolve().parents[1] / "data/registry"
    taxonomy = {r["subtopic_id"]: r for r in read_csv(reg / "subtopic_registry.csv")}
    return {r["question_id"]: (r["old_unit"], taxonomy[r["subtopic_id"]])
            for r in read_csv(reg / "priority_corrections.csv")}


def assessment_bank(bank, overrides=()):
    """Align PYQ diagnostics with reviewed historical labels before CA expiry checks."""
    result = bank.copy()
    ids = result.question_id
    available = ~ids.isin(overrides)
    for qid, (unit, topic) in _GEOGRAPHY_REVIEW.items():
        mask = available & ids.eq(qid) & result.subtopic_id.eq("GEO_PHYS_GEOMORPH")
        if mask.any():
            result.loc[mask, ["unit_id", "subtopic_id"]] = [unit, topic]
    fields = ["subject_id", "unit_id", "subtopic_id"]
    for qid, (old, label) in _reviewed_labels().items():
        mask = available & ids.eq(qid) & result.unit_id.eq(old)
        if mask.any():
            result.loc[mask, fields] = [label[f] for f in fields]
    return result


def wilson(hits, n):
    """95% Wilson score limits. Undefined if there have been no choices."""
    if not n:
        return None, None
    z = 1.959963984540054
    p = hits / n
    centre = p + z*z/(2*n)
    width = z * sqrt((p*(1-p) + z*z/(4*n))/n)
    return max(0., (centre-width)/(1+z*z/n)), min(1., (centre+width)/(1+z*z/n))


@dataclass
class Evidence:
    first: str = ""
    first_seconds: float = 0
    last: str = ""
    last_at: object = None
    open_error: bool = False
    confident: bool = False
    guessed: bool = False
    misses: int = 0
    last_miss: object = None
    tested_later: bool = False
    recovered: bool = False
    tag: str = ""

    def observe(self, row):
        self.last_at = row.at
        if row.outcome not in ("CORRECT", "WRONG"):
            self.last = "skip" if row.selected_option in ("SKIP", "E", "UNATTEMPTED") else "blank"
            return
        self.last = row.outcome
        if not self.first:
            self.first = row.outcome
            self.first_seconds = row.time_spent_sec
        later = self.last_miss is not None and row.at - self.last_miss >= pd.Timedelta(days=1)
        self.tested_later |= later
        self.guessed = row.outcome == "CORRECT" and row.confidence_tag == "GUESS"
        if row.outcome == "WRONG":
            self.misses += 1
            self.last_miss = row.at
            self.confident |= row.confidence_tag == "SURE"
            self.open_error, self.recovered = True, False
            self.tag = row.error_tag
        elif later and not self.guessed:
            self.open_error, self.confident, self.recovered = False, False, True


def _ordered(attempts):
    """Collapse repeats before grouping. Never credit a same-session correction as retention."""
    rows = attempts.reindex(columns=["question_id", "outcome", "selected_option", "confidence_tag",
                                     "error_tag", "time_spent_sec", "created_at"],
                            fill_value="").astype(object).fillna("")
    rows["at"] = pd.to_datetime(rows.created_at, utc=True, errors="coerce", format="mixed")
    rows["time_spent_sec"] = pd.to_numeric(rows.time_spent_sec, errors="coerce").fillna(0)
    return rows.sort_values("at", kind="stable", na_position="first")


def item_evidence(attempts):
    records = defaultdict(Evidence)
    for row in _ordered(attempts).itertuples(index=False):
        if row.question_id:
            records[row.question_id].observe(row)
    return dict(records)


def inventory(bank):
    items = bank[["question_id", "subject_id", "unit_id", "subtopic_id"]].fillna("").copy()
    items["branch_id"] = branch_labels(bank)
    items.loc[items.branch_id.eq("Unclassified"), "branch_id"] = ""
    return items.drop_duplicates("question_id")


def summarize(ids, records):
    sampled = [records[i] for i in ids if i in records]
    answered = [v for v in sampled if v.first]
    n = len(answered)
    correct = sum(v.first == "CORRECT" for v in answered)
    unresolved = [v for v in answered if v.open_error]
    times = [v.first_seconds for v in answered if v.first_seconds > 0]
    low, high = wilson(correct, n)
    return dict(total=len(ids), seen=len(sampled), n=n, correct=correct,
                accuracy=correct/n if n else None, low=low, high=high,
                open=len(unresolved), sure=sum(v.confident for v in unresolved),
                repeated=sum(v.misses > 1 for v in unresolved),
                guessed=sum(v.guessed for v in answered),
                delayed=sum(v.tested_later for v in answered),
                recovered=sum(v.recovered for v in answered),
                blanks=sum(v.last == "blank" for v in sampled),
                skips=sum(v.last == "skip" for v in sampled),
                seconds=median(times) if times else None)


def rank_topics(items, records, master, level, historical=True):
    """Keep taxonomy paths distinct, even for identically named QB topics."""
    fields = ["subject_id", "branch_id", "unit_id", "subtopic_id"]
    field = level + "_id"
    keys = fields[:fields.index(field)+1]
    history = {(r["subject_id"], r[field]): r for r in master.get(level, [])}
    groups = defaultdict(list)
    for row in items[keys + ["question_id"]].itertuples(index=False, name=None):
        groups[row[:-1]].append(row[-1])
    ranked = []
    for path, ids in groups.items():
        topic = path[-1]
        if not topic:
            continue
        info = history.get((path[0], topic), {})
        stats = summarize(ids, records)
        mean = info.get("mean") if historical else None
        risk = wilson(stats["open"], stats["n"])[0] or 0.
        # A recurring issue spans distinct items. Single misses get a check,
        # even when they represent 100% of choices. Never invent a PYQ weight.
        if stats["open"]:
            tier = 0 if stats["open"] >= 2 else 1
        elif stats["guessed"] or stats["skips"] or stats["blanks"]:
            tier = 2
        else:
            tier = 3 if not stats["n"] else 4
        ranked.append(dict(**stats, ids=ids, path=path, subject=path[0], topic=topic,
                           name=info.get(level+"_name") or topic.replace("_", " ").title() or "Unclassified",
                           mean=mean, tier=tier, priority=risk * mean if mean is not None else risk))
    # If some topics have no historical mapping, use the same personal-only
    # scale throughout. Never compare a proportion with a weighted score.
    if historical and any(r["mean"] is None for r in ranked):
        for r in ranked:
            r["priority"] = wilson(r["open"], r["n"])[0] or 0.
    return sorted(ranked, key=lambda r: (r["tier"], -r["priority"], -r["repeated"],
                  -r["sure"], -r["open"], -(r["mean"] or 0), -r["total"], r["path"]))


def drill_ids(topic, records, kind, limit=10, now=None):
    """Exact topic membership only. No widening to a different unit on a thin bank."""
    ids = topic["ids"]
    if kind == "Fresh questions":
        return [q for q in ids if q not in records][:limit]
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    review = []
    for q in ids:
        e = records.get(q)
        if not e:
            continue
        if kind == "Delayed retest" and e.open_error and now - e.last_at >= pd.Timedelta(days=1):
            review.append(q)
        elif kind == "Check guesses" and e.guessed:
            review.append(q)
        elif kind == "Unanswered" and e.last in ("blank", "skip"):
            review.append(q)
        elif kind == "Review mistakes" and e.open_error:
            review.append(q)
    return sorted(review, key=lambda q: (records[q].last_at.value, -records[q].confident,
                                         -records[q].misses, q))[:limit]


def check_priorities(attempts, items, master, level, historical=False):
    """Daily replay on unseen items. Days without both comparison groups are omitted.

    Current taxonomy and historical weights are held fixed, so this evaluates the
    learner signal retrospectively, never an exam forecast or a causal effect.
    """
    rows = _ordered(attempts[attempts.question_id.isin(items.question_id)])
    undated = set(rows.loc[rows["at"].isna(), "question_id"])
    rows = rows[~rows.question_id.isin(undated)]
    seen = defaultdict(Evidence)
    result = dict(days=0, focus_n=0, focus_wrong=0, other_n=0, other_wrong=0)
    # Preserve full bank sizes for tie breaks, independent of future practice.
    for _, day in rows.groupby(rows["at"].dt.tz_convert("Asia/Kolkata").dt.date):
        if seen:
            topics = rank_topics(items, seen, master, level, historical)
            tested = [r for r in topics if r["n"]]
            focus = [r for r in tested if r["open"]][:3]
            focus_ids = {q for r in focus for q in r["ids"]}
            other_ids = {q for r in tested for q in r["ids"]} - focus_ids
            fresh = day[~day.question_id.isin(seen)].drop_duplicates("question_id")
            fresh = fresh[fresh.outcome.isin(["CORRECT", "WRONG"])]
            groups = {"focus": fresh[fresh.question_id.isin(focus_ids)],
                      "other": fresh[fresh.question_id.isin(other_ids)]}
            if all(len(g) for g in groups.values()):
                result["days"] += 1
                for name, sample in groups.items():
                    result[name+"_n"] += len(sample)
                    result[name+"_wrong"] += int(sample.outcome.eq("WRONG").sum())
        for row in day.itertuples(index=False):
            seen[row.question_id].observe(row)
    return result
