"""Descriptive diagnostics and stratified sampling for the study tutor."""
from math import ceil
from random import SystemRandom
import re

import pandas as pd

from backend.labels import subject_label, unit_label, subtopic_label
from backend.learning_focus import assessment_bank, inventory, item_evidence, summarize, wilson
from backend.workspace_service import get_master_priorities, get_pyq_bank, get_qb_bank
from core.practice.analytics import eligible_questions


def words(value):
    return " ".join(re.findall(r"[a-z0-9]+|[\u0900-\u097f]+", str(value).lower()))


def assessment_items(store, source):
    banks = []
    if source != "QB":
        paper = assessment_bank(get_pyq_bank(), store.get_classification_overrides())
        banks.append(eligible_questions(paper[~paper.question_id.str.startswith("CA72_")]))
    if source != "PYQ":
        banks.append(get_qb_bank())
    bank = pd.concat(banks, ignore_index=True)
    items = inventory(bank)
    items["stem"] = items.question_id.map(dict(zip(bank.question_id, bank.stem_en.map(words))))
    return items


def scope_labels(items):
    labels = {}
    for field, label in (("subtopic_id", subtopic_label), ("unit_id", unit_label),
                         ("branch_id", str), ("subject_id", subject_label)):
        for value in items[field].unique():
            if value:
                for name in (value.replace("_", " ").title(), label(value)):
                    if words(name) not in ("general", "other", "misc", "all"):
                        labels[words(name)] = (field, value, name)
    return labels


def choose_scope(query, items):
    labels = scope_labels(items)
    query = words(query)
    if query in labels:
        field, value, name = labels[query]
        return name, items[items[field] == value]
    query = re.sub(r"\b(?:assess|my|performance|in|on|strength|knowledge|of|the|evaluate|diagnose|diagnostic|test|me|please|give|a|for)\b", " ", query)
    query = " ".join(query.split())
    if query in ("", "all", "all subjects", "overall", "assess me", "assess my performance"):
        return "All subjects", items
    aliases = {"freedom struggle": "inc freedom struggle",
               "indian independence movement": "inc freedom struggle",
               "socio religious reform movements": "socio religious reforms"}
    query = aliases.get(query, query)
    matches = [name for name in labels if f" {name} " in f" {query} "]
    if not matches:
        # Cover common terms such as "Parliament" in "Union Executive Parliament".
        matches = [name for name in labels if len(query) >= 4 and f" {query} " in f" {name} "]
        if len(matches) != 1:
            return "", items.iloc[:0]
    field, value, name = labels[max(matches, key=len)]
    return name, items[items[field] == value]


def recommendation(stats):
    if stats["sure"]:
        return "Recheck the rule behind confident errors. Explain why each distractor fails."
    if stats["repeated"]:
        return "Relearn the missed concept, then retest it tomorrow without notes."
    if stats["open"] >= 2:
        return "Review missed concepts first, then solve fresh questions."
    if stats["open"]:
        return "Check the missed answer with a second question."
    if stats["guessed"]:
        return "Reconstruct guessed answers without options."
    if stats["skips"] or stats["blanks"]:
        return "Try unanswered items untimed before a speed drill."
    if stats["n"] < 5:
        return "Collect more first attempts."
    if stats["seconds"] and stats["seconds"] > 48:
        return "Practise pacing against the 48-second mock average."
    return "Revisit later to check retention."


def plan_size(n, groups):
    # At p=.5, a 95% Wilson interval has half-width <= .15 at n=39.
    # This is a planning target only. The draw deliberately oversamples weak areas.
    precision_target = ceil(1.96**2 * (1 / (4 * .15**2) - 1))
    return min(50, max(10, precision_target - n, groups))


def diagnostic(store, source, query, session_id=""):
    items = assessment_items(store, source)
    attempts = store.load_attempts_df()
    previous = set()
    if session_id:
        previous = set(attempts.loc[attempts.session_id != session_id, "question_id"])
        attempts = attempts[attempts.session_id == session_id]
        items = items[items.question_id.isin(attempts.question_id)]
        from backend.study_guide import movement_topic
        items = items.copy()
        movement = items.unit_id.str.lower().str.contains("inc_freedom_struggle")
        for idx in items.index[movement]:
            label = movement_topic(items.at[idx, "stem"])
            if label:
                items.at[idx, "subtopic_id"] = label
        name = "This assessment"
    else:
        name, items = choose_scope(query, items)
    if items.empty:
        return {"kind": "answer", "answer": "No matching scope. Try a subject, branch or exact topic from Performance, or select Both banks.", "items": []}

    records = item_evidence(attempts)
    scoped = attempts[attempts.question_id.isin(items.question_id)]
    first = scoped[scoped.outcome.isin(["CORRECT", "WRONG"])].sort_values(
        "created_at", kind="stable").drop_duplicates("question_id")
    seconds = pd.to_numeric(first.time_spent_sec, errors="coerce")
    timing = {}
    for outcome in ("CORRECT", "WRONG"):
        times = seconds[(seconds > 0) & (first.outcome == outcome)]
        timing[outcome] = {"n": len(times), "median": float(times.median()) if len(times) else None}
    confidence = {}
    for tag in ("SURE", "FIFTY_FIFTY", "GUESS"):
        tagged = first[first.confidence_tag == tag]
        if len(tagged):
            confidence[tag] = {"n": len(tagged), "correct": int((tagged.outcome == "CORRECT").sum())}
    totals = summarize(items.question_id, records)
    seen_stems = set(items.loc[items.question_id.isin(records), "stem"])
    rng = SystemRandom()
    master = get_master_priorities()
    history = {level: {(row["subject_id"], row[level + "_id"]): row
                       for row in master[level]} for level in ("unit", "subtopic")}
    groups = []
    queues = []
    fields = ["subject_id", "branch_id", "unit_id", "subtopic_id"]
    for (sid, branch, unit, subtopic), part in items.groupby(fields):
        stats = summarize(part.question_id, records)
        topic = subtopic_label(subtopic) if subtopic else unit_label(unit)
        path = list(dict.fromkeys(filter(None, [branch or subject_label(sid), unit_label(unit), topic])))
        risk = wilson(stats["open"], stats["n"])[0] or 0
        parent = history["unit"].get((sid, unit), {})
        detail = history["subtopic"].get((sid, subtopic), {})
        if detail.get("unit_id") != unit:
            detail = {}
        # Only assign cycle evidence at the level actually matched in the registry.
        historical = detail or parent
        if stats["open"] >= 2 or stats["sure"] or stats["repeated"]:
            tier = 3
        elif stats["open"] or stats["guessed"] or stats["skips"] or stats["blanks"]:
            tier = 2
        elif not stats["n"]:
            tier = 1
        else:
            tier = 0
        priority = (tier, risk, stats["sure"], stats["guessed"],
                    detail.get("mean", 0), parent.get("mean", 0), -stats["n"])
        fresh = [(qid, stem) for qid, stem in zip(part.question_id, part.stem)
                 if qid not in records and stem and stem not in seen_stems]
        rng.shuffle(fresh)
        queues.append((priority, fresh))
        missed = [qid for qid in part.question_id if qid in records and records[qid].open_error]
        practice = [qid for qid, _ in fresh] + missed
        if not practice:
            practice = part.question_id.tolist()
        if detail.get("subtopic_name"):
            path = [detail["subtopic_name"]]
        title = parent.get("unit_name") or unit_label(unit)
        if session_id and unit.lower() == "inc_freedom_struggle":
            title = "Indian national movement"
            path = [topic if subtopic != unit else "Freedom struggle"]
        groups.append((priority, dict(**stats, unit=title,
                                      appearances=historical.get("appearances"),
                                      historyLevel="topic" if detail else "unit",
                                      practice=practice[:5], topic=" · ".join(path), action=recommendation(stats))))

    # Randomize equal priorities so early alphabetic subjects do not dominate short tests.
    rng.shuffle(queues)
    queues.sort(key=lambda pair: pair[0], reverse=True)
    groups.sort(key=lambda pair: pair[0], reverse=True)
    count = plan_size(totals["n"], len(groups))
    draw = []
    while len(draw) < count:
        before = len(draw)
        for _, queue in queues:
            while queue:
                qid, stem = queue.pop()
                if stem not in seen_stems:
                    seen_stems.add(stem)
                    draw.append(qid)
                    break
            if len(draw) == count:
                break
        if before == len(draw):
            break
    rows = [row for _, row in groups if row["seen"]]
    # Include untouched high-frequency topics even when the learner has very few attempts.
    focus = [row for priority, row in groups if priority[0] > 0][:3]
    if not focus:
        focus = sorted(rows, key=lambda row: (row["n"], -(row["seconds"] or 0)))[:3]
    subjects = {subject_label(sid): summarize(part.question_id, records)
                for sid, part in items.groupby("subject_id")}
    by_source = {}
    for pool, part in items.groupby(items.question_id.str.startswith("QB_")):
        by_source["QB" if pool else "PYQ"] = summarize(part.question_id, records)
    return {
        "kind": "assessment", "answer": name, "items": [], "ids": draw,
        "focus": focus, "cycles": master["cycles"],
        "stats": totals, "groups": rows, "available": len(groups), "by_source": by_source,
        "retests": len(previous.intersection(items.question_id)),
        "timing": timing, "confidence": confidence, "subjects": subjects,
        "planned": count, "scope": query,
    }
