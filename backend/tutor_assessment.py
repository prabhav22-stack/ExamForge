"""Descriptive diagnostics and stratified sampling for the study tutor."""
from math import ceil, isfinite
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
        banks.append(eligible_questions(paper))
    if source != "PYQ":
        banks.append(get_qb_bank())
    if not banks:
        return pd.DataFrame(columns=["question_id", "subject_id", "unit_id", "subtopic_id", "branch_id", "exam_cycle", "stem"])
    bank = pd.concat(banks, ignore_index=True).drop_duplicates("question_id")
    items = inventory(bank)
    items["stem"] = items.question_id.map(dict(zip(bank.question_id, bank.stem_en.map(words))))
    if "exam_cycle" in bank.columns:
        items["exam_cycle"] = items.question_id.map(dict(zip(bank.question_id, bank.exam_cycle.fillna("").astype(str))))
    else:
        items["exam_cycle"] = ""
    return items


_QUALIFIED_UNIT_NAMES = {
    "GEO_INDIAN": "Indian Geography",
    "GEO_PHYSICAL": "Physical Geography",
    "GEO_WORLD_MAPPING": "World Geography",
    "HIS_ANCIENT": "Ancient History",
    "HIS_MEDIEVAL": "Medieval History",
}
_AMBIGUOUS_SINGLE_WORDS = {"indian", "physical", "world", "ancient", "medieval", "modern", "general", "other", "misc", "all", "state"}


def scope_labels(items):
    labels = {}
    for field, label in (("subtopic_id", subtopic_label), ("unit_id", unit_label),
                         ("branch_id", str), ("subject_id", subject_label)):
        if field not in items.columns:
            continue
        for value in items[field].unique():
            if value:
                raw_title = value.replace("_", " ").title()
                pretty = _QUALIFIED_UNIT_NAMES.get(str(value), label(value)) if field == "unit_id" else label(value)
                for name in (raw_title, pretty):
                    key = words(name)
                    if key and key not in _AMBIGUOUS_SINGLE_WORDS:
                        labels[key] = (field, value, pretty if field == "unit_id" and str(value) in _QUALIFIED_UNIT_NAMES else name)
    if "exam_cycle" in items.columns:
        for cyc in items["exam_cycle"].unique():
            cyc_s = str(cyc or "").strip()
            if not cyc_s or cyc_s == "QB_PRACTICE":
                continue
            pretty = f"{cyc_s.replace('_', ' ')} BPSC" if "CDPO" not in cyc_s and "CA" not in cyc_s else cyc_s.replace("_", " ")
            for variant in (cyc_s, f"{cyc_s} bpsc", pretty):
                k = words(variant)
                if k:
                    labels[k] = ("exam_cycle", cyc_s, pretty)
    return labels


_FREEDOM_UNITS = (
    "inc_freedom_struggle",
    "HIS_INC_SWADESHI_REV",
    "HIS_GANDHIAN_MASS_MOVEMENTS",
    "HIS_CONSTITUTIONAL_SUBHAS_INDEP",
    "HIS_REFORMS_PRESS_EDUCATION",
)


def _match_special_scope(cleaned_query, items):
    if cleaned_query in ("", "all", "all subjects", "overall", "assess me", "assess my performance"):
        return "All subjects", items
    if re.search(r"\b(indian national movement|freedom struggle|indian independence movement|national movement|inc freedom struggle)\b", cleaned_query):
        mask = items["unit_id"].astype(str).isin(_FREEDOM_UNITS) | items["unit_id"].astype(str).str.lower().str.contains("freedom_struggle")
        sub = items[mask]
        if not sub.empty:
            return "Indian National Movement", sub
    if cleaned_query in ("bihar", "bihar special", "bihar gk"):
        sub = items[items["subject_id"].astype(str) == "BIHAR_SPECIAL"]
        if not sub.empty:
            return "Bihar Special", sub
    if re.search(r"\b(socio religious reforms?|social reform movements?)\b", cleaned_query):
        mask = items["unit_id"].astype(str).isin(("socio_religious_reforms", "HIS_REFORMS_PRESS_EDUCATION"))
        sub = items[mask]
        if not sub.empty:
            return "Socio-Religious Reforms", sub
    return None


def choose_scope(query, items):
    if items.empty:
        return "", items
    labels = scope_labels(items)
    raw_q = words(query)
    if raw_q in labels:
        field, value, name = labels[raw_q]
        return name, items[items[field] == value]
    cleaned = re.sub(
        r"\b(?:assess|my|performance|in|on|strength|knowledge|of|the|evaluate|diagnose|diagnostic|test|me|please|give|a|for|so|far|how|am|i|doing|strong|weak|what|should|study|focus|do|don|dont|t|not|no|never|without|start|begin|want|create|make|only|just)\b",
        " ",
        raw_q,
    )
    cleaned = " ".join(cleaned.split())
    special = _match_special_scope(cleaned, items)
    if special is not None:
        return special

    # Exact match on cleaned query
    if cleaned in labels:
        field, value, name = labels[cleaned]
        return name, items[items[field] == value]

    # Check if both an exam_cycle and a subject/unit appear (e.g. "71st BPSC Polity")
    cycle_hits = [k for k in labels if labels[k][0] == "exam_cycle" and f" {k} " in f" {raw_q} "]
    topic_hits = [k for k in labels if labels[k][0] != "exam_cycle" and f" {k} " in f" {raw_q} "]
    if cycle_hits and topic_hits:
        ck = max(cycle_hits, key=len)
        tk = max(topic_hits, key=len)
        cf, cv, cn = labels[ck]
        tf, tv, tn = labels[tk]
        sub = items[(items[cf] == cv) & (items[tf] == tv)]
        if not sub.empty:
            return f"{cn} · {tn}", sub

    # Prefer longest substring match contained in raw_q / cleaned
    matches = [name for name in labels if f" {name} " in f" {cleaned} " or f" {name} " in f" {raw_q} "]
    if matches:
        best_len = max(len(m) for m in matches)
        top = [m for m in matches if len(m) == best_len]
        if len(top) == 1:
            field, value, name = labels[top[0]]
            return name, items[items[field] == value]
        # Union identical-length ties (e.g., QB + PYQ scopes)
        mask = pd.Series(False, index=items.index)
        chosen_name = labels[top[0]][2]
        for m in top:
            field, value, _ = labels[m]
            mask |= (items[field] == value)
        return chosen_name, items[mask]

    # Partial token match (e.g. "Quit India" matching "Quit India 42" & "Quit India Movement")
    if len(cleaned) >= 4:
        partial = [name for name in labels if f" {cleaned} " in f" {name} "]
        if partial:
            # Prefer subject/branch/unit over subtopics only if exact; otherwise union all matching scopes
            mask = pd.Series(False, index=items.index)
            names = []
            for m in partial:
                field, value, disp = labels[m]
                mask |= (items[field] == value)
                names.append(disp)
            # Use shortest clean display name (e.g. cleaned title)
            title = min(names, key=len) if len(set(names)) == 1 else cleaned.title()
            sub = items[mask]
            if not sub.empty:
                return title, sub
    return "", items.iloc[:0]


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


def _empty_assessment(message, query, master):
    return {
        "kind": "assessment",
        "empty": True,
        "answer": message,
        "items": [],
        "ids": [],
        "focus": [],
        "cycles": master.get("cycles", []),
        "stats": summarize([], {}),
        "groups": [],
        "available": 0,
        "by_source": {},
        "retests": 0,
        "timing": {"CORRECT": {"n": 0, "median": None}, "WRONG": {"n": 0, "median": None}},
        "confidence": {},
        "subjects": {},
        "planned": 0,
        "scope": query,
    }


def diagnostic(store, source, query, session_id=""):
    master = get_master_priorities()
    items = assessment_items(store, source)
    attempts = store.load_attempts_df()
    previous = set()
    relaxed_note = ""
    if session_id:
        if source != "Both":
            items = assessment_items(store, "Both")
        previous = set(attempts.loc[attempts.session_id != session_id, "question_id"]) if not attempts.empty else set()
        attempts = attempts[attempts.session_id == session_id] if not attempts.empty else attempts
        items = items[items.question_id.isin(attempts.question_id)] if not attempts.empty else items.iloc[:0]
        from backend.study_guide import movement_topic
        items = items.copy()
        freedom_lower = {u.lower() for u in _FREEDOM_UNITS}
        movement = items.unit_id.astype(str).str.lower().apply(
            lambda u: u in freedom_lower or "freedom_struggle" in u
        )
        for idx in items.index[movement]:
            label = movement_topic(items.at[idx, "stem"])
            if label:
                items.at[idx, "subtopic_id"] = label
        name = "This assessment"
    else:
        name, scoped_items = choose_scope(query, items)
        if scoped_items.empty and source != "Both":
            both_items = assessment_items(store, "Both")
            name, scoped_items = choose_scope(query, both_items)
            if not scoped_items.empty:
                relaxed_note = f" (expanded from {source} to Both banks)"
        items = scoped_items
    if items.empty:
        msg = (
            f"No recorded attempts found for session {session_id}."
            if session_id
            else "No matching scope. Try a subject, branch, exam cycle (e.g. 71st BPSC) or exact topic from Performance."
        )
        return _empty_assessment(msg, query, master)

    records = item_evidence(attempts)
    scoped = attempts[attempts.question_id.isin(items.question_id)] if not attempts.empty else attempts
    first = (
        scoped[scoped.outcome.isin(["CORRECT", "WRONG"])].sort_values("created_at", kind="stable").drop_duplicates("question_id")
        if not scoped.empty
        else scoped
    )
    seconds = pd.to_numeric(first.time_spent_sec, errors="coerce") if not first.empty else pd.Series(dtype=float)
    timing = {}
    for outcome in ("CORRECT", "WRONG"):
        times = seconds[(seconds > 0) & (first.outcome == outcome)] if not first.empty else pd.Series(dtype=float)
        med = float(times.median()) if len(times) else None
        timing[outcome] = {"n": int(len(times)), "median": med if (med is not None and isfinite(med)) else None}
    confidence = {}
    for tag in ("SURE", "FIFTY_FIFTY", "GUESS"):
        tagged = first[first.confidence_tag == tag] if not first.empty else first
        if len(tagged):
            confidence[tag] = {"n": int(len(tagged)), "correct": int((tagged.outcome == "CORRECT").sum())}
    totals = summarize(items.question_id, records)
    seen_stems = set(items.loc[items.question_id.isin(records), "stem"])
    rng = SystemRandom()
    history = {level: {(row["subject_id"], row[level + "_id"]): row
                       for row in master.get(level, [])} for level in ("unit", "subtopic")}
    groups = []
    queues = []
    retest_queues = []
    fields = ["subject_id", "branch_id", "unit_id", "subtopic_id"]
    freedom_set = {u.lower() for u in _FREEDOM_UNITS}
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
                    (historical.get("appearances") or 0) if tier == 1 else 0,
                    detail.get("mean", 0), parent.get("mean", 0), -stats["n"])
        fresh = [(qid, stem) for qid, stem in zip(part.question_id, part.stem)
                 if qid not in records and stem and stem not in seen_stems]
        rng.shuffle(fresh)
        queues.append((priority, fresh))
        missed = [qid for qid in part.question_id if qid in records and records[qid].open_error]
        retest_candidates = [(qid, stem) for qid, stem in zip(part.question_id, part.stem) if qid in missed]
        if not retest_candidates:
            retest_candidates = [(qid, stem) for qid, stem in zip(part.question_id, part.stem)]
        retest_queues.append((priority, retest_candidates))
        practice = [qid for qid, _ in fresh] + missed
        if not practice:
            practice = part.question_id.tolist()
        if detail.get("subtopic_name"):
            path = [detail["subtopic_name"]]
        title = parent.get("unit_name") or unit_label(unit)
        if session_id and str(unit).lower() in freedom_set:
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
    if not draw and retest_queues:
        retest_queues.sort(key=lambda pair: pair[0], reverse=True)
        seen_ids = set()
        for _, rqueue in retest_queues:
            for qid, _ in rqueue:
                if qid not in seen_ids:
                    seen_ids.add(qid)
                    draw.append(qid)
                    if len(draw) >= count:
                        break
            if len(draw) >= count:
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
        "kind": "assessment", "answer": f"{name}{relaxed_note}", "items": [], "ids": draw,
        "focus": focus, "cycles": master.get("cycles", []),
        "stats": totals, "groups": rows, "available": len(groups), "by_source": by_source,
        "retests": len(previous.intersection(items.question_id)),
        "timing": timing, "confidence": confidence, "subjects": subjects,
        "planned": count, "scope": query,
    }
