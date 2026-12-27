"""Bounded local search and research grouping. No network or model calls."""
from __future__ import annotations

import math
import re
from collections import defaultdict

WORDS = re.compile(r"[a-z0-9]+")
# Do not infer the meaning of codes, negated questions, or moving dates by overlap.
SPECIAL = {
    "negative_stem": re.compile(r"\b(not|except|incorrect|false|least|wrong|untrue|mismatched)\b", re.I),
    "time_sensitive": re.compile(r"\b(current(?:ly)?|presently|latest|recent(?:ly)?|today|at present|as of now)\b", re.I),
    "compound": re.compile(r"\b(match (?:list|the)|assertion|following statements|choose the code|chronological order)\b", re.I),
}
FILLER = set("given below regard related associated respect reference called known important among statements "
             "statement order code terms pair pairs list select choose mentioned said used consider "
             "take place time located author book celebrated".split())


class PassageIndex:
    """Postings for distinct words, scored by topic rarity and option overlap."""

    def __init__(self, docs):
        import numpy as np

        self.docs = docs
        self.postings = defaultdict(list)
        for i, (_, _, body, _) in enumerate(docs):
            for word in set(WORDS.findall(body.lower())):
                if len(word) > 1 or word.isdigit():
                    self.postings[word].append(i)
        n = len(docs)
        self.weight = {w: math.log((n + 1) / len(p)) for w, p in self.postings.items()}
        self.postings = {w: np.asarray(p, dtype=np.intp) for w, p in self.postings.items()}

    def search(self, stem, choices, limit=8):
        # Every option has the same opportunity to retrieve evidence. A keyed
        # answer cannot retrieve a document that shares no topic with the stem.
        import numpy as np

        topics = [t for t in stem if t in self.weight and t not in FILLER]
        if not topics:
            topics = [t for t in stem if t in self.weight]
        options = sorted(t for t in choices if t in self.weight and t not in topics)
        if not topics:
            topics, options = options, []
        scores = np.zeros(len(self.docs))
        for t in sorted(topics, key=self.weight.get, reverse=True)[:10]:
            scores[self.postings[t]] += 1 + self.weight[t]
        eligible = scores > 0
        for t in sorted(options, key=self.weight.get, reverse=True)[:12]:
            scores[self.postings[t]] += .65 * (1 + self.weight[t])
        scores[~eligible] = 0
        if len(scores) > limit:
            cut = np.partition(scores, -limit)[-limit]
            top = np.flatnonzero(scores > cut)
            top = np.concatenate((top, np.flatnonzero(scores == cut)[:limit-len(top)]))
        else:
            top = range(len(scores))
        return [self.docs[i] for i in sorted(top, key=scores.__getitem__, reverse=True) if scores[i]]


def safety_flags(stem, options, key, best):
    flags = [label for label, regex in SPECIAL.items() if regex.search(stem)]
    if key not in options or not all(o.strip() for o in options.values()):
        return flags + ["missing_key_or_option"]
    if len({" ".join(o.split()) for o in options.values()}) < 4:
        flags.append("duplicate_options")
    if best:
        body = " " + " ".join(WORDS.findall(best["excerpt"].lower())) + " "
        for k, value in options.items():
            phrase = " ".join(WORDS.findall(value.lower()))
            if k != key and len(phrase) >= 3 and " " + phrase + " " in body:
                flags.append("other_option_in_excerpt")
                break
    return flags


def research_groups(records, tokenize):
    """Cover weak matches with shared subject-specific queries. Never share verdicts."""
    groups = defaultdict(set)
    remaining = {r["id"]: r for r in records}
    for r in records:
        terms = [w for w in tokenize(r["original"]["question"]) if w not in FILLER]
        for a, b in zip(terms, terms[1:]):
            if not (a.isdigit() or b.isdigit()):
                groups[r["subject"], a + " " + b].add(r["id"])
    for (subject, topic), ids in sorted(groups.items(), key=lambda p: (-len(p[1]), p[0])):
        ready = sorted(ids.intersection(remaining.keys()))
        if len(ready) < 2:
            continue
        yield subject, topic, ready
        for i in ready:
            del remaining[i]
    for i, r in remaining.items():
        yield r["subject"], " ".join(tokenize(r["original"]["question"])[:9]), [i]
