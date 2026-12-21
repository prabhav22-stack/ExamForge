"""Syllabus-aware text suggestions. Keep predictions separate from reviewed labels."""
import re
import unicodedata

import numpy as np
from scipy.linalg import solve
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from core.priorities import read_csv

FIELDS = ("subject_id", "unit_id", "subtopic_id")
# Screening margins on a similarity scale, not probability thresholds.
MARGINS = (.22, .16, .12)


def clean(text):
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    text = re.sub(r"[^\w]+", " ", normalized)
    return " ".join(w for w in text.split() if w not in {
        "which","following","correct","incorrect","none","above","more","than",
        "one","what","when","how","of","was","the","in","is","a","an","are",
        "statements","statement","regarding","given","option","and","to","with",
        "these","below","answer","code","codes","among","select","from","choose",
    })


def question_text(row):
    stem = clean(row["stem_en"])
    choices = " ".join(clean(row.get("option_"+k, "")) for k in "abcd")
    return f"{stem} {stem} {choices}".strip()


def taxonomy(root):
    path = root/"data/registry"
    return [sorted(read_csv(path/(key[:-3]+"_registry.csv")), key=lambda row: row[key])
            for key in FIELDS]


def profile(row):
    return clean(" ".join(row.get(k, "") for k in ("subject_name","unit_name","subtopic_name",
                                                      "canonical_entities","keywords_positive","description")))


def route(stem):
    """High-specificity cues. A Bihar mention alone never sets the subject."""
    text = clean(stem)
    if re.search(r"\b(?:in a code language|code language|missing number|odd (?:one|pair)|"
                 r"alphabetical order|logical and meaningful order|written code|day week|"
                 r"rank(?:s)? (?:ahead|behind)|missing entry grid|blood relation)\b", text):
        return "MENTAL_ABILITY"
    if re.search(r"\b(?:19|20)\d\d\b", text) and re.search(
            r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", text):
        return "MENTAL_ABILITY"
    if re.search(r"\b(?:recently|current affairs|recently launched|economic survey|"
                 r"union budget|plfs|fiscal year|financial year)\b",text):
        return "CURRENT_AFFAIRS"
    if re.search(r"\b(?:constituent assembly|fundamental rights|directive principles|"
                 r"constitutional amendment|article \d+|panchayat samiti|indian constitution)\b", text):
        return "POLITY"
    return ""


def matrices(train, test, profiles):
    """Vocabulary and IDF see the training papers and registry only."""
    x, z = [], []
    for analyzer, span, weight in (("word",(1,2),.6), ("char_wb",(3,5),.4)):
        vec = TfidfVectorizer(analyzer=analyzer, ngram_range=span, sublinear_tf=True,
                              token_pattern=r"(?u)\b\w+\b" if analyzer=="word" else None)
        x.append(vec.fit_transform(train + profiles)*np.sqrt(weight))
        z.append(vec.transform(test)*np.sqrt(weight))
    return hstack(x, format="csr"), hstack(z, format="csr")


def choose(scores, registry, margins=MARGINS):
    """Descend only through a valid parent. Keep the forced path for auditing."""
    result = {}
    parent, stop = None, False
    for i,(field, rows, values) in enumerate(zip(FIELDS, registry, scores)):
        candidates = [j for j,row in enumerate(rows) if i==0 or row[FIELDS[i-1]] == parent]
        candidates.sort(key=lambda j: -values[j])
        first = candidates[0]
        margin = float(values[first]-max(0., values[candidates[1]] if len(candidates)>1 else 0.))
        parent = rows[first][field]
        stop = stop or margin < margins[i]
        result["suggested_"+field] = "" if stop else parent
        result["best_"+field] = parent
        result["margin_"+field] = round(margin, 5)
    return result


def suggest(root, training, queries, evidence=None, *, return_scores=False):
    """Fit multi-output kernel ridge on labelled examples and registry profiles."""
    registry = taxonomy(root)
    profiles = [profile(row) for rows in registry for row in rows]
    texts = [question_text(row) for row in queries]
    blocked = set(texts)
    train = [r for r in training if question_text(r) not in blocked]
    n = len(train)
    x, q = matrices([question_text(r) for r in train], texts, profiles)
    bounds = np.cumsum([len(rows) for rows in registry])[:-1]
    sources = train + [row for rows in registry for row in rows]
    def targets(field, rows):
        index = {r[field]: j for j,r in enumerate(rows)}
        labels = np.zeros((len(sources), len(rows)))
        for i,r in enumerate(sources):
            if r.get(field):
                labels[i,index[r[field]]] = 1.
        return labels
    labels = np.column_stack([targets(field,rows) for field,rows in zip(FIELDS, registry)])
    gram = (x@x.T).toarray()
    gram.flat[::len(gram)+1] += .5
    kernel = (q@x.T).toarray()
    predicted = kernel @ solve(gram, labels, assume_a="pos")
    # Registry-only nearest profile comparator. Aggregate child evidence to
    # ancestors to allow an entity to identify its subject.
    direct = kernel[:, n:]
    baseline = np.zeros_like(predicted)
    for j, mask in enumerate(labels[n:].T):
        baseline[:,j] = direct[:, mask.astype(bool)].max(1)
    # Training papers have strong subject imbalance. Remove the common
    # intercept and let direct syllabus matches carry more weight for rare leaves.
    prior = labels[:n].mean(0) if n else 0.
    combined = baseline + (predicted - prior*.5)*np.repeat([.8,.4,.35],list(map(len,registry)))
    if evidence is not None:
        support, links = evidence.match(queries)
        # Chapters are stronger evidence for the subject than for a specific leaf.
        support *= np.repeat([1., .35, .25], list(map(len, registry)))
    results = []
    for i,row in enumerate(queries):
        hint = route(row["stem_en"])
        if hint:
            combined[i, next(j for j,r in enumerate(registry[0]) if r["subject_id"]==hint)] += .5
        result = choose(np.split(combined[i],bounds), registry)
        if evidence is not None:
            previous = result
            used = bool(links[i]) and previous["best_subject_id"] not in {"CURRENT_AFFAIRS","MENTAL_ABILITY"}
            if used:
                result = choose(np.split(combined[i]+support[i],bounds), registry)
            result = {**result, **links[i], "booklet_used":used,
                      **{"original_"+k:v for k,v in previous.items()}}
        ref = choose(np.split(baseline[i],bounds),registry)
        result.update({"registry_"+k:ref["best_"+k] for k in FIELDS})
        result["question_id"] = row["question_id"]
        result["neighbor"] = train[kernel[i,:n].argmax()]["question_id"] if n and kernel[i,:n].max()>0 else ""
        results.append(result)
    if return_scores:
        return results, np.split(combined, bounds, axis=1)
    return results
