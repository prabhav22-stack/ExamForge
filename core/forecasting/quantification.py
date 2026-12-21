"""Prequential calibration and paper-level prevalence estimation."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
from core.classification.syllabus_review import clean, suggest, taxonomy
from scripts.review_syllabus import rows

GOLD = "data/registry/v4_gold.json"


def emq(g, prior, gold, gamma=15.):
    if gamma <= 0:
        raise ValueError("Positive MAP strength required")
    prior = np.maximum(prior, 1e-6)
    prior /= prior.sum()
    pi = prior.copy()
    known = gold >= 0
    for _ in range(500):
        q = g * (pi / prior)
        q /= q.sum(1, keepdims=True)
        q[known] = 0
        q[known, gold[known]] = 1
        updated = (q.sum(0) + gamma*prior)/(len(g)+gamma)
        if abs(updated-pi).sum() < 1e-5:
            break
        pi = updated
    return q


def rubin(values, within):
    values = np.asarray(values)
    u = np.mean(within, axis=0)
    b = values.var(0, ddof=1) if len(values)>1 else np.zeros_like(u)
    extra = (1+1/len(values))*b
    return dict(estimate=values.mean(0), within=u, between=b, total=u+extra,
                fmi=extra/np.maximum(u+extra, 1e-20))


def shift_errors(truth, hard, probabilities, prior, gamma, rng):
    """Hide the labels throughout prediction, including any human overrides."""
    n_classes = len(prior)
    valid = np.flatnonzero(truth >= 0)
    weights = rng.lognormal(0, 1, n_classes)[truth[valid]]
    sample = rng.choice(valid, 150, p=weights/weights.sum())
    actual = np.bincount(truth[sample], minlength=n_classes)/150
    accepted = hard[sample]
    counts = np.bincount(accepted[accepted >= 0], minlength=n_classes)
    soft = emq(probabilities[sample], prior, np.full(150, -1), gamma)
    cdf = soft.cumsum(1)
    cdf[:, -1] = 1
    samples = (rng.random((20, 150, 1)) >= cdf).sum(2)
    imputed = np.bincount(samples.ravel(), minlength=n_classes)/samples.size
    return dict(hard_l1=abs(counts/max(1, counts.sum())-actual).sum(),
                soft_l1=abs(soft.mean(0)-actual).sum(), mi_l1=abs(imputed-actual).sum())


def ingest(root, seed=7291, gamma=15., shift_repeats=1):
    reviewed, _ = rows(root)
    lookup = {r["question_id"]:r for r in reviewed}
    registry = taxonomy(root)
    subjects, units, leaves = registry
    ids = [r["subtopic_id"] for r in leaves]
    indices = [[r[field] for r in level] for field,level in
               zip(("subject_id","unit_id"), (subjects,units))]
    si, ui = [[index.index(r[field]) for r in leaves] for index,field in
              zip(indices,("subject_id","unit_id"))]
    decisions = pd.read_csv(root/"data/registry/pyq_labels.csv", keep_default_na=False)
    gold = {k: lookup[k]["subtopic_id"] for k in decisions.question_id if k in lookup}
    if (root/GOLD).exists():
        gold.update(json.loads((root/GOLD).read_text()))
    raw = pd.read_csv(root/"data/processed/bpsc_classified_corpus.csv",keep_default_na=False)
    terms = [{clean(term) for field in ("keywords_positive", "canonical_entities")
              for term in leaf[field].split(";") if clean(term)} for leaf in leaves]
    train, scores, targets, result = [], [], [], []
    rng = np.random.default_rng(seed)
    for cycle in range(66,72):
        temperature = .1
        if scores:
            x, y = np.vstack(scores), np.concatenate(targets)
            def nll(t):
                return -log_softmax(x/t,axis=1)[np.arange(len(y)),y].mean()
            temperature = minimize_scalar(nll, bounds=(.01,2.), method="bounded").x
        # EM divides by the source prior. Laplace smoothing limits the
        # amplification of unseen leaves in the early, one-paper folds.
        prior = np.ones(len(ids))
        for r in train:
            if r["subtopic_id"]:
                prior[ids.index(r["subtopic_id"])] += 1
        new = []
        for paper, part in raw[raw.exam_cycle.str.startswith(str(cycle)) &
                               ~raw.exam_cycle.str.contains("cancelled")].groupby("exam_cycle"):
            queries = []
            for r in part.sort_values("q_num").to_dict("records"):
                key = paper+"_Q"+str(r["q_num"])
                queries.append(lookup.get(key,dict(r,question_id=key,stem_en=r["question_text"])))
            assert len(queries)==150
            hard, (s,u,v) = suggest(root,train,queries,return_scores=True)
            logits = v + u[:,ui] + s[:,si]
            blind = softmax(logits/temperature, axis=1)
            g = blind.copy()
            locked = np.full(150,-1)
            truth = np.full(150,-1)
            for j,row in enumerate(queries):
                key = row["question_id"]
                if gold.get(key):
                    locked[j] = ids.index(gold[key])
                    row = dict(row, **{k:leaves[locked[j]][k] for k in ("subject_id","unit_id","subtopic_id")})
                if key in lookup or locked[j]>=0:
                    new.append(row)
                    if row["subtopic_id"]:
                        truth[j] = ids.index(row["subtopic_id"])
                    elif row["unit_id"]:
                        # Unit-only review restricts admissible leaves.
                        g[j] *= np.array(ui)==indices[1].index(row["unit_id"])
                        g[j] /= g[j].sum()
            mask = truth>=0
            scores.append(logits[mask])
            targets.append(truth[mask])
            # Condition historical reconstructions on recorded leaves. Only
            # explicit reviews count as gold for the human review queue.
            q = emq(g, prior, truth, gamma)
            concepts = set()
            for index, row in zip(truth, queries):
                if index >= 0:
                    stem = " " + clean(row["stem_en"]) + " "
                    concepts.update((int(index), term) for term in terms[index]
                                    if " " + term + " " in stem)
            hard_ids = np.array([ids.index(key) if key else -1
                                 for key in (r["suggested_subtopic_id"] for r in hard)])
            errors = []
            for repeat in range(shift_repeats):
                # Preserve the original benchmark as replicate zero.
                stream = rng if repeat == 0 else np.random.default_rng([seed, cycle, len(result), repeat])
                errors.append(shift_errors(truth, hard_ids, blind, prior, gamma, stream))
            result.append(dict(cycle=cycle, paper=paper, temperature=temperature,
                               q=q, g=blind, locked=locked, truth=truth, hard=hard_ids,
                               keys=[r["question_id"] for r in queries],
                               concepts=concepts, shifts=errors, **errors[0]))
        train.extend(new)
    return result


def complete(papers, rng, mode="multiple_imputation", copies=20):
    probs = np.stack([p["q"] for p in papers])
    if mode=="fractional":
        return probs.sum(1)[None]
    if mode=="hard":
        return np.stack([np.bincount(p["hard"][p["hard"]>=0],minlength=probs.shape[-1]) for p in papers])[None]
    if mode!="multiple_imputation":
        raise ValueError(mode)
    cdf = probs.cumsum(2)
    cdf[:,:,-1] = 1
    counts = np.empty((copies,len(papers),probs.shape[-1]),int)
    for row in counts:
        labels = (rng.random((*cdf.shape[:2],1)) >= cdf).sum(2)
        for dest, sample in zip(row, labels):
            dest[:] = np.bincount(sample,minlength=probs.shape[-1])
    return counts

