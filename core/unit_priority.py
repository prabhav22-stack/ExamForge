"""Unit study order derived from the validated appearance model."""
import numpy as np

from core.appearance import calibrated_path


def _unit_order(counts, probability, ids):
    """One point per question, plus one for covering a distinct unit.

    The cycle mean already includes zeroes. Multiplying by P(hit) would
    penalize absence twice. Break equal utilities by P(hit), then stable id.
    """
    mean = counts.mean(axis=0)
    score = np.round(mean + probability, 12)
    order = sorted(range(len(ids)), key=lambda i: (-score[i], -probability[i], ids[i]))
    return score, order


def _unit_rankings(rows, counts, probability):
    score, order = _unit_order(counts, probability, [u["unit_id"] for u in rows])
    within = {}
    for rank, i in enumerate(order, 1):
        subject = rows[i].get("subject_id")
        within[subject] = within.get(subject, 0) + 1
        rows[i].update(priority_score=float(score[i]), priority_rank=rank,
                       subject_priority_rank=within[subject])


def rank_units(master):
    """Add global and subject priority without changing historical rank or forecasts."""
    rows = master["unit"]
    ids = [u["unit_id"] for u in rows]
    parent = {uid: i for i, uid in enumerate(ids)}
    data = {level: tuple(np.array([u[key] for u in master[level]], dtype=float).T
                         for key in ("hit_history", "counts"))
            for level in ("unit", "subtopic")}
    presence, counts = data["unit"]
    _unit_rankings(rows, counts, np.array([u["probability"] for u in rows]))

    # Refit on prefixes with the original hierarchy. Never use final probabilities
    # or curated ranks as a tiebreaker on an earlier test cycle.
    cycles = master["cycles"]
    path = calibrated_path(data, list(range(len(cycles))),
                           [parent[r["unit_id"]] for r in master["subtopic"]])
    validation = master["appearance_validation"]["unit"]
    replay = []
    for t in range(1, len(cycles)):
        _, order = _unit_order(counts[:t], path[t-1]["unit"]["calibrated"], ids)
        top = order[:validation["budget"]]
        replay.append(dict(cycle=cycles[t], units=[ids[j] for j in top],
                           hits=float(presence[t, top].sum()), questions=float(counts[t, top].sum())))
    validation["priority_replay"] = replay
