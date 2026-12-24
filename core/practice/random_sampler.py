"""WP43.4: true exposure-balanced random question distribution.

Zero-LLM, deterministic given an explicit seed (tests), genuinely random
in production: every session draws a fresh 64-bit OS-entropy seed
(`secrets.randbits(64)`), candidates are weighted by mode intent divided
by exposure — `w_mode / (1 + impressions)^2.5` with a cooldown factor for
recently-drawn questions — and sampled without replacement via exact
Efraimidis–Spirakis weighted sampling. The selected set is then ordered
by a max-spread interleaver so consecutive questions rarely share a unit
or exam cycle. Impressions come from completed attempts plus recent
session draws persisted in the ledger, so even skipped/abandoned tests
rotate questions out.
"""

from __future__ import annotations

import random
import re
import secrets
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

COOLDOWN_FACTOR = 0.02
EXPOSURE_EXPONENT = 2.5

_DEPENDENCY_PATTERNS = [
    # Composite answers refer to displayed letters, including "(A) + (C) both".
    re.compile(r"\b[a-d]\)?\s*(?:and|or|&|\+)\s*\(?[a-d]\b", re.IGNORECASE),
    re.compile(r"\ball of the above\b", re.IGNORECASE),
    re.compile(r"\bnone of the above\b", re.IGNORECASE),
    re.compile(r"\bmore than one\b", re.IGNORECASE),
    re.compile(r"\bboth\s+(?:a|1)\s+(?:and|&)\s+(?:b|2)\b", re.IGNORECASE),
    re.compile(r"\bboth\s+(?:a|b)\s+and\s+(?:b|c)\b", re.IGNORECASE),
    re.compile(r"^\s*[a-d]\s*[-–]\s*\d", re.IGNORECASE),  # match-code options
    re.compile(r"\b(option|statement|list)\s*[a-d1-4]\b", re.IGNORECASE),
]


def fresh_session_seed() -> int:
    """Fresh 64-bit OS entropy seed for a new test session."""
    return secrets.randbits(64)


def _impression_counts(attempts_df: Optional[pd.DataFrame], recent_draws: Optional[Sequence[Sequence[str]]]) -> Counter:
    counts: Counter = Counter()
    if attempts_df is not None and not getattr(attempts_df, "empty", True) and "question_id" in attempts_df.columns:
        for qid, n in attempts_df["question_id"].astype(str).value_counts().items():
            counts[str(qid)] += int(n)
    for draw in recent_draws or []:
        for qid in draw or []:
            counts[str(qid)] += 1
    return counts


def _recent_ids(recent_draws: Optional[Sequence[Sequence[str]]], cooldown_sessions: int) -> set:
    if not recent_draws or cooldown_sessions <= 0:
        return set()
    out: set = set()
    for draw in list(recent_draws)[-cooldown_sessions:]:
        out.update(str(q) for q in (draw or []))
    return out


def _es_draw(indices: List[int], weights: List[float], n: int, rng: random.Random) -> List[int]:
    """Efraimidis–Spirakis weighted sampling without replacement."""
    keyed = []
    for idx, w in zip(indices, weights):
        u = rng.random()
        while u <= 0.0:
            u = rng.random()
        key = u ** (1.0 / max(float(w), 1e-12))
        keyed.append((key, idx))
    keyed.sort(key=lambda t: t[0], reverse=True)
    return [idx for _k, idx in keyed[:n]]


def _interleave(rows: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    """Max-spread order: avoid back-to-back same unit/cycle when possible."""
    remaining = list(rows)
    rng.shuffle(remaining)
    result: List[Dict[str, Any]] = []
    unit_counts: Counter = Counter()
    cycle_counts: Counter = Counter()
    prev_unit: Optional[str] = None
    prev_cycle: Optional[str] = None
    while remaining:
        def _score(r: Dict[str, Any]):
            unit = str(r.get("unit_id") or "")
            cycle = str(r.get("exam_cycle") or "")
            penalty = 0
            if unit and unit == prev_unit:
                penalty += 100
            if cycle and cycle == prev_cycle:
                penalty += 100
            return (penalty + unit_counts[unit] + cycle_counts[cycle], rng.random())

        pick = min(remaining, key=_score)
        remaining.remove(pick)
        result.append(pick)
        prev_unit = str(pick.get("unit_id") or "")
        prev_cycle = str(pick.get("exam_cycle") or "")
        unit_counts[prev_unit] += 1
        cycle_counts[prev_cycle] += 1
    return result


def sample_session_questions(
    pool: pd.DataFrame,
    n: int,
    *,
    attempts_df: Optional[pd.DataFrame] = None,
    recent_draws: Optional[Sequence[Sequence[str]]] = None,
    mode_weights: Optional[Dict[str, float]] = None,
    seed: Optional[int] = None,
    cooldown_sessions: int = 3,
    prefer_unseen: bool = False,
    strata_counts: Optional[Dict[str, int]] = None,
    strata_col: str = "subject_id",
) -> Tuple[pd.DataFrame, int]:
    """Draw `n` questions from `pool` with exposure balancing + anti-clumping.

    Returns (sampled_df_in_session_order, session_seed). `seed=None` draws
    fresh OS entropy; pass an explicit int only for reproducible tests.
    `strata_counts` (e.g. {subject_a: 10, subject_b: 10}) draws per-stratum
    quotas (used by Same-Day 2-Subject) then interleaves the union.
    """
    session_seed = fresh_session_seed() if seed is None else int(seed)
    rng = random.Random(session_seed)
    if pool is None or pool.empty or n <= 0:
        return pool.iloc[:0].copy() if pool is not None else pd.DataFrame(), session_seed

    impressions = _impression_counts(attempts_df, recent_draws)
    attempted = set()
    if attempts_df is not None and not getattr(attempts_df, "empty", True) and "question_id" in attempts_df.columns:
        attempted = set(attempts_df["question_id"].astype(str))
    recent_cooldown = _recent_ids(recent_draws, cooldown_sessions)
    records = pool.to_dict("records")
    qids = [str(r.get("question_id")) for r in records]

    def _weight(i: int, cooldown_factor: float) -> float:
        qid = qids[i]
        w_mode = 1.0
        if mode_weights and qid in mode_weights:
            w_mode = float(mode_weights[qid])
        elif qid not in attempted:
            w_mode = 2.0  # unseen boost (mode intent for Learn/Timed pools)
        w = w_mode / ((1.0 + impressions.get(qid, 0)) ** EXPOSURE_EXPONENT)
        return w * cooldown_factor

    def _draw_from(subset_idx: List[int], need: int) -> List[int]:
        if need <= 0 or not subset_idx:
            return []
        if need >= len(subset_idx):
            return list(subset_idx)
        if prefer_unseen:
            unseen = [i for i in subset_idx if qids[i] not in attempted]
            if 0 < len(unseen) < need:
                seen = [i for i in subset_idx if qids[i] in attempted]
                return unseen + _draw_from(seen, need - len(unseen))
            if unseen:
                subset_idx = unseen
        fresh = [i for i in subset_idx if qids[i] not in recent_cooldown]
        if len(fresh) >= need:
            weights = [_weight(i, 1.0) for i in fresh]
            return _es_draw(fresh, weights, need, rng)
        # Hard cooldown would starve the quota: fall back to soft factor.
        weights = [_weight(i, COOLDOWN_FACTOR if qids[i] in recent_cooldown else 1.0) for i in subset_idx]
        return _es_draw(subset_idx, weights, need, rng)

    if strata_counts:
        chosen: List[int] = []
        used: set = set()
        for stratum, quota in strata_counts.items():
            subset = [i for i, r in enumerate(records) if str(r.get(strata_col) or "") == str(stratum) and i not in used]
            picked = _draw_from(subset, int(quota))
            chosen.extend(picked)
            used.update(picked)
        # Top up from the whole pool if a stratum ran dry.
        if len(chosen) < n:
            rest = [i for i in range(len(records)) if i not in used]
            chosen.extend(_draw_from(rest, n - len(chosen)))
    else:
        chosen = _draw_from(list(range(len(records))), min(n, len(records)))

    ordered = _interleave([records[i] for i in chosen], rng)
    return pd.DataFrame(ordered).reset_index(drop=True), session_seed


def proportional_subject_strata(
    pool: pd.DataFrame,
    target_n: int,
    subject_weights: Optional[Dict[str, float]] = None,
    strata_col: str = "subject_id",
) -> Dict[str, int]:
    """Allocate `target_n` slots across subjects in `pool` using Largest Remainder
    (Hamilton) apportionment over `subject_weights` (e.g., full-paper subject means).
    Each subject's quota is capped at its available count in `pool`, with any remainder
    redistributed proportionally across subjects that still have spare capacity.
    """
    if pool is None or pool.empty or target_n <= 0 or strata_col not in pool.columns:
        return {}
    avail_series = pool[strata_col].astype(str).value_counts()
    avail = {str(k): int(v) for k, v in avail_series.items() if str(k).strip() and int(v) > 0}
    if not avail:
        return {}

    total_cap = sum(avail.values())
    goal = min(int(target_n), total_cap)
    weights = {
        sid: max(0.0, float((subject_weights or {}).get(sid, 0.0)))
        for sid in avail
    }
    if sum(weights.values()) <= 0.0:
        weights = {sid: float(cap) for sid, cap in avail.items()}

    quotas: Dict[str, int] = {sid: 0 for sid in avail}
    remaining = goal
    while remaining > 0:
        eligible = [sid for sid in avail if quotas[sid] < avail[sid]]
        if not eligible:
            break
        w_sum = sum(weights[sid] for sid in eligible)
        if w_sum <= 0.0:
            w_sum = float(len(eligible))
            eff_w = {sid: 1.0 for sid in eligible}
        else:
            eff_w = {sid: weights[sid] for sid in eligible}

        step_alloc: Dict[str, int] = {}
        remainders: List[Tuple[float, str]] = []
        for sid in eligible:
            exact = (eff_w[sid] / w_sum) * remaining
            base = min(avail[sid] - quotas[sid], int(exact))
            step_alloc[sid] = base
            remainders.append((exact - int(exact), sid))

        allocated_now = sum(step_alloc.values())
        for sid, add in step_alloc.items():
            quotas[sid] += add
        remaining -= allocated_now

        if remaining > 0:
            remainders.sort(key=lambda x: (-x[0], -eff_w[x[1]], x[1]))
            progressed = False
            for _, sid in remainders:
                if remaining <= 0:
                    break
                if quotas[sid] < avail[sid]:
                    quotas[sid] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

    return {sid: q for sid, q in quotas.items() if q > 0}


def has_option_dependencies(question: Dict[str, Any]) -> bool:
    """True when permuting options would change meaning (letter references,
    'All/None of the above', match codes, statement references)."""
    for col in ("option_a", "option_b", "option_c", "option_d"):
        txt = str(question.get(col) or "")
        if any(p.search(txt) for p in _DEPENDENCY_PATTERNS):
            return True
    return False


def maybe_shuffle_options(question: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Permute A–D (+ remap correct answer) only for safe 4-option rows.
    Returns a copy; unsafe rows are returned unchanged."""
    out = dict(question)
    ans = str(out.get("correct_option") or "").strip().upper()
    if ans not in {"A", "B", "C", "D"}:
        return out
    # Some master explanations refer to the original letter or compare old keys.
    if out.get("explanation_source") == "qb_master" and re.search(
        r"\b[A-D]\b|\([a-d]\)", str(out.get("explanation_text", ""))
    ):
        return out
    if has_option_dependencies(out):
        return out
    opts = [str(out.get(f"option_{c}") or "") for c in "abcd"]
    if any(not o.strip() for o in opts):
        return out
    perm = [0, 1, 2, 3]
    rng.shuffle(perm)
    if perm == [0, 1, 2, 3]:
        return out
    return apply_option_order(out, "".join("ABCD"[i] for i in perm))


def apply_option_order(question: Dict[str, Any], order: str) -> Dict[str, Any]:
    """Restore the displayed choices and key together from the original row."""
    out = dict(question)
    answer = str(question.get("correct_option") or "").upper()
    if sorted(order) != list("ABCD") or answer not in list("ABCD"):
        return out
    for displayed, original in zip("abcd", order.lower()):
        out[f"option_{displayed}"] = question[f"option_{original}"]
    out["correct_option"] = "ABCD"[order.index(answer)]
    out["option_order"] = order
    return out
