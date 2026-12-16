"""WP44.1: deterministic connected-concept knowledge graph + Personalized PageRank.

Zero-LLM, zero-network (numpy/scipy/scikit-learn/pandas only). Graph over
playable PYQs with four deterministic edge types — distractor-entity
bridges (0.40), TF-IDF semantic similarity (0.30), WP22 co-page links
(0.18), subtopic/chronology/article adjacency (0.12) — pruned to top-15
per node, cached as a sparse CSR artifact keyed by bank hash. Queries run
20 steps of mistake-seeded Personalized PageRank (alpha=0.20 teleport).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "data" / "processed"
GRAPH_FILENAME = "concept_graph_v2.npz"
GRAPH_META_FILENAME = "concept_graph_v2_meta.json"
GRAPH_NPZ = ARTIFACT_DIR / GRAPH_FILENAME
GRAPH_META = ARTIFACT_DIR / GRAPH_META_FILENAME
TOP_K_EDGES = 15
PPR_ALPHA = 0.20
PPR_STEPS = 20

_W_BRIDGE, _W_SEMANTIC, _W_COPAGE, _W_ADJACENCY = 0.40, 0.30, 0.18, 0.12

_CAP_PHRASE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+(?:of|the|and|de|di)?\s*){0,2}(?:[A-Z][a-z]+))+\b")
_ARTICLE = re.compile(r"\bArticle\s+(\d{1,3})[A-Z]?\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)\b")
_GENERIC_ENTITIES = {
    "none of the above", "more than one of the above", "all of the above",
    "skip / unattempted", "both a and b", "both 1 and 2",
}


@dataclass
class ConceptClusterResult:
    seed_question_ids: List[str] = field(default_factory=list)
    direct_connected_pyqs: List[Dict[str, Any]] = field(default_factory=list)
    possible_adjacent_angles: List[Dict[str, Any]] = field(default_factory=list)
    shared_booklet_refs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed_question_ids": self.seed_question_ids,
            "direct_connected_pyqs": self.direct_connected_pyqs,
            "possible_adjacent_angles": self.possible_adjacent_angles,
            "shared_booklet_refs": self.shared_booklet_refs,
        }


def bank_hash(bank_df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    cols = ["question_id", "stem_en", "option_a", "option_b", "option_c", "option_d", "correct_option", "explanation_text"]
    sub = bank_df[[c for c in cols if c in bank_df.columns]].astype(str)
    for row in sub.itertuples(index=False):
        h.update("|".join(row).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:24]


def _structured(row: Mapping[str, Any]) -> Dict[str, Any]:
    raw = row.get("explanation_structured_json")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip() not in ("", "nan", "None", "{}"):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _norm_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def _entities_from_text(text: Any) -> set:
    """Entity/concept phrases worth bridging on (deterministic heuristics)."""
    s = str(text or "")
    out: set = set()
    for m in _CAP_PHRASE.finditer(s):
        phrase = _norm_text(m.group(0))
        if 4 <= len(phrase) <= 60 and phrase not in _GENERIC_ENTITIES:
            out.add(phrase)
    for m in _ARTICLE.finditer(s):
        out.add(f"article {m.group(1)}")
    # Bare years are excluded as bridge entities: they hub dozens of
    # unrelated questions. Year proximity is handled by chronology edges.
    return out


def _wrong_option_entities(row: Mapping[str, Any], correct: str) -> set:
    entities: set = set()
    correct = str(correct or "").strip().upper()
    for label in "ABCD":
        if label == correct:
            continue
        txt = str(row.get(f"option_{label.lower()}") or "")
        norm = _norm_text(txt)
        # The whole short wrong option is itself an entity phrase — but only
        # multi-word phrases (single words like "Bihar"/"Mango" are hubs).
        if 3 <= len(norm) <= 45 and 2 <= len(norm.split()) <= 5 and norm not in _GENERIC_ENTITIES:
            entities.add(norm)
        entities.update(_entities_from_text(txt))
    structured = _structured(row)
    for bullet in structured.get("option_elimination") or []:
        entities.update(_entities_from_text(bullet))
    return {e for e in entities if e not in _GENERIC_ENTITIES and len(e) >= 3}


def _stem_core_text(row: Mapping[str, Any]) -> str:
    structured = _structured(row)
    core = str(structured.get("core_answer") or "")
    return f"{row.get('stem_en') or ''} {core}"


def _doc_text(row: Mapping[str, Any]) -> str:
    structured = _structured(row)
    facts = " ".join(str(f) for f in (structured.get("key_facts") or []))
    return f"{row.get('stem_en') or ''} {structured.get('core_answer') or ''} {facts}"


def _booklet_groups(row: Mapping[str, Any]) -> List[Tuple[str, int, int, int]]:
    """(book, chapter, page_start, page_end) tuples from WP22 refs."""
    refs = str(row.get("booklet_refs") or "")
    out = []
    for m in re.finditer(r"([^;:]+?)\s*Ch\.?\s*(\d+)[^;:]*?pp\.?\s*(\d+)\s*[-–—]\s*(\d+)", refs, re.IGNORECASE):
        out.append((m.group(1).strip().lower(), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    return out


def _first_sentence(text: Any, limit: int = 140) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    cut = s.find(". ")
    s = s[: cut + 1] if 20 < cut < limit else s[:limit]
    return s.strip()


class ConceptGraph:
    """Sparse weighted graph + PPR queries. Build via ConceptGraph.build()."""

    def __init__(self, bank_df: pd.DataFrame, adjacency: sparse.csr_matrix,
                 edge_reasons: Dict[Tuple[int, int], List[str]]):
        self.bank = bank_df.reset_index(drop=True).copy()
        self.qids: List[str] = self.bank["question_id"].astype(str).tolist()
        self.index_of: Dict[str, int] = {q: i for i, q in enumerate(self.qids)}
        self.adjacency = adjacency.tocsr()
        self.edge_reasons = dict(edge_reasons)
        self._row_norm = self._row_normalize(self.adjacency)
        self._records: List[Dict[str, Any]] = self.bank.to_dict("records")
        self.stats: Dict[str, Any] = {}

    @staticmethod
    def _row_normalize(mat: sparse.csr_matrix) -> sparse.csr_matrix:
        row_sums = np.asarray(mat.sum(axis=1)).ravel()
        row_sums[row_sums == 0] = 1.0
        return sparse.diags(1.0 / row_sums) @ mat

    # -- construction -----------------------------------------------------
    @classmethod
    def build(cls, bank_df: pd.DataFrame) -> "ConceptGraph":
        bank = bank_df.reset_index(drop=True).copy()
        n = len(bank)
        rows = [r.to_dict() for _, r in bank.iterrows()]
        weights: Dict[Tuple[int, int], float] = {}
        reasons: Dict[Tuple[int, int], List[str]] = defaultdict(list)

        def _add(i: int, j: int, w: float, reason: str) -> None:
            if i == j:
                return
            key = (min(i, j), max(i, j))
            cur = weights.get(key, 0.0)
            weights[key] = 1.0 - (1.0 - cur) * (1.0 - w)  # noisy-or combine
            if reason not in reasons[key]:
                reasons[key].append(reason)

        # Edge 1: distractor-entity bridges (wrong-option entity -> stem/core)
        target_texts = [_norm_text(_stem_core_text(r)) for r in rows]
        token_index: Dict[str, List[int]] = defaultdict(list)
        for j, txt in enumerate(target_texts):
            for tok in set(re.findall(r"[a-z0-9]+", txt)):
                token_index[tok].append(j)
        for i, r in enumerate(rows):
            correct = str(r.get("correct_option") or "")
            hits: Dict[int, str] = {}
            for ent in sorted(_wrong_option_entities(r, correct)):
                toks = [t for t in re.findall(r"[a-z0-9]+", ent) if len(t) > 2] or ent.split()
                if not toks:
                    continue
                rarest = min(toks, key=lambda t: len(token_index.get(t, [])))
                for j in token_index.get(rarest, []):
                    if j != i and ent in target_texts[j] and j not in hits:
                        hits[j] = ent
            for j, ent in hits.items():
                _add(i, j, _W_BRIDGE, f"DISTRACTOR_BRIDGE:{ent.title()}")

        # Edge 2: TF-IDF semantic similarity
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            docs = [_doc_text(r) or " " for r in rows]
            X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(docs)
            from sklearn.preprocessing import normalize as _sk_normalize

            Xn = _sk_normalize(X)
            chunk = 256
            for start in range(0, n, chunk):
                sims = (Xn[start:start + chunk] @ Xn.T).toarray()
                for li in range(sims.shape[0]):
                    i = start + li
                    row_sims = sims[li]
                    cand = np.argsort(row_sims)[::-1][:40]
                    for j in cand:
                        if j <= i:
                            continue
                        sim = float(row_sims[j])
                        if 0.28 <= sim <= 0.95:
                            tag = "DIRECT_REPEAT" if sim >= 0.72 else "SIBLING_CONCEPT"
                            _add(int(i), int(j), _W_SEMANTIC, f"SEMANTIC_{tag}:{sim:.2f}")
        except Exception:
            pass  # semantic edges are best-effort; deterministic edges still apply

        # Edge 3: WP22 co-page (same unit + overlapping chapter pages)
        groups: Dict[Tuple[str, int], List[Tuple[int, int, int]]] = defaultdict(list)
        for i, r in enumerate(rows):
            for book, ch, ps, pe in _booklet_groups(r):
                groups[(book, ch)].append((i, ps, pe))
        for (book, ch), items in groups.items():
            for a in range(len(items)):
                for b in range(a + 1, len(items)):
                    i, ps1, pe1 = items[a]
                    j, ps2, pe2 = items[b]
                    if i == j:
                        continue
                    if str(rows[i].get("unit_id") or "") != str(rows[j].get("unit_id") or ""):
                        continue
                    if max(ps1, ps2) <= min(pe1, pe2):
                        _add(i, j, _W_COPAGE, f"SAME_BOOKLET_PAGE:{book.title()} Ch.{ch}")

        # Edge 4: shared subtopic + article adjacency + year proximity
        by_subtopic: Dict[str, List[int]] = defaultdict(list)
        articles: Dict[int, List[int]] = defaultdict(list)
        years_by_subject: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for i, r in enumerate(rows):
            sub = str(r.get("subtopic_id") or "").strip()
            if sub:
                by_subtopic[sub].append(i)
            for m in _ARTICLE.finditer(f"{r.get('stem_en') or ''} {_stem_core_text(r)}"):
                articles[int(m.group(1))].append(i)
            subj = str(r.get("subject_id") or "")
            if subj in {"HISTORY", "BIHAR_SPECIAL"}:
                for m in _YEAR.finditer(str(r.get("stem_en") or "")):
                    years_by_subject[subj].append((int(m.group(1)), i))
        for _sub, idxs in by_subtopic.items():
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    _add(idxs[a], idxs[b], _W_ADJACENCY, "SAME_SUBTOPIC")
        for art, idxs in articles.items():
            for other in range(art + 1, min(art + 6, 400)):
                for i in idxs:
                    for j in articles.get(other, []):
                        if i != j:
                            _add(i, j, _W_ADJACENCY, f"ARTICLE_ADJACENCY:{art}-{other}")
        for _subj, pairs in years_by_subject.items():
            pairs.sort()
            for a in range(len(pairs)):
                for b in range(a + 1, len(pairs)):
                    if pairs[b][0] - pairs[a][0] > 10:
                        break
                    if pairs[a][1] != pairs[b][1]:
                        _add(pairs[a][1], pairs[b][1], _W_ADJACENCY, "CHRONOLOGY_ADJACENT")

        # Prune top-K per node, symmetrize (union), build CSR.
        per_node: Dict[int, List[Tuple[float, int]]] = defaultdict(list)
        for (i, j), w in weights.items():
            per_node[i].append((w, j))
            per_node[j].append((w, i))
        keep: set = set()
        for i, lst in per_node.items():
            for _w, j in lst:
                keep.add((min(i, j), max(i, j)))
            for _w, j in sorted(lst, key=lambda t: -t[0])[:TOP_K_EDGES]:
                keep.add((min(i, j), max(i, j)))
        r_idx, c_idx, data = [], [], []
        final_reasons: Dict[Tuple[int, int], List[str]] = {}
        for (i, j) in sorted(keep):
            w = weights[(i, j)]
            r_idx += [i, j]
            c_idx += [j, i]
            data += [w, w]
            final_reasons[(i, j)] = reasons.get((i, j), [])

        adjacency = sparse.csr_matrix((data, (r_idx, c_idx)), shape=(n, n)) if n else sparse.csr_matrix((0, 0))
        graph = cls(bank, adjacency, final_reasons)
        type_counts: Counter = Counter()
        for rs in final_reasons.values():
            for r in rs:
                type_counts[r.split(":")[0]] += 1
        graph.stats = {
            "nodes": n, "edges": len(final_reasons),
            "edges_by_type": dict(type_counts),
            "bank_hash": bank_hash(bank),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        return graph

    # -- persistence --------------------------------------------------------
    def save(self, artifact_dir: Path = ARTIFACT_DIR) -> None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(artifact_dir / GRAPH_FILENAME, self.adjacency)
        meta = {
            "qids": self.qids, "bank_hash": self.stats.get("bank_hash", ""),
            "stats": self.stats,
            "edge_reasons": [[i, j, rs] for (i, j), rs in sorted(self.edge_reasons.items())],
        }
        (artifact_dir / GRAPH_META_FILENAME).write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, bank_df: pd.DataFrame, artifact_dir: Path = ARTIFACT_DIR) -> "ConceptGraph":
        adjacency = sparse.load_npz(artifact_dir / GRAPH_FILENAME)
        meta = json.loads((artifact_dir / GRAPH_META_FILENAME).read_text(encoding="utf-8"))
        reasons = {(int(i), int(j)): list(rs) for i, j, rs in meta["edge_reasons"]}
        graph = cls(bank_df, adjacency, reasons)
        graph.stats = meta.get("stats", {})
        return graph


def _tmp_graph_dir() -> Path:
    return Path(tempfile.gettempdir()) / "examforge_concept_graph"


def is_concept_graph_cached(bank_df: Optional[pd.DataFrame] = None, artifact_dir: Path = ARTIFACT_DIR) -> bool:
    """Check whether a valid concept graph cache exists (matching bank_df hash if provided)."""
    candidates = [artifact_dir, _tmp_graph_dir()]
    cur_hash = bank_hash(bank_df.reset_index(drop=True)) if bank_df is not None else None
    cur_qids = bank_df["question_id"].astype(str).tolist() if bank_df is not None and not bank_df.empty else None
    for cand in candidates:
        meta_path = cand / GRAPH_META_FILENAME
        npz_path = cand / GRAPH_FILENAME
        if meta_path.is_file() and npz_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if cur_hash is None:
                    return bool(meta.get("bank_hash"))
                if meta.get("bank_hash") == cur_hash and meta.get("qids") == cur_qids:
                    return True
            except Exception:
                continue
    return False


def load_or_build(bank_df: pd.DataFrame, artifact_dir: Path = ARTIFACT_DIR) -> ConceptGraph:
    """Load cached graph when the bank hash matches; otherwise rebuild+save (with /tmp fallback on read-only FS)."""
    current_hash = bank_hash(bank_df.reset_index(drop=True))
    qids = bank_df["question_id"].astype(str).tolist() if not bank_df.empty else []
    for cand in (artifact_dir, _tmp_graph_dir()):
        meta_path = cand / GRAPH_META_FILENAME
        npz_path = cand / GRAPH_FILENAME
        if meta_path.exists() and npz_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("bank_hash") == current_hash and meta.get("qids") == qids:
                    return ConceptGraph.load(bank_df, cand)
            except Exception:
                pass
    graph = ConceptGraph.build(bank_df)
    save_dir = _tmp_graph_dir() if os.environ.get("VERCEL") else artifact_dir
    try:
        graph.save(save_dir)
    except OSError:
        if save_dir != _tmp_graph_dir():
            try:
                graph.save(_tmp_graph_dir())
            except Exception:
                pass
    except Exception:
        pass
    return graph


# -- PPR queries ------------------------------------------------------------

def severity_weights(attempts: Sequence[Mapping[str, Any]] | None) -> Dict[str, float]:
    """Per-question mistake severity from attempt rows (WP42-style weighting)."""
    weights: Dict[str, float] = {}
    counts: Counter = Counter()
    base: Dict[str, float] = {}
    for a in attempts or []:
        qid = str(a.get("question_id") or "")
        if not qid:
            continue
        outcome = str(a.get("outcome") or "").upper()
        if outcome not in {"WRONG", "BLANK_PENALTY"}:
            continue
        counts[qid] += 1
        conf = str(a.get("confidence_tag") or "NONE").upper()
        w = {"SURE": 1.6, "FIFTY_FIFTY": 1.1, "GUESS": 0.9}.get(conf, 1.0)
        base[qid] = max(base.get(qid, 0.0), w)
    for qid, w in base.items():
        weights[qid] = w * (1.5 if counts[qid] >= 2 else 1.0)
    return weights


def _seed_vector(graph: ConceptGraph, seed_ids: List[str], attempts: Optional[Sequence[Mapping[str, Any]]]) -> np.ndarray:
    vec = np.zeros(len(graph.qids))
    sev = severity_weights(attempts) if attempts else {}
    for qid in seed_ids:
        idx = graph.index_of.get(str(qid))
        if idx is not None:
            vec[idx] = sev.get(str(qid), 1.0)
    total = vec.sum()
    return vec / total if total > 0 else vec


def personalized_pagerank(graph: ConceptGraph, seed_ids: List[str],
                          attempts: Optional[Sequence[Mapping[str, Any]]] = None) -> np.ndarray:
    s = _seed_vector(graph, seed_ids, attempts)
    if s.sum() == 0:
        return s
    p = s.copy()
    transition_t = graph._row_norm.T
    for _ in range(PPR_STEPS):
        p = PPR_ALPHA * s + (1.0 - PPR_ALPHA) * (transition_t @ p)
    return p


def _clean_reason(reason: str) -> str:
    if reason.startswith("DISTRACTOR_BRIDGE:"):
        return reason  # already carries the entity
    return reason


def query_connected_concepts(
    graph: ConceptGraph,
    question_id: Any = None,
    *,
    attempts: Optional[Sequence[Mapping[str, Any]]] = None,
    top_k: int = 8,
    attempted_ids: Optional[Sequence[str]] = None,
    mastered_ids: Optional[Sequence[str]] = None,
) -> ConceptClusterResult:
    """PPR query from one question or a list of {question_id,...} seeds."""
    if isinstance(question_id, (list, tuple)):
        seed_ids = [str(x.get("question_id") if isinstance(x, Mapping) else x) for x in question_id]
    elif isinstance(question_id, Mapping):
        seed_ids = [str(question_id.get("question_id"))]
    else:
        seed_ids = [str(question_id)] if question_id else []
    seed_ids = [q for q in seed_ids if q in graph.index_of]
    result = ConceptClusterResult(seed_question_ids=seed_ids)
    if not seed_ids:
        return result

    scores = personalized_pagerank(graph, seed_ids, attempts)
    attempted_set = {str(q) for q in (attempted_ids or [])}
    mastered_set = {str(q) for q in (mastered_ids or [])}
    seed_idx = {graph.index_of[q] for q in seed_ids}

    # 1-hop direct neighbours ranked by PPR score.
    neighbour_idx: set = set()
    for si in seed_idx:
        neighbour_idx.update(graph.adjacency.indices[graph.adjacency.indptr[si]:graph.adjacency.indptr[si + 1]].tolist())
    direct = sorted((i for i in neighbour_idx if i not in seed_idx), key=lambda i: -scores[i])[: int(top_k)]
    bank_by_idx = {i: r for i, r in enumerate(graph._records)}
    for i in direct:
        r = bank_by_idx[i]
        all_reasons: List[str] = []
        for si in seed_idx:
            for reason in graph.edge_reasons.get((min(i, si), max(i, si)), []):
                if reason not in all_reasons:
                    all_reasons.append(reason)
        structured = _structured(r)
        result.direct_connected_pyqs.append({
            "question_id": graph.qids[i],
            "exam_cycle": str(r.get("exam_cycle") or ""),
            "subject_id": str(r.get("subject_id") or ""),
            "unit_id": str(r.get("unit_id") or ""),
            "score": round(float(scores[i]), 6),
            "edge_reasons": [_clean_reason(x) for x in all_reasons],
            "one_line_takeaway": _first_sentence(structured.get("core_answer") or r.get("stem_en") or ""),
        })

    # 2-hop unseen angles (exclude seeds; attempted/mastered filtered when known).
    two_hop: set = set()
    for i in neighbour_idx:
        two_hop.update(graph.adjacency.indices[graph.adjacency.indptr[i]:graph.adjacency.indptr[i + 1]].tolist())
    two_hop -= seed_idx
    two_hop -= neighbour_idx
    ranked_2hop = sorted(two_hop, key=lambda i: -scores[i])
    for i in ranked_2hop:
        qid = graph.qids[i]
        if qid in attempted_set or qid in mastered_set:
            continue
        r = bank_by_idx[i]
        structured = _structured(r)
        result.possible_adjacent_angles.append({
            "question_id": qid,
            "angle_title": _first_sentence(r.get("stem_en") or qid, 80),
            "why_likely": "Two graph hops from your errored question(s) — a plausible adjacent 72nd angle.",
            "key_fact_to_remember": _first_sentence(structured.get("core_answer") or ""),
            "origin_tag": "TWO_HOP_GRAPH",
            "score": round(float(scores[i]), 6),
        })
        if len(result.possible_adjacent_angles) >= int(top_k) + 4:
            break

    # Entity angles: seed distractors not present in attempted stems.
    attempted_texts = ""
    if attempted_ids:
        attempted_texts = " ".join(
            _norm_text(_stem_core_text(bank_by_idx[graph.index_of[q]]))
            for q in attempted_set if q in graph.index_of
        ) if bank_by_idx else ""
    seed_rows = {str(s): bank_by_idx[graph.index_of[s]] for s in seed_ids}
    entity_angles: List[Dict[str, Any]] = []
    for sqid, r in seed_rows.items():
        structured = _structured(r)
        ents = _wrong_option_entities(r, str(r.get("correct_option") or ""))
        for ent in sorted(ents):
            if ent.isdigit() or len(ent) < 4:
                continue
            if attempted_texts and ent in attempted_texts:
                continue
            entity_angles.append({
                "question_id": None,
                "origin_question_id": sqid,
                "angle_title": ent.title(),
                "why_likely": f"This appeared as a distractor in {sqid} — BPSC often turns prior distractors into direct questions.",
                "key_fact_to_remember": (structured.get("option_elimination") or [""])[0] if structured.get("option_elimination") else _first_sentence(structured.get("core_answer") or ""),
                "origin_tag": "DISTRACTOR_BRIDGE",
                "score": 0.0,
            })
            if len(entity_angles) >= 5:
                break
        if len(entity_angles) >= 5:
            break
    # Entity angles first (highest BPSC yield), then 2-hop graph angles.
    result.possible_adjacent_angles = (entity_angles + result.possible_adjacent_angles)[: int(top_k) + 4]

    refs: List[str] = []
    for qid in seed_ids + [d["question_id"] for d in result.direct_connected_pyqs]:
        r = bank_by_idx[graph.index_of[qid]]
        for ref in str(r.get("booklet_refs") or "").split(";"):
            ref = ref.strip()
            if ref and ref not in refs and ref.upper() != "EXTERNAL_PREP":
                refs.append(ref)
    result.shared_booklet_refs = refs
    return result
