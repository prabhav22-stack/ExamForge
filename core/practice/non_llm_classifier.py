"""
core/practice/non_llm_classifier.py
WP41.1: Zero-LLM 4-View Feature Pipeline, Calibrated Text Ensemble
(LinearSVC + LogisticRegression + ComplementNB), Subtopic Prototype Cosine Scorer
with WP22 Booklet Chapter Titles, and 134-Path Global Hierarchical Classifier.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from core.practice.taxonomy_ontology import (
    TaxonomyOntology,
    get_ontology,
    normalize_bpsc_text,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "data" / "processed" / "non_llm_global_classifier.joblib"
FORECAST_MASTER_PATH = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"

RANDOM_STATE = 42


def _safe_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def extract_stem_and_options(row: Any) -> str:
    """Combine question stem and options A-E deterministically."""
    if isinstance(row, dict):
        stem = _safe_str(row.get("stem_en") or row.get("question_text") or row.get("stem"))
        opts = [
            _safe_str(row.get(k))
            for k in ("option_a", "option_b", "option_c", "option_d", "option_e")
        ]
    else:
        stem = _safe_str(getattr(row, "stem_en", "") or getattr(row, "question_text", ""))
        opts = [
            _safe_str(getattr(row, k, ""))
            for k in ("option_a", "option_b", "option_c", "option_d", "option_e")
        ]
    joined_opts = " ".join(o for o in opts if o)
    return f"{stem} {joined_opts}".strip()


def extract_explanation(row: Any) -> str:
    """Extract explanation_text safely."""
    if isinstance(row, dict):
        return _safe_str(row.get("explanation_text"))
    return _safe_str(getattr(row, "explanation_text", ""))


def _rows_to_records(X: Any) -> List[Dict[str, str]]:
    if isinstance(X, pd.DataFrame):
        return [
            {
                "stem_options": extract_stem_and_options(rec),
                "explanation_text": extract_explanation(rec),
            }
            for rec in X.to_dict(orient="records")
        ]
    records: List[Dict[str, str]] = []
    for item in X:
        if isinstance(item, dict):
            records.append(
                {
                    "stem_options": item.get("stem_options") or extract_stem_and_options(item),
                    "explanation_text": extract_explanation(item),
                }
            )
        else:
            records.append(
                {
                    "stem_options": _safe_str(item),
                    "explanation_text": "",
                }
            )
    return records


# ---------------------------------------------------------------------------
# 4-View Feature Pipeline Transformers (Picklable at module top-level)
# ---------------------------------------------------------------------------


class _StemOptionsTextSelector(BaseEstimator, TransformerMixin):
    """Select and normalize stem + options text from records."""

    def fit(self, X: Any, y: Any = None) -> "_StemOptionsTextSelector":
        self.fitted_ = True
        return self

    def transform(self, X: Any) -> List[str]:
        return [normalize_bpsc_text(r["stem_options"]) for r in _rows_to_records(X)]


class _ExplanationTextSelector(BaseEstimator, TransformerMixin):
    """Select and normalize explanation_text safely (handles empty strings)."""

    def fit(self, X: Any, y: Any = None) -> "_ExplanationTextSelector":
        self.fitted_ = True
        return self

    def transform(self, X: Any) -> List[str]:
        return [normalize_bpsc_text(r["explanation_text"]) for r in _rows_to_records(X)]


class _SafeExplanationTfidf(BaseEstimator, TransformerMixin):
    """TfidfVectorizer wrapper that never crashes on all-empty explanation corpora."""

    def __init__(self, ngram_range: Tuple[int, int] = (1, 2), max_features: int = 15000) -> None:
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vec = TfidfVectorizer(
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            max_features=self.max_features,
            min_df=1,
        )
        self._empty_vocab = False

    def fit(self, X: Sequence[str], y: Any = None) -> "_SafeExplanationTfidf":
        texts = [t if t.strip() else "" for t in X]
        if not any(texts):
            self._empty_vocab = True
            self.fitted_ = True
            return self
        try:
            self.vec.fit(texts)
            self._empty_vocab = False
        except ValueError:
            self._empty_vocab = True
        self.fitted_ = True
        return self

    def transform(self, X: Sequence[str]) -> sparse.csr_matrix:
        n = len(X)
        if self._empty_vocab:
            return sparse.csr_matrix((n, 1), dtype=np.float64)
        return self.vec.transform([t if t.strip() else "" for t in X])


class _OntologyFlagsExtractor(BaseEstimator, TransformerMixin):
    """Extract deterministic 6-boundary & keyword density features via TaxonomyOntology."""

    def __init__(self, registry_dir: Optional[str] = None) -> None:
        self.registry_dir = registry_dir
        self.vectorizer = DictVectorizer(sparse=True)

    def fit(self, X: Any, y: Any = None) -> "_OntologyFlagsExtractor":
        ont = get_ontology(self.registry_dir)
        dicts = [ont.extract_ontology_features(r["stem_options"]) for r in _rows_to_records(X)]
        self.vectorizer.fit(dicts)
        self.fitted_ = True
        return self

    def transform(self, X: Any) -> sparse.csr_matrix:
        ont = get_ontology(self.registry_dir)
        dicts = [ont.extract_ontology_features(r["stem_options"]) for r in _rows_to_records(X)]
        return self.vectorizer.transform(dicts)


def build_feature_pipeline(registry_dir: Optional[str] = None) -> FeatureUnion:
    """
    Build the 4-view deterministic feature pipeline:
      1. stem_word (Tfidf 1-3, weight 1.0)
      2. char_subword (char_wb 3-5, weight 0.9) on stem + options
      3. expl_word (Tfidf 1-2, weight 0.75) on explanation_text (safe on empty strings)
      4. ontology_flags (taxonomy_ontology.py features, weight 1.2)
    """
    stem_word = Pipeline(
        [
            ("sel", _StemOptionsTextSelector()),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    sublinear_tf=True,
                    max_features=8000,
                    min_df=1,
                ),
            ),
        ]
    )
    char_subword = Pipeline(
        [
            ("sel", _StemOptionsTextSelector()),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    max_features=12000,
                    min_df=1,
                ),
            ),
        ]
    )
    expl_word = Pipeline(
        [
            ("sel", _ExplanationTextSelector()),
            ("tfidf", _SafeExplanationTfidf(ngram_range=(1, 2), max_features=5000)),
        ]
    )
    ontology_flags = Pipeline(
        [
            ("extract", _OntologyFlagsExtractor(registry_dir=registry_dir)),
            ("scale", MaxAbsScaler()),
        ]
    )

    return FeatureUnion(
        transformer_list=[
            ("stem_word", stem_word),
            ("char_subword", char_subword),
            ("expl_word", expl_word),
            ("ontology_flags", ontology_flags),
        ],
        transformer_weights={
            "stem_word": 1.0,
            "char_subword": 0.9,
            "expl_word": 0.75,
            "ontology_flags": 1.2,
        },
    )


def _get_tfidf_col_count(feature_union: FeatureUnion) -> int:
    """Return total column count of the 3 non-negative TF-IDF views."""
    total = 0
    for name, trans in feature_union.transformer_list:
        if name in ("stem_word", "char_subword", "expl_word"):
            if name == "expl_word":
                safe_vec = trans.named_steps["tfidf"]
                total += 1 if safe_vec._empty_vocab else len(safe_vec.vec.vocabulary_)
            else:
                total += len(trans.named_steps["tfidf"].vocabulary_)
    return total


# ---------------------------------------------------------------------------
# Calibrated Text Ensemble (LinearSVC 0.45 + LR 0.35 + ComplementNB 0.20)
# ---------------------------------------------------------------------------


class _CalibratedTextEnsemble:
    """
    Blends:
      - CalibratedClassifierCV(LinearSVC(class_weight='balanced', random_state=42), cv=3, method='sigmoid') [0.45]
      - LogisticRegression(class_weight='balanced', C=2.0, max_iter=1000, random_state=42) [0.35]
      - ComplementNB(alpha=0.5) [0.20, applied strictly to non-negative TF-IDF views]
    """

    def __init__(
        self,
        random_state: int = RANDOM_STATE,
        tfidf_col_count: Optional[int] = None,
    ) -> None:
        self.random_state = random_state
        self.tfidf_col_count = tfidf_col_count
        self.svc_: Optional[Any] = None
        self.lr_: Optional[LogisticRegression] = None
        self.cnb_: Optional[ComplementNB] = None
        self.classes_: np.ndarray = np.array([])
        self._single_class: Optional[Any] = None

    def fit(self, X: sparse.csr_matrix, y: Sequence[Any]) -> "_CalibratedTextEnsemble":
        y_arr = np.asarray(y)
        uniq, counts = np.unique(y_arr, return_counts=True)
        self.classes_ = uniq

        if len(uniq) == 1:
            self._single_class = uniq[0]
            return self
        self._single_class = None

        min_count = int(counts.min())
        cv_folds = min(3, min_count)

        if cv_folds >= 2:
            base_svc = LinearSVC(
                class_weight="balanced",
                tol=1e-3,
                max_iter=2000,
                random_state=self.random_state,
            )
            self.svc_ = CalibratedClassifierCV(base_svc, cv=cv_folds, method="sigmoid")
            self.svc_.fit(X, y_arr)
        else:
            # Fallback if a rare class has only 1 sample in the fold
            self.svc_ = LogisticRegression(
                class_weight="balanced",
                C=1.5,
                max_iter=1000,
                random_state=self.random_state,
            )
            self.svc_.fit(X, y_arr)

        self.lr_ = LogisticRegression(
            class_weight="balanced",
            C=2.0,
            max_iter=1000,
            tol=1e-3,
            random_state=self.random_state,
        )
        self.lr_.fit(X, y_arr)

        X_tfidf = X[:, : self.tfidf_col_count] if self.tfidf_col_count else X
        # Ensure strictly non-negative for ComplementNB
        if X_tfidf.min() < 0:
            X_tfidf = X_tfidf.maximum(0)
        self.cnb_ = ComplementNB(alpha=0.5)
        self.cnb_.fit(X_tfidf, y_arr)
        return self

    def predict_proba(self, X: sparse.csr_matrix) -> np.ndarray:
        n = X.shape[0]
        if self._single_class is not None:
            return np.ones((n, 1), dtype=np.float64)

        p_svc = self._align_proba(self.svc_.classes_, self.svc_.predict_proba(X))
        p_lr = self._align_proba(self.lr_.classes_, self.lr_.predict_proba(X))
        X_tfidf = X[:, : self.tfidf_col_count] if self.tfidf_col_count else X
        if X_tfidf.min() < 0:
            X_tfidf = X_tfidf.maximum(0)
        p_cnb = self._align_proba(self.cnb_.classes_, self.cnb_.predict_proba(X_tfidf))

        blended = 0.45 * p_svc + 0.35 * p_lr + 0.20 * p_cnb
        row_sums = blended.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return blended / row_sums

    def _align_proba(self, src_classes: np.ndarray, src_proba: np.ndarray) -> np.ndarray:
        if np.array_equal(src_classes, self.classes_):
            return src_proba
        out = np.zeros((src_proba.shape[0], len(self.classes_)), dtype=np.float64)
        idx_map = {c: i for i, c in enumerate(self.classes_)}
        for j, c in enumerate(src_classes):
            if c in idx_map:
                out[:, idx_map[c]] = src_proba[:, j]
        return out


# ---------------------------------------------------------------------------
# Subtopic Prototype Cosine Scorer (Registry + WP22 Booklet Chapter Titles)
# ---------------------------------------------------------------------------


def _load_wp22_chapter_titles(forecast_path: Path = FORECAST_MASTER_PATH) -> Dict[str, List[str]]:
    """Load WP22 booklet chapter titles per unit_id from 72ND_BPSC_FORECAST_MASTER.json."""
    titles_by_unit: Dict[str, List[str]] = {}
    if not forecast_path.exists():
        return titles_by_unit
    try:
        data = json.loads(forecast_path.read_text(encoding="utf-8"))
        for unit_obj in data.get("unit_forecast", {}).get("units", []):
            uid = _safe_str(unit_obj.get("unit_id"))
            if not uid:
                continue
            titles: List[str] = []
            for bref in unit_obj.get("booklet_refs", []):
                ch_title = re.sub(r"[\x00-\x1f]+", " ", _safe_str(bref.get("chapter_title"))).strip()
                if ch_title:
                    titles.append(ch_title)
            if titles:
                titles_by_unit[uid] = titles
    except Exception:
        return {}
    return titles_by_unit


class SubtopicPrototypeScorer:
    """TF-IDF cosine similarity scorer over all 134 subtopics enriched with WP22 chapter titles."""

    def __init__(
        self,
        ontology: Optional[TaxonomyOntology] = None,
        forecast_path: Path = FORECAST_MASTER_PATH,
    ) -> None:
        self.ontology = ontology or get_ontology()
        self.subtopic_ids: List[str] = self.ontology.all_subtopics()
        self._subtopic_to_idx: Dict[str, int] = {st: i for i, st in enumerate(self.subtopic_ids)}
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.proto_matrix: Optional[sparse.csr_matrix] = None
        self._build_prototypes(forecast_path)

    def _build_prototypes(self, forecast_path: Path) -> None:
        wp22_titles = _load_wp22_chapter_titles(forecast_path)
        proto_texts: List[str] = []
        for stid in self.subtopic_ids:
            st = self.ontology.subtopics[stid]
            uinfo = self.ontology.units.get(st.unit_id)
            unit_name = uinfo.unit_name if uinfo else ""
            ch_titles = " ".join(wp22_titles.get(st.unit_id, ()))
            raw = " ".join(
                [
                    st.subtopic_name,
                    " ".join(st.keywords_positive),
                    " ".join(st.canonical_entities),
                    unit_name,
                    ch_titles,
                ]
            )
            proto_texts.append(normalize_bpsc_text(raw))
        self.proto_matrix = self.vectorizer.fit_transform(proto_texts)

    def score_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Return (N, 134) cosine similarity matrix."""
        if self.proto_matrix is None:
            return np.zeros((len(texts), len(self.subtopic_ids)), dtype=np.float64)
        normed = [normalize_bpsc_text(t) for t in texts]
        q_mat = self.vectorizer.transform(normed)
        return cosine_similarity(q_mat, self.proto_matrix)


# ---------------------------------------------------------------------------
# Global Hierarchical Classifier (134-Path Joint Decoder)
# ---------------------------------------------------------------------------


@dataclass
class OOFClassificationResult:
    oof_df: pd.DataFrame
    p_oof: np.ndarray
    unit_ids: List[str]
    metrics: Dict[str, Any]
    full_model: "GlobalHierarchicalClassifier"


def _compute_ontology_unit_nudges(
    ont: TaxonomyOntology,
    unit_ids: List[str],
    text: str,
) -> np.ndarray:
    """Deterministic log-space nudges for 6-boundary disambiguation."""
    feats = ont.extract_ontology_features(text)
    nudges = np.zeros(len(unit_ids), dtype=np.float64)
    uid_idx = {u: i for i, u in enumerate(unit_ids)}

    def _boost_subject(subject_id: str, delta: float) -> None:
        for u in ont.get_valid_units(subject_id):
            if u in uid_idx:
                nudges[uid_idx[u]] += delta

    def _boost_unit(unit_id: str, delta: float) -> None:
        if unit_id in uid_idx:
            nudges[uid_idx[unit_id]] += delta

    # Boundary 1: Bihar History vs Indian History
    if feats["flag_bihar_history"] > 0 and feats["flag_indian_history"] == 0:
        _boost_unit("BHR_HISTORY_CULTURE", 0.35)
    # Boundary 2: Bihar Geo vs Indian/World Geo
    if feats["flag_bihar_geography"] > 0 and feats["flag_indian_world_geography"] == 0:
        _boost_unit("BHR_GEO_RIVERS_RESOURCES", 0.35)
    # Boundary 3: CA Budget/Survey vs Static Economy
    if feats["flag_ca_budget_survey"] > 0 and feats["flag_static_economy"] == 0:
        _boost_unit("CA_BUDGET_SURVEY", 0.30)
    # Boundary 4: CA Polity vs Static Polity
    if feats["flag_ca_polity"] > 0 and feats["flag_static_polity"] == 0:
        _boost_unit("CA_POLITY_BILLS_INDICES", 0.25)
    # Boundary 5: CA Space/Defence/Tech vs Static Science
    if feats["flag_ca_space_defence_tech"] > 0 and feats["flag_static_science"] == 0:
        _boost_unit("CA_SCIENCE_SPACE_DEFENCE", 0.30)
    # Boundary 6: Mental Ability
    if feats["flag_mental_ability"] >= 2.0 or (
        feats["flag_mental_ability"] >= 1.0 and feats["flag_math_symbol"] > 0
    ):
        _boost_subject("MENTAL_ABILITY", 0.45)

    return nudges


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


class GlobalHierarchicalClassifier:
    """
    3-level hierarchical classifier (Subject -> Unit -> Per-Unit Subtopic + Prototype)
    that decodes all 134 valid registry triples simultaneously.
    """

    def __init__(
        self,
        registry_dir: Optional[str] = None,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.registry_dir = registry_dir
        self.random_state = random_state
        self.feature_pipeline: Optional[FeatureUnion] = None
        self.tfidf_col_count: int = 0
        self.subject_clf: Optional[_CalibratedTextEnsemble] = None
        self.unit_clf: Optional[_CalibratedTextEnsemble] = None
        self.subtopic_clfs: Dict[str, _CalibratedTextEnsemble] = {}
        self.proto_scorer: Optional[SubtopicPrototypeScorer] = None
        self.unit_ids: List[str] = []
        self.subject_ids: List[str] = []
        self.valid_paths: List[Tuple[str, str, str]] = []

    def _init_taxonomy(self) -> TaxonomyOntology:
        ont = get_ontology(self.registry_dir)
        self.unit_ids = ont.all_units()
        self.subject_ids = ont.all_subjects()
        self.valid_paths = [
            (st.subject_id, st.unit_id, st.subtopic_id)
            for stid in ont.all_subtopics()
            for st in (ont.subtopics[stid],)
        ]
        if self.proto_scorer is None:
            self.proto_scorer = SubtopicPrototypeScorer(ontology=ont)
        return ont

    def fit(self, df: pd.DataFrame) -> "GlobalHierarchicalClassifier":
        ont = self._init_taxonomy()
        self.feature_pipeline = build_feature_pipeline(self.registry_dir)
        X = self.feature_pipeline.fit_transform(df)
        self.tfidf_col_count = _get_tfidf_col_count(self.feature_pipeline)

        y_subj = df["subject_id"].astype(str).to_numpy()
        y_unit = df["unit_id"].astype(str).to_numpy()
        y_sub = df["subtopic_id"].astype(str).to_numpy()

        self.subject_clf = _CalibratedTextEnsemble(
            random_state=self.random_state,
            tfidf_col_count=self.tfidf_col_count,
        ).fit(X, y_subj)

        self.unit_clf = _CalibratedTextEnsemble(
            random_state=self.random_state,
            tfidf_col_count=self.tfidf_col_count,
        ).fit(X, y_unit)

        self.subtopic_clfs = {}
        for uid in self.unit_ids:
            mask = y_unit == uid
            n_u = int(mask.sum())
            if n_u < 3:
                continue
            y_u_sub = y_sub[mask]
            if len(np.unique(y_u_sub)) < 2:
                continue
            self.subtopic_clfs[uid] = _CalibratedTextEnsemble(
                random_state=self.random_state,
                tfidf_col_count=self.tfidf_col_count,
            ).fit(X[mask], y_u_sub)

        return self

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict all 134 paths simultaneously and return structured predictions DataFrame."""
        ont = get_ontology(self.registry_dir)
        if self.feature_pipeline is None or self.subject_clf is None or self.unit_clf is None:
            raise RuntimeError("GlobalHierarchicalClassifier must be fitted before predict_df.")

        X = self.feature_pipeline.transform(df)
        p_subj_raw = self.subject_clf.predict_proba(X)
        p_unit_raw = self.unit_clf.predict_proba(X)

        subj_map = {c: i for i, c in enumerate(self.subject_clf.classes_)}
        unit_map = {c: i for i, c in enumerate(self.unit_clf.classes_)}

        # Align probabilities to full 8 subjects & 43 units
        n = len(df)
        p_subj = np.full((n, len(self.subject_ids)), 1e-6, dtype=np.float64)
        for i, sid in enumerate(self.subject_ids):
            if sid in subj_map:
                p_subj[:, i] = np.clip(p_subj_raw[:, subj_map[sid]], 1e-6, 1.0)
        p_subj /= p_subj.sum(axis=1, keepdims=True)

        p_unit_base = np.full((n, len(self.unit_ids)), 1e-6, dtype=np.float64)
        for i, uid in enumerate(self.unit_ids):
            if uid in unit_map:
                p_unit_base[:, i] = np.clip(p_unit_raw[:, unit_map[uid]], 1e-6, 1.0)
        p_unit_base /= p_unit_base.sum(axis=1, keepdims=True)

        # Subtopic prototype cosine similarities (N x 134)
        records = _rows_to_records(df)
        full_texts = [f"{r['stem_options']} {r['explanation_text']}".strip() for r in records]
        proto_sims = self.proto_scorer.score_batch(full_texts)

        # Precompute per-unit local subtopic probabilities
        local_sub_probs: Dict[str, Tuple[Dict[str, int], np.ndarray]] = {}
        for uid, clf in self.subtopic_clfs.items():
            probs = clf.predict_proba(X)
            cmap = {str(c): j for j, c in enumerate(clf.classes_)}
            local_sub_probs[uid] = (cmap, probs)

        sid_idx = {s: i for i, s in enumerate(self.subject_ids)}
        uid_idx = {u: i for i, u in enumerate(self.unit_ids)}
        stid_idx = self.proto_scorer._subtopic_to_idx

        # Group valid paths by unit for fast per-unit softmax over subtopics
        unit_sub_indices: Dict[str, List[int]] = {}
        for p_idx, (_, uid, _) in enumerate(self.valid_paths):
            unit_sub_indices.setdefault(uid, []).append(p_idx)

        qids = (
            df["question_id"].astype(str).tolist()
            if "question_id" in df.columns
            else [str(i) for i in range(n)]
        )

        rows_out: List[Dict[str, Any]] = []
        n_paths = len(self.valid_paths)
        log_p_subj = np.log(np.clip(p_subj, 1e-6, 1.0))
        log_p_unit = np.log(np.clip(p_unit_base, 1e-6, 1.0))

        for i in range(n):
            nudges = _compute_ontology_unit_nudges(ont, self.unit_ids, records[i]["stem_options"])

            # Compute subtopic probs within each unit (blend local classifier + prototype)
            sub_log_prob = np.zeros(n_paths, dtype=np.float64)
            for uid, p_indices in unit_sub_indices.items():
                proto_vals = np.array(
                    [proto_sims[i, stid_idx[self.valid_paths[idx][2]]] for idx in p_indices],
                    dtype=np.float64,
                )
                proto_p = _softmax(proto_vals * 6.0)
                if uid in local_sub_probs:
                    cmap, mat = local_sub_probs[uid]
                    loc_p = np.array(
                        [
                            mat[i, cmap[self.valid_paths[idx][2]]]
                            if self.valid_paths[idx][2] in cmap
                            else 1e-4
                            for idx in p_indices
                        ],
                        dtype=np.float64,
                    )
                    loc_p = np.clip(loc_p, 1e-6, 1.0)
                    loc_p /= loc_p.sum()
                    blended_st = 0.70 * loc_p + 0.30 * proto_p
                else:
                    blended_st = proto_p
                blended_st = np.clip(blended_st, 1e-6, 1.0)
                for k, idx in enumerate(p_indices):
                    sub_log_prob[idx] = np.log(blended_st[k])

            # Score all 134 paths simultaneously
            path_scores = np.zeros(n_paths, dtype=np.float64)
            for p_idx, (sid, uid, _) in enumerate(self.valid_paths):
                ui = uid_idx[uid]
                si = sid_idx[sid]
                path_scores[p_idx] = (
                    0.25 * log_p_subj[i, si]
                    + 0.55 * log_p_unit[i, ui]
                    + 0.20 * sub_log_prob[p_idx]
                    + nudges[ui]
                )

            path_probs = _softmax(path_scores)
            best_p_idx = int(np.argmax(path_probs))
            pred_s, pred_u, pred_st = self.valid_paths[best_p_idx]
            path_prob = float(path_probs[best_p_idx])

            # Marginalize unit probability vector (len 43)
            unit_prob_vec = np.zeros(len(self.unit_ids), dtype=np.float64)
            for p_idx, (_, uid, _) in enumerate(self.valid_paths):
                unit_prob_vec[uid_idx[uid]] += path_probs[p_idx]
            u_sum = unit_prob_vec.sum()
            if u_sum > 0:
                unit_prob_vec /= u_sum

            sorted_u_idx = np.argsort(-unit_prob_vec)
            top1_idx = int(sorted_u_idx[0])
            top2_idx = int(sorted_u_idx[1]) if len(sorted_u_idx) > 1 else top1_idx

            # Ensure pred_u aligns with top1 unit if marginal differs slightly
            pred_u = self.unit_ids[top1_idx]
            pred_s = ont.get_subject_for_unit(pred_u) or pred_s
            # Pick best subtopic inside pred_u
            u_p_indices = unit_sub_indices.get(pred_u, [best_p_idx])
            best_st_p_idx = max(u_p_indices, key=lambda idx: path_probs[idx])
            pred_st = self.valid_paths[best_st_p_idx][2]
            path_prob = float(path_probs[best_st_p_idx])

            unit_prob = float(unit_prob_vec[top1_idx])
            runner_up_prob = float(unit_prob_vec[top2_idx])
            unit_margin = float(unit_prob - runner_up_prob)
            runner_up_unit_id = self.unit_ids[top2_idx]

            rows_out.append(
                {
                    "question_id": qids[i],
                    "pred_subject_id": pred_s,
                    "pred_unit_id": pred_u,
                    "pred_subtopic_id": pred_st,
                    "path_prob": path_prob,
                    "unit_prob": unit_prob,
                    "unit_margin": unit_margin,
                    "runner_up_unit_id": runner_up_unit_id,
                    "unit_prob_vector": unit_prob_vec.tolist(),
                }
            )

        return pd.DataFrame(rows_out)

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL_PATH) -> "GlobalHierarchicalClassifier":
        return joblib.load(path)


# ---------------------------------------------------------------------------
# 5-Fold Stratified OOF Evaluation (with safe fallback for <5 sample classes)
# ---------------------------------------------------------------------------


def _build_safe_stratified_folds(
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Build deterministic StratifiedKFold splits, safely handling rare classes with < n_splits samples
    by assigning rare samples deterministically across folds so every fold trains cleanly.
    """
    n = len(y)
    uniq, counts = np.unique(y, return_counts=True)
    rare_classes = set(uniq[counts < n_splits])

    if not rare_classes:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(skf.split(np.zeros(n), y))

    common_mask = np.array([val not in rare_classes for val in y])
    common_idx = np.where(common_mask)[0]
    rare_idx = np.where(~common_mask)[0]

    fold_assignments = np.zeros(n, dtype=int)
    if len(common_idx) >= n_splits:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_id, (_, val_rel) in enumerate(skf.split(np.zeros(len(common_idx)), y[common_idx])):
            fold_assignments[common_idx[val_rel]] = fold_id

    rng = np.random.RandomState(seed)
    rare_perm = rng.permutation(rare_idx)
    for k, idx in enumerate(rare_perm):
        fold_assignments[idx] = k % n_splits

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(n)
    for fold_id in range(n_splits):
        val_idx = all_idx[fold_assignments == fold_id]
        train_idx = all_idx[fold_assignments != fold_id]
        splits.append((train_idx, val_idx))
    return splits


def _compute_hierarchical_metrics(
    y_true_df: pd.DataFrame,
    y_pred_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute Hierarchical P/R/F1, Path Accuracy, Subject/Unit Macro-F1, Top-2 Unit Accuracy."""
    true_s = y_true_df["subject_id"].astype(str).tolist()
    true_u = y_true_df["unit_id"].astype(str).tolist()
    true_st = y_true_df["subtopic_id"].astype(str).tolist()

    pred_s = y_pred_df["pred_subject_id"].astype(str).tolist()
    pred_u = y_pred_df["pred_unit_id"].astype(str).tolist()
    pred_st = y_pred_df["pred_subtopic_id"].astype(str).tolist()
    runner_u = y_pred_df["runner_up_unit_id"].astype(str).tolist()

    n = len(true_s)
    # Hierarchical P/R/F1 (each item has 3-level ancestor set {S, (S,U), (S,U,ST)})
    inter_sum = 0
    for i in range(n):
        t_set = {("S", true_s[i]), ("U", true_s[i], true_u[i]), ("ST", true_s[i], true_u[i], true_st[i])}
        p_set = {("S", pred_s[i]), ("U", pred_s[i], pred_u[i]), ("ST", pred_s[i], pred_u[i], pred_st[i])}
        inter_sum += len(t_set & p_set)
    denom = 3 * n if n > 0 else 1
    h_prec = inter_sum / denom
    h_rec = inter_sum / denom
    h_f1 = (2 * h_prec * h_rec / (h_prec + h_rec)) if (h_prec + h_rec) > 0 else 0.0

    path_acc = float(
        np.mean(
            [
                (true_s[i] == pred_s[i] and true_u[i] == pred_u[i] and true_st[i] == pred_st[i])
                for i in range(n)
            ]
        )
    )
    subj_macro_f1 = float(f1_score(true_s, pred_s, average="macro", zero_division=0))
    unit_macro_f1 = float(f1_score(true_u, pred_u, average="macro", zero_division=0))
    unit_acc = float(accuracy_score(true_u, pred_u))
    top2_unit_acc = float(
        np.mean([(true_u[i] == pred_u[i] or true_u[i] == runner_u[i]) for i in range(n)])
    )

    return {
        "n_evaluated": n,
        "hierarchical_precision": round(float(h_prec), 6),
        "hierarchical_recall": round(float(h_rec), 6),
        "hierarchical_f1": round(float(h_f1), 6),
        "path_accuracy": round(path_acc, 6),
        "subject_macro_f1": round(subj_macro_f1, 6),
        "unit_macro_f1": round(unit_macro_f1, 6),
        "unit_accuracy": round(unit_acc, 6),
        "top2_unit_accuracy": round(top2_unit_acc, 6),
    }


def fit_oof_predictions(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
    registry_dir: Optional[str] = None,
) -> OOFClassificationResult:
    """
    Fit 5-fold Stratified OOF predictions on labeled rows (valid unit_id) and fit
    full GlobalHierarchicalClassifier on all labeled rows to also predict unlabeled rows.
    """
    ont = get_ontology(registry_dir)
    valid_units = set(ont.all_units())
    df_reset = df.reset_index(drop=True)

    labeled_mask = df_reset["unit_id"].astype(str).isin(valid_units)
    labeled_idx = np.where(labeled_mask.to_numpy())[0]
    unlabeled_idx = np.where(~labeled_mask.to_numpy())[0]

    df_labeled = df_reset.iloc[labeled_idx].reset_index(drop=True)
    splits = _build_safe_stratified_folds(
        df_labeled["unit_id"].astype(str).to_numpy(),
        n_splits=n_splits,
        seed=seed,
    )

    oof_parts: List[pd.DataFrame] = []
    for train_rel, val_rel in splits:
        clf_fold = GlobalHierarchicalClassifier(registry_dir=registry_dir, random_state=seed)
        clf_fold.fit(df_labeled.iloc[train_rel].reset_index(drop=True))
        preds_val = clf_fold.predict_df(df_labeled.iloc[val_rel].reset_index(drop=True))
        preds_val["_orig_idx"] = labeled_idx[val_rel]
        oof_parts.append(preds_val)

    oof_labeled_df = pd.concat(oof_parts, ignore_index=True).sort_values("_orig_idx").reset_index(drop=True)
    metrics = _compute_hierarchical_metrics(df_labeled, oof_labeled_df)

    # Fit full model on all labeled rows
    full_model = GlobalHierarchicalClassifier(registry_dir=registry_dir, random_state=seed)
    full_model.fit(df_labeled)

    if len(unlabeled_idx) > 0:
        unlabeled_preds = full_model.predict_df(df_reset.iloc[unlabeled_idx].reset_index(drop=True))
        unlabeled_preds["_orig_idx"] = unlabeled_idx
        combined = pd.concat([oof_labeled_df, unlabeled_preds], ignore_index=True)
    else:
        combined = oof_labeled_df

    combined = combined.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    p_oof = np.vstack(combined["unit_prob_vector"].to_list())

    return OOFClassificationResult(
        oof_df=combined,
        p_oof=p_oof,
        unit_ids=full_model.unit_ids,
        metrics=metrics,
        full_model=full_model,
    )
