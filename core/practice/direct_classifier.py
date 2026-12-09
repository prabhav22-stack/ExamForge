"""
core/practice/direct_classifier.py
WP40: Deterministic 3-Level Hierarchical BPSC Classifier (Subject -> Unit -> Subtopic)
with FeatureUnion (word 1-3 + char_wb 3-5 + ontology flags), Calibrated LinearSVC + LR blend,
5-fold Stratified OOF evaluation, and confidence-gated routing (100% Zero-LLM).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from core.practice.taxonomy_ontology import (
    TaxonomyOntology,
    get_ontology,
    normalize_bpsc_text,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "data" / "processed" / "direct_classifier_v2.joblib"
GOLD_OVERRIDES_PRIMARY = REPO_ROOT / "data" / "overrides" / "verified_labels.csv"
GOLD_OVERRIDES_FALLBACK = REPO_ROOT / "data" / "processed" / "verified_labels.csv"
USER_LEDGER_PATH = REPO_ROOT / "data" / "personal" / "pyq_ledger.json"


@dataclass
class ClassificationPrediction:
    question_id: str
    subject_id: str
    unit_id: str
    subtopic_id: str
    subject_prob: float
    unit_prob: float
    unit_margin: float
    subtopic_prob: float
    top2_unit_id: str = ""
    top2_unit_prob: float = 0.0
    routing_bucket: str = "BORDERLINE_VERIFY"  # HIGH_CONF_DIRECT | BORDERLINE_VERIFY | DISPUTED_VERIFY
    agrees_with_existing: Optional[bool] = None
    ontology_conflicts: List[str] = field(default_factory=list)
    ontology_flags: Dict[str, float] = field(default_factory=dict)
    model_version: str = "direct_classifier_v2"

    # Compatibility aliases for cross-module consumers
    @property
    def route_bucket(self) -> str:
        return self.routing_bucket

    @property
    def agrees_with_original(self) -> bool:
        return bool(self.agrees_with_existing)

    @property
    def ontology_conflict(self) -> bool:
        return len(self.ontology_conflicts) > 0


# ---------------------------------------------------------------------------
# Feature Transformers (Picklable at module top-level)
# ---------------------------------------------------------------------------


class TextNormalizerTransformer(BaseEstimator, TransformerMixin):
    """Applies deterministic Hindi-English transliteration normalization."""

    def fit(self, X: Sequence[str], y: Any = None) -> "TextNormalizerTransformer":
        return self

    def transform(self, X: Sequence[str]) -> List[str]:
        return [normalize_bpsc_text(x) for x in X]


class OntologyFeatureTransformer(BaseEstimator, TransformerMixin):
    """Extracts 6-boundary disambiguation & keyword density features into sparse matrix."""

    def __init__(self, registry_dir: Optional[str] = None) -> None:
        self.registry_dir = registry_dir
        self.vectorizer = DictVectorizer(sparse=True)

    def fit(self, X: Sequence[str], y: Any = None) -> "OntologyFeatureTransformer":
        ont = get_ontology(self.registry_dir)
        dicts = [ont.extract_ontology_features(x) for x in X]
        self.vectorizer.fit(dicts)
        return self

    def transform(self, X: Sequence[str]) -> Any:
        ont = get_ontology(self.registry_dir)
        dicts = [ont.extract_ontology_features(x) for x in X]
        return self.vectorizer.transform(dicts)


class CalibratedLinearBlendClassifier(BaseEstimator):
    """Blends calibrated LinearSVC probabilities with balanced LogisticRegression."""

    def __init__(self, seed: int = 42, svc_weight: float = 0.5) -> None:
        self.seed = seed
        self.svc_weight = svc_weight
        self.classes_: np.ndarray = np.array([])
        self._svc_model: Any = None
        self._lr_model: Any = None
        self._svc_is_calibrated: bool = False

    def fit(self, X: Any, y: Sequence[str]) -> "CalibratedLinearBlendClassifier":
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        counts = Counter(y_arr)
        min_count = min(counts.values()) if counts else 0

        self._lr_model = LogisticRegression(
            random_state=self.seed,
            class_weight="balanced",
            max_iter=500,
            tol=1e-3,
            C=2.0,
        )
        self._lr_model.fit(X, y_arr)

        base_svc = LinearSVC(
            random_state=self.seed,
            class_weight="balanced",
            max_iter=5000,
        )
        if min_count >= 2 and len(self.classes_) >= 2:
            cv_folds = min(3, min_count)
            self._svc_model = CalibratedClassifierCV(base_svc, cv=cv_folds, method="sigmoid")
            self._svc_model.fit(X, y_arr)
            self._svc_is_calibrated = True
        else:
            self._svc_model = base_svc
            self._svc_model.fit(X, y_arr)
            self._svc_is_calibrated = False
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        p_lr = self._lr_model.predict_proba(X)
        if self._svc_is_calibrated:
            p_svc = self._svc_model.predict_proba(X)
        else:
            scores = self._svc_model.decision_function(X)
            if scores.ndim == 1:
                p1 = 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))
                p_svc = np.column_stack([1.0 - p1, p1])
            else:
                shifted = scores - np.max(scores, axis=1, keepdims=True)
                exp_s = np.exp(np.clip(shifted, -30, 30))
                p_svc = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        return self.svc_weight * p_svc + (1.0 - self.svc_weight) * p_lr

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]


def build_feature_union(registry_dir: Optional[str] = None) -> FeatureUnion:
    """Build deterministic word + char_wb + ontology FeatureUnion."""
    word_pipe = Pipeline(
        [
            ("norm", TextNormalizerTransformer()),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=15000,
                ),
            ),
        ]
    )
    char_pipe = Pipeline(
        [
            ("norm", TextNormalizerTransformer()),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=3,
                    max_features=15000,
                ),
            ),
        ]
    )
    onto_pipe = OntologyFeatureTransformer(registry_dir=registry_dir)
    return FeatureUnion(
        [
            ("word_ngrams", word_pipe),
            ("char_ngrams", char_pipe),
            ("ontology_flags", onto_pipe),
        ]
    )


# ---------------------------------------------------------------------------
# Gold & User Overrides Loader
# ---------------------------------------------------------------------------


def load_overrides_map() -> Tuple[Dict[Tuple[str, int], Tuple[str, str, str]], Dict[str, Tuple[str, str, str]]]:
    """Load gold overrides (exam_cycle, q_num) and user overrides (question_id)."""
    gold_map: Dict[Tuple[str, int], Tuple[str, str, str]] = {}
    gold_path = GOLD_OVERRIDES_PRIMARY if GOLD_OVERRIDES_PRIMARY.exists() else GOLD_OVERRIDES_FALLBACK
    if gold_path.exists():
        gdf = pd.read_csv(gold_path)
        for _, row in gdf.iterrows():
            cyc = str(row.get("exam_cycle", "")).strip()
            qnum_raw = row.get("q_num")
            if not cyc or pd.isna(qnum_raw):
                continue
            sid = str(row.get("verified_subject_id", "")).strip()
            uid = str(row.get("verified_unit_id", "")).strip()
            stid = str(row.get("verified_subtopic_id", "")).strip()
            if sid and uid and stid:
                gold_map[(cyc, int(qnum_raw))] = (sid, uid, stid)

    user_map: Dict[str, Tuple[str, str, str]] = {}
    if USER_LEDGER_PATH.exists():
        try:
            ledger = json.loads(USER_LEDGER_PATH.read_text(encoding="utf-8"))
            for qid, ov in (ledger.get("user_classification_overrides") or {}).items():
                if isinstance(ov, dict):
                    sid = str(ov.get("subject_id", "")).strip()
                    uid = str(ov.get("unit_id", "")).strip()
                    stid = str(ov.get("subtopic_id", "")).strip()
                    if sid and uid and stid:
                        user_map[str(qid)] = (sid, uid, stid)
        except Exception:
            pass

    return gold_map, user_map


def compose_question_text(row: pd.Series | Dict[str, Any]) -> str:
    """Build unified text representation from stem_en/question_text and options A-E."""
    stem = str(row.get("stem_en") or row.get("question_text") or "").strip()
    opts = []
    for col in ("option_a", "option_b", "option_c", "option_d", "option_e"):
        val = str(row.get(col) or "").strip()
        if val and val.lower() != "nan":
            opts.append(val)
    return f"{stem} {' '.join(opts)}".strip()


# ---------------------------------------------------------------------------
# Hierarchical 3-Level Classifier
# ---------------------------------------------------------------------------


class HierarchicalDirectClassifier:
    """3-level Subject -> Unit -> Subtopic hierarchical classifier with registry masking."""

    def __init__(self, seed: int = 42, registry_dir: Optional[str] = None) -> None:
        self.seed = seed
        self.registry_dir = registry_dir
        self.feature_union: Optional[FeatureUnion] = None
        self.subject_clf: Optional[CalibratedLinearBlendClassifier] = None
        self.unit_clf: Optional[CalibratedLinearBlendClassifier] = None
        self.subtopic_clf: Optional[CalibratedLinearBlendClassifier] = None
        self.model_version = "direct_classifier_v2"

    def _get_ont(self) -> TaxonomyOntology:
        return get_ontology(self.registry_dir)

    def apply_gold_overrides(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return copy of df with gold & user classification overrides applied."""
        out = df.copy()
        gold_map, user_map = load_overrides_map()
        if not gold_map and not user_map:
            return out
        ont = self._get_ont()
        for idx, row in out.iterrows():
            qid = str(row.get("question_id", "")).strip()
            cyc = str(row.get("exam_cycle", "")).strip()
            qnum = row.get("q_num")
            triple = user_map.get(qid)
            if triple is None and cyc and pd.notna(qnum):
                triple = gold_map.get((cyc, int(qnum)))
            if triple and ont.validate_triple(*triple):
                out.at[idx, "subject_id"] = triple[0]
                out.at[idx, "unit_id"] = triple[1]
                out.at[idx, "subtopic_id"] = triple[2]
        return out

    def fit(self, df: pd.DataFrame, apply_overrides: bool = True) -> "HierarchicalDirectClassifier":
        """Fit FeatureUnion and 3-level classifiers on labeled rows."""
        ont = self._get_ont()
        work = self.apply_gold_overrides(df) if apply_overrides else df.copy()

        texts = [compose_question_text(r) for _, r in work.iterrows()]
        self.feature_union = build_feature_union(self.registry_dir)
        X_all = self.feature_union.fit_transform(texts)

        # Level 1: Subject
        subj_series = work["subject_id"].fillna("").astype(str).str.strip()
        subj_mask = subj_series.isin(ont.all_subjects()).to_numpy()
        self.subject_clf = CalibratedLinearBlendClassifier(seed=self.seed)
        self.subject_clf.fit(X_all[subj_mask], subj_series.to_numpy()[subj_mask])

        # Level 2: Unit
        unit_series = work["unit_id"].fillna("").astype(str).str.strip()
        unit_mask = unit_series.isin(ont.all_units()).to_numpy()
        self.unit_clf = CalibratedLinearBlendClassifier(seed=self.seed)
        self.unit_clf.fit(X_all[unit_mask], unit_series.to_numpy()[unit_mask])

        # Level 3: Subtopic
        sub_series = work["subtopic_id"].fillna("").astype(str).str.strip()
        sub_mask = sub_series.isin(ont.all_subtopics()).to_numpy()
        self.subtopic_clf = CalibratedLinearBlendClassifier(seed=self.seed)
        self.subtopic_clf.fit(X_all[sub_mask], sub_series.to_numpy()[sub_mask])

        return self

    @staticmethod
    def _masked_top_k(
        probs_row: np.ndarray,
        classes: np.ndarray,
        allowed_ids: Sequence[str],
        k: int = 2,
    ) -> List[Tuple[str, float]]:
        allowed_set = set(allowed_ids)
        indices = [i for i, c in enumerate(classes) if c in allowed_set]
        if not indices:
            return []
        sub_probs = probs_row[indices]
        total = float(np.sum(sub_probs))
        if total > 0:
            sub_probs = sub_probs / total
        else:
            sub_probs = np.full(len(indices), 1.0 / len(indices))
        order = np.argsort(-sub_probs)[:k]
        return [(str(classes[indices[j]]), float(sub_probs[j])) for j in order]

    def _predict_row_from_probs(
        self,
        question_id: str,
        stem_text: str,
        options_text: str,
        s_probs: np.ndarray,
        u_probs: np.ndarray,
        st_probs: np.ndarray,
        existing_subject_id: str = "",
        existing_unit_id: str = "",
        existing_subtopic_id: str = "",
    ) -> ClassificationPrediction:
        ont = self._get_ont()
        s_idx = int(np.argmax(s_probs))
        pred_subj = str(self.subject_clf.classes_[s_idx])
        subj_prob = float(s_probs[s_idx])

        valid_units = ont.get_valid_units(pred_subj)
        top_units = self._masked_top_k(u_probs, self.unit_clf.classes_, valid_units, k=2)
        if top_units:
            pred_unit, unit_prob = top_units[0]
            if len(top_units) > 1:
                top2_unit_id, top2_unit_prob = top_units[1]
            else:
                top2_unit_id, top2_unit_prob = "", 0.0
        else:
            pred_unit = valid_units[0]
            unit_prob = 0.0
            top2_unit_id, top2_unit_prob = "", 0.0
        unit_margin = float(unit_prob - top2_unit_prob)

        valid_subs = ont.get_valid_subtopics(pred_unit)
        top_subs = self._masked_top_k(st_probs, self.subtopic_clf.classes_, valid_subs, k=1)
        if top_subs:
            pred_subtopic, subtopic_prob = top_subs[0]
        else:
            pred_subtopic = valid_subs[0]
            subtopic_prob = 0.0

        if not ont.validate_triple(pred_subj, pred_unit, pred_subtopic):
            pred_unit = ont.get_valid_units(pred_subj)[0]
            pred_subtopic = ont.get_valid_subtopics(pred_unit)[0]

        ex_s = (existing_subject_id or "").strip()
        ex_u = (existing_unit_id or "").strip()
        if ex_s and ex_u:
            agrees = (ex_s == pred_subj) and (ex_u == pred_unit)
        elif ex_s:
            agrees = ex_s == pred_subj
        else:
            agrees = None

        conflicts = ont.detect_ontology_conflicts(pred_subj, pred_unit, pred_subtopic, stem_text, options_text)
        flags = ont.extract_ontology_features(stem_text, options_text)

        if (
            unit_prob >= 0.82
            and unit_margin >= 0.25
            and agrees is True
            and len(conflicts) == 0
        ):
            route = "HIGH_CONF_DIRECT"
        elif agrees is False or len(conflicts) > 0:
            route = "DISPUTED_VERIFY"
        else:
            route = "BORDERLINE_VERIFY"

        return ClassificationPrediction(
            question_id=question_id,
            subject_id=pred_subj,
            unit_id=pred_unit,
            subtopic_id=pred_subtopic,
            subject_prob=round(subj_prob, 6),
            unit_prob=round(unit_prob, 6),
            unit_margin=round(unit_margin, 6),
            subtopic_prob=round(subtopic_prob, 6),
            top2_unit_id=top2_unit_id,
            top2_unit_prob=round(top2_unit_prob, 6),
            routing_bucket=route,
            agrees_with_existing=agrees,
            ontology_conflicts=conflicts,
            ontology_flags=flags,
            model_version=self.model_version,
        )

    def predict_with_routing(
        self,
        question_id: str,
        stem_text: str,
        options_text: str = "",
        existing_subject_id: str = "",
        existing_unit_id: str = "",
        existing_subtopic_id: str = "",
    ) -> ClassificationPrediction:
        """Predict validated triple with hierarchical masking and confidence routing."""
        if self.feature_union is None or self.subject_clf is None or self.unit_clf is None or self.subtopic_clf is None:
            raise RuntimeError("HierarchicalDirectClassifier must be fitted or loaded before predicting.")

        full_text = f"{stem_text} {options_text}".strip()
        X = self.feature_union.transform([full_text])
        return self._predict_row_from_probs(
            question_id=question_id,
            stem_text=stem_text,
            options_text=options_text,
            s_probs=self.subject_clf.predict_proba(X)[0],
            u_probs=self.unit_clf.predict_proba(X)[0],
            st_probs=self.subtopic_clf.predict_proba(X)[0],
            existing_subject_id=existing_subject_id,
            existing_unit_id=existing_unit_id,
            existing_subtopic_id=existing_subtopic_id,
        )

    def predict_batch_with_routing(self, df: pd.DataFrame) -> List[ClassificationPrediction]:
        """Run vectorized feature transform + predict_proba and route all rows of df."""
        if self.feature_union is None or self.subject_clf is None or self.unit_clf is None or self.subtopic_clf is None:
            raise RuntimeError("HierarchicalDirectClassifier must be fitted or loaded before predicting.")
        if len(df) == 0:
            return []

        stems: List[str] = []
        opts_list: List[str] = []
        full_texts: List[str] = []
        for _, row in df.iterrows():
            stem = str(row.get("stem_en") or row.get("question_text") or "").strip()
            opts = " ".join(
                str(row.get(c) or "").strip()
                for c in ("option_a", "option_b", "option_c", "option_d", "option_e")
                if str(row.get(c) or "").strip()
            )
            stems.append(stem)
            opts_list.append(opts)
            full_texts.append(f"{stem} {opts}".strip())

        X = self.feature_union.transform(full_texts)
        s_probs_all = self.subject_clf.predict_proba(X)
        u_probs_all = self.unit_clf.predict_proba(X)
        st_probs_all = self.subtopic_clf.predict_proba(X)

        preds: List[ClassificationPrediction] = []
        for i, (_, row) in enumerate(df.iterrows()):
            preds.append(
                self._predict_row_from_probs(
                    question_id=str(row.get("question_id", "")),
                    stem_text=stems[i],
                    options_text=opts_list[i],
                    s_probs=s_probs_all[i],
                    u_probs=u_probs_all[i],
                    st_probs=st_probs_all[i],
                    existing_subject_id=str(row.get("subject_id") or ""),
                    existing_unit_id=str(row.get("unit_id") or ""),
                    existing_subtopic_id=str(row.get("subtopic_id") or ""),
                )
            )
        return preds

    def save(self, path: Optional[Path] = None) -> Path:
        out_path = Path(path) if path else DEFAULT_MODEL_PATH
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "HierarchicalDirectClassifier":
        in_path = Path(path) if path else DEFAULT_MODEL_PATH
        return joblib.load(in_path)


# ---------------------------------------------------------------------------
# 5-Fold Stratified OOF Evaluation
# ---------------------------------------------------------------------------


def evaluate_oof(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    registry_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run deterministic 5-fold Stratified OOF evaluation on unit-labeled rows."""
    ont = get_ontology(registry_dir)
    base = HierarchicalDirectClassifier(seed=seed, registry_dir=registry_dir)
    work = base.apply_gold_overrides(df)
    work = work[work["unit_id"].fillna("").astype(str).isin(ont.all_units())].reset_index(drop=True)

    y_unit = work["unit_id"].astype(str).to_numpy()
    y_subj = work["subject_id"].astype(str).to_numpy()
    counts = Counter(y_unit)

    # Stratify units with >= n_splits samples; distribute rare units deterministically
    fold_ids = np.zeros(len(work), dtype=int)
    frequent_idx = np.array([i for i, u in enumerate(y_unit) if counts[u] >= n_splits])
    rare_idx = np.array([i for i, u in enumerate(y_unit) if counts[u] < n_splits])

    if len(frequent_idx) >= n_splits:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (_, val_pos) in enumerate(skf.split(frequent_idx, y_unit[frequent_idx])):
            fold_ids[frequent_idx[val_pos]] = fold
    for k, idx in enumerate(rare_idx):
        fold_ids[idx] = k % n_splits

    oof_subj_pred: List[str] = [""] * len(work)
    oof_unit_pred: List[str] = [""] * len(work)
    oof_top2_hit: List[bool] = [False] * len(work)

    for fold in range(n_splits):
        train_df = work[fold_ids != fold].reset_index(drop=True)
        val_indices = np.where(fold_ids == fold)[0]
        val_df = work.iloc[val_indices].reset_index(drop=True)
        clf = HierarchicalDirectClassifier(seed=seed, registry_dir=registry_dir)
        clf.fit(train_df, apply_overrides=False)
        preds = clf.predict_batch_with_routing(val_df)
        for idx, pred in zip(val_indices, preds):
            oof_subj_pred[idx] = pred.subject_id
            oof_unit_pred[idx] = pred.unit_id
            oof_top2_hit[idx] = y_unit[idx] in (pred.unit_id, pred.top2_unit_id)

    confusion_counter: Counter[Tuple[str, str]] = Counter()
    for yt, yp in zip(y_unit, oof_unit_pred):
        if yt != yp:
            confusion_counter[(str(yt), str(yp))] += 1

    top10_confusions = [
        {"true_unit": t, "pred_unit": p, "count": c}
        for (t, p), c in confusion_counter.most_common(10)
    ]

    return {
        "n_evaluated": len(work),
        "oof_subject_f1": round(float(f1_score(y_subj, oof_subj_pred, average="macro", zero_division=0)), 4),
        "oof_unit_f1": round(float(f1_score(y_unit, oof_unit_pred, average="macro", zero_division=0)), 4),
        "oof_unit_weighted_f1": round(float(f1_score(y_unit, oof_unit_pred, average="weighted", zero_division=0)), 4),
        "top2_unit_accuracy": round(float(np.mean(oof_top2_hit)) if oof_top2_hit else 0.0, 4),
        "top10_confusion_pairs": top10_confusions,
    }
