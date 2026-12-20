"""
core/classification/taxonomy_classifier.py
Multi-Stage Zero-LLM Subject, Unit & Subtopic Classifier for BPSC Prelims MCQs.
Implements:
  Stage 1: Verified human overrides (data/overrides/verified_labels.csv)
  Stage 2: Deterministic pattern/CA routing + underlying static domain tracking
  Stage 3: Weighted Hierarchical BM25 + Sublinear Word/Char TF-IDF + EntityHit - NegPenalty
  Stage 4: Optional LOEO-CV-gated Calibrated LinearSVC refinement (>=300 labels across >=3 exams)
  Stage 5-6: Orthogonal Bihar tagging, Structural Archetype tagging, Margin audit & Taxonomy Gap report.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from rank_bm25 import BM25Okapi
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.semi_supervised import LabelSpreading
from sklearn.svm import LinearSVC

from core.classification.archetype_detector import compute_qci_score, detect_mcq_archetype
from core.classification.bihar_tagger import BiharContextTagger
from core.classification.ca_detector import CurrentAffairsDetector, write_ca_audit_report
from core.classification.eduteria_tagger import EduTeriaChapterTagger
from core.classification.entity_prior import EntityPriorMatcher
from core.classification.text_cleaner import (
    DOMAIN_STOPWORDS,
    build_weighted_question_text,
    canonicalize_with_aliases,
    extract_devanagari,
    extract_stem_and_options,
    tokenize_bm25,
)
from core.syllabus.registry import CanonicalBPSCRegistry


QUANT_ROUTER_RE = re.compile(
    r"(?:complete the series|find the missing|next term|missing number|missing letter|wrong number in the series|number series|question mark|"
    r"(?:\d+(?:st|nd|rd|th)\s+term\s+of\s+(?:the\s+)?sequence|term\s+of\s+(?:the\s+)?(?:ap|gp|series|sequence)|sequence\s+\d+\s*,)|"
    r"in a certain code|code language|coded as|written as|odd (?:one|pair|man) out|find the odd (?:one|pair)|out of four words.*different|find the different\s*\.?\s*one|"
    r"choose the group of letters.*different|alphabetic(?:al)? order|dictionary order|mirror image|"
    r"is\s+related\s+to\s+.*\s+in\s+the\s+same\s+way|"
    r"\baverage of\b|\bratio of\b|\bin the ratio\b|simple interest|compound interest|\bper annum\b|\bcost price\b|\bselling price\b|"
    r"\bmarked price\b|\bdiscount\b|profit\s*(?:percent|%|of \d+)|\bloss\s*(?:percent|%|of \d+)|loses \d+%|percentage (?:increase|decrease)|"
    r"time and work|days to complete|pipes and cisterns|fills a tank|speed of (?:a|the) train|km/hr|m/sec|"
    r"per dozen|upstream|downstream|present age|sum of the ages|(?:mixture\s+of\s+.*(?:milk|water|alcohol|acid|ratio)|\balligation\b)|\bpartnership\b|"
    r"find the value of|then the value\b.*\bof\s+[a-z]\s+is|solve for\s+[xy]|if x\s*[\+\-\*/=]|\d+\s*[xy]\s*[+\-]\s*\d+\s*[xy]\s*=|then\s+x\s+and\s+y|^\s*[-+]?\s*\d+\s*[x*+\-/]\s*\d+|roots of the equation|\bquadratic\b|"
    r"arithmetic progression|geometric progression|sum of first \d+|\blcm\b|\bhcf\b|remainder when divided|"
    r"area of (?:a|the) (?:circle|triangle|rectangle|square|trapezium|rhombus)|\bperimeter\b|volume of (?:a|the) (?:cylinder|cone|sphere|cube)|"
    r"diagonals of|\bcircumference\b|\blog_?\d|\b(?:sin|cos|tan)\s*\(?[0-9]|"
    r"how many ways|how many words.*can be formed|letters of the word|probability that|\bpermutation\b|\bcombination\b|venn diagram|number of students who|"
    r"point(?:ing)? to a|how is .* related to|blood relation|(?:daughter|son|wife|husband|brother|sister) of my (?:sister|brother|father|mother|uncle|aunt|son|daughter)|"
    r"\b[A-Z]\s+is\s+(?:the\s+)?(?:brother|sister|father|mother|son|daughter|wife|husband)\s+of\s+[A-Z]\b|"
    r"(?:walk(?:s|ed)?|go(?:es)?|mov(?:es|ed)?|travel(?:s|led)?)\s+\d+\s*(?:m|km|met(?:re|er)s?)\b|(?:walk(?:s|ed)?|go(?:es)?|turn(?:s|ed)?)\s+(?:towards\s+)?(?:north|south|east|west|left|right)\b|how far is .* original position|facing (?:north|south|east|west)|hands of a (?:watch|clock)|angle between the hands|"
    r"day of the week|what\s+day\s+is\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)|\bcalendar\b|"
    r"(?:arranged|chairs|persons|students)\s+in\s+a\s+row|counting from the (?:left|right)|sitting around a circular table|logical and meaningful order|\bsyllogism\b|conclusions?\s*(?:logically\s+)?follow|statement and conclusions|ranks? ahead|"
    r"every\s+(?:square|rhombus|parallelogram|rectangle|quadrilateral)|"
    r"from the last|from the beginning|set right at|divisible by|how many numbers|travels towards|\bif\s+\+\s+means)",
    re.I,
)

QUANT_STATIC_GK_VETO_RE = re.compile(
    r"\b(?:blood group|blood pressure|cell division|north pole|south pole|time zone|longitude|latitude|latitudes|saka era|vikram samvat|calendar era|"
    r"focal distance|focal length|plane mirror|concave mirror|convex mirror|electric current|short circuit|speed of light|speed of sound|acceleration due to gravity|"
    r"kosi|mean sea level|reserve bank|commercial banks?|total deposits|nfhs|national family|indian national congress|match list|rivers?|soils?|constitution|"
    r"supreme court|high court|article\s+\d+|amendment|census|gdp|gsdp|fiscal deficit|revenue deficit|population)\b",
    re.I,
)

STATIC_NUMERIC_OPTION_VETO_RE = re.compile(
    r"\b(?:gdp|gsdp|census|budget|economic survey|fiscal deficit|revenue deficit|primary deficit|"
    r"article\s+\d+|constitutional|office of profit|amendment|schedule|atomic number|mass number|valency|wavelength|\bph\b|"
    r"neutrons?|protons?|electrons?|nucleus|nuclide|isotope|"
    r"dandi march|satyagraha|tinkathia|indigo|revolt|movement|"
    r"velocity of light|speed of light|acceleration due to gravity|gravity|literacy|sex ratio|"
    r"population density|latitude|latitudes|longitude|elevation|melting point|boiling point|freezing point|"
    r"kosi|mean sea level|reserve bank|commercial banks?|total deposits|national family|indian national congress|match list|rivers?|soils?|constitution|"
    r"medals?|olympics?|paralympics?|asian games|championship|ministry|family\s+(?:health\s+)?survey|nfhs|survey of india|workforce|"
    r"states?\b|countries\b|districts?\b|payloads?|mission|aditya|chandrayaan|satellites?|"
    r"seats?\b|constituenc|yojana|scheme|departments?|iron begin|pre-monsoon|showers|"
    r"focal distance|focal length|plane mirror|concave mirror|convex mirror|speed of light|speed of sound|electric current|short circuit)\b",
    re.I,
)

NUMERIC_OPT_VALUE_RE = re.compile(
    r"^(?:"
    r"[+\-]?\d+(?:,\d{3})*(?:\.\d+)?"
    r"|[+\-]?\d+(?:\.\d+)?\s*[:/]\s*\d+(?:\.\d+)?"
    r"|[+\-]?\d+(?:\.\d+)?\s*%"
    r"|(?:rs\.?|₹|\$)?\s*\d+(?:,\d{3})*(?:\.\d+)?\s*(?:km/hr|kmph|m/s|m/sec|days?|yrs?|years?|hrs?|hours?|minutes?|mins?|secs?|seconds?|cm(?:\^2|\^3|2|3)?|m(?:\^2|\^3|2|3)?|km|sq\.?\s*(?:cm|m|km|units?)|deg|degree|degrees|rupees|litres?|kg|units?)?"
    r"|\(?\s*\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?){1,3}\s*\)?"
    r"|[+\-]?\d*\s*[xy]\s*(?:[+\-*/]\s*\d+|[+\-*/=]\s*[+\-]?\d*\s*[xy]?)+"
    r")$",
    re.I,
)

FOUR_DIGIT_YEAR_RE = re.compile(r"^(?:1[0-9]{3}|20[0-3][0-9])$")


def is_numeric_option_set(oa: str, ob: str, oc: str, od: str, full_text: str) -> bool:
    """Option-structure quant signal: >=3 of 4 options numeric/quant unless static Economics/Census/Science veto fires."""
    if STATIC_NUMERIC_OPTION_VETO_RE.search(full_text):
        return False
    opts = []
    for raw in [oa, ob, oc, od]:
        s = re.sub(r"^\([A-Ea-e]\)\s*", "", str(raw or "").strip())
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            opts.append(s)
    if len(opts) < 3:
        return False
    # Exclude History/Polity/Census pure 4-digit year sets unless quant/interest/calendar context
    year_count = sum(1 for o in opts if FOUR_DIGIT_YEAR_RE.match(o))
    if year_count >= 3 and not re.search(r"\b(?:series|interest|age|calendar|leap|day|sum|ratio|percent|profit)\b", full_text, re.I):
        return False
    num_hits = sum(1 for o in opts if NUMERIC_OPT_VALUE_RE.match(o))
    return num_hits >= 3


class _TemporalFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts deterministic numeric CA/temporal + numeric-option indicator columns for Stage 4 FeatureUnion."""

    def fit(self, X: Any, y: Any = None) -> "_TemporalFeatureExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        feats = np.zeros((len(X), 4), dtype=float)
        feats[:, 0] = X["is_current_affairs"].astype(float).values
        feats[:, 1] = X["signal_recent_year"].astype(float).values
        feats[:, 2] = (X["temporality_class"] == "BUDGET_SURVEY_DATA").astype(float).values
        if "is_numeric_option_set" in X.columns:
            feats[:, 3] = X["is_numeric_option_set"].astype(float).values
        return feats


class _TextColumnSelector(BaseEstimator, TransformerMixin):
    def __init__(self, col: str = "weighted_norm"):
        self.col = col

    def fit(self, X: Any, y: Any = None) -> "_TextColumnSelector":
        return self

    def transform(self, X: pd.DataFrame) -> List[str]:
        return X[self.col].fillna("").astype(str).tolist()


class ZeroLLMTaxonomyClassifier:
    """100% deterministic zero-LLM classifier assigning every MCQ to exactly one (subject_id, unit_id, subtopic_id)."""

    def __init__(
        self,
        registry: CanonicalBPSCRegistry,
        config: Optional[Dict[str, Any]] = None,
        overrides_path: Optional[Path] = None,
    ):
        self.registry = registry
        self.config = config or {}
        cls_cfg = self.config.get("classification", {})
        self.stem_weight = float(cls_cfg.get("stem_weight", 1.0))
        self.options_weight = float(cls_cfg.get("options_weight", 0.35))
        self.w_bm25 = float(cls_cfg.get("bm25_weight", 0.35))
        self.w_tfidf = float(cls_cfg.get("tfidf_weight", 0.40))
        self.w_ent = float(cls_cfg.get("entity_hit_weight", 0.25))
        self.w_neg = float(cls_cfg.get("negative_keyword_penalty", 0.40))
        self.diff_stem_w = float(cls_cfg.get("diff_stem_weight", 0.70))
        self.diff_opt_w = float(cls_cfg.get("diff_opt_weight", 0.20))
        self.diff_kw_w = float(cls_cfg.get("diff_kw_weight", 0.10))
        self.bilingual_hi_beta = float(cls_cfg.get("bilingual_hi_beta", 0.25))
        self.bilingual_min_chars = int(cls_cfg.get("bilingual_min_devanagari_chars", 10))
        self.entity_prior_boost = float(cls_cfg.get("entity_prior_boost", 0.22))
        self.abstention_margin = float(cls_cfg.get("abstention_margin_threshold", 0.08))
        self.soft_margin_temp = float(cls_cfg.get("soft_margin_temperature", 0.08))
        self.label_prop_min_labeled = int(cls_cfg.get("label_prop_min_labeled", 50))
        self.label_prop_alpha = float(cls_cfg.get("label_prop_alpha", 0.20))
        self.loeo_min_labeled = int(cls_cfg.get("loeo_min_labeled", 250))
        self.loeo_min_exams = int(cls_cfg.get("loeo_min_exams", 3))
        self.w_booklet = float(cls_cfg.get("booklet_weight", 0.0))
        self.w_svc = float(cls_cfg.get("svc_weight", 0.25))
        self.use_rrf = bool(cls_cfg.get("use_rrf", True))
        self.rrf_k = float(cls_cfg.get("rrf_k", 10.0))

        self.aliases = self.registry.get_aliases()
        self.ca_detector = CurrentAffairsDetector(self.registry.ca_lexicons)
        self.bihar_tagger = BiharContextTagger(self.registry.bihar_gazetteer)
        self.eduteria_tagger = EduTeriaChapterTagger(self.registry)

        root = Path(__file__).resolve().parent.parent.parent
        self.entity_prior = EntityPriorMatcher(root / "data" / "overrides" / "entity_subtopic_priors.yaml")
        self.hindi_lex_path = root / "data" / "overrides" / "hindi_domain_lexicon.yaml"

        booklet_idx_path = root / "data" / "processed" / "booklet_index.parquet"
        self.booklet_scorer = None
        if self.w_booklet > 0 and booklet_idx_path.exists():
            from core.booklets.booklet_indexer import BookletScorer
            self.booklet_scorer = BookletScorer(booklet_idx_path, self.registry)

        self.pre66_svc = None
        self.pre66_vec = None
        self.pre66_svc_train_cycles: List[str] = []
        eduteria_pq_path = root / "data" / "processed" / "eduteria_pyq_reference.parquet"
        if self.w_svc > 0 and eduteria_pq_path.exists():
            self._build_pre66_eduteria_svc(eduteria_pq_path)

        if overrides_path is None:
            overrides_path = root / "data" / "overrides" / "verified_labels.csv"
        self.overrides_path = Path(overrides_path)
        self.overrides_map = self._load_overrides()

        self._build_unit_and_subtopic_indices()

    def _build_pre66_eduteria_svc(self, eduteria_pq_path: Path) -> None:
        """
        WP24.5: Trains Calibrated LinearSVC strictly on pre-66th EduTeria questions
        (47th-65th + CDPO) excluding CURRENT_AFFAIRS/MENTAL_ABILITY/MIXED.
        Zero 66th-71st leakage.
        """
        df_edu = pd.read_parquet(eduteria_pq_path)
        pre66 = df_edu[
            df_edu["is_pre_66th"].astype(bool)
            & (~df_edu["canonical_subject_hint"].isin(["CURRENT_AFFAIRS", "MENTAL_ABILITY", "MIXED"]))
        ].copy()
        if len(pre66) < 40:
            return
        self.pre66_svc_train_cycles = sorted(pre66["cycle_label"].astype(str).unique().tolist())
        texts = (
            pre66["stem_en"].fillna("").astype(str)
            + " "
            + pre66["option_a"].fillna("").astype(str)
            + " "
            + pre66["option_b"].fillna("").astype(str)
        ).tolist()
        y = pre66["canonical_subject_hint"].astype(str).tolist()
        self.pre66_vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=20000, stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=20000)),
        ])
        X = self.pre66_vec.fit_transform(texts)
        svc = CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=42, max_iter=3000),
            cv=3,
            method="sigmoid",
        )
        svc.fit(X, y)
        self.pre66_svc = svc

    def _score_pre66_svc_units(self, query_text: str, allowed_unit_mask: np.ndarray) -> np.ndarray:
        n_u = len(self.unit_ids)
        if self.pre66_svc is None or self.pre66_vec is None or not query_text.strip():
            return np.zeros(n_u, dtype=float)
        X_q = self.pre66_vec.transform([query_text])
        probs = self.pre66_svc.predict_proba(X_q)[0]
        subj_prob = {str(c): float(p) for c, p in zip(self.pre66_svc.classes_, probs)}
        out = np.zeros(n_u, dtype=float)
        for idx, u in enumerate(self.units):
            if not allowed_unit_mask[idx]:
                continue
            sid = u["subject_id"]
            if sid in {"CURRENT_AFFAIRS", "MENTAL_ABILITY"}:
                continue
            out[idx] = subj_prob.get(sid, 0.0)
        return out

    def _load_overrides(self) -> Dict[Tuple[str, int], Dict[str, str]]:
        if not self.overrides_path.exists():
            return {}
        df = pd.read_csv(self.overrides_path, dtype=str).fillna("")
        out: Dict[Tuple[str, int], Dict[str, str]] = {}
        for _, r in df.iterrows():
            cyc = str(r.get("exam_cycle", "")).strip()
            qn_raw = str(r.get("q_num", "")).strip()
            sid = str(r.get("verified_subject_id") or r.get("subject_id") or "").strip()
            uid = str(r.get("verified_unit_id") or r.get("unit_id") or "").strip()
            stid = str(r.get("verified_subtopic_id") or r.get("subtopic_id") or "").strip()
            if cyc and qn_raw.isdigit() and sid and uid:
                self.registry.validate_classification_ids(sid, uid, stid or None)
                out[(cyc, int(qn_raw))] = {
                    "subject_id": sid,
                    "unit_id": uid,
                    "subtopic_id": stid,
                }
        return out

    def _unit_profile_doc(self, u: Dict[str, Any]) -> str:
        kw_pos = str(u.get("keywords_positive", "")).replace(";", " ")
        ents = str(u.get("canonical_entities", "")).replace(";", " ")
        raw = f"{u.get('unit_name', '')} {u.get('description', '')} {kw_pos} {kw_pos} {ents} {ents}"
        return canonicalize_with_aliases(raw, self.aliases)

    def _subtopic_profile_doc(self, st: Dict[str, Any]) -> str:
        kw_pos = str(st.get("keywords_positive", "")).replace(";", " ")
        ents = str(st.get("canonical_entities", "")).replace(";", " ")
        raw = f"{st.get('subtopic_name', '')} {kw_pos} {kw_pos} {ents} {ents}"
        return canonicalize_with_aliases(raw, self.aliases)

    def _build_unit_and_subtopic_indices(self) -> None:
        self.units = self.registry.get_units(include_ca=True)
        self.unit_ids = [u["unit_id"] for u in self.units]
        self.unit_by_id = {u["unit_id"]: u for u in self.units}
        self.ca_subject_ids = set(self.registry.get_ca_subject_ids())

        profile_docs = [self._unit_profile_doc(u) for u in self.units]
        tokenized = [tokenize_bm25(d) or ["empty"] for d in profile_docs]
        self.bm25_units = BM25Okapi(tokenized)

        sw_list = sorted(DOMAIN_STOPWORDS)
        self.word_vec = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=1, stop_words=sw_list)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        self.unit_word_mat = self.word_vec.fit_transform(profile_docs)
        self.unit_char_mat = self.char_vec.fit_transform(profile_docs)

        # Precompute normalized positive/negative terms per unit
        self.unit_pos_terms: Dict[str, List[str]] = {}
        self.unit_neg_terms: Dict[str, List[str]] = {}
        self.unit_entities: Dict[str, List[str]] = {}
        for u in self.units:
            uid = u["unit_id"]
            self.unit_pos_terms[uid] = [
                canonicalize_with_aliases(x, self.aliases)
                for x in str(u.get("keywords_positive", "")).split(";")
                if x.strip()
            ]
            self.unit_neg_terms[uid] = [
                canonicalize_with_aliases(x, self.aliases)
                for x in str(u.get("keywords_negative", "")).split(";")
                if x.strip()
            ]
            self.unit_entities[uid] = [
                canonicalize_with_aliases(x, self.aliases)
                for x in str(u.get("canonical_entities", "")).split(";")
                if x.strip()
            ]

        self.subtopics = self.registry.get_subtopics()
        self.subtopics_by_unit: Dict[str, List[Dict[str, Any]]] = {}
        for st in self.subtopics:
            self.subtopics_by_unit.setdefault(st["unit_id"], []).append(st)

        # Compact subtopic TF-IDF index so granular split units preserve crisp cosine similarity
        st_docs = [self._subtopic_profile_doc(st) for st in self.subtopics]
        self.subtopic_word_mat = self.word_vec.transform(st_docs) if st_docs else None
        self.subtopic_char_mat = self.char_vec.transform(st_docs) if st_docs else None
        self.subtopic_unit_indices: Dict[str, List[int]] = {}
        unit_idx_map = {uid: i for i, uid in enumerate(self.unit_ids)}
        for si, st in enumerate(self.subtopics):
            uid = st["unit_id"]
            if uid in unit_idx_map:
                self.subtopic_unit_indices.setdefault(uid, []).append(si)

        # Dynamically pool positive keywords across all MENTAL_ABILITY units (zero hardcoded unit IDs)
        self.quant_pos_terms: List[str] = []
        for u in self.units:
            if u["subject_id"] == "MENTAL_ABILITY":
                self.quant_pos_terms.extend(self.unit_pos_terms[u["unit_id"]])

        # WP14: Bilingual Devanagari char_wb TF-IDF + Lexicon index
        self.hindi_terms_by_unit: Dict[str, List[str]] = {uid: [] for uid in self.unit_ids}
        if getattr(self, "hindi_lex_path", None) and self.hindi_lex_path.exists():
            with open(self.hindi_lex_path, "r", encoding="utf-8") as f:
                hdata = yaml.safe_load(f) or {}
            for row in hdata.get("entries", []):
                uid = str(row.get("unit_id", "")).strip()
                term = str(row.get("term", "")).strip()
                if uid in self.hindi_terms_by_unit and term:
                    self.hindi_terms_by_unit[uid].append(term)
        hi_docs = [" ".join(self.hindi_terms_by_unit[uid]) or uid for uid in self.unit_ids]
        self.hi_char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        self.hi_unit_mat = self.hi_char_vec.fit_transform(hi_docs)

    @staticmethod
    def _term_hits(text_low: str, terms: List[str]) -> int:
        cnt = 0
        for t in terms:
            if t and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text_low):
                cnt += 1
        return cnt

    def _sim_for_text(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros(len(self.units), dtype=float)
        qw = self.word_vec.transform([text])
        qc = self.char_vec.transform([text])
        cos_w = (qw @ self.unit_word_mat.T).toarray().ravel()
        cos_c = (qc @ self.unit_char_mat.T).toarray().ravel()
        cos_sim = 0.70 * cos_w + 0.30 * cos_c
        if self.subtopic_word_mat is not None and self.subtopic_char_mat is not None:
            st_cw = (qw @ self.subtopic_word_mat.T).toarray().ravel()
            st_cc = (qc @ self.subtopic_char_mat.T).toarray().ravel()
            st_cos = 0.70 * st_cw + 0.30 * st_cc
            for idx, uid in enumerate(self.unit_ids):
                st_idxs = self.subtopic_unit_indices.get(uid)
                if st_idxs:
                    best_st = float(np.max(st_cos[st_idxs]))
                    if best_st > cos_sim[idx]:
                        cos_sim[idx] = best_st
        return cos_sim

    def _score_hindi_channel(self, raw_hi: str) -> np.ndarray:
        if not raw_hi:
            return np.zeros(len(self.units), dtype=float)
        q_hi = self.hi_char_vec.transform([raw_hi])
        cos_hi = (q_hi @ self.hi_unit_mat.T).toarray().ravel()
        lex_hits = np.zeros(len(self.units), dtype=float)
        for idx, uid in enumerate(self.unit_ids):
            terms = self.hindi_terms_by_unit.get(uid, [])
            if terms:
                hits = sum(1 for t in terms if t in raw_hi)
                lex_hits[idx] = min(1.0, 0.35 * hits)
        return np.clip(0.55 * cos_hi + 0.45 * lex_hits, 0.0, 1.0)

    def _score_units_stage3(
        self,
        weighted_text: str,
        full_text: str,
        allowed_unit_mask: np.ndarray,
        stem_clean: Optional[str] = None,
        opt_clean: Optional[str] = None,
        raw_hi: str = "",
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        q_tokens = tokenize_bm25(weighted_text)
        bm25_raw = np.array(self.bm25_units.get_scores(q_tokens), dtype=float)
        masked_bm25 = np.where(allowed_unit_mask, bm25_raw, 0.0)
        max_b = float(np.max(masked_bm25)) if np.max(masked_bm25) > 0 else 1.0
        bm25_norm = masked_bm25 / max_b

        if stem_clean is not None:
            sim_stem = self._sim_for_text(stem_clean)
            sim_opt = self._sim_for_text(opt_clean or "")
            cos_sim = self.diff_stem_w * sim_stem + self.diff_opt_w * sim_opt
        else:
            cos_sim = self._sim_for_text(weighted_text)
        masked_cos = np.where(allowed_unit_mask, cos_sim, 0.0)
        max_c = float(np.max(masked_cos)) if np.max(masked_cos) > 0 else 1.0
        cos_rel = masked_cos / max_c

        ent_scores = np.zeros(len(self.units), dtype=float)
        neg_penalties = np.zeros(len(self.units), dtype=float)
        for idx, uid in enumerate(self.unit_ids):
            pos_hits = self._term_hits(full_text, self.unit_pos_terms[uid])
            ent_hits = self._term_hits(full_text, self.unit_entities[uid])
            neg_hits = self._term_hits(full_text, self.unit_neg_terms[uid])
            ent_scores[idx] = min(1.0, (0.25 * pos_hits + 0.45 * ent_hits))
            neg_penalties[idx] = min(1.0, 0.50 * neg_hits)

        ep_scores = self.entity_prior.score_units(full_text, self.unit_ids, max_boost=self.entity_prior_boost)

        bk_scores = np.zeros(len(self.units), dtype=float)
        if self.booklet_scorer is not None and self.booklet_scorer.ready and self.w_booklet > 0:
            bk_scores = self.booklet_scorer.score_units(weighted_text, allowed_unit_mask=allowed_unit_mask)

        svc_scores = np.zeros(len(self.units), dtype=float)
        if self.pre66_svc is not None and self.w_svc > 0:
            svc_scores = self._score_pre66_svc_units(full_text, allowed_unit_mask)

        ent_total = ent_scores + ep_scores
        lexical_base = self.w_bm25 * bm25_norm + self.w_tfidf * cos_rel + (self.w_ent + self.diff_kw_w) * ent_scores + ep_scores
        lex_masked = np.where(allowed_unit_mask, lexical_base, -1e9)
        lex_sorted = np.sort(lex_masked[allowed_unit_mask]) if np.any(allowed_unit_mask) else np.array([0.0])
        lex_margin = float(lex_sorted[-1] - lex_sorted[-2]) if len(lex_sorted) >= 2 else 1.0
        # Adaptive booklet tie-break boost when lexical margin < 0.15
        eff_w_booklet = self.w_booklet * (1.5 if lex_margin < 0.15 else 1.0)

        if self.use_rrf:
            k_rrf = self.rrf_k

            def _rrf_term(scores_arr: np.ndarray, weight: float) -> np.ndarray:
                if weight <= 0 or np.max(np.where(allowed_unit_mask, scores_arr, 0.0)) <= 0:
                    return np.zeros(len(self.units), dtype=float)
                valid_idxs = np.where(allowed_unit_mask)[0]
                order = valid_idxs[np.argsort(-scores_arr[valid_idxs])]
                out_r = np.zeros(len(self.units), dtype=float)
                for rank_0, ui in enumerate(order):
                    if scores_arr[ui] > 0:
                        out_r[ui] = weight / (k_rrf + rank_0 + 1.0)
                return out_r

            rrf_sum = (
                _rrf_term(bm25_norm, self.w_bm25)
                + _rrf_term(cos_rel, self.w_tfidf)
                + _rrf_term(ent_total, self.w_ent + self.diff_kw_w)
                + _rrf_term(bk_scores, eff_w_booklet)
                + _rrf_term(svc_scores, self.w_svc)
            )
            max_rrf = float(np.max(rrf_sum)) if np.max(rrf_sum) > 0 else 1.0
            rrf_norm = rrf_sum / max_rrf
            # Blend RRF rank consensus (0.55) with calibrated linear magnitude (0.45) minus negative penalties
            lin_raw = lexical_base + eff_w_booklet * bk_scores + self.w_svc * svc_scores
            max_lin = float(np.max(np.where(allowed_unit_mask, lin_raw, 0.0))) or 1.0
            score_en = (0.55 * rrf_norm + 0.45 * (lin_raw / max_lin)) - self.w_neg * neg_penalties
        else:
            score_en = lexical_base + eff_w_booklet * bk_scores + self.w_svc * svc_scores - self.w_neg * neg_penalties

        hi_chars = len(re.findall(r"[\u0900-\u097F]", str(raw_hi or "")))
        if hi_chars >= self.bilingual_min_chars and self.bilingual_hi_beta > 0:
            score_hi = self._score_hindi_channel(raw_hi)
            total = (1.0 - self.bilingual_hi_beta) * score_en + self.bilingual_hi_beta * score_hi
        else:
            total = score_en

        total = np.where(allowed_unit_mask, total, -1e9)
        return total, {"max_bm25": max_b, "max_cos": float(np.max(masked_cos))}

    def _score_subtopics(self, unit_id: str, weighted_text: str, full_text: str) -> List[Tuple[str, float]]:
        cands = self.subtopics_by_unit.get(unit_id, [])
        if not cands:
            return []
        if len(cands) == 1:
            return [(cands[0]["subtopic_id"], 1.0)]
        q_toks = set(tokenize_bm25(weighted_text))
        st_idxs = self.subtopic_unit_indices.get(unit_id, [])
        st_cos_map: Dict[str, float] = {}
        if st_idxs and self.subtopic_word_mat is not None and self.subtopic_char_mat is not None:
            qw = self.word_vec.transform([weighted_text])
            qc = self.char_vec.transform([weighted_text])
            cw = (qw @ self.subtopic_word_mat[st_idxs].T).toarray().ravel()
            cc = (qc @ self.subtopic_char_mat[st_idxs].T).toarray().ravel()
            for local_i, global_si in enumerate(st_idxs):
                st_cos_map[self.subtopics[global_si]["subtopic_id"]] = float(0.70 * cw[local_i] + 0.30 * cc[local_i])
        ep_st = self.entity_prior.score_subtopics(full_text, [c["subtopic_id"] for c in cands], max_boost=self.entity_prior_boost)
        scored: List[Tuple[str, float]] = []
        for idx, st in enumerate(cands):
            kws = [canonicalize_with_aliases(x, self.aliases) for x in str(st.get("keywords_positive", "")).split(";") if x.strip()]
            ents = [canonicalize_with_aliases(x, self.aliases) for x in str(st.get("canonical_entities", "")).split(";") if x.strip()]
            kh = self._term_hits(full_text, kws)
            eh = self._term_hits(full_text, ents)
            name_toks = set(tokenize_bm25(st["subtopic_name"]))
            overlap = len(q_toks & name_toks) / max(1, len(name_toks))
            cos_st = st_cos_map.get(st["subtopic_id"], 0.0)
            sc = 0.35 * kh + 0.50 * eh + 0.25 * overlap + 1.50 * cos_st + float(ep_st[idx])
            scored.append((st["subtopic_id"], float(sc)))
        scored.sort(key=lambda x: -x[1])
        return scored

    def _pick_subtopic(self, unit_id: str, weighted_text: str, full_text: str) -> str:
        scored = self._score_subtopics(unit_id, weighted_text, full_text)
        # A confident unit does not establish a leaf. In particular do not
        # assign the first registry entry on zero evidence or a tie.
        if not scored or scored[0][1] <= 0:
            return ""
        if len(scored) > 1 and scored[0][1]-scored[1][1] <= self.abstention_margin:
            return ""
        return scored[0][0]

    def _compute_top3_subtopic_probs(
        self,
        unit_id: str,
        chosen_stid: str,
        weighted_text: str,
        full_text: str,
        margin: float,
        is_verified: bool,
    ) -> Dict[str, float]:
        if not chosen_stid:
            return {}
        if is_verified:
            return {chosen_stid: 1.0}
        scored = self._score_subtopics(unit_id, weighted_text, full_text)[:3]
        if len(scored) <= 1:
            return {chosen_stid: 1.0}
        vals = np.array([s for _, s in scored], dtype=float)
        temp = max(1e-3, self.soft_margin_temp)
        scaled = (vals - np.max(vals)) / temp
        exps = np.exp(np.clip(scaled, -30.0, 0.0))
        probs = exps / np.sum(exps)
        return {stid: round(float(p), 6) for (stid, _), p in zip(scored, probs)}

    def _maybe_run_label_propagation(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """WP14: Low-N (>=50 verified) cosine-kernel LabelSpreading over TruncatedSVD embeddings with LOEO gate."""
        active_mask = ~df["is_deleted"].astype(bool)
        act_idx = df.index[active_mask].to_numpy()
        texts = df.loc[act_idx, "weighted_norm"].fillna("").astype(str).tolist()
        if len(texts) < 20:
            return df, {"enabled": False, "reason": "Too few active rows for label propagation"}

        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=4000)
        X_tfidf = vec.fit_transform(texts)
        n_comp = max(2, min(64, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        X_emb = svd.fit_transform(X_tfidf)

        is_ver = (df.loc[act_idx, "classification_source"] == "VERIFIED_OVERRIDE").to_numpy()
        ver_units = df.loc[act_idx, "unit_id"].to_numpy()
        uniq_classes = sorted(set(ver_units[is_ver]))
        if len(uniq_classes) < 2:
            return df, {"enabled": False, "reason": "Fewer than 2 verified classes"}
        cls_to_id = {c: i for i, c in enumerate(uniq_classes)}

        def _cos_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
            return np.clip(cosine_similarity(A, B), 0.0, 1.0)

        # LOEO-CV gate on verified subset
        exams = df.loc[act_idx, "exam_cycle"].to_numpy()
        ver_positions = np.where(is_ver)[0]
        s3_preds, lp_preds, y_true = [], [], []
        for ex in np.unique(exams[ver_positions]):
            test_mask_v = is_ver & (exams == ex)
            train_mask_v = is_ver & (exams != ex)
            if not np.any(test_mask_v) or not np.any(train_mask_v):
                continue
            y_fold = np.full(len(act_idx), -1, dtype=int)
            for pos in np.where(train_mask_v)[0]:
                y_fold[pos] = cls_to_id[ver_units[pos]]
            lp = LabelSpreading(kernel=_cos_kernel, alpha=self.label_prop_alpha, max_iter=30)
            lp.fit(X_emb, y_fold)
            pred_ids = lp.predict(X_emb[test_mask_v])
            for pos, pid in zip(np.where(test_mask_v)[0], pred_ids):
                y_true.append(ver_units[pos])
                s3_preds.append(df.loc[act_idx[pos], "stage3_unit_id"])
                lp_preds.append(uniq_classes[int(pid)])

        if not y_true:
            return df, {"enabled": False, "reason": "No valid LOEO folds for label propagation"}
        f1_s3 = float(f1_score(y_true, s3_preds, average="macro", zero_division=0))
        f1_lp = float(f1_score(y_true, lp_preds, average="macro", zero_division=0))
        if f1_lp <= f1_s3:
            return df, {"enabled": False, "reason": f"LabelSpreading LOEO macro-F1 {f1_lp:.4f} <= Stage3 {f1_s3:.4f}"}

        y_full = np.full(len(act_idx), -1, dtype=int)
        for pos in ver_positions:
            y_full[pos] = cls_to_id[ver_units[pos]]
        lp_full = LabelSpreading(kernel=_cos_kernel, alpha=self.label_prop_alpha, max_iter=30)
        lp_full.fit(X_emb, y_full)
        probs = lp_full.label_distributions_
        out_df = df.copy()
        updated = 0
        for i, idx in enumerate(act_idx):
            if not is_ver[i] and out_df.at[idx, "classification_source"] == "STAGE3_BM25_TFIDF":
                best_j = int(np.argmax(probs[i]))
                if float(probs[i, best_j]) >= 0.60:
                    new_uid = uniq_classes[best_j]
                    out_df.at[idx, "unit_id"] = new_uid
                    out_df.at[idx, "subject_id"] = self.unit_by_id[new_uid]["subject_id"]
                    out_df.at[idx, "classification_source"] = "WP14_LABEL_PROP"
                    updated += 1
        return out_df, {"enabled": True, "loeo_f1_s3": f1_s3, "loeo_f1_lp": f1_lp, "updated_rows": updated}

    def _maybe_run_stage4_loeo(self, df: pd.DataFrame, outputs_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Stage 4: Optional offline supervised refinement gated strictly on >=300 labeled items
        across >=3 exams and strict Leave-One-Exam-Out (LOEO-CV) Macro-F1 improvement.
        """
        if not self.overrides_map:
            return df, {"enabled": False, "reason": "No human-verified overrides file present"}

        labeled_mask = df["classification_source"] == "VERIFIED_OVERRIDE"
        labeled_df = df[labeled_mask].copy()
        n_labeled = len(labeled_df)
        n_exams = labeled_df["exam_cycle"].nunique()
        if n_labeled < self.loeo_min_labeled or n_exams < self.loeo_min_exams:
            if n_labeled >= self.label_prop_min_labeled and n_exams >= 2:
                return self._maybe_run_label_propagation(df)
            return df, {
                "enabled": False,
                "reason": f"Insufficient verified labels ({n_labeled}/{self.loeo_min_labeled} across {n_exams}/{self.loeo_min_exams} exams)",
            }

        # Strict LOEO-CV comparing Stage 3 vs Stage 4 calibrated LinearSVC
        y_all = labeled_df["unit_id"].values
        exams = labeled_df["exam_cycle"].values
        stage3_preds = labeled_df["stage3_unit_id"].values
        stage3_f1 = float(f1_score(y_all, stage3_preds, average="macro", zero_division=0))

        pipe = Pipeline([
            (
                "features",
                FeatureUnion([
                    ("word_tfidf", Pipeline([("sel", _TextColumnSelector("weighted_norm")), ("vec", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2))])),
                    ("char_tfidf", Pipeline([("sel", _TextColumnSelector("weighted_norm")), ("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2))])),
                    ("temporal", _TemporalFeatureExtractor()),
                ]),
            ),
            ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3, method="sigmoid")),
        ])

        loeo_preds = np.empty(n_labeled, dtype=object)
        unique_exams = np.unique(exams)
        for held_out in unique_exams:
            tr_idx = exams != held_out
            te_idx = exams == held_out
            if len(np.unique(y_all[tr_idx])) < 2:
                loeo_preds[te_idx] = stage3_preds[te_idx]
                continue
            pipe.fit(labeled_df.iloc[tr_idx], y_all[tr_idx])
            loeo_preds[te_idx] = pipe.predict(labeled_df.iloc[te_idx])

        stage4_f1 = float(f1_score(y_all, loeo_preds, average="macro", zero_division=0))
        improved = stage4_f1 > stage3_f1

        audit_lines = [
            "# Classification Audit (Stage 4 LOEO-CV)",
            "",
            f"- **Verified Labeled Items:** {n_labeled} across {n_exams} exams",
            f"- **Stage 3 LOEO Macro-F1:** {stage3_f1:.4f}",
            f"- **Stage 4 LOEO Macro-F1:** {stage4_f1:.4f}",
            f"- **Stage 4 Blended:** {improved}",
            "",
            "## Per-Class Classification Report (LOEO-CV)",
            "```text",
            classification_report(y_all, loeo_preds, zero_division=0),
            "```",
        ]
        outputs_dir.mkdir(parents=True, exist_ok=True)
        (outputs_dir / "classification_audit.md").write_text("\n".join(audit_lines), encoding="utf-8")

        if not improved:
            return df, {"enabled": False, "stage3_loeo_f1": stage3_f1, "stage4_loeo_f1": stage4_f1, "reason": "No LOEO Macro-F1 gain"}

        pipe.fit(labeled_df, y_all)
        classes = list(pipe.classes_)
        probs = pipe.predict_proba(df)
        best_idx = np.argmax(probs, axis=1)
        for i in range(len(df)):
            if df.iloc[i]["classification_source"] == "VERIFIED_OVERRIDE" or df.iloc[i]["is_deleted"]:
                continue
            p_conf = float(probs[i, best_idx[i]])
            if p_conf >= 0.55:
                chosen_u = str(classes[best_idx[i]])
                df.at[df.index[i], "unit_id"] = chosen_u
                df.at[df.index[i], "subject_id"] = self.unit_by_id[chosen_u]["subject_id"]
                df.at[df.index[i], "classification_source"] = "STAGE4_LOEO_CALIBRATED"
                df.at[df.index[i], "confidence_score"] = round(p_conf, 4)

        return df, {"enabled": True, "stage3_loeo_f1": stage3_f1, "stage4_loeo_f1": stage4_f1}

    def _write_taxonomy_gap_audit(self, df: pd.DataFrame, outputs_dir: Path, alert_pct: float = 0.03) -> Dict[str, Any]:
        active = df[~df["is_deleted"].astype(bool)].copy()
        low_sim = active[active["max_cos_sim"] < 0.06]
        residual_rate = len(low_sim) / max(1, len(active))
        subj_residuals = {}
        for sid, grp in active.groupby("subject_id"):
            r = float((grp["max_cos_sim"] < 0.06).mean())
            subj_residuals[str(sid)] = round(r, 4)

        lines = [
            "# ExamForge Taxonomy-Gap Audit Report",
            "",
            f"- **Overall Low-Similarity Residual Rate (`cos_sim < 0.06`):** {residual_rate*100:.2f}% ({len(low_sim)}/{len(active)})",
            f"- **Alert Threshold:** {alert_pct*100:.1f}%",
            "",
            "## Per-Subject Low-Similarity Rate",
            "| Subject ID | Active Qs | Residual Rate (%) | Flagged |",
            "|---|---:|---:|---|",
        ]
        for sid, grp in active.groupby("subject_id"):
            rr = subj_residuals[str(sid)]
            flag = "ALERT (>3%)" if rr > alert_pct else "OK"
            lines.append(f"| `{sid}` | {len(grp)} | {rr*100:.2f}% | {flag} |")

        if not low_sim.empty:
            vec = TfidfVectorizer(ngram_range=(1, 3), stop_words="english", max_features=25)
            try:
                mat = vec.fit_transform(low_sim["stem_norm"].fillna("").tolist())
                scores = np.asarray(mat.sum(axis=0)).ravel()
                terms = vec.get_feature_names_out()
                top_idx = np.argsort(-scores)[:20]
                lines.extend(["", "## Candidate New Concepts / Keywords from Residual Cluster", ""])
                for ti in top_idx:
                    lines.append(f"- `{terms[ti]}` (score={scores[ti]:.2f})")
            except Exception:
                pass

        outputs_dir.mkdir(parents=True, exist_ok=True)
        (outputs_dir / "taxonomy_gap_report.md").write_text("\n".join(lines), encoding="utf-8")
        return {"overall_residual_rate": round(residual_rate, 4), "by_subject": subj_residuals}

    def classify_dataframe(self, raw_df: pd.DataFrame, outputs_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        if outputs_dir is None:
            outputs_dir = Path(__file__).resolve().parent.parent.parent / "outputs"
        outputs_dir = Path(outputs_dir)

        ca_mask_all = np.array([self.unit_by_id[u]["subject_id"] in self.ca_subject_ids for u in self.unit_ids], dtype=bool)
        quant_mask_all = np.array([self.unit_by_id[u]["subject_id"] == "MENTAL_ABILITY" for u in self.unit_ids], dtype=bool)
        bhr_mask_all = np.array([self.unit_by_id[u]["subject_id"] == "BIHAR_SPECIAL" or u.startswith("BHR_") for u in self.unit_ids], dtype=bool)
        static_mask_all = (~ca_mask_all) & (~quant_mask_all)

        records: List[Dict[str, Any]] = []
        for _, row in raw_df.iterrows():
            cycle = str(row["exam_cycle"])
            edate = str(row["exam_date"])
            qn = int(row["q_num"])
            qtext = str(row.get("question_text") or "")
            oa = str(row.get("option_a") or "")
            ob = str(row.get("option_b") or "")
            oc = str(row.get("option_c") or "")
            od = str(row.get("option_d") or "")
            is_del = bool(row.get("is_deleted", False))

            if is_del:
                records.append({
                    **row.to_dict(),
                    "stem_norm": "",
                    "weighted_norm": "",
                    "is_current_affairs": False,
                    "temporality_class": "DELETED",
                    "ca_rule_conflict": False,
                    "event_year_referenced": None,
                    "ca_lag_months": None,
                    "signal_recent_year": False,
                    "subject_id": "DELETED",
                    "unit_id": "DELETED",
                    "subtopic_id": "DELETED",
                    "underlying_domain_subject_id": "DELETED",
                    "stage3_unit_id": "DELETED",
                    "is_bihar_context": False,
                    "bihar_dimension": "NONE",
                    "is_numeric_option_set": False,
                    "structural_archetype": "DELETED",
                    "confidence_score": 1.0,
                    "second_best_score": 0.0,
                    "confidence_margin": 1.0,
                    "max_cos_sim": 1.0,
                    "classification_source": "OFFICIAL_DELETED",
                })
                continue

            txt = build_weighted_question_text(
                qtext, oa, ob, oc, od,
                aliases=self.aliases,
                stem_weight=self.stem_weight,
                options_weight=self.options_weight,
            )
            stem_opt = extract_stem_and_options(
                qtext, oa, ob, oc, od,
                correct_answer=str(row.get("correct_answer") or ""),
                aliases=self.aliases,
            )
            opt_or_corr = stem_opt["correct_option_clean"] or stem_opt["options_clean"]
            hindi_valid_flag = bool(row.get("hindi_text_valid", True))
            raw_hi_val = (
                (str(row.get("raw_hi") or "") or extract_devanagari(f"{qtext} {oa} {ob} {oc} {od}"))
                if hindi_valid_flag
                else ""
            )

            # CA Detection anchored strictly to exam_date
            ca_res = self.ca_detector.detect(qtext, oa, ob, oc, od, exam_date=edate)
            is_ca = ca_res["is_current_affairs"]

            # Orthogonal Bihar Context Gate computed BEFORE Stage 3 so non-Bihar questions NEVER enter BHR_* units
            pre_bihar = self.bihar_tagger.tag(
                qtext, oa, ob, oc, od,
                primary_subject_id="UNKNOWN",
                is_current_affairs=is_ca,
            )
            has_bihar_ctx = bool(pre_bihar["is_bihar_context"])
            static_mask_eff = static_mask_all & ((~bhr_mask_all) | has_bihar_ctx)

            # Compute best underlying static domain unit for every question (needed for BUDGET_SURVEY_DATA & CA duality)
            static_scores, static_diag = self._score_units_stage3(
                txt["weighted_norm"], txt["full_norm"], static_mask_eff,
                stem_clean=stem_opt["stem_clean"], opt_clean=opt_or_corr, raw_hi=raw_hi_val,
            )
            best_static_idx = int(np.argmax(static_scores))
            underlying_domain_sid = self.unit_by_id[self.unit_ids[best_static_idx]]["subject_id"]

            num_opt_flag = is_numeric_option_set(oa, ob, oc, od, txt["full_norm"])
            gk_quant_veto = bool(QUANT_STATIC_GK_VETO_RE.search(txt["full_norm"]))
            stem_quant_hit = (
                not gk_quant_veto
                and (
                    bool(QUANT_ROUTER_RE.search(txt["full_norm"]))
                    or self._term_hits(txt["stem_norm"], self.quant_pos_terms) >= 2
                )
            )
            opt_quant_hit = num_opt_flag and not is_ca and not gk_quant_veto
            is_quant_hit = stem_quant_hit or opt_quant_hit

            # Stage 1: Human Override Check
            ov = self.overrides_map.get((cycle, qn))
            if ov:
                chosen_sid = ov["subject_id"]
                chosen_uid = ov["unit_id"]
                chosen_stid = ov["subtopic_id"] or self._pick_subtopic(chosen_uid, txt["weighted_norm"], txt["full_norm"])
                top1 = 1.0
                top2 = 0.0
                margin = 1.0
                max_cos = static_diag["max_cos"]
                src = "VERIFIED_OVERRIDE"
                stage3_uid = chosen_uid
            elif is_quant_hit and np.any(quant_mask_all):
                # Stage 2A: Deterministic Quantitative / Mental Ability Routing
                is_ca = False
                ca_res["is_current_affairs"] = False
                if ca_res["temporality_class"] in {"PURE_CURRENT_AFFAIRS", "BUDGET_SURVEY_DATA"}:
                    ca_res["temporality_class"] = "PURE_STATIC"
                q_scores, q_diag = self._score_units_stage3(txt["weighted_norm"], txt["full_norm"], quant_mask_all)
                sorted_idx = np.argsort(-q_scores)
                chosen_uid = self.unit_ids[int(sorted_idx[0])]
                chosen_sid = self.unit_by_id[chosen_uid]["subject_id"]
                chosen_stid = self._pick_subtopic(chosen_uid, txt["weighted_norm"], txt["full_norm"])
                top1 = float(q_scores[sorted_idx[0]])
                top2 = float(q_scores[sorted_idx[1]]) if np.sum(quant_mask_all) > 1 else 0.0
                margin = max(0.15, top1 - top2) if np.sum(quant_mask_all) > 1 else 0.50
                max_cos = q_diag["max_cos"]
                src = "STAGE2_QUANT_ROUTER"
                stage3_uid = chosen_uid
            elif is_ca and np.any(ca_mask_all):
                # Stage 2B: Exam-Date-Anchored Current Affairs Routing across CA Beat units
                ca_scores, ca_diag = self._score_units_stage3(txt["weighted_norm"], txt["full_norm"], ca_mask_all)
                # Blend CA beat gazetteer preference ONLY when a beat gazetteer actually matched
                beat_uid = ca_res["ca_beat_unit_id"]
                if beat_uid in self.unit_ids and ca_res.get("ca_beat_matched", beat_uid != "CA_BOOKS_DAYS_MISC"):
                    ca_scores[self.unit_ids.index(beat_uid)] += 0.25
                sorted_idx = np.argsort(-ca_scores)
                chosen_uid = self.unit_ids[int(sorted_idx[0])]
                chosen_sid = self.unit_by_id[chosen_uid]["subject_id"]
                chosen_stid = self._pick_subtopic(chosen_uid, txt["weighted_norm"], txt["full_norm"])
                top1 = float(ca_scores[sorted_idx[0]])
                top2 = float(ca_scores[sorted_idx[1]]) if np.sum(ca_mask_all) > 1 else 0.0
                margin = top1 - top2
                max_cos = ca_diag["max_cos"]
                src = "STAGE2_CA_ROUTER"
                stage3_uid = chosen_uid
            else:
                # Stage 3: Weighted Hierarchical BM25 + Word/Char TF-IDF + Entities - NegPenalty
                sorted_idx = np.argsort(-static_scores)
                chosen_uid = self.unit_ids[int(sorted_idx[0])]
                chosen_sid = self.unit_by_id[chosen_uid]["subject_id"]
                chosen_stid = self._pick_subtopic(chosen_uid, txt["weighted_norm"], txt["full_norm"])
                top1 = float(static_scores[sorted_idx[0]])
                top2 = float(static_scores[sorted_idx[1]])
                margin = top1 - top2
                max_cos = static_diag["max_cos"]
                src = "STAGE3_BM25_TFIDF"
                stage3_uid = chosen_uid

            bihar_info = self.bihar_tagger.tag(
                qtext, oa, ob, oc, od,
                primary_subject_id=chosen_sid,
                is_current_affairs=is_ca,
            )
            archetype = (
                "QUANT_REASONING"
                if src == "STAGE2_QUANT_ROUTER" and detect_mcq_archetype(qtext, oa, ob, oc, od) == "DIRECT_FACTUAL"
                else detect_mcq_archetype(qtext, oa, ob, oc, od)
            )
            qci_val = compute_qci_score(qtext, oa, ob, oc, od, is_deleted=False, archetype=archetype)

            top3_probs = self._compute_top3_subtopic_probs(
                chosen_uid, chosen_stid, txt["weighted_norm"], txt["full_norm"],
                margin=margin, is_verified=bool(ov and ov["subtopic_id"]),
            )

            records.append({
                **row.to_dict(),
                "raw_hi": raw_hi_val,
                "stem_norm": txt["stem_norm"],
                "weighted_norm": txt["weighted_norm"],
                "is_current_affairs": bool(is_ca),
                "temporality_class": ca_res["temporality_class"],
                "ca_beat_matched": bool(ca_res.get("ca_beat_matched", False)),
                "ca_rule_conflict": bool(ca_res["ca_rule_conflict"]),
                "event_year_referenced": ca_res["event_year_referenced"],
                "ca_lag_months": ca_res["ca_lag_months"],
                "signal_recent_year": bool(ca_res["signal_recent_year"]),
                "subject_id": chosen_sid,
                "unit_id": chosen_uid,
                "subtopic_id": chosen_stid,
                "top3_subtopic_probs": json.dumps(top3_probs, sort_keys=True),
                "underlying_domain_subject_id": underlying_domain_sid,
                "stage3_unit_id": stage3_uid,
                "is_bihar_context": bool(bihar_info["is_bihar_context"]),
                "bihar_dimension": bihar_info["bihar_dimension"],
                "is_numeric_option_set": bool(num_opt_flag),
                "structural_archetype": archetype,
                "qci_score": qci_val,
                "confidence_score": round(top1, 4),
                "second_best_score": round(top2, 4),
                "confidence_margin": round(margin, 4),
                "max_cos_sim": round(max_cos, 4),
                "classification_source": src,
            })

        df_out = pd.DataFrame(records)
        df_out, stage4_summary = self._maybe_run_stage4_loeo(df_out, outputs_dir)
        df_out = self.eduteria_tagger.tag_dataframe(df_out)
        write_ca_audit_report(df_out, outputs_dir / "ca_audit_report.md")
        gap_summary = self._write_taxonomy_gap_audit(
            df_out, outputs_dir,
            alert_pct=float(self.config.get("classification", {}).get("taxonomy_residual_alert_pct", 0.03)),
        )

        return df_out, {
            "stage4_summary": stage4_summary,
            "taxonomy_gap_summary": gap_summary,
        }
