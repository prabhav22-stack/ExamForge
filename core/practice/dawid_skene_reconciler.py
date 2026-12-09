"""
core/practice/dawid_skene_reconciler.py
WP41.3: Multi-source Label Matrix Assembly, Log-Space Dawid-Skene EM Reconciler
with Gold Anchor Pinning, and Policy-Gated Record Reconciliation.
100% Zero-LLM & Zero-Network.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from core.practice.non_llm_classifier import (
    SubtopicPrototypeScorer,
    extract_explanation,
    extract_stem_and_options,
)
from core.practice.taxonomy_ontology import (
    TaxonomyOntology,
    get_ontology,
    normalize_bpsc_text,
    validate_triple,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS_CSV_PATH = REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv"
GOLD_PRIMARY_PATH = REPO_ROOT / "data" / "overrides" / "verified_labels.csv"
GOLD_FALLBACK_PATH = REPO_ROOT / "data" / "processed" / "verified_labels.csv"
LEDGER_PATH = REPO_ROOT / "data" / "personal" / "pyq_ledger.json"
FORECAST_MASTER_PATH = REPO_ROOT / "data" / "processed" / "72ND_BPSC_FORECAST_MASTER.json"
WP37_SQLITE_PATH = REPO_ROOT / "data" / "personal" / "wp37_groq_checkpoint.sqlite"
WP39_SQLITE_PATH = REPO_ROOT / "data" / "personal" / "wp39_verify_checkpoint.sqlite"
WP40_SQLITE_PATH = REPO_ROOT / "data" / "personal" / "wp40_swarm_checkpoint.sqlite"

SOURCE_NAMES = (
    "legacy_corpus",
    "ontology_rules",
    "non_llm_global_oof",
    "wp37_groq",
    "wp39_40_gemini",
)


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


# ---------------------------------------------------------------------------
# High-Precision Deterministic Ontology Rule Source (Abstains when uncertain)
# ---------------------------------------------------------------------------


def predict_ontology_rule_unit(
    stem_options: str,
    ont: TaxonomyOntology,
    valid_units: set[str],
) -> Optional[str]:
    """
    High-precision deterministic ontology rule predictor.
    Returns a unit_id only when a 6-boundary or unambiguous canonical-entity rule fires;
    otherwise abstains (None).
    """
    feats = ont.extract_ontology_features(stem_options)

    if feats["flag_bihar_history"] > 0 and feats["flag_indian_history"] == 0:
        if "BHR_HISTORY_CULTURE" in valid_units:
            return "BHR_HISTORY_CULTURE"
    if feats["flag_bihar_geography"] > 0 and feats["flag_indian_world_geography"] == 0:
        if "BHR_GEO_RIVERS_RESOURCES" in valid_units:
            return "BHR_GEO_RIVERS_RESOURCES"
    if feats["flag_ca_budget_survey"] > 0 and feats["flag_static_economy"] == 0:
        if "CA_BUDGET_SURVEY" in valid_units:
            return "CA_BUDGET_SURVEY"
    if feats["flag_ca_polity"] > 0 and feats["flag_static_polity"] == 0:
        if "CA_POLITY_BILLS_INDICES" in valid_units:
            return "CA_POLITY_BILLS_INDICES"
    if feats["flag_ca_space_defence_tech"] > 0 and feats["flag_static_science"] == 0:
        if "CA_SCIENCE_SPACE_DEFENCE" in valid_units:
            return "CA_SCIENCE_SPACE_DEFENCE"

    norm = normalize_bpsc_text(stem_options)
    best_uid: Optional[str] = None
    best_hits = 0
    second_hits = 0
    for uid, uinfo in ont.units.items():
        if any(neg and neg in norm for neg in uinfo.keywords_negative):
            continue
        hits = sum(2 for ent in uinfo.canonical_entities if ent and ent in norm)
        hits += sum(1 for kw in uinfo.keywords_positive if kw and kw in norm)
        if hits > best_hits:
            second_hits = best_hits
            best_hits = hits
            best_uid = uid
        elif hits > second_hits:
            second_hits = hits

    if best_uid is not None and best_hits >= 3 and second_hits == 0:
        return best_uid
    return None


# ---------------------------------------------------------------------------
# Checkpoint & Gold Anchor Loaders
# ---------------------------------------------------------------------------


def _load_gold_anchors(
    df: pd.DataFrame,
    valid_units: set[str],
    gold_primary: Path = GOLD_PRIMARY_PATH,
    gold_fallback: Path = GOLD_FALLBACK_PATH,
    ledger_path: Path = LEDGER_PATH,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Load gold anchors from verified_labels.csv (primary -> fallback) and
    user_classification_overrides from pyq_ledger.json.
    Returns (gold_unit_by_qid, gold_source_by_qid).
    """
    gold_units: Dict[str, str] = {}
    gold_sources: Dict[str, str] = {}

    # Map (exam_cycle, q_num) -> question_id
    ec_q_to_qid: Dict[Tuple[str, str], str] = {}
    for rec in df[["question_id", "exam_cycle", "q_num"]].to_dict(orient="records"):
        qid = _clean_str(rec["question_id"])
        ec = _clean_str(rec["exam_cycle"])
        qn = _clean_str(rec["q_num"])
        if ec and qn and qid:
            ec_q_to_qid[(ec, qn)] = qid

    csv_path = gold_primary if gold_primary.exists() else gold_fallback
    if csv_path.exists():
        vdf = pd.read_csv(csv_path)
        for rec in vdf.to_dict(orient="records"):
            ec = _clean_str(rec.get("exam_cycle"))
            qn = _clean_str(rec.get("q_num"))
            uid = _clean_str(rec.get("verified_unit_id"))
            qid = ec_q_to_qid.get((ec, qn))
            if qid and uid in valid_units:
                gold_units[qid] = uid
                gold_sources[qid] = _clean_str(rec.get("provenance")) or "verified_labels_csv"

    if ledger_path.exists():
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            overrides = ledger.get("user_classification_overrides", {})
            if isinstance(overrides, dict):
                for key, val in overrides.items():
                    uid = _clean_str(val.get("unit_id") if isinstance(val, dict) else val)
                    if uid not in valid_units:
                        continue
                    qid = str(key).strip()
                    if qid in set(df["question_id"].astype(str)):
                        gold_units[qid] = uid
                        gold_sources[qid] = "user_classification_overrides"
        except Exception:
            pass

    return gold_units, gold_sources


def _load_wp37_groq_labels(
    df: pd.DataFrame,
    valid_units: set[str],
    sqlite_path: Path = WP37_SQLITE_PATH,
    gold_primary: Path = GOLD_PRIMARY_PATH,
) -> Dict[str, str]:
    """Load WP37 Groq unit labels from checkpoint sqlite (and groq-provenance CSV rows)."""
    labels: Dict[str, str] = {}
    if sqlite_path.exists():
        try:
            con = sqlite3.connect(str(sqlite_path))
            rows = con.execute("SELECT payload_json FROM batches WHERE stage='stage1b'").fetchall()
            con.close()
            for (payload_str,) in rows:
                data = json.loads(payload_str)
                for item in data.get("adjudications", []):
                    qid = _clean_str(item.get("question_id"))
                    uid = _clean_str(item.get("verified_unit_id"))
                    if qid and uid in valid_units:
                        labels[qid] = uid
        except Exception:
            pass

    # Also include groq-agreed verified labels if present
    if gold_primary.exists():
        ec_q_to_qid = {
            (_clean_str(r["exam_cycle"]), _clean_str(r["q_num"])): _clean_str(r["question_id"])
            for r in df[["question_id", "exam_cycle", "q_num"]].to_dict(orient="records")
        }
        vdf = pd.read_csv(gold_primary)
        for rec in vdf.to_dict(orient="records"):
            prov = _clean_str(rec.get("provenance")).lower()
            if "groq" in prov:
                qid = ec_q_to_qid.get((_clean_str(rec.get("exam_cycle")), _clean_str(rec.get("q_num"))))
                uid = _clean_str(rec.get("verified_unit_id"))
                if qid and uid in valid_units and qid not in labels:
                    labels[qid] = uid
    return labels


def _load_wp39_40_gemini_labels(
    valid_units: set[str],
    wp39_path: Path = WP39_SQLITE_PATH,
    wp40_path: Path = WP40_SQLITE_PATH,
) -> Dict[str, str]:
    """Load WP39/40 Gemini unit labels from checkpoint sqlites if present."""
    labels: Dict[str, str] = {}
    if wp39_path.exists():
        try:
            con = sqlite3.connect(str(wp39_path))
            rows = con.execute("SELECT item_key, payload_json FROM verified_items").fetchall()
            con.close()
            for item_key, payload_str in rows:
                data = json.loads(payload_str)
                qid = _clean_str(data.get("question_id") or item_key)
                uid = _clean_str(data.get("unit_id") or data.get("verified_unit_id"))
                if qid and uid in valid_units:
                    labels[qid] = uid
        except Exception:
            pass

    if wp40_path.exists():
        try:
            con = sqlite3.connect(str(wp40_path))
            rows = con.execute("SELECT question_id, payload_json FROM pass1_blind").fetchall()
            con.close()
            for qid_raw, payload_str in rows:
                data = json.loads(payload_str)
                qid = _clean_str(data.get("question_id") or qid_raw)
                uid = _clean_str(data.get("unit_id") or data.get("verified_unit_id"))
                if qid and uid in valid_units:
                    labels[qid] = uid
        except Exception:
            pass
    return labels


def assemble_label_matrix(
    df: pd.DataFrame,
    oof_preds_df: pd.DataFrame,
    ont: Optional[TaxonomyOntology] = None,
) -> Tuple[np.ndarray, List[str], Dict[str, str], Dict[str, str]]:
    """
    Assemble (N x 5) integer label matrix (-1 = abstain) over SOURCE_NAMES:
      [legacy_corpus, ontology_rules, non_llm_global_oof, wp37_groq, wp39_40_gemini]
    Returns (label_matrix, unit_ids, gold_units_by_qid, gold_sources_by_qid).
    """
    ont = ont or get_ontology()
    unit_ids = ont.all_units()
    valid_units = set(unit_ids)
    uid_to_idx = {u: i for i, u in enumerate(unit_ids)}

    # Fallback lookup from bpsc_classified_corpus.csv if needed
    corpus_unit_map: Dict[Tuple[str, str], str] = {}
    if CORPUS_CSV_PATH.exists():
        cdf = pd.read_csv(CORPUS_CSV_PATH, usecols=["exam_cycle", "q_num", "unit_id"])
        for rec in cdf.to_dict(orient="records"):
            u = _clean_str(rec.get("unit_id"))
            if u in valid_units:
                corpus_unit_map[(_clean_str(rec.get("exam_cycle")), _clean_str(rec.get("q_num")))] = u

    oof_unit_by_qid = dict(
        zip(
            oof_preds_df["question_id"].astype(str),
            oof_preds_df["pred_unit_id"].astype(str),
        )
    )

    gold_units, gold_sources = _load_gold_anchors(df, valid_units)
    wp37_labels = _load_wp37_groq_labels(df, valid_units)
    wp39_40_labels = _load_wp39_40_gemini_labels(valid_units)

    n = len(df)
    mat = np.full((n, len(SOURCE_NAMES)), -1, dtype=np.int64)

    for i, rec in enumerate(df.to_dict(orient="records")):
        qid = _clean_str(rec.get("question_id"))

        # 0: legacy_corpus
        leg_u = _clean_str(rec.get("unit_id"))
        if leg_u not in valid_units:
            leg_u = corpus_unit_map.get((_clean_str(rec.get("exam_cycle")), _clean_str(rec.get("q_num"))), "")
        if leg_u in uid_to_idx:
            mat[i, 0] = uid_to_idx[leg_u]

        # 1: ontology_rules (abstains when uncertain)
        stem_opts = extract_stem_and_options(rec)
        ont_u = predict_ontology_rule_unit(stem_opts, ont, valid_units)
        if ont_u in uid_to_idx:
            mat[i, 1] = uid_to_idx[ont_u]

        # 2: non_llm_global_oof
        oof_u = oof_unit_by_qid.get(qid, "")
        if oof_u in uid_to_idx:
            mat[i, 2] = uid_to_idx[oof_u]

        # 3: wp37_groq
        g_u = wp37_labels.get(qid, "")
        if g_u in uid_to_idx:
            mat[i, 3] = uid_to_idx[g_u]

        # 4: wp39_40_gemini
        gem_u = wp39_40_labels.get(qid, "")
        if gem_u in uid_to_idx:
            mat[i, 4] = uid_to_idx[gem_u]

    return mat, unit_ids, gold_units, gold_sources


# ---------------------------------------------------------------------------
# Log-Space Dawid-Skene EM Reconciler
# ---------------------------------------------------------------------------


@dataclass
class DawidSkeneResult:
    posterior: np.ndarray  # (N, K)
    reconciled_unit_idx: np.ndarray  # (N,)
    reconciled_posterior: np.ndarray  # (N,)
    pi: np.ndarray  # (K,)
    confusion_matrices: np.ndarray  # (M, K, K)
    n_iters: int
    converged: bool
    source_diagnostics: Dict[str, Any]


class DawidSkeneReconciler:
    """
    Log-space Dawid-Skene EM reconciler with Dirichlet smoothing and gold-anchor pinning.
    """

    def __init__(
        self,
        max_iter: int = 50,
        tol: float = 1e-6,
        alpha_diag: float = 2.0,
        alpha_off: float = 0.05,
        gold_anchor_weight: float = 3.0,
    ) -> None:
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_diag = alpha_diag
        self.alpha_off = alpha_off
        # Gold rows are ground truth, so they count extra in every M-step.
        # Without this, EM can drift back to a correlated-majority optimum
        # even when gold-seeded initialization starts at the correct one.
        self.gold_anchor_weight = max(1.0, float(gold_anchor_weight))

    def fit_predict(
        self,
        label_matrix: np.ndarray,
        unit_ids: Sequence[str],
        gold_indices: Optional[Dict[int, int]] = None,
        source_names: Sequence[str] = SOURCE_NAMES,
    ) -> DawidSkeneResult:
        y = np.asarray(label_matrix, dtype=np.int64)
        n_items, n_sources = y.shape
        n_classes = len(unit_ids)
        gold_map = gold_indices or {}

        # Dirichlet prior matrix (K x K)
        alpha = np.full((n_classes, n_classes), self.alpha_off, dtype=np.float64)
        np.fill_diagonal(alpha, self.alpha_diag)

        # Deterministic initialization from non-abstained votes + gold pinning
        q = np.full((n_items, n_classes), 1e-4, dtype=np.float64)
        for i in range(n_items):
            if i in gold_map:
                q[i, :] = 0.0
                q[i, gold_map[i]] = 1.0
            else:
                for m in range(n_sources):
                    lbl = y[i, m]
                    if 0 <= lbl < n_classes:
                        q[i, lbl] += 1.0
                q[i, :] /= q[i, :].sum()

        pi = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
        theta = np.zeros((n_sources, n_classes, n_classes), dtype=np.float64)

        # Gold-seeded confusion matrices: when gold anchors exist, estimate each
        # source's confusion from its agreement with gold labels BEFORE the first
        # E-step. Majority-vote initialization alone can lock EM into a local
        # optimum where a correlated noisy majority outvotes an accurate expert
        # (and the expert is then learned as the unreliable source). Gold rows
        # break that symmetry with ground truth.
        _gold_seeded = False
        if gold_map:
            for m in range(n_sources):
                counts = alpha.copy()
                col_g = y[:, m]
                for i, gk in gold_map.items():
                    lbl = int(col_g[i])
                    if 0 <= lbl < n_classes:
                        counts[gk, lbl] += 1.0
                theta[m] = counts / counts.sum(axis=1, keepdims=True)
            _gold_seeded = True

        converged = False
        n_iters = 0
        prev_ll = -np.inf

        for it in range(1, self.max_iter + 1):
            n_iters = it

            # M-step (skipped on iteration 1 when theta was gold-seeded: the
            # seeded confusion matrices drive the first E-step instead)
            pi = (q.sum(axis=0) + 1.0) / (n_items + n_classes)
            log_pi = np.log(np.clip(pi, 1e-12, 1.0))

            for m in range(n_sources if not (_gold_seeded and it == 1) else 0):
                counts = np.zeros((n_classes, n_classes), dtype=np.float64)
                col = y[:, m]
                valid_mask = (col >= 0) & (col < n_classes)
                if np.any(valid_mask):
                    rows_v = np.where(valid_mask)[0]
                    lbls_v = col[rows_v]
                    # Accumulate soft counts: counts[:, l] += q[n, :]
                    np.add.at(counts.T, lbls_v, q[rows_v])
                if gold_map and self.gold_anchor_weight > 1.0:
                    _extra = self.gold_anchor_weight - 1.0
                    for _gi, _gk in gold_map.items():
                        _lbl = int(col[_gi])
                        if 0 <= _lbl < n_classes:
                            counts[:, _lbl] += _extra * q[_gi]
                smoothed = counts + alpha
                theta[m] = smoothed / smoothed.sum(axis=1, keepdims=True)

            log_theta = np.log(np.clip(theta, 1e-12, 1.0))

            # E-step in log-space
            log_q = np.broadcast_to(log_pi[None, :], (n_items, n_classes)).copy()
            for m in range(n_sources):
                col = y[:, m]
                valid_mask = (col >= 0) & (col < n_classes)
                if np.any(valid_mask):
                    rows_v = np.where(valid_mask)[0]
                    lbls_v = col[rows_v]
                    # log_theta[m, :, lbls_v] has shape (rows_v, K)
                    log_q[rows_v] += log_theta[m][:, lbls_v].T

            log_norm = logsumexp(log_q, axis=1, keepdims=True)
            ll = float(np.sum(log_norm))
            q_new = np.exp(log_q - log_norm)

            # Pin gold anchors
            for i, g_k in gold_map.items():
                q_new[i, :] = 0.0
                q_new[i, g_k] = 1.0

            max_diff = float(np.max(np.abs(q_new - q)))
            q = q_new
            if abs(ll - prev_ll) < self.tol and max_diff < self.tol:
                converged = True
                break
            prev_ll = ll

        reconciled_idx = np.argmax(q, axis=1)
        reconciled_post = q[np.arange(n_items), reconciled_idx]

        # Per-source diagnostics
        source_diag: Dict[str, Any] = {}
        for m, sname in enumerate(source_names):
            col = y[:, m]
            valid_mask = (col >= 0) & (col < n_classes)
            n_cov = int(valid_mask.sum())
            emp_acc = (
                float(np.mean(col[valid_mask] == reconciled_idx[valid_mask]))
                if n_cov > 0
                else None
            )
            diag_theta = np.diag(theta[m])
            expected_acc = float(np.sum(pi * diag_theta))
            # Worst-3 per-unit accuracy (among units with at least 1 observation in source, or all)
            unit_accs = []
            for k, uid in enumerate(unit_ids):
                n_u_obs = int(np.sum((reconciled_idx == k) & valid_mask))
                if n_u_obs > 0:
                    unit_accs.append((float(diag_theta[k]), uid, n_u_obs))
            unit_accs.sort(key=lambda x: (x[0], x[1]))
            worst3 = [
                {"unit_id": uid, "accuracy": round(acc, 4), "support": sup}
                for acc, uid, sup in unit_accs[:3]
            ]
            source_diag[sname] = {
                "coverage": n_cov,
                "empirical_agreement_with_reconciled": round(emp_acc, 4) if emp_acc is not None else None,
                "em_expected_accuracy": round(expected_acc, 4),
                "worst3_per_unit_accuracy": worst3,
            }

        return DawidSkeneResult(
            posterior=q,
            reconciled_unit_idx=reconciled_idx,
            reconciled_posterior=reconciled_post,
            pi=pi,
            confusion_matrices=theta,
            n_iters=n_iters,
            converged=converged,
            source_diagnostics=source_diag,
        )


# ---------------------------------------------------------------------------
# Record Reconciliation, WP22 Sync, & Adjudication Queue
# ---------------------------------------------------------------------------


def _load_unit_weights_and_booklets(
    forecast_path: Path = FORECAST_MASTER_PATH,
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Load expected_72nd_unit_weight and WP22 booklet citations per unit_id."""
    weights: Dict[str, float] = {}
    booklet_cits: Dict[str, str] = {}
    if not forecast_path.exists():
        return weights, booklet_cits
    try:
        data = json.loads(forecast_path.read_text(encoding="utf-8"))
        for u in data.get("unit_forecast", {}).get("units", []):
            uid = _clean_str(u.get("unit_id"))
            if not uid:
                continue
            w = u.get("expected_q_reconciled") or u.get("expected_yield") or 1.0
            weights[uid] = float(w)
            cits = [
                _clean_str(b.get("citation"))
                for b in u.get("booklet_refs", [])
                if _clean_str(b.get("citation"))
            ]
            if cits:
                # Deterministic concise citation list (up to 3)
                booklet_cits[uid] = "; ".join(dict.fromkeys(cits[:3]))
    except Exception:
        pass
    return weights, booklet_cits


def reconcile_records(
    df: pd.DataFrame,
    oof_preds_df: pd.DataFrame,
    cl_df: pd.DataFrame,
    ds_result: DawidSkeneResult,
    unit_ids: Sequence[str],
    gold_units_by_qid: Dict[str, str],
    gold_sources_by_qid: Dict[str, str],
    ont: Optional[TaxonomyOntology] = None,
    proto_scorer: Optional[SubtopicPrototypeScorer] = None,
    auto_threshold: float = 0.85,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Produce reconciled DataFrame (preserving answer keys and is_72nd_ca_counterpart rows)
    and sorted ADJUDICATE_HUMAN queue DataFrame.
    """
    ont = ont or get_ontology()
    proto_scorer = proto_scorer or SubtopicPrototypeScorer(ontology=ont)
    unit_weights, unit_booklets = _load_unit_weights_and_booklets()

    oof_map = oof_preds_df.set_index("question_id").to_dict(orient="index")
    cl_map = cl_df.set_index("question_id").to_dict(orient="index")

    # Precompute prototype similarities for fallback subtopic selection
    full_texts = [
        f"{extract_stem_and_options(rec)} {extract_explanation(rec)}".strip()
        for rec in df.to_dict(orient="records")
    ]
    proto_sims = proto_scorer.score_batch(full_texts)
    stid_to_idx = proto_scorer._subtopic_to_idx

    reconciled_rows: List[Dict[str, Any]] = []
    adjudication_rows: List[Dict[str, Any]] = []

    for i, rec in enumerate(df.to_dict(orient="records")):
        out = dict(rec)
        qid = _clean_str(rec.get("question_id"))
        is_ca_counterpart = bool(rec.get("is_72nd_ca_counterpart", False))

        if is_ca_counterpart:
            # Preserve verified WP37/WP39 CA counterpart rows & answer keys untouched
            reconciled_rows.append(out)
            continue

        u_idx = int(ds_result.reconciled_unit_idx[i])
        rec_unit = unit_ids[u_idx]
        posterior = float(ds_result.reconciled_posterior[i])
        rec_subject = ont.get_subject_for_unit(rec_unit) or _clean_str(rec.get("subject_id"))

        oof_info = oof_map.get(qid, {})
        cl_info = cl_map.get(qid, {})
        cl_issue = bool(cl_info.get("cl_is_label_issue", False))
        cl_suggested = _clean_str(cl_info.get("cl_suggested_unit_id"))

        # Policy assignment
        if qid in gold_units_by_qid:
            policy = "GOLD_LOCKED"
            rec_unit = gold_units_by_qid[qid]
            rec_subject = ont.get_subject_for_unit(rec_unit) or rec_subject
            posterior = 1.0
        elif posterior >= auto_threshold and (not cl_issue or rec_unit == cl_suggested):
            policy = "RECONCILED_AUTO"
        else:
            policy = "ADJUDICATE_HUMAN"

        # Pick best valid subtopic_id inside (rec_subject, rec_unit)
        pred_subtopic = _clean_str(oof_info.get("pred_subtopic_id"))
        pred_unit = _clean_str(oof_info.get("pred_unit_id"))
        orig_subtopic = _clean_str(rec.get("subtopic_id"))

        if policy == "GOLD_LOCKED" and validate_triple(rec_subject, rec_unit, orig_subtopic):
            rec_subtopic = orig_subtopic
        elif pred_unit == rec_unit and validate_triple(rec_subject, rec_unit, pred_subtopic):
            rec_subtopic = pred_subtopic
        else:
            valid_subs = ont.get_valid_subtopics(rec_unit)
            if valid_subs:
                rec_subtopic = max(
                    valid_subs,
                    key=lambda st: float(proto_sims[i, stid_to_idx[st]]) if st in stid_to_idx else -1.0,
                )
            else:
                rec_subtopic = orig_subtopic

        # Sync WP22 booklet_refs & is_bihar_context
        orig_unit = _clean_str(rec.get("unit_id"))
        orig_booklet = _clean_str(rec.get("booklet_refs"))
        if (not orig_booklet or rec_unit != orig_unit) and rec_unit in unit_booklets:
            out["booklet_refs"] = unit_booklets[rec_unit]

        stem_opts = extract_stem_and_options(rec)
        has_bihar_gaz, _ = ont.has_bihar_gazetteer_hit(stem_opts)
        out["is_bihar_context"] = bool(
            rec_subject == "BIHAR_SPECIAL" or rec_unit.startswith("BHR_") or has_bihar_gaz
        )

        out["subject_id"] = rec_subject
        out["unit_id"] = rec_unit
        out["subtopic_id"] = rec_subtopic
        reconciled_rows.append(out)

        if policy == "ADJUDICATE_HUMAN":
            exp_w = float(unit_weights.get(rec_unit, 1.0))
            priority = exp_w * (1.0 - posterior)
            adjudication_rows.append(
                {
                    "question_id": qid,
                    "exam_cycle": _clean_str(rec.get("exam_cycle")),
                    "q_num": _clean_str(rec.get("q_num")),
                    "orig_unit_id": orig_unit,
                    "reconciled_unit_id": rec_unit,
                    "reconciled_subject_id": rec_subject,
                    "reconciled_subtopic_id": rec_subtopic,
                    "posterior": round(posterior, 6),
                    "expected_72nd_unit_weight": round(exp_w, 4),
                    "priority_score": round(priority, 6),
                    "cl_is_label_issue": cl_issue,
                    "cl_suggested_unit_id": cl_suggested,
                    "non_llm_pred_unit_id": pred_unit,
                    "non_llm_unit_prob": round(float(oof_info.get("unit_prob", 0.0)), 6),
                    "stem_preview": _clean_str(rec.get("stem_en"))[:140],
                }
            )

    reconciled_df = pd.DataFrame(reconciled_rows)
    if adjudication_rows:
        adj_df = pd.DataFrame(adjudication_rows).sort_values(
            by=["priority_score", "question_id"],
            ascending=[False, True],
        ).reset_index(drop=True)
    else:
        adj_df = pd.DataFrame(
            columns=[
                "question_id",
                "exam_cycle",
                "q_num",
                "orig_unit_id",
                "reconciled_unit_id",
                "reconciled_subject_id",
                "reconciled_subtopic_id",
                "posterior",
                "expected_72nd_unit_weight",
                "priority_score",
                "cl_is_label_issue",
                "cl_suggested_unit_id",
                "non_llm_pred_unit_id",
                "non_llm_unit_prob",
                "stem_preview",
            ]
        )

    return reconciled_df, adj_df
