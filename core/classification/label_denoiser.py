"""
core/classification/label_denoiser.py
WP24.4: 3-Source Dawid-Skene EM Aggregator & Out-of-Fold Confident Learning Label-Error Detector.
Zero LLMs, 100% deterministic (seed=42).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC


def _match_eduteria_same_cycle(
    active_df: pd.DataFrame,
    eduteria_df: pd.DataFrame,
    min_sim: float = 0.30,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Matches 66th-70th_reexam active PYQs strictly against same-cycle EduTeria Archive rows."""
    if eduteria_df.empty:
        return {}
    arch = eduteria_df[eduteria_df["canonical_subject_hint"] != "MIXED"].copy()
    matched: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for cyc, grp in active_df.groupby("exam_cycle", sort=False):
        cyc_s = str(cyc)
        e_sub = arch[arch["cycle_label"] == cyc_s]
        if e_sub.empty:
            continue
        e_texts = (e_sub["stem_en"].fillna("") + " " + e_sub["option_a"].fillna("") + " " + e_sub["option_b"].fillna("")).tolist()
        q_texts = (grp["question_text"].fillna("") + " " + grp["option_a"].fillna("") + " " + grp["option_b"].fillna("")).tolist()
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
        X_e = vec.fit_transform(e_texts)
        X_q = vec.transform(q_texts)
        sims = cosine_similarity(X_q, X_e)
        for i, (_, qrow) in enumerate(grp.iterrows()):
            best_j = int(np.argmax(sims[i]))
            best_s = float(sims[i, best_j])
            if best_s >= min_sim:
                er = e_sub.iloc[best_j]
                matched[(cyc_s, int(qrow["q_num"]))] = {
                    "eduteria_subject": str(er["canonical_subject_hint"]),
                    "eduteria_section": str(er["eduteria_section"]),
                    "eduteria_sim": round(best_s, 4),
                }
    return matched


def run_dawid_skene_em(
    votes_matrix: np.ndarray,
    n_classes: int,
    n_iter: int = 25,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic Dawid-Skene EM over `N x M` integer vote matrix (-1 = missing).
    Returns:
      - posteriors: (N, K) class posterior probabilities
      - pi: (K,) class priors
      - theta: (M, K, K) per-annotator confusion matrices theta[m, true_k, observed_l]
    """
    N, M = votes_matrix.shape
    K = n_classes

    # Initialize posteriors from majority vote
    post = np.full((N, K), 1e-3, dtype=float)
    for i in range(N):
        obs = votes_matrix[i]
        valid = obs[obs >= 0]
        if len(valid) > 0:
            for v in valid:
                post[i, int(v)] += 1.0
        post[i] /= post[i].sum()

    theta = np.zeros((M, K, K), dtype=float)
    pi = np.full(K, 1.0 / K, dtype=float)

    n_iter_run = 0
    max_post_delta = 0.0
    for it_i in range(1, n_iter + 1):
        n_iter_run = it_i
        prev_post = post.copy()
        # M-step
        pi = (post.sum(axis=0) + 1.0) / (N + K)
        for m in range(M):
            for k in range(K):
                counts = np.full(K, 0.05, dtype=float)  # Laplace smoothing
                mask_m = votes_matrix[:, m] >= 0
                if np.any(mask_m):
                    obs_m = votes_matrix[mask_m, m]
                    w_m = post[mask_m, k]
                    np.add.at(counts, obs_m, w_m)
                theta[m, k, :] = counts / counts.sum()

        # E-step
        log_post = np.tile(np.log(np.maximum(pi, 1e-12)), (N, 1))
        for m in range(M):
            mask_m = votes_matrix[:, m] >= 0
            if np.any(mask_m):
                obs_m = votes_matrix[mask_m, m]
                log_post[mask_m, :] += np.log(np.maximum(theta[m, :, obs_m], 1e-12))
        log_post -= np.max(log_post, axis=1, keepdims=True)
        post = np.exp(log_post)
        post /= np.sum(post, axis=1, keepdims=True)

        max_post_delta = float(np.max(np.abs(post - prev_post)))
        if max_post_delta < tol:
            break

    run_dawid_skene_em.last_diagnostics = {
        "n_iter_run": int(n_iter_run),
        "max_post_delta": round(max_post_delta, 8),
        "converged": bool(max_post_delta < tol),
    }
    return post, pi, theta


def compute_oof_confident_learning(
    active_df: pd.DataFrame,
    subject_ids: List[str],
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly out-of-fold LOEO-CV Calibrated LinearSVC to compute Confident Learning
    `label_quality_score` and `is_confident_label_error` (Northcutt et al., 2021).
    """
    N = len(active_df)
    K = len(subject_ids)
    sid_to_idx = {s: i for i, s in enumerate(subject_ids)}
    y_obs = np.array([sid_to_idx.get(str(s), 0) for s in active_df["subject_id"]], dtype=int)
    oof_probs = np.full((N, K), 1.0 / K, dtype=float)

    texts = (
        active_df["question_text"].fillna("").astype(str)
        + " "
        + active_df["option_a"].fillna("").astype(str)
        + " "
        + active_df["option_b"].fillna("").astype(str)
        + " "
        + active_df["option_c"].fillna("").astype(str)
        + " "
        + active_df["option_d"].fillna("").astype(str)
    ).tolist()
    cycles = active_df["exam_cycle"].astype(str).tolist()
    unique_cycles = sorted(set(cycles))

    for held_cyc in unique_cycles:
        tr_idx = [i for i, c in enumerate(cycles) if c != held_cyc]
        te_idx = [i for i, c in enumerate(cycles) if c == held_cyc]
        if len(tr_idx) < 50 or not te_idx:
            continue
        vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=20000, stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=20000)),
        ])
        X_tr = vec.fit_transform([texts[i] for i in tr_idx])
        X_te = vec.transform([texts[i] for i in te_idx])
        y_tr = y_obs[tr_idx]

        # Calibrated LinearSVC over observed classes in fold
        clf = CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=seed, max_iter=3000),
            cv=3,
            method="sigmoid",
        )
        clf.fit(X_tr, y_tr)
        probs_te = clf.predict_proba(X_te)
        for col_j, cls_id in enumerate(clf.classes_):
            oof_probs[te_idx, int(cls_id)] = probs_te[:, col_j]

    # Normalize OOF probs
    row_sums = np.sum(oof_probs, axis=1, keepdims=True)
    oof_probs = np.where(row_sums > 0, oof_probs / row_sums, 1.0 / K)

    # Per-class self-confidence thresholds t_j
    t_j = np.zeros(K, dtype=float)
    for k in range(K):
        mask_k = y_obs == k
        t_j[k] = float(np.mean(oof_probs[mask_k, k])) if np.any(mask_k) else 0.5

    self_conf = oof_probs[np.arange(N), y_obs]
    pred_cls = np.argmax(oof_probs, axis=1)
    pred_conf = oof_probs[np.arange(N), pred_cls]

    is_err = (pred_cls != y_obs) & (pred_conf >= t_j[pred_cls]) & ((pred_conf - self_conf) >= 0.15)
    return self_conf, is_err, pred_cls


def run_multisource_denoiser(
    classified_df: pd.DataFrame,
    pw_audit_csv: Path,
    eduteria_parquet: Path,
    subject_ids: List[str],
    out_audit_csv: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs 3-Source Dawid-Skene EM + Out-of-Fold Confident Learning and exports
    data/processed/multisource_reconciliation_audit.csv.
    """
    active = classified_df[~classified_df["is_deleted"].astype(bool)].copy().reset_index(drop=True)
    sid_to_idx = {s: i for i, s in enumerate(subject_ids)}
    K = len(subject_ids)
    N = len(active)

    pw_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if pw_audit_csv.exists():
        pw_df = pd.read_csv(pw_audit_csv)
        for _, r in pw_df.iterrows():
            pw_map[(str(r["cycle"]), int(r["q_num"]))] = r.to_dict()

    edu_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if eduteria_parquet.exists():
        edu_df = pd.read_parquet(eduteria_parquet)
        edu_map = _match_eduteria_same_cycle(active, edu_df)

    votes = np.full((N, 3), -1, dtype=int)
    pw_subjs: List[str] = []
    edu_subjs: List[str] = []
    ag_types: List[str] = []

    for i, r in active.iterrows():
        cyc = str(r["exam_cycle"])
        qn = int(r["q_num"])
        eng_s = str(r["subject_id"])
        votes[i, 0] = sid_to_idx.get(eng_s, -1)

        pw_s = str(pw_map.get((cyc, qn), {}).get("booklet_subject", "") or "")
        pw_subjs.append(pw_s)
        if pw_s in sid_to_idx:
            votes[i, 1] = sid_to_idx[pw_s]

        ed_s = str(edu_map.get((cyc, qn), {}).get("eduteria_subject", "") or "")
        edu_subjs.append(ed_s)
        if ed_s in sid_to_idx:
            votes[i, 2] = sid_to_idx[ed_s]

        present = [s for s in (eng_s, pw_s, ed_s) if s]
        if len(present) == 3:
            if len(set(present)) == 1:
                ag_types.append("3/3 UNANIMOUS")
            elif len(set(present)) == 2:
                ag_types.append("2/3 MAJORITY")
            else:
                ag_types.append("3-WAY SPLIT")
        elif len(present) == 2:
            ag_types.append("2/2 MATCH" if len(set(present)) == 1 else "2-WAY CONFLICT")
        else:
            ag_types.append("SINGLE_SOURCE")

    ds_post, _, theta = run_dawid_skene_em(votes, K)
    self_conf, is_err, cl_pred = compute_oof_confident_learning(active, subject_ids, seed=seed)

    rows: List[Dict[str, Any]] = []
    for i, r in active.iterrows():
        cons_idx = int(np.argmax(ds_post[i]))
        rows.append({
            "question_id": f"{r['exam_cycle']}_Q{int(r['q_num']):03d}",
            "exam_cycle": str(r["exam_cycle"]),
            "q_num": int(r["q_num"]),
            "engine_subject": str(r["subject_id"]),
            "engine_unit": str(r["unit_id"]),
            "pw_booklet_subject": pw_subjs[i],
            "eduteria_subject": edu_subjs[i],
            "agreement_type": ag_types[i],
            "dawid_skene_consensus": subject_ids[cons_idx],
            "dawid_skene_prob": round(float(ds_post[i, cons_idx]), 4),
            "label_quality_score": round(float(self_conf[i]), 4),
            "cl_suggested_subject": subject_ids[int(cl_pred[i])],
            "is_confident_label_error": bool(is_err[i]),
            "consensus_verified": ag_types[i] == "3/3 UNANIMOUS",
        })

    out_df = pd.DataFrame(rows)
    out_audit_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_audit_csv, index=False)

    ag_counts = out_df["agreement_type"].value_counts().to_dict()
    src_names = ["engine", "pw_booklet", "eduteria"]
    src_acc = {
        src_names[m]: round(float(np.mean(np.diag(theta[m]))), 4)
        for m in range(3)
    }
    flagged_errs = out_df[out_df["is_confident_label_error"]].sort_values("label_quality_score").head(10)

    return {
        "total_active_questions": int(N),
        "agreement_breakdown": ag_counts,
        "dawid_skene_estimated_source_accuracy": src_acc,
        "dawid_skene_convergence": getattr(run_dawid_skene_em, "last_diagnostics", {}),
        "confident_learning_error_count": int(out_df["is_confident_label_error"].sum()),
        "top_10_confident_learning_errors": flagged_errs[
            ["question_id", "engine_subject", "cl_suggested_subject", "label_quality_score", "agreement_type"]
        ].to_dict(orient="records"),
        "audit_csv_path": str(out_audit_csv),
    }
