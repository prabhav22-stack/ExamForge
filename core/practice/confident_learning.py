"""
core/practice/confident_learning.py
WP41.2: Pure-NumPy/SciPy Confident Learning (Northcutt et al., 2021)
on OOF probability matrix P_OOF (N x 43) and observed unit labels.
100% Zero-LLM & Zero-Network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class ConfidentLearningResult:
    thresholds: Dict[str, float]
    confident_joint: np.ndarray
    unit_ids: List[str]
    per_question_df: pd.DataFrame
    top_confusion_pairs: List[Dict[str, Any]]
    summary: Dict[str, Any]


def run_confident_learning(
    p_oof: np.ndarray,
    observed_unit_ids: Sequence[Optional[str]],
    unit_ids: Sequence[str],
    question_ids: Optional[Sequence[str]] = None,
    top_k_pairs: int = 15,
) -> ConfidentLearningResult:
    """
    Compute Confident Learning diagnostics on P_OOF (N x K) and observed unit labels.
    Unlabeled rows (None / "" / not in unit_ids) are excluded from threshold estimation
    and Confident Joint counts, while still receiving argmax suggested unit_id.
    """
    probs = np.asarray(p_oof, dtype=np.float64)
    unit_list = list(unit_ids)
    k_classes = len(unit_list)
    n_samples = probs.shape[0]

    if probs.shape != (n_samples, k_classes):
        raise ValueError(f"Expected p_oof shape ({n_samples}, {k_classes}), got {probs.shape}")

    uid_to_idx = {u: i for i, u in enumerate(unit_list)}
    obs_indices = np.array(
        [uid_to_idx[str(u).strip()] if (u is not None and str(u).strip() in uid_to_idx) else -1 for u in observed_unit_ids],
        dtype=int,
    )
    labeled_mask = obs_indices >= 0

    # 1. Per-unit thresholds t_j = E[P(s=j | y_obs=j)]
    labeled_self_probs = probs[labeled_mask, obs_indices[labeled_mask]] if labeled_mask.any() else np.array([1.0 / k_classes])
    global_fallback_t = float(np.mean(labeled_self_probs)) if len(labeled_self_probs) > 0 else (1.0 / k_classes)

    thresholds_vec = np.zeros(k_classes, dtype=np.float64)
    thresholds_dict: Dict[str, float] = {}
    for j, uid in enumerate(unit_list):
        mask_j = obs_indices == j
        if np.any(mask_j):
            t_j = float(np.mean(probs[mask_j, j]))
        else:
            t_j = global_fallback_t
        thresholds_vec[j] = t_j
        thresholds_dict[uid] = round(t_j, 6)

    # 2. Confident Joint C (K x K) and per-question metrics
    confident_joint = np.zeros((k_classes, k_classes), dtype=np.int64)
    self_confidence = np.zeros(n_samples, dtype=np.float64)
    normalized_margin = np.zeros(n_samples, dtype=np.float64)
    cl_is_label_issue = np.zeros(n_samples, dtype=bool)
    cl_suggested_unit_id: List[str] = []

    above_thresh = probs >= thresholds_vec[None, :]

    for n in range(n_samples):
        row_p = probs[n]
        row_above = above_thresh[n]
        argmax_all = int(np.argmax(row_p))

        if np.any(row_above):
            masked_p = np.where(row_above, row_p, -1.0)
            conf_j = int(np.argmax(masked_p))
        else:
            conf_j = -1

        obs_i = int(obs_indices[n])
        if obs_i >= 0:
            p_self = float(row_p[obs_i])
            other_max = float(np.max(np.delete(row_p, obs_i))) if k_classes > 1 else 0.0
            self_confidence[n] = p_self
            normalized_margin[n] = p_self - other_max

            if conf_j >= 0:
                confident_joint[obs_i, conf_j] += 1
                is_issue = (conf_j != obs_i) and (p_self < thresholds_vec[obs_i] or row_p[conf_j] >= thresholds_vec[conf_j])
            else:
                is_issue = False

            cl_is_label_issue[n] = is_issue
            suggested_idx = conf_j if conf_j >= 0 else argmax_all
        else:
            self_confidence[n] = 0.0
            normalized_margin[n] = -float(np.max(row_p))
            cl_is_label_issue[n] = False
            suggested_idx = conf_j if conf_j >= 0 else argmax_all

        cl_suggested_unit_id.append(unit_list[suggested_idx])

    # 3. Top-K off-diagonal confusion pairs
    pairs: List[Tuple[int, str, str]] = []
    for i in range(k_classes):
        for j in range(k_classes):
            if i != j and confident_joint[i, j] > 0:
                pairs.append((int(confident_joint[i, j]), unit_list[i], unit_list[j]))

    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    top_confusion_pairs = [
        {
            "observed_unit_id": obs_u,
            "suggested_unit_id": pred_u,
            "count": cnt,
        }
        for cnt, obs_u, pred_u in pairs[:top_k_pairs]
    ]

    qids = list(question_ids) if question_ids is not None else [str(i) for i in range(n_samples)]
    per_question_df = pd.DataFrame(
        {
            "question_id": qids,
            "observed_unit_id": [
                str(observed_unit_ids[n]).strip() if obs_indices[n] >= 0 else ""
                for n in range(n_samples)
            ],
            "self_confidence": np.round(self_confidence, 6),
            "normalized_margin": np.round(normalized_margin, 6),
            "cl_is_label_issue": cl_is_label_issue,
            "cl_suggested_unit_id": cl_suggested_unit_id,
        }
    )

    n_labeled = int(labeled_mask.sum())
    n_issues = int(cl_is_label_issue.sum())
    summary = {
        "n_total": n_samples,
        "n_labeled": n_labeled,
        "n_label_issues": n_issues,
        "issue_rate_on_labeled": round(n_issues / n_labeled, 6) if n_labeled > 0 else 0.0,
        "confident_joint_total": int(confident_joint.sum()),
        "confident_joint_off_diagonal": int(confident_joint.sum() - np.trace(confident_joint)),
    }

    return ConfidentLearningResult(
        thresholds=thresholds_dict,
        confident_joint=confident_joint,
        unit_ids=unit_list,
        per_question_df=per_question_df,
        top_confusion_pairs=top_confusion_pairs,
        summary=summary,
    )
