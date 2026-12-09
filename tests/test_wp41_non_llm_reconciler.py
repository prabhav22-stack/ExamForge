"""
tests/test_wp41_non_llm_reconciler.py
WP41 Verification: Global 134-path Hierarchical Classifier (tree-path rescue & OOF),
Confident Learning synthetic 15% label-flip recall, Dawid-Skene EM superiority over
majority vote, and end-to-end determinism (100% Zero-LLM & Zero-Network).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from core.practice.confident_learning import run_confident_learning
from core.practice.dawid_skene_reconciler import (
    DawidSkeneReconciler,
    reconcile_records,
)
from core.practice.non_llm_classifier import (
    GlobalHierarchicalClassifier,
    fit_oof_predictions,
)
from core.practice.taxonomy_ontology import get_ontology, validate_triple


def _make_synthetic_wp41_df() -> pd.DataFrame:
    specs = [
        ("HISTORY", "HIS_ANCIENT", "HIS_ANC_IVC", [
            "Indus Valley Civilization Harappan dockyard Lothal",
            "Mohenjodaro Great Bath bronze dancing girl Harappa",
            "Kalibangan ploughed field Rigveda Vedic sabha",
        ]),
        ("HISTORY", "HIS_GANDHIAN_MASS_MOVEMENTS", "HIS_GAN_CDM_DANDI_SALT", [
            "Dandi March Salt Satyagraha Gandhi Irwin Pact",
            "Civil Disobedience Movement Quit India 1942",
            "Non Cooperation Movement Chauri Chaura Khilafat",
        ]),
        ("BIHAR_SPECIAL", "BHR_HISTORY_CULTURE", "BHR_HC_PERSONALITIES_INST", [
            "Veer Kunwar Singh Jagdishpur 1857 revolt Bihar",
            "Swami Sahajanand Saraswati Bihar Kisan Sabha Patna",
            "Rajendra Prasad Bihar Vidyapith Jayaprakash Narayan",
        ]),
        ("POLITY", "POL_CONSTITUTION_RIGHTS", "POL_CON_FUNDAMENTAL_RIGHTS", [
            "Article 14 Right to Equality Fundamental Rights",
            "Habeas Corpus Mandamus Writ Supreme Court Article 32",
            "Directive Principles of State Policy DPSP Article 40",
        ]),
    ]
    rows: List[Dict[str, Any]] = []
    for s_idx, (sid, uid, stid, stems) in enumerate(specs):
        # 6 rows for first 3 classes, 3 rows for 4th class to also exercise <5 rare-class fold fallback
        n_rows = 3 if s_idx == 3 else 6
        for k in range(n_rows):
            rows.append({
                "question_id": f"W41_{s_idx}_{k}",
                "exam_cycle": f"{66 + (k % 5)}th",
                "q_num": 8000 + s_idx * 20 + k,
                "subject_id": sid,
                "unit_id": uid,
                "subtopic_id": stid,
                "stem_en": f"{stems[k % len(stems)]} sample {k}",
                "option_a": "Alpha",
                "option_b": "Beta",
                "option_c": "Gamma",
                "option_d": "Delta",
                "option_e": "",
                "explanation_text": f"Explanation for {stems[k % len(stems)]}",
                "booklet_refs": "",
                "is_72nd_ca_counterpart": False,
            })
    return pd.DataFrame(rows)


def test_global_tree_path_decoding_rescues_borderline_subject_and_valid_triples():
    df = _make_synthetic_wp41_df()
    oof_res = fit_oof_predictions(df, n_splits=3, seed=42)
    assert oof_res.metrics["n_evaluated"] == len(df)
    assert oof_res.p_oof.shape == (len(df), 43)
    assert oof_res.metrics["subject_macro_f1"] >= 0.70
    assert oof_res.metrics["top2_unit_accuracy"] >= 0.80

    clf = oof_res.full_model
    # Verify every predicted triple is valid in the 134-path registry
    preds = clf.predict_df(df)
    for r in preds.to_dict(orient="records"):
        assert validate_triple(r["pred_subject_id"], r["pred_unit_id"], r["pred_subtopic_id"])

    # Rescue test: force subject_clf to slightly prefer HISTORY (0.52 vs BIHAR_SPECIAL 0.48),
    # while unit_clf strongly prefers BHR_HISTORY_CULTURE (0.94). Joint 134-path decoding
    # must rescue BIHAR_SPECIAL / BHR_HISTORY_CULTURE and preserve a valid triple.
    class _BorderlineSubjClf:
        classes_ = np.array(["HISTORY", "BIHAR_SPECIAL"])

        def predict_proba(self, X):
            return np.tile([0.52, 0.48], (X.shape[0], 1))

    class _StrongUnitClf:
        classes_ = np.array(["HIS_ANCIENT", "BHR_HISTORY_CULTURE"])

        def predict_proba(self, X):
            return np.tile([0.04, 0.96], (X.shape[0], 1))

    clf_rescue = GlobalHierarchicalClassifier(random_state=42).fit(df)
    clf_rescue.subject_clf = _BorderlineSubjClf()  # type: ignore[assignment]
    clf_rescue.unit_clf = _StrongUnitClf()  # type: ignore[assignment]
    clf_rescue.subtopic_clfs = {}  # use prototype scorer

    probe_df = pd.DataFrame([{
        "question_id": "RESCUE_1",
        "stem_en": "Who led the 1857 revolt in Jagdishpur and Bihar Kisan Sabha?",
        "option_a": "Veer Kunwar Singh",
        "option_b": "Swami Sahajanand",
        "option_c": "Rajendra Prasad",
        "option_d": "None",
        "explanation_text": "Veer Kunwar Singh of Jagdishpur led 1857 in Bihar.",
    }])
    rescued = clf_rescue.predict_df(probe_df).iloc[0]
    assert rescued["pred_subject_id"] == "BIHAR_SPECIAL"
    assert rescued["pred_unit_id"] == "BHR_HISTORY_CULTURE"
    assert validate_triple(
        rescued["pred_subject_id"],
        rescued["pred_unit_id"],
        rescued["pred_subtopic_id"],
    )


def test_confident_learning_recovers_15pct_synthetic_label_flips():
    rng = np.random.default_rng(42)
    unit_ids = ["U0", "U1", "U2", "U3", "U4"]
    n_per_unit = 40
    n_total = n_per_unit * len(unit_ids)

    true_idx = np.repeat(np.arange(len(unit_ids)), n_per_unit)
    p_oof = np.full((n_total, len(unit_ids)), 0.03, dtype=np.float64)
    p_oof[np.arange(n_total), true_idx] = 0.88

    # Flip 15% (30 items) deterministically to another unit
    flip_indices = rng.choice(n_total, size=30, replace=False)
    obs_idx = true_idx.copy()
    for idx in flip_indices:
        obs_idx[idx] = (true_idx[idx] + 1) % len(unit_ids)

    observed_units = [unit_ids[i] for i in obs_idx]
    cl_res = run_confident_learning(
        p_oof=p_oof,
        observed_unit_ids=observed_units,
        unit_ids=unit_ids,
        question_ids=[f"Q_{i}" for i in range(n_total)],
        top_k_pairs=10,
    )

    flagged_mask = cl_res.per_question_df["cl_is_label_issue"].to_numpy()
    recalled = int(flagged_mask[flip_indices].sum())
    recall = recalled / len(flip_indices)
    assert recall >= 0.90, f"Expected >=90% flip recall, got {recall:.2%}"
    # Every flipped item's suggested unit recovers the true unit
    suggested = cl_res.per_question_df["cl_suggested_unit_id"].to_numpy()
    assert all(suggested[idx] == unit_ids[true_idx[idx]] for idx in flip_indices)


def test_dawid_skene_beats_majority_vote_with_correlated_noisy_annotators():
    rng = np.random.default_rng(42)
    unit_ids = ["CLASS_A", "CLASS_B", "CLASS_C"]
    n_items = 180
    true_y = np.repeat([0, 1, 2], n_items // 3)

    # 3 annotators:
    # - Source 0 & Source 1: correlated 60% wrong on CLASS_A (both emit CLASS_B together), 70% right on B/C
    # - Source 2: 95% accurate across all 3 classes
    y_mat = np.zeros((n_items, 3), dtype=np.int64)
    for i, t in enumerate(true_y):
        if t == 0:
            if rng.random() < 0.60:
                y_mat[i, 0] = 1
                y_mat[i, 1] = 1
            else:
                y_mat[i, 0] = 0
                y_mat[i, 1] = 0
        else:
            y_mat[i, 0] = t if rng.random() < 0.70 else (t + 1) % 3
            y_mat[i, 1] = t if rng.random() < 0.70 else (t + 2) % 3

        y_mat[i, 2] = t if rng.random() < 0.95 else (t + 1) % 3

    # Majority vote on each item
    maj_pred = np.array([int(np.bincount(y_mat[i], minlength=3).argmax()) for i in range(n_items)])
    maj_acc_a = float(np.mean(maj_pred[true_y == 0] == 0))

    # Gold anchors: 8 per class (out of 60 per class)
    gold_indices: Dict[int, int] = {}
    for cls_idx in range(3):
        cls_rows = np.where(true_y == cls_idx)[0][:8]
        for r in cls_rows:
            gold_indices[int(r)] = cls_idx

    ds = DawidSkeneReconciler(max_iter=50, tol=1e-6, alpha_diag=2.0, alpha_off=0.05)
    ds_res = ds.fit_predict(
        label_matrix=y_mat,
        unit_ids=unit_ids,
        gold_indices=gold_indices,
        source_names=("corr_noisy_1", "corr_noisy_2", "expert_src"),
    )

    non_gold_a = np.array([i for i in np.where(true_y == 0)[0] if i not in gold_indices])
    ds_acc_a = float(np.mean(ds_res.reconciled_unit_idx[non_gold_a] == 0))
    maj_acc_non_gold_a = float(np.mean(maj_pred[non_gold_a] == 0))

    assert maj_acc_a < 0.55 and maj_acc_non_gold_a < 0.55
    assert ds_acc_a >= 0.85, f"Expected Dawid-Skene >=85% on Class A, got {ds_acc_a:.2%}"
    assert ds_acc_a > maj_acc_non_gold_a + 0.30
    assert (
        ds_res.source_diagnostics["expert_src"]["em_expected_accuracy"]
        > ds_res.source_diagnostics["corr_noisy_1"]["em_expected_accuracy"]
    )


def test_reconcile_records_determinism_and_ca_counterpart_preservation():
    ont = get_ontology()
    df = _make_synthetic_wp41_df()
    # Add a verified 72nd CA counterpart that must remain completely untouched
    ca_row = {
        "question_id": "CA72_PRESERVED",
        "exam_cycle": "72nd",
        "q_num": 9999,
        "subject_id": "CURRENT_AFFAIRS",
        "unit_id": "CA_NATIONAL_SCHEMES",
        "subtopic_id": "CA_NAT_WELFARE_SCHEMES",
        "stem_en": "Verified 72nd CA question",
        "option_a": "A1", "option_b": "B1", "option_c": "C1", "option_d": "D1", "option_e": "",
        "correct_option": "B",
        "explanation_text": "Verified",
        "booklet_refs": "CA_BOOKLET p.1",
        "is_72nd_ca_counterpart": True,
    }
    df_full = pd.concat([df, pd.DataFrame([ca_row])], ignore_index=True)

    oof1 = fit_oof_predictions(df_full, n_splits=3, seed=42)
    oof2 = fit_oof_predictions(df_full, n_splits=3, seed=42)
    assert oof1.oof_df["pred_unit_id"].tolist() == oof2.oof_df["pred_unit_id"].tolist()
    assert np.allclose(oof1.p_oof, oof2.p_oof)

    cl_res = run_confident_learning(
        oof1.p_oof,
        df_full["unit_id"].tolist(),
        oof1.unit_ids,
        question_ids=df_full["question_id"].tolist(),
    )
    uid_to_idx = {u: i for i, u in enumerate(oof1.unit_ids)}
    obs_idx = np.array([uid_to_idx[u] for u in df_full["unit_id"].tolist()], dtype=np.int64)
    mat = np.column_stack([obs_idx, obs_idx])

    ds_res = DawidSkeneReconciler().fit_predict(mat, oof1.unit_ids, source_names=("s1", "s2"))
    rec1, adj1 = reconcile_records(df_full, oof1.oof_df, cl_res.per_question_df, ds_res, oof1.unit_ids, {}, {}, ont=ont)
    rec2, adj2 = reconcile_records(df_full, oof2.oof_df, cl_res.per_question_df, ds_res, oof2.unit_ids, {}, {}, ont=ont)

    assert rec1["unit_id"].tolist() == rec2["unit_id"].tolist()
    assert adj1.equals(adj2)
    ca_out = rec1[rec1["question_id"] == "CA72_PRESERVED"].iloc[0]
    assert ca_out["unit_id"] == "CA_NATIONAL_SCHEMES"
    assert ca_out["correct_option"] == "B"
