"""
scripts/sample_gold_audit.py
Reproducible Stratified Gold-Audit Sampler (n=120, seed=42) & Out-of-Sample Accuracy Evaluator.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def generate_gold_sample(n_total: int = 120, seed: int = 42) -> Path:
    cls_p = REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv"
    out_p = REPO_ROOT / "data" / "overrides" / "gold_audit_sample.csv"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cls_p)
    active = df[~df["is_deleted"].astype(bool)].copy()
    rng = np.random.default_rng(seed)

    # Proportional stratified allocation across all dynamic subjects (at least 6 per subject)
    subj_counts = active["subject_id"].value_counts()
    alloc = {}
    for sid, cnt in subj_counts.items():
        alloc[sid] = max(6, int(round(n_total * (cnt / len(active)))))
    # Trim/pad to exact n_total
    while sum(alloc.values()) > n_total:
        top_s = max(alloc, key=lambda k: alloc[k])
        alloc[top_s] -= 1
    while sum(alloc.values()) < n_total:
        top_s = max(alloc, key=lambda k: subj_counts[k])
        alloc[top_s] += 1

    sampled_parts = []
    for sid, take_n in sorted(alloc.items()):
        grp = active[active["subject_id"] == sid]
        # Oversample up to 30% borderline (low margin) within each subject stratum
        borderline = grp[grp["confidence_margin"] < 0.08]
        clear = grp[grp["confidence_margin"] >= 0.08]
        n_bord = min(len(borderline), max(1, int(round(take_n * 0.30))))
        n_clr = min(len(clear), take_n - n_bord)
        if n_bord + n_clr < take_n:
            n_bord = min(len(borderline), take_n - n_clr)

        chosen_idx = []
        if n_bord > 0:
            chosen_idx.extend(rng.choice(borderline.index.to_numpy(), size=n_bord, replace=False).tolist())
        if n_clr > 0:
            chosen_idx.extend(rng.choice(clear.index.to_numpy(), size=n_clr, replace=False).tolist())
        part = grp.loc[chosen_idx].copy()
        part["sample_stratum"] = np.where(part["confidence_margin"] < 0.08, "BORDERLINE", "CLEAR")
        sampled_parts.append(part)

    sample_df = pd.concat(sampled_parts, ignore_index=True).sort_values(["exam_date", "q_num"])
    export_df = pd.DataFrame({
        "exam_cycle": sample_df["exam_cycle"],
        "q_num": sample_df["q_num"],
        "exam_date": sample_df["exam_date"],
        "sample_stratum": sample_df["sample_stratum"],
        "question_text": sample_df["question_text"].astype(str).str.slice(0, 240),
        "option_a": sample_df["option_a"].astype(str).str.slice(0, 80),
        "option_b": sample_df["option_b"].astype(str).str.slice(0, 80),
        "option_c": sample_df["option_c"].astype(str).str.slice(0, 80),
        "option_d": sample_df["option_d"].astype(str).str.slice(0, 80),
        "pred_subject_id": sample_df["subject_id"],
        "pred_unit_id": sample_df["unit_id"],
        "pred_is_ca": sample_df["is_current_affairs"].astype(bool),
        "gold_subject_id": "",
        "gold_unit_id": "",
        "gold_is_ca": "",
    })
    export_df.to_csv(out_p, index=False)
    print(f"Generated stratified gold audit sample ({len(export_df)} rows, seed={seed}) -> {out_p}")
    return out_p


def evaluate_gold_sample() -> int:
    gold_p = REPO_ROOT / "data" / "overrides" / "gold_audit_sample.csv"
    ver_p = REPO_ROOT / "data" / "overrides" / "verified_labels.csv"
    cls_p = REPO_ROOT / "data" / "processed" / "bpsc_classified_corpus.csv"
    out_md = REPO_ROOT / "outputs" / "classification_gold_metrics.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)

    cls_df = pd.read_csv(cls_p)
    rows = []
    if gold_p.exists():
        g = pd.read_csv(gold_p, dtype=str).fillna("")
        g = g[g["gold_subject_id"].str.strip() != ""].copy()
        if not g.empty:
            g["q_num"] = g["q_num"].astype(int)
            rows.append(g[["exam_cycle", "q_num", "gold_subject_id", "gold_unit_id", "gold_is_ca"]])
    if ver_p.exists() and not rows:
        v = pd.read_csv(ver_p, dtype=str).fillna("")
        v = v[v["verified_subject_id"].str.strip() != ""].copy()
        if not v.empty:
            v["q_num"] = v["q_num"].astype(int)
            rows.append(pd.DataFrame({
                "exam_cycle": v["exam_cycle"],
                "q_num": v["q_num"],
                "gold_subject_id": v["verified_subject_id"],
                "gold_unit_id": v["verified_unit_id"],
                "gold_is_ca": (v["verified_subject_id"] == "CURRENT_AFFAIRS").astype(str),
            }))

    if not rows:
        out_md.write_text(
            "# Classification Gold-Audit Evaluation\n\n- **Status:** No labeled rows filled yet in `data/overrides/gold_audit_sample.csv`.\n",
            encoding="utf-8",
        )
        print(f"No gold labels filled yet. Wrote placeholder -> {out_md}")
        return 0

    gold_df = pd.concat(rows, ignore_index=True).drop_duplicates(subset=["exam_cycle", "q_num"])
    merged = gold_df.merge(cls_df, on=["exam_cycle", "q_num"], how="inner")
    y_true_s = merged["gold_subject_id"].astype(str).str.strip()
    y_pred_s = merged["subject_id"].astype(str).str.strip()
    subj_acc = accuracy_score(y_true_s, y_pred_s)
    subj_f1 = f1_score(y_true_s, y_pred_s, average="macro", zero_division=0)

    has_u = merged["gold_unit_id"].astype(str).str.strip() != ""
    unit_acc = accuracy_score(merged.loc[has_u, "gold_unit_id"], merged.loc[has_u, "unit_id"]) if has_u.any() else float("nan")

    has_ca = merged["gold_is_ca"].astype(str).str.strip() != ""
    ca_prec = ca_rec = ca_f1 = float("nan")
    if has_ca.any():
        yt_ca = merged.loc[has_ca, "gold_is_ca"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
        yp_ca = merged.loc[has_ca, "is_current_affairs"].astype(bool).astype(int)
        ca_prec, ca_rec, ca_f1, _ = precision_recall_fscore_support(yt_ca, yp_ca, average="binary", zero_division=0)

    labels = sorted(set(y_true_s) | set(y_pred_s))
    cm = confusion_matrix(y_true_s, y_pred_s, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    lines = [
        "# Classification Gold-Audit Evaluation Report",
        "",
        f"- **Evaluated Gold Labels:** {len(merged)}",
        f"- **Subject Accuracy:** {subj_acc*100:.2f}%",
        f"- **Subject Macro-F1:** {subj_f1:.4f}",
        f"- **Unit Accuracy:** {unit_acc*100:.2f}%" if pd.notna(unit_acc) else "- **Unit Accuracy:** N/A",
        f"- **Current Affairs P / R / F1:** {ca_prec:.3f} / {ca_rec:.3f} / {ca_f1:.3f}" if pd.notna(ca_f1) else "- **CA P/R/F1:** N/A",
        "",
        "## Per-Subject Classification Report",
        "```text",
        classification_report(y_true_s, y_pred_s, zero_division=0),
        "```",
        "",
        "## Confusion Matrix (Rows = Gold, Cols = Predicted)",
        "```text",
        cm_df.to_string(),
        "```",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Evaluated {len(merged)} gold items -> Subject Acc={subj_acc*100:.2f}%, Macro-F1={subj_f1:.4f} -> {out_md}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Stratified Gold-Audit Sampler & Evaluator")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--evaluate-gold", action="store_true")
    args = ap.parse_args()
    if args.evaluate_gold:
        return evaluate_gold_sample()
    generate_gold_sample(n_total=args.n, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
