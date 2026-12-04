"""
scripts/review_queue.py
Interactive & Batch Helper for inspecting outputs/manual_review_queue.csv
and writing verified labels into data/overrides/verified_labels.csv with provenance.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.syllabus.registry import CanonicalBPSCRegistry


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect and label manual_review_queue.csv into verified_labels.csv")
    ap.add_argument("--limit", type=int, default=25, help="Max items to review in interactive session")
    ap.add_argument("--summary", action="store_true", help="Print review queue and verified_labels status summary")
    args = ap.parse_args()

    q_path = REPO_ROOT / "outputs" / "manual_review_queue.csv"
    v_path = REPO_ROOT / "data" / "overrides" / "verified_labels.csv"
    v_path.parent.mkdir(parents=True, exist_ok=True)

    if not q_path.exists():
        print(f"Review queue not found: {q_path}")
        return 1

    q_df = pd.read_csv(q_path, dtype=str).fillna("")
    if v_path.exists():
        v_df = pd.read_csv(v_path, dtype=str).fillna("")
    else:
        v_df = pd.DataFrame(columns=[
            "exam_cycle", "q_num", "verified_subject_id", "verified_unit_id",
            "verified_subtopic_id", "provenance", "verified_at_utc",
        ])

    existing_keys = set(zip(v_df["exam_cycle"].astype(str), v_df["q_num"].astype(str)))
    pending = q_df[~q_df.apply(lambda r: (str(r["exam_cycle"]), str(r["q_num"])) in existing_keys, axis=1)].copy()

    if args.summary:
        print(f"Total queued      : {len(q_df)}")
        print(f"Verified overrides: {len(v_df)} (Stage 4 LOEO-CV unlocks at >=250 across >=3 exams)")
        print(f"Pending review    : {len(pending)}")
        return 0

    reg = CanonicalBPSCRegistry(registry_dir=str(REPO_ROOT / "data" / "registry"))
    new_rows = []
    print(f"Pending review items: {len(pending)} | Existing verified: {len(v_df)}")
    print("Commands: [Enter]=Accept prediction | [e]=Edit unit/subtopic | [s]=Skip | [q]=Save & Quit")

    for _, r in pending.head(args.limit).iterrows():
        print("-" * 72)
        print(f"[{r['exam_cycle']} Q{r['q_num']}] margin={r['confidence_margin']} | conflict={r['ca_rule_conflict']}")
        print(f"Stem: {r['question_text']}")
        print(f"Pred: {r['predicted_subject_id']} -> {r['predicted_unit_id']} -> {r['predicted_subtopic_id']}")
        cmd = input("Action ([Enter]/e/s/q): ").strip().lower()
        if cmd == "q":
            break
        if cmd == "s":
            continue
        if cmd == "e":
            uid = input("  Enter unit_id: ").strip()
            stid = input("  Enter subtopic_id (blank for auto): ").strip()
            u_row = next((u for u in reg.get_units(include_ca=True) if u["unit_id"] == uid), None)
            if not u_row:
                print("  Invalid unit_id; skipping.")
                continue
            sid = u_row["subject_id"]
            reg.validate_classification_ids(sid, uid, stid or None)
        else:
            sid = r["predicted_subject_id"]
            uid = r["predicted_unit_id"]
            stid = r["predicted_subtopic_id"]
        new_rows.append({
            "exam_cycle": r["exam_cycle"],
            "q_num": r["q_num"],
            "verified_subject_id": sid,
            "verified_unit_id": uid,
            "verified_subtopic_id": stid,
            "provenance": "human_review_queue_cli",
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        })

    if new_rows:
        out_df = pd.concat([v_df, pd.DataFrame(new_rows)], ignore_index=True)
        out_df.drop_duplicates(subset=["exam_cycle", "q_num"], keep="last", inplace=True)
        out_df.to_csv(v_path, index=False)
        print(f"Saved {len(new_rows)} verified labels (total={len(out_df)}) -> {v_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
