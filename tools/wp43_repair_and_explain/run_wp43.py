"""WP43 runner: Pass 0 audit -> reconstruct -> explain -> apply.

Examples:
    python tools/wp43_repair_and_explain/run_wp43.py --pass 0 --dry-run
    python tools/wp43_repair_and_explain/run_wp43.py --pass all --limit 20
    python tools/wp43_repair_and_explain/run_wp43.py --pass apply

Checkpointed in data/personal/wp43_repair_checkpoint.sqlite (resume-safe).
Apply writes data/processed/practice_bank_curated.parquet (backup .bak kept)
and outputs/wp43_repair_report.md. Forecasting engine/parity untouched.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path
from typing import List

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.practice.analytics import playable_questions  # noqa: E402
from core.practice.garble_gate import evaluate_question, explanation_garble_flags  # noqa: E402
from core.practice.question_bank import load_question_bank  # noqa: E402
from tools.wp43_repair_and_explain import checkpoint  # noqa: E402
from tools.wp43_repair_and_explain.reconstruct_garbled import reconstruct_rows  # noqa: E402
from tools.wp43_repair_and_explain.upgrade_explanations import TASK as EXPLAIN_TASK  # noqa: E402
from tools.wp43_repair_and_explain.upgrade_explanations import prioritize, upgrade_batch  # noqa: E402

PARQUET = ROOT / "data" / "processed" / "practice_bank_curated.parquet"
REPORT = ROOT / "outputs" / "wp43_repair_report.md"
BATCH = 15


def flagged_rows(bank: pd.DataFrame) -> pd.DataFrame:
    mask = []
    for _, r in bank.iterrows():
        hard = bool(evaluate_question(r.to_dict()).hard_errors)
        mask.append(hard or bool(r.get("garble_quarantined")))
    return bank[pd.Series(mask, index=bank.index)]


def pass0(bank: pd.DataFrame) -> dict:
    flagged = flagged_rows(bank)
    playable = playable_questions(bank)
    garbled_expl = sum(1 for _, r in playable.iterrows() if explanation_garble_flags(r.to_dict()))
    return {
        "bank_rows": len(bank),
        "hard_flagged": len(flagged),
        "playable": len(playable),
        "garbled_explanations_in_playable": garbled_expl,
        "projected_reconstruct_calls": len(flagged),
        "projected_explain_calls": math.ceil(len(playable) / BATCH),
        "flagged_ids": [str(q) for q in flagged["question_id"].tolist()],
    }


def write_report(lines: List[str]) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def do_apply(cp: Path, *, dry_run: bool = False, rebuild_runtime: bool = False) -> dict:
    from tools.wp43_repair_and_explain.upgrade_explanations import _has_answer_contradiction

    df = pd.read_parquet(PARQUET)
    idx = {str(q): i for i, q in enumerate(df["question_id"].astype(str))}
    for col, default in (("explanation_structured_json", ""), ("wp43_reconstructed", False), ("wp43_quarantined", False)):
        if col not in df.columns:
            df[col] = default

    reconstructed, quarantined = [], []
    with sqlite3_connect(cp) as conn:
        rows = conn.execute("SELECT question_id, payload_json FROM results WHERE task='reconstruct'").fetchall()
    import json as _json

    for qid, payload_json in rows:
        res = _json.loads(payload_json)
        if qid not in idx:
            continue
        i = idx[qid]
        if res.get("status") == "RECONSTRUCTED_VERIFIED":
            df.at[i, "stem_en"] = res["reconstructed_stem"]
            for c in "abcde":
                col = f"option_{c}"
                if res.get(col):
                    df.at[i, col] = res[col]
            df.at[i, "correct_option"] = res["official_answer"]
            if res.get("source_url"):
                df.at[i, "ca_source_url"] = res["source_url"]
            df.at[i, "wp43_reconstructed"] = True
            df.at[i, "wp43_quarantined"] = False
            reconstructed.append(res)
        else:
            df.at[i, "wp43_quarantined"] = True
            quarantined.append(qid)

    explained = 0
    skipped_contradictions = 0
    with sqlite3_connect(cp) as conn:
        erows = conn.execute("SELECT question_id, payload_json FROM results WHERE task=?", (EXPLAIN_TASK,)).fetchall()
    for qid, payload_json in erows:
        if qid not in idx:
            continue
        payload = _json.loads(payload_json)
        structured = payload.get("structured") or {}
        core = str(structured.get("core_answer") or "").strip()
        i = idx[qid]
        if not core or _has_answer_contradiction(str(df.at[i, "correct_option"] or ""), core):
            skipped_contradictions += 1
            continue
        df.at[i, "explanation_structured_json"] = _json.dumps(structured, ensure_ascii=False)
        if payload.get("markdown"):
            df.at[i, "explanation_text"] = payload["markdown"]
        explained += 1

    if not dry_run:
        backup = PARQUET.with_suffix(".parquet.bak")
        if not backup.exists():
            shutil.copyfile(PARQUET, backup)
        tmp_parquet = PARQUET.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_parquet, index=False)
        tmp_parquet.replace(PARQUET)
        if rebuild_runtime:
            from tools.wp43_repair_and_explain.merge_verified_explanations import rebuild_runtime_bank

            rebuild_runtime_bank(ROOT)

    return {
        "reconstructed": reconstructed,
        "quarantined": quarantined,
        "explained": explained,
        "skipped_contradictions": skipped_contradictions,
        "parquet_rows": len(df),
        "dry_run": dry_run,
    }


def sqlite3_connect(cp: Path):
    checkpoint.init_db(cp)
    return checkpoint._connect(cp)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pass", dest="pass_name", choices=["all", "0", "reconstruct", "explain", "apply"], default="0")
    ap.add_argument("--dry-run", action="store_true", help="report counts only (Pass 0); no API calls")
    ap.add_argument("--limit", type=int, default=None, help="cap questions processed this run")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True, help="reuse checkpointed results (default)")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="ignore checkpoint cache and re-run API calls")
    ap.add_argument("--rebuild-runtime", action="store_true", help="rebuild practice_bank_runtime.parquet after apply")
    ap.add_argument("--checkpoint", default=str(checkpoint.DEFAULT_CHECKPOINT))
    args = ap.parse_args()
    cp = Path(args.checkpoint)
    resume = bool(args.resume) and not args.dry_run

    bank = load_question_bank(ROOT)
    counts = pass0(bank)
    print(f"Pass 0: bank={counts['bank_rows']} hard-flagged={counts['hard_flagged']} "
          f"playable={counts['playable']} garbled-explanations={counts['garbled_explanations_in_playable']} "
          f"projected calls=reconstruct {counts['projected_reconstruct_calls']} + explain {counts['projected_explain_calls']}")

    lines = [
        "# WP43 Repair Report", "",
        f"- Bank rows: {counts['bank_rows']}", f"- Hard-flagged (garble gate): {counts['hard_flagged']}",
        f"- Playable before repair: {counts['playable']}",
        f"- Garbled explanations in playable: {counts['garbled_explanations_in_playable']}",
        f"- Projected API calls: reconstruct {counts['projected_reconstruct_calls']} + explain {counts['projected_explain_calls']}",
        "",
    ]

    if args.pass_name in ("0",) or (args.dry_run and args.pass_name != "apply"):
        lines.append("## Flagged question IDs\n\n" + "\n".join(f"- {q}" for q in counts["flagged_ids"]))
        write_report(lines)
        print(f"Report: {REPORT}")
        return 0

    if args.pass_name in ("all", "reconstruct"):
        flagged = flagged_rows(bank)
        if args.limit:
            flagged = flagged.head(args.limit)
        results = reconstruct_rows([r.to_dict() for _, r in flagged.iterrows()],
                                   checkpoint_path=cp, resume=resume)
        ok = sum(1 for r in results if r["status"] == "RECONSTRUCTED_VERIFIED")
        lines += ["", f"## Reconstruction: {ok}/{len(results)} verified, {len(results) - ok} quarantined"]
        for r in results:
            lines.append(f"- {r['question_id']}: {r['status']} conf={r['verification_confidence']:.2f} source={r.get('source_url') or '-'}")
        print(f"Reconstruction: {ok}/{len(results)} verified")

    if args.pass_name in ("all", "explain"):
        playable = prioritize([r.to_dict() for _, r in playable_questions(bank).iterrows()])
        if args.limit:
            playable = playable[: args.limit]
        done = 0
        for start in range(0, len(playable), BATCH):
            batch = playable[start:start + BATCH]
            got = upgrade_batch(batch, checkpoint_path=cp, resume=resume)
            done += len(got)
            print(f"Explain batch {start // BATCH + 1}: {len(got)}/{len(batch)} upgraded (cumulative {done})")
        cached = checkpoint.count_cached(cp, EXPLAIN_TASK)
        lines += ["", f"## Explanation upgrade: checkpointed {cached} (coverage {cached}/{len(playable_questions(bank))} of playable)"]
        print(f"Explanations checkpointed: {cached}")

    if args.pass_name in ("all", "apply"):
        summary = do_apply(cp, dry_run=args.dry_run, rebuild_runtime=args.rebuild_runtime)
        after = playable_questions(load_question_bank(ROOT))
        lines += [
            "", f"## Apply: reconstructed={len(summary['reconstructed'])} quarantined={len(summary['quarantined'])} "
            f"explained={summary['explained']} parquet_rows={summary['parquet_rows']}",
            f"Playable after apply: {len(after)}",
            "", "### Reconstructed (verified)", "",
        ]
        for r in summary["reconstructed"]:
            lines.append(f"- {r['question_id']} — {r.get('source_url') or 'no source URL'}")
        lines += ["", "### Quarantined IDs", ""]
        lines += [f"- {q}" for q in summary["quarantined"]] or ["- (none)"]
        print(f"Apply done. Playable after: {len(after)}")

    write_report(lines)
    print(f"Report: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
