"""Blind source review, explanation drafts and version-bound sign-off."""
import argparse
import json
from datetime import date
from pathlib import Path

from scripts.content_audit import REG, approved, fingerprint, read_bank

LEDGER = REG / "content_reviews.jsonl"


def choices(row):
    return [row[f"option_{k}"] for k in "abcde" if row[f"option_{k}"]
            and not row[f"option_{k}"].lower().startswith(("skip /", "unattempted"))]


def packet(row):
    return dict(question_id=row["question_id"], sha256=fingerprint(row),
                question=row["stem_en"], options=sorted(choices(row)),
                subject=row["subject_id"], paper=row["exam_cycle"],
                answer="", source="", locator="", rationale="", author="")


def draft(row, evidence):
    if evidence["sha256"] != fingerprint(row) or evidence["question_id"] != row["question_id"]:
        raise ValueError("Question changed since source review")
    if evidence.get("status") == "unresolved":
        raise ValueError("Resolve the source conflict before drafting")
    answer = evidence["answer"].strip()
    if choices(row).count(answer) != 1 or answer != row["option_"+row["correct_option"].lower()]:
        raise ValueError("Blind answer conflicts with key or options")
    why = evidence["rationale"].strip()
    if len(why) < 40 or not evidence["locator"].strip() or not evidence["author"].strip():
        raise ValueError("A cited rationale and named author are required")
    return {**evidence, "explanation": row["explanation_text"].strip() or f"{answer}. {why}"}


def sign(row, item):
    if item["explanation"] != row["explanation_text"].strip():
        raise ValueError("Apply the approved draft to the bank before signing")
    record = {**item, "date": date.today().isoformat()}
    if not approved(row, record):
        raise ValueError("Missing or inconsistent reviewer evidence")
    return record


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["export", "draft", "sign"])
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    bank = {r["question_id"]:r for r in read_bank().to_dict("records")}
    if args.action == "export":
        with args.path.open("x", encoding="utf8") as out:
            for row in bank.values():
                if row["question_id"].startswith("QB_"):
                    print(json.dumps(packet(row), ensure_ascii=False), file=out)
        return
    records = []
    for line in args.path.read_text("utf8").splitlines():
        item = json.loads(line)
        row = bank[item["question_id"]]
        if args.action == "draft":
            result = draft(row, item)
            # Bind the second review to the exact proposed revision.
            proposed = dict(row, explanation_text=result["explanation"])
            result.update(sha256=fingerprint(proposed), reviewer="", verdict="")
        else:
            result = sign(row, item)
        records.append(json.dumps(result, ensure_ascii=False))
    target = LEDGER if args.action == "sign" else args.path.with_suffix(".drafts.jsonl")
    with target.open("a" if args.action == "sign" else "x", encoding="utf8") as out:
        for line in records:
            print(line, file=out)


if __name__ == "__main__":
    main()
