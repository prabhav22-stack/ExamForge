"""Run from repo root with python -m tools.audit_remaining_qb. Read only."""
import json
import random
import re
import unicodedata
from itertools import permutations
from pathlib import Path

import pandas as pd

from backend.workspace_service import get_qb_bank
from core.practice.question_bank import apply_qb_master, qb_master
from core.practice.random_sampler import apply_option_order, maybe_shuffle_options
from core.practice.release_holds import held_question_ids


def norm(text):
    return ' '.join(re.findall(r'[\w]+|[+\-−%./²³×°]', unicodedata.normalize("NFC", text).casefold()))


def audit():
    out = Path("outputs/qb-master")
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet("data/processed/qb_practice_bank.parquet")
    active = get_qb_bank().set_index("question_id")
    refs = pd.read_csv("tests/qb_key_reference.csv").set_index("question_id")
    bank = apply_qb_master(raw.copy()).set_index("question_id")
    if not all(frame.index.is_unique for frame in [active, refs, bank]):
        raise ValueError("Duplicate question IDs")
    reviewed = json.loads(Path("core/practice/qb_audited.json").read_text(encoding="utf8"))
    bank.update(active)
    bank["normalized"] = bank.stem_en.map(norm)
    repeated = set(bank.normalized[bank.normalized.duplicated(False)])
    rows = []
    for qid, r in bank.iterrows():
        flags = []
        opts = [r["option_"+c] for c in "abcd"]
        key = r.correct_option
        stem, exp = r.stem_en, r.explanation_text
        fields = [stem, exp, *opts]
        if not all(isinstance(v, str) and v.strip() for v in fields):
            flags.append("missing field")
        stem, exp, *opts = [str(v or "") for v in fields]
        if key not in list("ABCD"):
            flags.append("invalid key")
            answer = ""
        else:
            answer = opts["ABCD".index(key)]
            record = dict(r, question_id=qid)
            for order in permutations("ABCD"):
                shown = apply_option_order(record, "".join(order))
                if shown["option_"+shown["correct_option"].lower()] != answer:
                    flags.append("shuffle mismatch")
                    break
        if len({o.casefold().strip() for o in opts}) < 4:
            flags.append("similar options")
        if r.normalized in repeated:
            flags.append("repeated stem")
        if re.search(r"�|Ã.|â€|\x00|(?i:\b(?:TODO|FIXME|UNVERIFIED)\b)", " ".join([stem, exp, *opts])):
            flags.append("encoding or placeholder")
        if any(t.count("(") != t.count(")") for t in [stem, *opts]):
            flags.append("parentheses")
        if re.search(r"\b(currently|presently|latest|recently|at present|as of now|today)\b",stem,re.I):
            flags.append("time sensitive")
        if re.search(r"\b(ambiguous|disputed|controversial|debatable|misprint|erroneous|flawed|multiple answers|none of the options|technically|likely intended|no correct|closest option|actually|incorrect key)\b",exp,re.I):
            flags.append("explanation caveat")
        if len(stem)<18 or len(exp)<45:
            flags.append("short text")
        hits = [i for i,o in enumerate(opts) if len(norm(o))>=3 and ' '+norm(o)+' ' in ' '+norm(exp)+' ']
        if len(hits)==1 and opts[hits[0]]!=answer and not re.search(r"\b(not|except|incorrect|wrong|false|untrue|mismatched)\b",stem,re.I):
            flags.append("only distractor mentioned")
        if re.search(r"\b(typo|misprint|OCR|translation error|FACTUAL FLAG|SOURCE NOTE|source marks|source says|source gives|source accepts|no option|source typo)\b", exp, re.I):
            flags.append("editorial note")
        witness = ""
        for opt in opts:
            pair = re.search(r"\b([A-D])\)?\s*(?:and|or|&|\+)\s*\(?([A-D])\b", opt)
            if pair:
                for seed in range(12):
                    order = maybe_shuffle_options(dict(r), random.Random(seed)).get("option_order", "ABCD")
                    if {order["ABCD".index(c)] for c in pair.groups()} != set(pair.groups()):
                        witness = f"seed {seed}, order {order}, option {opt}"
                        break
            if witness:
                flags.append("shuffle changes references")
                break
        source = qb_master()["sources"].get(qid, "")
        finding = "Source linked" if source else ""
        rows.append(dict(id=qid, status="active" if qid in active.index else "held" if qid in held_question_ids() else "inactive",
                         finding=finding, source=source, shuffle_example=witness,
                         subject=r.subject_id, flags=" | ".join(flags), question=stem, **dict(zip("ABCD",opts)),
                         key=key, answer=answer, explanation=exp, baseline=refs.loc[qid,"reviewed_key"]))
    df = pd.DataFrame(rows)
    for name, subset in [("audit", df), ("triage",df[df["flags"]!=""]), ("findings",df[df.finding!=""])]:
        subset.to_csv(out/f"full-{name}.csv",index=False,encoding="utf-8-sig")
    print(df.status.value_counts())
    print(df["flags"].str.split(" | ",regex=False).explode().value_counts())
    print("Key changes", (df.key != df.baseline).sum())
    original = out / "remaining-triage.csv"
    if original.exists():
        before = pd.read_csv(original, keep_default_na=False).set_index("id")
        after = df.set_index("id").loc[before.index]
        assert set(before.index) <= reviewed.keys()
        columns = ["question", "A", "B", "C", "D", "key", "answer", "explanation"]
        comparison = before[["status", "flags", "shuffle_example"]].join(
            before[columns].add_prefix("old_")).join(after[columns + ["source"]])
        comparison["changed_fields"] = (before[columns] != after[columns]).apply(
            lambda row: ", ".join(row.index[row]) or "Source added", axis=1)
        comparison.to_csv(out / "flagged-review.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    audit()
