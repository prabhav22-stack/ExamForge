"""Run from project root with python -m scripts.content_audit."""
import argparse
from collections import Counter

from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
from urllib.parse import urlsplit

import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from core.practice.analytics import fresh_ca_mask
from core.practice.garble_gate import evaluate_question, explanation_garble_flags
from core.practice.release_holds import HOLD_REGISTRY, held_question_ids, parse_holds

REG = Path("data/registry")
BANKS = ["practice_bank_curated", "qb_practice_bank"]
SERIES = {"66th": "A", "67th_reexam": "B", "68th": "A", "69th": "A",
          "70th": "E", "70th_reexam": "I", "71st": "E"}
RULES = {
    "SCIENCE": r"\b(?:electric current|capacitance|photosynthesis|chromosome|chemical formula|magnetic flux)\b",
    "POLITY": r"\b(?:fundamental duties|directive principles|constitutional amendment)\b",
    "HISTORY": r"\b(?:battle of plassey|chalcolithic|mauryan dynasty|swadeshi movement)\b",
    "GEOGRAPHY": r"\b(?:tropic of cancer|alluvial soil|plate tectonics)\b",
    "ECONOMY": r"\b(?:repo rate|money multiplier|balance of payments)\b",
}


def read_bank():
    return pd.concat([pd.read_parquet(f"data/processed/{b}.parquet").fillna("")
                      for b in BANKS], ignore_index=True).fillna("")


def fingerprint(row):
    return sha256(json.dumps(row, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()


def release_fingerprint(row):
    """Compare effective release state without changing exact review signatures."""
    fields = dict(row)
    fields["is_active_practice"] = fields.get("is_active_practice") != False
    fields["wp43_quarantined"] = bool(fields.get("wp43_quarantined"))
    return fingerprint(fields)


def changed_release_rows(live, previous, previous_holds):
    old = {r["question_id"]: release_fingerprint(r) for r in previous.to_dict("records")}
    return live[live.release_sha256.ne(pd.Series(old).reindex(live.index)) | live.index.isin(previous_holds)]


def classification_hash(row):
    fields = ["stem_en", "option_a", "option_b", "option_c", "option_d",
              "option_e", "subject_id", "unit_id", "subtopic_id"]
    return sha256(json.dumps([row[k] for k in fields], ensure_ascii=False).encode()).hexdigest()


def final_keys():
    table = {}
    for item in pd.read_csv(REG / "final_keys.csv").itertuples():
        k = item.cycle, item.series
        if k in table or not re.fullmatch("[A-E-]{150}", item.keys):
            raise ValueError(k)
        table[k] = item.keys
    expected = {(cycle, letter) for cycle, first in SERIES.items()
                for letter in ("IJKL" if first == "I" else "EFGH" if first == "E" else "ABCD")}
    if set(table) != expected:
        raise ValueError("Missing or unexpected series")
    return table


def reconcile(row, keys):
    cycle = row["exam_cycle"]
    if cycle not in SERIES:
        return "unmapped"
    expected = keys[cycle, SERIES[cycle]][int(row["q_num"]) - 1]
    if expected == "-":
        return "deleted"
    if row["correct_option"] != expected:
        return "mismatch"
    if row.get("booklet_keys"):
        refs = re.findall(r"([A-L]) Q(\d+) · ([A-E])", row["booklet_keys"])
        if len(set(a for a, _, _ in refs)) != 4 or any(
            keys.get((cycle, a), "")[int(n)-1:int(n)] != value for a, n, value in refs
        ):
            return "series_conflict"
    return "matched"


def subjects(bank):
    """Latent semantic analysis, excluding self from each vote. Suggestions only."""
    docs = bank.stem_en + " " + bank.option_a + " " + bank.option_b
    with threadpool_limits(limits=1):
        x = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2).fit_transform(docs)
        z = normalize(TruncatedSVD(n_components=128, random_state=17).fit_transform(x))
        distances, neighbors = NearestNeighbors(n_neighbors=7, algorithm="brute").fit(z).kneighbors()
    labels = bank.subject_id.to_numpy()
    for i, (dist, ids) in enumerate(zip(distances, neighbors)):
        suggested, votes = Counter(labels[ids]).most_common(1)[0]
        rules = [k for k, pattern in RULES.items() if k != labels[i] and re.search(pattern, docs.iloc[i], re.I)]
        if votes >= 6 and dist[5] < 1 and suggested != labels[i]:
            rules.append(f"semantic:{suggested}:{votes}/7")
        yield "|".join(rules)


def calculate(stem):
    """Return independently computed answer text, never use the key as input."""
    m = re.fullmatch(r"How many (?:numbers|integers) between (\d+) and (\d+) are divisible by (\d+), (\d+) and (\d+)\?", stem)
    if m:
        a, b, *factors = map(int, m.groups())
        if 0 < b-a <= 1000000 and min(factors):
            return str(sum(all(i % f == 0 for f in factors) for i in range(a+1, b)))
    m = re.fullmatch(r"The population of a town is (\d+). If it increases annually at the rate of (\d+)%, then what will be its population after two years\?", stem)
    if m:
        n, rate = map(int, m.groups())
        value = n * (100+rate)**2
        if not value % 10000:
            return str(value // 10000)
    m = re.fullmatch(r"Given that (\d+)x\+(\d+)y=(\d+) (\d+)x \+(\d+)y = (\d+) then x and y are respectively", stem)
    if m:
        a,b,c,d,e,f = map(int,m.groups())
        det = a*e-b*d
        if det and not (c*e-b*f)%det and not (a*f-c*d)%det:
            return f"{(c*e-b*f)//det} and {(a*f-c*d)//det}"
    m = re.fullmatch(r"The difference between the squares of two numbers is (\d+) and the sum of the numbers is (\d+). The numbers are .*", stem)
    if m:
        diff, total = map(int,m.groups())
        if total and not diff%total and not (total+diff//total)%2:
            return f"{(total+diff//total)//2}, {(total-diff//total)//2}"
    if stem == 'The missing number in the sequence 4, 18, 48, 100, ?, 294, 448 is':
        return str(5 * 6**2)
    if stem == 'Mohan can do a bit of work in 25 days which can be completed by Sohan in 20 days. Both together work for 5 days and afterward Mohan leaves off. How long will Sohan take to complete the remaining work?':
        return f"{20 - 5*(1+20/25):g} days"
    if stem == 'A clock is started at 12:00 noon. By 10 minutes past 5:00, the hour hand has turned through':
        return f"{(5*60+10)/2:g}º"
    if stem == 'In a mixture of 70 kg, the ratio of sand and cement is 4:1. How much sand should be added to the mixture so that the ratio of sand and cement in it becomes 6 : 1?':
        return f"{70*(6-4)//(4+1)} kg"
    if stem == 'Shashi loses 25% by selling oranges at the rate of Rs 150 per dozen.At what rate should she sell then to get a profit of 20%?':
        return f"Rs {150*120//75} per dozen"
    if stem == 'A 140 m train travels at 60 km/h parallel to a dog running at 18 km/h in the same direction. How long does the train take to pass the dog?':
        return f"{140*36//(10*(60-18))} seconds"
    if stem == 'What are those two natural numbers whose product is 2400 and the sum of whose squares is 5200?':
        return next(f"{x}, {2400//x}" for x in range(1,73) if 2400%x==0 and x>=2400//x and x*x+(2400//x)**2==5200)
    if stem == 'What is the sum of n + 1/3 for n = 1, 2, …, 15?':
        return str(sum(range(1,16))+15//3)
    if stem == 'Two trains, each of length 150 meters, are moving in opposite directions with equal speed of 90 km per hour. The time taken by the trains to cross each other will be :':
        return f"{2*150*36//(10*2*90)} seconds"
    if stem == 'The number of ways in which 12 identical pens can be distributed between two students, if each student is to get at least two pens, is :':
        return str(sum(1 for k in range(13) if min(k,12-k)>=2))
    if stem == 'If the radii of circles A and B are in the ratio 1.5 : 1, then the areas of the circles A and B will be in the ratio :':
        return f"{1.5**2} : 1"
    if stem == 'If x² – y² = 7 and x – y = 1, then the length of a diagonal of a rectangle with length and width respectively x cm and ycm will be:':
        return f"{((7+1)**2/4+(7-1)**2/4)**0.5:g} cm."
    if stem == 'In a class of 80 students, 60% students play carrom, 45% play chess and 10% students neither play carrom nor chess. The number of students who play only chess is':
        return str(80*(100-10-60)//100)
    if stem.endswith("15, 20, 32, 62, 118, 248, ?"):
        terms = [15]
        for i, prime in enumerate([2, 3, 5, 7, 11, 13]):
            terms.append(terms[-1] + prime**2 + 2*i + 1)
        if terms[:-1] == [15,20,32,62,118,248]:
            return str(terms[-1])
    return ""


def approved(row, record):
    if not record or record.get("sha256") != fingerprint(row):
        return False
    source = urlsplit(record.get("source", ""))
    host = source.hostname or ""
    reviewers = [str(record.get(k, "")).strip().casefold() for k in ("author", "reviewer")]
    return bool(source.scheme == "https" and host.endswith((".gov.in", ".gov", ".nic.in", ".ac.in", ".int"))
                and source.path.strip("/") and all(reviewers) and len(set(reviewers)) == 2
                and record.get("answer") == row.get("option_"+row["correct_option"].lower())
                and record.get("explanation") == row["explanation_text"].strip()
                and len(record.get("rationale", "").strip()) >= 40
                and record.get("verdict") == "approved" and record.get("locator", "").strip()
                and row["explanation_text"].strip())


def audit(bank):
    holds = held_question_ids()
    keys = final_keys()
    decisions = pd.read_csv(REG / "classification_review.csv", keep_default_na=False)
    if not decisions.question_id.is_unique:
        raise ValueError("Duplicate classification decisions")
    signatures = decisions.set_index("question_id").classification_hash.to_dict()
    reviews = {}
    for line in (REG / "content_reviews.jsonl").read_text("utf8").splitlines():
        record = json.loads(line)
        reviews[record["question_id"]] = record
    references = pd.read_csv("tests/qb_key_reference.csv").set_index("question_id").reviewed_key.to_dict()
    if not bank.question_id.is_unique or not set(references).issubset(bank.question_id):
        raise ValueError("Duplicate ID or missing QB record")
    if missing := holds.difference(bank.question_id):
        raise ValueError(f"Unknown question IDs in release holds: {sorted(missing)}")
    current = fresh_ca_mask(bank)
    for row, suggestion, fresh in zip(bank.to_dict("records"), subjects(bank), current):
        uid = row["question_id"]
        enabled = row["is_active_practice"] != False and not row["wp43_quarantined"] and uid not in holds
        key = reconcile(row, keys)
        errors = list(evaluate_question(row).hard_errors)
        if key not in {"matched", "unmapped"}:
            errors.append(key)
        if uid.startswith("QB_") and references.get(uid) != row["correct_option"]:
            errors.append("qb_key_conflict")
        value = calculate(row["stem_en"])
        answer = row.get("option_"+row["correct_option"].lower())
        if value and value != answer:
            errors.append("calculation_conflict")
        if row["explanation_text"]:
            flags = explanation_garble_flags(row)
            # Long technical names can trigger the OCR heuristic without a word join.
            if "explanation_merged_words" in flags and all(
                word.lower() in {"cyclotetramethylene", "institutionalization",
                                 "polytetrafluoroethylene", "tetrafluoroethylene",
                                 "buckminsterfullerene", "electroencephalogram"}
                for word in re.findall(r"[A-Za-z]{19,}", row["explanation_text"])
            ):
                flags.remove("explanation_merged_words")
            errors.extend(flags)
        if row["is_72nd_ca_counterpart"] and not fresh:
            errors.append("expired_or_missing_evidence")
        reviewed = signatures.get(uid) == classification_hash(row)
        yield dict(subject_reviewed=reviewed, pending_subject=bool(suggestion and not reviewed),
                   question_id=uid, sha256=fingerprint(row), release_sha256=release_fingerprint(row),
                   active=enabled, held=uid in holds, official=key,
                   subject=row["subject_id"], check_subject=suggestion, calculation=value,
                   explanation=bool(row["explanation_text"].strip()),
                   approved=approved(row, reviews.get(uid)), errors="|".join(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--base")
    args = parser.parse_args()
    report = pd.DataFrame(audit(read_bank())).set_index("question_id")
    Path("outputs").mkdir(exist_ok=True)
    report.to_csv("outputs/content_audit.csv", columns=["sha256", *[c for c in report if c != "sha256"]])
    live = report[report.active]
    print(live.official.value_counts(), "flags", live.check_subject.ne("").sum(), "pending subjects", live.pending_subject.sum(),
          "computed", live.calculation.ne("").sum(), "missing explanations", (~live.explanation).sum(),
          "errors", live.errors.value_counts().head(10), "approved", live.approved.sum())
    if args.base and not args.strict:
        import io
        previous = pd.concat([pd.read_parquet(io.BytesIO(subprocess.check_output(
            ["git","show",f"{args.base}:data/processed/{b}.parquet"]))).fillna("")
            for b in BANKS], ignore_index=True).fillna("")
        baseline_holds = subprocess.check_output(["git", "ls-tree", args.base, "--", HOLD_REGISTRY])
        previous_holds = (
            parse_holds(subprocess.check_output(["git", "show", f"{args.base}:{HOLD_REGISTRY}"])
                        .decode("utf-8").splitlines())
            if baseline_holds else frozenset()
        )
        live = changed_release_rows(live, previous, previous_holds)
        for name in ("correction_history.jsonl", "content_reviews.jsonl"):
            path = REG / name
            baseline = subprocess.run(["git","show",f"{args.base}:{path.as_posix()}"],
                                      capture_output=True)
            if baseline.returncode == 0 and not path.read_text("utf8").splitlines()[:len(baseline.stdout.splitlines())] == baseline.stdout.decode().splitlines():
                raise SystemExit(f"History changed in {path}")
    if args.strict or args.base:
        blocked = live[live.errors.ne("") | ~live.approved]
        if len(blocked):
            raise SystemExit(f"Blocked {len(blocked)} rows. See outputs/content_audit.csv")


if __name__ == "__main__":
    main()
