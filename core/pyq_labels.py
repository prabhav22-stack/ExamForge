"""Text-bound PYQ adjudications shared by forecasts and practice releases."""
import csv
from hashlib import sha256
from pathlib import Path


def label_key(row):
    fields = ("question_id", "subject_id", "unit_id", "subtopic_id", "stem_en",
              "option_a", "option_b", "option_c", "option_d", "option_e")
    text = "\x1f".join(" ".join(str(row.get(k, "")).split()) for k in fields)
    return sha256(text.encode()).hexdigest()


def read_decisions(root: Path):
    reg = root / "data/registry"

    def read(name):
        with (reg / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    units = {r["unit_id"]: r["subject_id"] for r in read("unit_registry.csv")}
    topics = {r["subtopic_id"]: r["unit_id"] for r in read("subtopic_registry.csv")}
    decisions = {}
    for r in read("pyq_labels.csv"):
        qid, sid, uid, tid = (r[k] for k in ("question_id", "subject_id", "unit_id", "subtopic_id"))
        if not qid or qid in decisions or not r["evidence"] or r["source"] not in {"curated", "corpus"}:
            raise ValueError(f"Invalid PYQ decision: {qid}")
        if sid in {"STATIC_GK", "REVIEW"}:
            if uid or tid or not r["practice_hold"]:
                raise ValueError(f"Invalid unranked decision: {qid}")
        elif units.get(uid) != sid or (tid and topics.get(tid) != uid):
            raise ValueError(f"Invalid taxonomy for {qid}")
        decisions[qid] = r
    return decisions


def check_source(row, decision):
    if label_key(row) != decision["source_hash"]:
        raise ValueError(f"Source changed, recheck PYQ label: {decision['question_id']}")


def apply_practice_labels(bank, root, unit_refs, topic_refs):
    """Retain the immutable editorial source. Never reactivate an archived or held row."""
    if not (root / "data/registry/pyq_labels.csv").exists():
        return bank
    decisions = read_decisions(root)
    bank = bank.copy()
    if not bank.question_id.is_unique:
        raise ValueError("Duplicate question ID in curated PYQs")
    positions = {qid: i for i, qid in bank.question_id.items()}
    records = bank.fillna("").set_index("question_id", drop=False).to_dict("index")
    for qid, decision in decisions.items():
        if decision["source"] != "curated":
            continue
        if qid not in positions:
            raise ValueError(f"Missing reviewed PYQ: {qid}")
        i = positions[qid]
        row = records[qid]
        check_source(row, decision)
        sid, uid, tid = (decision[k] for k in ("subject_id", "unit_id", "subtopic_id"))
        for key in ("subject_id", "unit_id", "subtopic_id"):
            bank.at[i, key] = decision[key]
        if uid != row["unit_id"] or tid != row["subtopic_id"]:
            bank.at[i, "booklet_refs"] = topic_refs.get(tid) or unit_refs.get(uid) or "EXTERNAL_PREP"
            if "booklet_keys" in bank:
                bank.at[i, "booklet_keys"] = ""
        if sid == "BIHAR_SPECIAL" or uid == "CA_BIHAR_STATE" or tid == "CA_BUD_BIHAR_BUDGET_SURVEY":
            bank.at[i, "is_bihar_context"] = True
        if decision["practice_hold"]:
            bank.at[i, "is_active_practice"] = False
            bank.at[i, "qa_disposition"] = "QUARANTINE"
        elif sid == "CURRENT_AFFAIRS" and not row.get("is_72nd_ca_counterpart") and row.get("is_active_practice"):
            bank.at[i, "is_active_practice"] = False
            bank.at[i, "qa_disposition"] = "CA_ELIMINATED_OBSOLETE"
    return bank
