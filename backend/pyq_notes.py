"""Local, reusable CCE evidence index. Never infer correct options from distractors."""
import csv
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from core.priorities import history

ROOT = Path(__file__).resolve().parents[1]
STOP = set("give please make what does with this from your bpsc exam oriented provide revision notes reverse engineer engineering pyqs high yield prelims questions topic explain study detailed analysis prepare important related about".split())


def tokens(text):
    return set(re.findall(r"[a-z0-9]{4,}|[\u0900-\u097f]+", text.lower())) - STOP


@lru_cache(maxsize=1)
def index():
    def read(name):
        with (ROOT/name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    units = {r["unit_id"]:r["unit_name"] for r in read("data/registry/unit_registry.csv")}
    labels = {r["question_id"]:r for r in history(ROOT)[-1] if r["status"] in ("curated","corpus_only")}
    rows = []
    for r in read("data/processed/bpsc_classified_corpus.csv"):
        cycle = r["exam_cycle"]
        qid = cycle+"_Q"+r["q_num"]
        if qid not in labels:
            continue
        meta = labels[qid]
        stem = " ".join(r["question_text"].split())
        options = [" ".join(r["option_"+k].split()) for k in "abcd"]
        rows.append((qid, cycle, meta["unit_id"], meta["subtopic_id"], stem, options, tokens(stem)))
    names = {r["subtopic_id"]: r["subtopic_name"] for r in read("data/registry/subtopic_registry.csv")}
    return units, rows, names


def anchors(query, bank):
    units, rows, names = index()
    words = tokens(query)
    unit = next((u for u,n in units.items() if n.lower() in query.lower()), None)
    bihar = "bihar" in words and {"modern", "history"} <= words
    matches = []
    for qid, cycle, uid, leaf, stem, options, bag in rows:
        overlap = len(words & bag)
        if bihar:
            if not uid.startswith("HIS_") or not re.search(
                r"champaran|kunwar singh|bihar|patna|rajendra prasad|jayaprakash|hazaribagh|sahajanand",stem,re.I):
                continue
            if uid in {"HIS_ANCIENT", "HIS_MEDIEVAL"}:
                continue
        elif unit:
            if uid != unit:
                continue
        elif not words or overlap < min(2,len(words)):
            continue
        matches.append((overlap,cycle,qid,leaf or uid,stem,options))
    if not matches:
        return ""
    matches.sort(reverse=True)
    cycles = sorted({r[1] for r in matches})
    recent = [r for r in matches if int(r[1][:2]) >= 68]
    negative = re.compile(r"\b(not|incorrect|except|false|wrongly)\b", re.I)
    n = sum(bool(negative.search(r[4])) for r in recent)
    lines = ["### PYQ evidence", f"- {len(matches)} matching stems across {len(cycles)} papers. "
             f"{len(recent)} from the 68th onward, including {n} with negative wording.",
             "- Papers · "+", ".join(cycles)+". Both 70th sittings are separate here.",
             "### What the examiner asks"]
    themes = Counter(m[3] for m in matches if m[3] in names)
    lines[3:3] = [f"- **{names[k]}** · {count} matching questions in {len({r[1] for r in matches if r[3]==k})} papers"
                  for k, count in themes.most_common(3) if count > 1]
    ids = {m[2] for m in matches}
    lookup = {r.question_id:r for r in bank[bank.question_id.isin(ids)].itertuples()} if hasattr(bank, "question_id") else {}
    used, prompts, distractors = Counter(), [], []
    for _,cycle,qid,leaf,stem,options in matches:
        if used[leaf] >= 2 or len(stem)>430:
            continue
        used[leaf] += 1
        row = lookup.get(qid)
        fact = ""
        if row is not None:
            key = str(row.correct_option).lower()
            if key in ("a","b","c","d","e"):
                answer = str(getattr(row, "option_"+key, "")).strip()
                if answer and answer.lower() != "nan":
                    fact = f" **Bank answer** · {answer[:140]}"
                    if not distractors:
                        distractors = [str(getattr(row, "option_"+k, ""))[:80] for k in "abcd" if k != key]
        lines.append(f"- **{qid}** · {stem}"+fact)
        prompts.append(stem)
        if len(prompts) == 4:
            break
    lines.append("### Distractor check")
    if distractors:
        lines.append("- Other choices from the keyed example · "+" / ".join(distractors)+". Verify each separately before learning it.")
    lines.append("- Underline NOT or EXCEPT before choosing. Swap a date, person or institution and explain why the answer changes.")
    if prompts:
        lines.extend(["### Closed-book recall", *["- "+s for s in prompts[:2]]])
    return "\n".join(lines)


def structure(text):
    """Recover section breaks when a model flattens markdown into one line."""
    text = re.sub(r"(?<=[.!?।:])\s+(?=\d{1,2}[.)]\s+[^\d])", "\n", text.strip())
    text = re.sub(r"(?i)\s+(?=(?:quick recall prompts?|memory hooks?|exam traps?|key facts):)", "\n\n### ", text)
    text = re.sub(r"(?<=\s)(?=(?:P|Q)\d{1,2}: )", "\n- ", text)
    text = re.sub(r"(?m)^\d{1,2}[.)]\s+", "- ", text)
    if not text.startswith("#"):
        text = "### Revision notes\n"+text
    return re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text)


def history_outline(query):
    if tokens(query) - {"bihar", "modern", "history", "overview", "short", "summary"} or not {"bihar", "modern", "history"} <= tokens(query):
        return ""
    return """### Modern Bihar · Three turning points
- **1857 · Jagdishpur** — Kunwar Singh led rebel forces in Shahabad. Connect his estate at Jagdishpur with the siege at Arrah.
- **1912 · Provincial reorganisation** — Bihar and Orissa separated from Bengal together. Orissa became a separate province later.
- **1917 · Champaran** — Indigo cultivator Rajkumar Shukla persuaded Gandhi to investigate. Under tinkathia, tenants had to plant indigo on three twentieths of their land.
### Exam traps
- **Place vs event** — Jagdishpur was Kunwar Singh’s base. Champaran points to an agrarian struggle.
- **Person vs role** — Shukla brought the grievance to Gandhi. Gandhi investigated and led the satyagraha.
### Recall
- Which event followed the provincial reorganisation by five years?
- What fraction of the holding did tinkathia cover?
### Sources
- Ministry of Culture · Dictionary of Martyrs, vol. 4, Kunwar Singh
- Bihar Foundation · History of Bihar
- PIB · Hundred years of Champaran Satyagraha, 7 April 2017"""
