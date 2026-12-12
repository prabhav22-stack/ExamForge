"""Blind retrieval of supporting and conflicting passages. No auto-approval."""
from pathlib import Path
import re

import pandas as pd
import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer

CONSTITUTION = "https://www.legislative.gov.in/static/uploads/2025/07/ca7ce5c746fa7480804bbdeb6cb704f0.pdf"


def references():
    booklets = pd.read_parquet("data/processed/booklet_index.parquet")
    for row in booklets.itertuples():
        text = " ".join(row.clean_text.split())
        for start in range(0, len(text), 430):
            yield row.pdf_name, str(row.page_start)+"-"+str(row.page_end), text[start:start+620]
    path = Path("outputs") / CONSTITUTION.split("/")[-1]
    if path.exists():
        with pymupdf.open(path) as doc:
            for page in doc:
                yield CONSTITUTION, str(page.number+1), " ".join(page.get_text().split())


def norm(text):
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


def scan(questions, corpus):
    model = TfidfVectorizer(ngram_range=(1,2), stop_words="english", sublinear_tf=True)
    matrix = model.fit_transform([t for _, _, t in corpus])
    texts = [norm(t) for _, _, t in corpus]
    for row in questions.itertuples():
        scores = (matrix @ model.transform([row.stem_en]).T).toarray().ravel()
        top = scores.argsort()[::-1][:5]
        answers = {letter: norm(getattr(row,"option_"+letter.lower())) for letter in "ABCD"}
        hints = {}
        for i in top:
            if scores[i] < .12:
                continue
            hits = [k for k,v in answers.items() if len(v.strip()) >= 4 and v in texts[i]]
            if len(hits) == 1:
                hints.setdefault(hits[0], i)
        idx = next(iter(hints.values()), top[0])
        letter = next(iter(hints)) if len(hints)==1 else ""
        # Negations and multi-statement items cannot be resolved by word overlap.
        if re.search(r"\b(not|except|incorrect|false|match|statements|wrong)\b",row.stem_en,re.I):
            letter = ""
        yield dict(question_id=row.question_id, candidate=letter, source=corpus[idx][0],
                   pages=corpus[idx][1], similarity=round(scores[idx],4))


def main():
    bank = pd.read_parquet("data/processed/qb_practice_bank.parquet")
    blind = bank[["question_id","stem_en","option_a","option_b","option_c","option_d"]]
    result = pd.DataFrame(scan(blind, list(references())))
    result = result.merge(bank[["question_id","correct_option"]],validate="one_to_one")
    result["status"] = "unresolved"
    result.loc[result.candidate.eq(result.correct_option),"status"] = "possible_support"
    result.loc[result.candidate.ne("") & result.candidate.ne(result.correct_option),"status"] = "inspect_conflict"
    print(result.status.value_counts())
    result.to_csv("outputs/qb_reference_scan.csv",index=False)


if __name__ == "__main__":
    main()
