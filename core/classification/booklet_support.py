"""Optional evidence from revision text, separate from the PYQ anchor bank."""
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

from core.classification.syllabus_review import clean, profile, question_text, taxonomy


class RevisionEvidence:
    def __init__(self, root):
        proc = root / "data/processed"
        manifest = json.loads((proc/"booklet_manifest.json").read_bytes())
        mapping = yaml.safe_load((root/"data/registry/booklet_chapter_map.yaml").read_bytes())["booklets"]
        sources = {r["booklet_id"]: r for r in manifest["booklets"]}
        self.verified = []
        for key, src in sources.items():
            if src["pdf_name"] != mapping[key]["pdf_name"]:
                raise ValueError(f"Unmapped PDF: {key}")
            path = root/"Prelims revision booklets"/src["pdf_name"]
            if path.exists():
                if sha256(path.read_bytes()).hexdigest() != src["sha256"]:
                    raise ValueError(f"Re-index changed PDF: {key}")
                self.verified.append(key)

        registry = taxonomy(root)
        units = {r["unit_id"]:r["subject_id"] for r in registry[1]}
        leaves = {r["subtopic_id"]:r["unit_id"] for r in registry[2]}
        corpus = pd.read_parquet(proc/"booklet_index.parquet")
        if len(corpus) != manifest["total_chunks"] or set(corpus.booklet_id) != set(sources):
            raise ValueError("Booklet index differs from manifest")
        docs, groups, refs = [], [], []
        self.skipped = 0
        for r in corpus.itertuples():
            source = sources[r.booklet_id]
            chapter = mapping[r.booklet_id]["chapters"][r.chapter_num]
            if source["pdf_name"] != r.pdf_name or units[chapter["unit_id"]] != chapter["subject_id"]:
                raise ValueError(f"Inconsistent chapter {r.chunk_id}")
            # Reject residual question-style chunks in the cleaned curriculum.
            if re.search(r"\?|\b(?:pyqs?|which of the following|previous year questions?)\b", r.clean_text, re.I):
                self.skipped += 1
                continue
            words = clean(r.clean_text).split()
            for start in range(0,len(words),72):
                block = words[start:start+96]
                if len(block) < 12:
                    continue
                docs.append(" ".join(block))
                groups.append(chapter)
                refs.append((r.booklet_id, r.chapter_num, r.page_start, r.page_end))
        self.refs = refs
        self.vectorizer = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, strip_accents="unicode")
        self.passages = self.vectorizer.fit_transform(docs)
        profiles = self.vectorizer.transform([profile(r) for r in registry[2]])
        affinities = (self.passages @ profiles.T).toarray()
        self.locations = []
        codes = [{r[k+"_id"]:j for j,r in enumerate(rows)}
                 for k,rows in zip(("subject","unit","subtopic"),registry)]
        for i,ch in enumerate(groups):
            topics = ch["subtopic_ids"]
            local = np.array([affinities[i,codes[2][k]] for k in topics])
            # Allow secondary units only via their own canonical child.
            paths = [(1, codes[1][ch["unit_id"]], 1.), (0,codes[0][ch["subject_id"]],1.)]
            for tid,v in zip(topics,local):
                strength = 1. if len(topics)==1 else v/(local.max()+.025)
                uid = leaves[tid]
                paths.extend([(2,codes[2][tid],strength),(1,codes[1][uid],strength)])
            self.locations.append(paths)
        self.sizes = list(map(len,registry))
        self.sources = sources

    def match(self, queries):
        scores = [np.zeros((len(queries),n)) for n in self.sizes]
        links = []
        vectors = self.vectorizer.transform([question_text(q) for q in queries])
        similarity = (vectors @ self.passages.T).tocsr()
        for i in range(len(queries)):
            start,end = similarity.indptr[i:i+2]
            values = similarity.data[start:end]
            link = {}
            for pos in np.argsort(-values)[:8]:
                v = float(values[pos])
                if v < .075:
                    break
                j = similarity.indices[start+pos]
                if not link:
                    book,ch,first,last = self.refs[j]
                    link = dict(booklet=book,pdf=self.sources[book]["pdf_name"],
                                chapter=ch,pdf_start=first,pdf_end=last,
                                similarity=round(v,4))
                for level,idx,w in self.locations[j]:
                    scores[level][i,idx] = max(scores[level][i,idx], v*w)
            links.append(link)
        return np.column_stack(scores),links
