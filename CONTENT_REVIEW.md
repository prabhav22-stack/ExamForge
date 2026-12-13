# ExamForge content review

Run commands from the repository root. Never use the printed QB key as independent evidence.

## Reconcile and triage

Run `python -m scripts.content_audit`. Open `outputs/content_audit.csv` and filter by errors, check_subject and missing explanation. Semantic votes suggest a review and never change labels. A blank calculation means no solver applied.

Each series in data/registry/final_keys.csv contains 150 letters in that series' own numbering. A dash denotes deletion. The 66th, 67th re-exam, 68th and 69th tables list the commission URLs. The later three list original local PDF paths. Do not infer an equivalent question number in another series. Only explicit mappings such as the 68th booklet references can be cross-checked across sets. Cancelled papers, older items without keys and editorial material remain unmapped.

## Independent review

1. Run `python -m scripts.review_content export outputs/blind.jsonl`. Give the reviewer the stem and options without the stored key. Work in small JSONL batches. Record the exact answer text, named author, authoritative HTTPS source, page or table locator and an original rationale. Preserve the fingerprint.
2. Optionally run `python -m scripts.source_drafts passages.jsonl outputs/proposals.jsonl AUTHOR_MODEL CHECKER_MODEL` with two installed local Ollama models. Supply a curated reference corpus of JSON lines with source, locator and text. Both models receive choices without the stored key. The checker must cite a different host. Model output is a suggestion. A quoted substring alone cannot prove a claim. Only advance manually reviewed, supported records. Use a new output filename when changing the corpus.
3. Run `python -m scripts.review_content draft batch.jsonl` on completed evidence. Investigate conflicting answers. Preserve original choices and edits in scripts/qb_corrections.json. Apply the proposed explanation to the actual bank and its rebuild inputs. Append a correction event with before, after, date, question_id and source to data/registry/correction_history.jsonl.
4. Have a different reviewer check the entire draft against the cited document, including distractors, subject and dates. Enter reviewer and verdict approved only after sign-off. Run `python -m scripts.review_content sign batch.drafts.jsonl`. Sign-off records are attestations. GitHub review permissions must establish reviewer identity.
5. Run `python -m scripts.content_audit --base HEAD` for working tree changes or `python -m scripts.content_audit --strict` for the full active bank. Strict mode intentionally fails during the backlog. Require the Question quality audit check in GitHub branch protection and restrict deployments to passing commits. A workflow alone cannot stop direct deployment from an unprotected branch.

Questions in `data/registry/release_holds.csv` remain in the source banks and blind review exports. Practice, mocks, and revision exclude them. Once the exact question and explanation have independent sign-off, remove its entry from the hold registry. The CI gate treats removal as a release and requires the signed review even when the question row is unchanged.

## Monthly sources and reports

Run `python -m scripts.monthly_ca` or dispatch Question quality. The first-of-month workflow uploads a review artifact. Local runs deduplicate by URL. Check dates against the original publication. A discovery date does not establish an event date. Reject stale links, navigation pages and unsupported claims. Only add reviewed questions with an event date, verification date and source. The collector never publishes automatically.

Learner reports are separate UUID events in the user's existing ledger. Keep personal data out of the public registry. Link corrections to relevant issue IDs where appropriate. Durable retention of learner reports requires persistent ledger storage.
