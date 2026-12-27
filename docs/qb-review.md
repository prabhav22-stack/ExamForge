# ExamForge question review

Run the commands from the repository root with Python and the project plus content_engine/requirements.txt dependencies installed. The workbench is local. Its SQLite database, source text, queue and snapshots live under outputs/qb-master/workbench. These files are ignored by Git and Vercel. Back up this directory together with individual-verification.csv and the bank before changing machines.

## Prepare

The current checkout already has a review ledger. On a fresh checkout without a ledger or database, run `python -m tools.qb_review init` once to audit the bank and queue rows without source links. It cannot reconstruct prior signoffs. Restore the local ledger and workbench instead to keep those signoffs.

```powershell
python -m tools.audit_remaining_qb
python -m tools.qb_review prepare --size 25
python -m tools.qb_review status
python -m tools.qb_review export
```

Preparation adds missing pending IDs only. It compares the audit snapshot with queued content and stops on conflicts. Regenerate the audit after outside edits. Avoid editing the bank or ledger during an integration. The queue CSV groups questions by subject and shared wording, starting batches with flagged items. Similarity compares character sequences within a subject. A similar question can have opposite polarity. Never transfer a verdict between IDs.

## Research and assign

```powershell
python -m tools.qb_review cache https://www.imf.org/en/about/factsheets/imf-at-a-glance https://hdr.undp.org/data-center/human-development-index
python -m tools.qb_review search "special drawing rights"
python -m tools.qb_review claim economics-1 outputs/qb-master/econ-1.json --subject ECONOMY
python -m tools.qb_review claim science-1 outputs/qb-master/sci-1.json --subject SCIENCE
```

Choose authoritative URLs from online research. The cache downloads supplied HTTPS URLs in parallel, checks redirects against trusted domains and indexes text from PDFs and HTML. Use --refresh to replace a changed source. This invalidates citations against the previous text. Failed downloads need another authoritative source or a later retry. Check dates and confirm that each page is genuine and relevant. Search results and extracted sentences are leads only. HTML pages use page 1.

Each reviewer gets one outstanding batch. Claiming again with the same name and a new filename resumes unsubmitted items. Local edits remain in the packet until submitted. Use `release economics-1` to free unfinished assignments. Separate processes must share the same SQLite file. Work on unique packet filenames.

## Record one decision per question

Keep original fields unchanged. Set decision to Supported, Revised, Ambiguous, Outdated or Unverifiable. Leave it empty to defer. Explain the reasoning in evidence. For Supported and Revised, write a specific assessment under each checks field for the stem, A through D, key, explanation, uniqueness and topic fit. Include dates for changing facts. Check negations, matching lists, calculations and references to option letters under shuffling.

For citations, copy url, page and hash from a cached result, then add excerpt with a short exact passage of at least 20 characters. Include further citations for unrelated claims. For Revised, enter only corrected fields in changes. For example, a replacement key uses `{"key":"C"}`. A correction must preserve the learning objective. Keep uncertain rows unresolved if evidence is insufficient. Unresolved decisions enter the review ledger and do not change production availability.

```powershell
python -m tools.qb_review submit outputs/qb-master/econ-1.json
python -m tools.qb_review status
python -m tools.qb_review show QB_ET-0598
```

A second reviewer checks the evidence and proposed wording for every revision, then runs `python -m tools.qb_review approve ID REVIEWER "specific findings"`. Names are local labels, not authenticated identities. Use `reopen ID` to archive a submitted decision and return the question to the queue before integration.

## Preview and integrate

```powershell
python -m tools.qb_review apply
python -m tools.qb_review apply --commit
```

Review workbench/preview.json before committing. The second command updates local files only. It snapshots the previous ledger and qb_audited.json, applies all ready decisions, runs the live bank audit and regression tests, and restores the two files if validation fails. A changed answer letter may also require an independently reviewed update to the repository's key regression fixture. No fixture is edited automatically.

After interruption, inspect the timestamped snapshot and current changes before restoring. To undo the most recent integration with no intervening edits, restore both files from its snapshot, rerun tools.audit_remaining_qb, then reopen any rejected decisions before applying again. Older integrations require a selective merge. SQLite preserves submitted reviews across a rollback.

## Antigravity on Windows

Open the same ExamForge folder in Antigravity IDE. Ask the agent to “Use examforge-qb to show verification progress” or “Use examforge-qb to review one HISTORY batch and leave corrections for independent review.” For direct terminal access run `.\tools\qb-review.cmd` for status or `.\tools\qb-review.cmd --help` for commands. Quote URLs containing shell punctuation.

The launcher uses EXAMFORGE_PYTHON if set to a Python executable path, then .venv-content, .venv, or python.exe on PATH. For a new environment install dependencies with `python -m pip install -r requirements-local.txt -r content_engine/requirements.txt` in that interpreter. In a Linux or remote workspace use `python -m tools.qb_review` with the same arguments. The ignored local queue and sources do not sync through GitHub.

## Low-quota classification

Run these from the repository root. The dry runs and local classification use no model quota.

    python -m tools.qb_precache --dry-run
    python -m tools.qb_triage
    python -m tools.qb_stage3_judge --bucket A --dry-run

Remove the first dry-run flag to cache public documents. Classification ranks passages in batches using TF-IDF over the question and all four options. It checks answer overlap within the selected excerpt. A is a review candidate, B needs more research, and C needs closer inspection. No bucket proves an answer. Use --fts for small targeted runs and a separate --out-dir for partial runs to preserve the full queue.

Stage 3 without --dry-run sends questions and excerpts to Gemini and can consume API quota. Use --limit and --batch-size to bound the run. --submit imports saved results locally. Confirm independent approval before applying. The committed review index restores recorded supported and unresolved statuses on fresh initialization only for matching content fingerprints. Full reviewer notes and source text remain local.
