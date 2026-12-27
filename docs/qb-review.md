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

Remove the first dry-run flag to cache public documents. Classification uses a local inverted index with rarity weights. It searches the stem, explanation and all four options, then checks answer overlap against actual excerpts. It diverts negations, date-sensitive wording, compound prompts and potentially competing choices to inspection. A is a review candidate, B needs more research, and C needs closer inspection. No bucket proves an answer. Use --fts for small targeted runs. Subject and limit filters write under triage/subset unless an alternative --out-dir is given. Use --rebuild to force a new ranking. Hashes cover code, source text, question content and completed reports. An unchanged run reuses the reports. A single job change reuses other rankings while changes to the source index invalidate all rankings.

Under outputs/qb-master/workbench/triage, bank.csv lists the action for every ID from full-audit.csv. Revisit means a past review was unresolved. research.csv groups weak matches by subject and shared search terms. Check each ID separately. summary.json describes the last generated classification. These reports stay local.

Stage 3 without --dry-run sends questions and excerpts to Gemini and can consume API quota. By default it sends at most one request for 25 questions with no automatic retries. --max-calls caps request count, not token usage. --max-calls 0 sends nothing. Use --limit and --batch-size for smaller packets. It skips assigned and checkpointed items, stale questions and missing or weak excerpts. --submit imports saved results locally. Confirm independent approval before applying. The committed review index restores recorded supported and unresolved statuses on fresh initialization only for matching content fingerprints. Full reviewer notes and source text remain local.

## Optional local evidence models

Use Python 3.12 on Windows for the isolated retrieval environment. From the project root, run these setup commands once. Installation and model setup download software and public weights. No question data is needed for setup.

    py -3.12 -m venv scratch/qb-env
    $qb = ".\scratch\qb-env\Scripts\python.exe"
    & $qb -m pip install -r tools/requirements-qb-local.txt
    & $qb -m tools.qb_local_models setup --engine flashrank
    & $qb -m tools.qb_local_models setup --engine fastembed

The virtual environment and weights live in ignored scratch folders. Use this environment only for retrieval, extraction and local benchmarks. Use the main project environment for preparation, review submissions and integration.

    $qb = ".\scratch\qb-env\Scripts\python.exe"
    & $qb -m tools.qb_triage --local-ranker flashrank
    & $qb -m tools.qb_triage --local-ranker fastembed --subject HISTORY --limit 50
    & $qb -m tools.qb_local_models benchmark --engine flashrank
    & $qb -m tools.qb_local_models benchmark --engine fastembed

FlashRank TinyBERT is the faster option. FastEmbed MiniLM runs a slower semantic comparison. Both preserve the first two keyword results and choose a third lead from the remaining two excerpts. Read local-leads.csv in the triage output directory or its subset folder for filtered runs. The selected lead is excluded from model API requests. Running plain triage without --local-ranker restores the keyword-only reports. The benchmark compares top-three cited URL and page recovery on locally supported reviews. This measures retrieval on familiar examples, not factual correctness or generalization.

Trafilatura runs automatically on newly fetched HTML in this environment. Short or tabular pages fall back to BeautifulSoup. Existing sources stay unchanged until explicitly refreshed. Fetching public sources needs network access. Ranking and benchmarking use the local cache and do not call Gemini or Codex. Model setup is separate from ranking.
