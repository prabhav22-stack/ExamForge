# ExamForge — Deterministic Exam Forecasting, Practice & Study Tutor Platform

ExamForge is a full-stack exam preparation and analytics platform combining a **zero-LLM deterministic forecasting & classification core**, a **FastAPI** API service, and a **Next.js 16 + React 19** interactive study workspace with an AI-assisted **Study Tutor**.

See the [V5 statistical audit and backtest](V5_AUDIT.md) for the recommendation count, benchmark results and open data requirements. In the app, use **Ctrl/⌘ K** to search questions or ask Study Tutor. Open **Syllabus → Forecast → How the forecast works** to compare the research models.

---

## 1. Core Architecture & Key Features

### Study Workspace (`apps/web/`)
- **Today (`/`)**: Daily mixed capsule, pending due reviews, study targets, and quick-launch drills.
- **Practice (`/practice`) & `ExamRunner`**:
  - Timed (`48s/Q` pace or custom duration) and untimed Practice / Learning modes across verified Past-Year Question (`PYQ`), Question Bank (`QB`), and Current Affairs (`CA`) pools.
  - `localStorage` draft backup/recovery (`examforge.draft.<session_id>`), per-question timing, confidence tags (`SURE`, `FIFTY_FIFTY`, `GUESS`), error tagging, rough work pad, stem highlighting, bilingual English/Hindi stem toggle, and post-test `SessionAssessment`.
- **Study Tutor (`/guide`)**:
  - **Structured Custom Test & Mix Builder (1–150 Qs)**: Parses multi-subject allocations and composable filters (`source`, `attempt_status`, `exam_cycles`, timing, `-1/3` negative marking) into an interactive `TestBlueprintCard` backed by `POST /v1/ai/test-blueprint/rebuild`. Strictly enforces **Zero Fabricated MCQs** (every question originates from verified local Parquet banks).
  - **Time-Boxed Study Sprints & Structured Visuals**: Generates `StudySprintPlan` checklists, `ComparisonMatrix` tables with exam-trap callouts, `ChronologicalTimeline` views, and rapid-fire mnemonics.
  - **Local BM25 RAG & Hybrid Bilingual Retrieval**: `LocalStudyRetriever` grounds Notes, Flashcards, and Teach Back over local booklet chunks, PYQ anchors, facts, and verified explanations with English/Hindi/Hinglish term expansion.
  - **Stateful Teach-Back Engine**: Multi-turn `TeachBackState` (`mastery_level` 0–3, covered/missing concepts, misconceptions) with an optional browser Web Speech API (STT/TTS) voice toggle.
  - **Behavioral Autopsy & Option-Elimination Coach**: Analyzes `-1/3` negative-marking skip-vs-attempt decisions and distractor traps, linked directly from reviewed questions (`/guide?qid=...`).
  - **Confirmation-Gated Agentic Actions**: Proposes and executes Vault additions, delayed retests, saved flashcards, study preference updates, and Anki `.apkg` exports via `POST /v1/ai/actions/execute`.
  - **Unified Ask & SSE Streaming**: Unifies `/v1/ai/guide`, `/v1/ai/ask`, and `/v1/ai/ask-ledger`, with live streaming progress on `POST /v1/ai/guide/stream`.
- **Performance (`/performance`)**: Shrunk Bayesian unit/subtopic mastery, pacing & fatigue curves, Current Affairs freshness/themes, **Behavioral Mistake Clusters** (rushed `<15s` misses, `SURE` overconfident misses, negative-stem traps, premature eliminations), and `-1/3` **Expected Mark Yield Calibration** (`mark_ev_table`).
- **Revision Vault (`/revision`)**: Confidence-weighted spaced repetition queue, IST-accurate due filtering, subject filtering & pagination, **Saved Flashcards** deck, **Scheduled Retests**, and Anki `.apkg` deck export (`backend/anki_exporter.py`).
- **Syllabus (`/syllabus`)**: Hierarchical subject/unit/subtopic weightings, **High-Yield Gap** indicators (`gap_score`, `gap_tier`), subtopic-targeted drill launches (`subtopic_id`), and direct **Ask Tutor** deep links.

### Backend & Deterministic Analytics Core (`backend/`, `core/`)
- **Zero-LLM Deterministic Runtime Core (`core/`)**: Past-paper classification, rolling-origin CV evaluators, Dirichlet-Multinomial / Empirical Bayes / hurdle count forecasting, MC/MILP coverage optimization, `ConceptGraph`, and `AttemptStore`.
- **Resilient Persistence (`AttemptStore`)**: Supports Supabase/Neon Postgres JSONB (`DATABASE_URL` with thread-safe locking, `statement_timeout`, and transient recovery), GitHub ledger sync, or local/temp JSON fallback (with read-only filesystem `/tmp` handling).
- **Verified Staging Explanation Overlay**: `core/practice/question_bank.py` cleanly overlays verified explanations from `question_explanations_staging.parquet` (when present) with explicit `explanation_source` and `has_verified_explanation` metadata.
- **Gemini AI Resilience (`backend/ai_coach.py`)**: Env-overridable model chains, `10000`ms default HTTP timeout (`EXAMFORGE_GEMINI_TIMEOUT_MS`), exponential backoff on transient `429`/`503` errors, decoupled Google Search grounding, JSON fence guards, and deterministic offline fallbacks.

---

## 2. Quick Start

### Prerequisites
- Python 3.12+ (`.venv` recommended)
- Node.js 20+ & npm (for `apps/web`)

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt

cd apps\web
npm ci
cd ..\..
```

### 2. Run Locally (Backend + Frontend)
On Windows, you can launch both servers with:
```powershell
.\Start-ExamForge-Web.cmd
```
Or run them separately:
```powershell
# Terminal 1: FastAPI backend (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --reload --port 8000

# Terminal 2: Next.js frontend (http://localhost:3000)
npm --prefix apps\web run dev
```

### 3. Verify & Test
```powershell
# Backend Pytest suites
.\.venv\Scripts\python.exe -m pytest -q

# Frontend checks
cd apps\web
npx tsc --noEmit
npm run lint
npm run build
```

---

## 3. Environment & Deployment Notes

Copy `.env.example` to `.env` (gitignored) and configure as needed:
- `DATABASE_URL`: Optional Postgres session-pooler URL (Supabase/Neon, SSL enabled). If unset, `AttemptStore` falls back to GitHub/local JSON (`EXAMFORGE_PERSONAL_DIR` overrides storage directory).
- `GEMINI_API_KEY`: Optional API key for Study Tutor AI synthesis & `GeminiCoach`.
- `EXAMFORGE_GEMINI_TIMEOUT_MS`: Per-call Gemini timeout in ms (defaults to `10000`).
- `EXAMFORGE_GEMINI_DEEP_MODEL`, `EXAMFORGE_GEMINI_FAST_MODEL`, `EXAMFORGE_GEMINI_FALLBACK_MODELS`: Optional model ID overrides.
- `BACKEND_INTERNAL_URL`: Backend URL used by `apps/web/next.config.ts` rewrites when frontend and backend are deployed separately.
- `vercel.json`: Configures region `bom1` (Mumbai) and `/api/v1/*` rewrites. The backend excludes the frontend tree, ingestion caches and offline exports. Keep both curated and runtime question banks, the forecast source files and `scripts/run_v4_validation.py` for fingerprint checks. The ignored build step compares the last deployed commit with HEAD and builds whenever the comparison is unavailable.

---

## 4. Data & Offline Tooling

- Rebuild the precompiled runtime bank after updating curated bank data or cleanup rules:
  ```powershell
  .\.venv\Scripts\python.exe -m scripts.build_runtime_pyq
  ```
- Safely validate and merge staged verified explanations (`question_explanations_staging.parquet`):
  ```powershell
  .\.venv\Scripts\python.exe tools\wp43_repair_and_explain\merge_verified_explanations.py --dry-run
  .\.venv\Scripts\python.exe tools\wp43_repair_and_explain\merge_verified_explanations.py --apply --rebuild-runtime
  ```
- Migrate local/GitHub ledger data to Postgres:
  ```powershell
  .\.venv\Scripts\python.exe scripts\migrate_ledger_to_postgres.py
  ```

---

## 5. Repository Layout

- `apps/web/` — Next.js 16 + React 19 frontend (`src/app/`, `src/components/`, `src/lib/`)
- `backend/` — FastAPI app (`api.py`), workspace service, Study Tutor (`study_guide.py`, `tutor_assessment.py`, `study_synthesizer.py`), AI coach, diagnostics, error forensics, and Anki exporter
- `core/` — Deterministic forecasting, classification, registry, booklet indexing, concept graph, analytics, and `AttemptStore`
- `data/` — Registry taxonomies (`data/registry/`), processed Parquet banks/indices (`data/processed/`), and gitignored personal state (`data/personal/`)
- `scripts/` & `tools/` — Bank build/audit scripts, Postgres migration, and offline explanation/verification workers (`tools/wp43_repair_and_explain/`, `tools/wp40_verifier/`)
- `tests/` — Automated Pytest unit, invariant, contract, and integration test suites
- `archive/streamlit/` — Archived legacy Streamlit UI
- `AUDIT_AND_ENHANCEMENT_REPORT.md` — Detailed audit findings, before/after architecture, verification results, and deployment checklist
## 72nd BPSC appearance forecasts

Version 3 keeps a separate, calibrated appearance estimate and uses it to adjust count distributions. The **Robust trend** option reduces the influence of large counts on the experimental ranking. **Question classification audit** shows both agreement and abstention. Unit rows include specific study concepts for questions with no reviewed subtopic.

Run `python -m scripts.review_syllabus` to replay chronological text classification, `python -m scripts.review_syllabus --new path/to/questions.csv` for suggestions only, or `python -m scripts.export_bpsc_dashboard` for the offline HTML view. See [the model guide](PAPER_MODEL.md) for input fields and evaluation limits.

### Revision booklet evidence

Run `python -m scripts.review_syllabus --booklets` for a paired comparison in
`outputs/booklet_scores.json` and question-level results in `outputs/booklet_review.csv`.
Add `--new path/to/questions.csv` to produce `outputs/booklet_proposed_labels.csv`.
Reviewed labels and forecast snapshots remain unchanged.

The optional mode searches short passages in the eight indexed revision books.
Local PDF hashes are checked when present. The EduTeria collections and extracted
PYQ anchors are excluded. A further filter drops question-like chunks.
The PDF range identifies the closest indexed chunk. Check the passage before
accepting a suggestion. Multiple passages may affect the ranking. A blank
`suggested_*` field means the margin was too small at that level or an ancestor.
`best_*` gives the top-ranked path regardless of margin.

The 67th–70th cycles informed the relative subject, unit and subtopic weights
(1, 0.35, 0.25). On the separate 71st cycle, top-ranked matches changed from
123 to 125 of 141 subjects, stayed at 104 of 141 units and rose from 85 to 89
of 136 labelled subtopics. These retrospective comparisons use later revision
material and current reviewed labels. They cannot establish forecast accuracy.

The **Question yield** and **Study scenario** views add experimental count forecasts and a whole-hour planner to the Syllabus page. Open **Compare question coverage** before choosing a ranking. See [the paper model guide](PAPER_MODEL.md) for the benchmark, assumptions, rebuild instructions and prospective scoring.

Open **Syllabus → 72nd forecast**. The default ranks subtopics by estimated chance of at least one usable question. Select Units and click a unit to narrow the list. Historical average counts remain available for allocating study time. The separate study planner still optimizes historical question coverage.

The live path runs through `core/priorities.py` and `core/appearance.py`. The archived master JSON supplies booklet references only. The input includes seven keyed papers from the 66th through 71st cycles. Partial older collections, practice questions, cancelled papers, deleted slots and review holds are excluded. An unknown subtopic stays in its unit. Predictions concern the local classification of usable PYQs. Classification errors, syllabus changes and the small number of cycles limit interpretation.

For each item, sum the within-cycle fraction of papers with any hit (H) and the within-cycle mean count (C) across n cycles. Each 70th paper contributes half a likelihood on the log scale. A four-question hit on just one of those two papers contributes 0.5 to H and 2 to C.

- The Beta-Bernoulli component predicts (a+H)/(a+b+n).
- The Gamma-Poisson component predicts 1−((b+n)/(b+n+1))^(a+C), with b a rate.
- Each component averages over a fixed discrete hyperprior using marginal likelihood across items at that level. This working independence approximation ignores competition for paper slots. An equal blend is the starting point. A regularised slope fitted on earlier forecast errors shrinks extreme log odds towards the level-wide base rate. Subtopic probabilities are capped by their parent unit. These are marginal estimates, unsuitable for multiplying into a joint paper probability.
- Rolling tests fit each prefix from scratch, use a fixed registry and score the next cycle. Labels were audited retrospectively. Paired papers share a fold and losses are averaged across them. Tied cutoffs receive fractional credit. Log loss clips extremes at 1e-12. Omit-one ranges measure sensitivity only.

The syllabus API returns `probability`, `hit_history`, `omit_low` and `omit_high` alongside historical rows. See `appearance_validation` for per-fold scores, calibration and comparisons. The common hit rate assigns the same training frequency to every item at a level. The Poisson comparator ranks by historical mean count. Run `python -m pytest tests/test_appearance.py` to check the model.

References include the [BPSC syllabus](https://bpsc.bihar.gov.in/wp-content/uploads/BPSC_content/Misc/Syllabus-CC-Exam-Updated.pdf), [partial pooling](https://mc-stan.org/learn-stan/case-studies/pool-binary-trials-rstanarm.html), [Poisson prediction](https://sergey-kushnarev.github.io/bs-lecture-notes/bs-lecture03.html), [forecast combinations](https://otexts.com/fpp3/practical.html), [rolling-origin evaluation](https://otexts.com/fpptr/tscv.html) and [Brier scores](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html).

### PYQ label audit

The shared corrections in `data/registry/pyq_labels.csv` supersede the old forecast-only corrections. Keep the signed editorial Parquet and OCR corpus as source snapshots. Each decision identifies its source and binds the old taxonomy, English stem and choices to a content hash. A changed source requires a new decision. The registry holds evidence excerpts or paper locators for recovered slots. Source quotations may retain OCR defects. A reassignment is not independent verification of the answer key or explanation.

1. Run `python -m scripts.build_runtime_pyq` to rebuild the active practice database.
2. Run `python -m scripts.audit_pyq_labels` to check practice/forecast parity and export `outputs/pyq_label_audit.csv`. The export includes source labels, effective labels, practice holds, inclusion status and the original stem. A runtime flag indicates release membership before additional filters such as date expiry.
3. Restart an already running API process to clear its in-memory bank and forecast caches.

Use the knowledge required to answer as the primary label. Dated rankings, budgets, event outcomes, recent appointments, contemporary schemes and project launches count as current affairs. A fixed census reference, scientific mechanism, basic constitutional principle or historical event can be static even when the prompt mentions news. For instance, the September 2023 paper tests the biology of mRNA separately from the recent ChatGPT acronym. Time-sensitive practice material stays archived unless released as a current replacement. A practice hold can still permit historical counting if source evidence is sufficient for a label. Existing release holds and quarantines still exclude those questions from forecasts.

A blank subtopic means the unit is the narrowest defensible match. STATIC_GK marks general knowledge outside the current registry. REVIEW indicates insufficient evidence. Both stay outside scored rankings. For interpretation, a missed subtopic can reflect missing evidence. The forecast does not adjust for this uncertainty.
