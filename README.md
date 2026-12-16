# ExamForge — Deterministic Exam Forecasting, Practice & Study Tutor Platform

ExamForge is a full-stack exam preparation and analytics platform combining a **zero-LLM deterministic forecasting & classification core**, a **FastAPI** API service, and a **Next.js 16 + React 19** interactive study workspace with an AI-assisted **Study Tutor**.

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
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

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
- `vercel.json`: Configures region `bom1` (Mumbai) and `/api/v1/*` rewrites. Note that `scipy`, `scikit-learn`, `pyarrow`, and `pandas` can exceed serverless 250 MB bundle limits unless slimmed or hosted on a container backend (`BACKEND_INTERNAL_URL`).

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
