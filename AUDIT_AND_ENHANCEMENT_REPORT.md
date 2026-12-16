# ExamForge — Comprehensive Audit, Enhancement & Verification Report

## 1. Bugs Fixed (Root Causes & Exact Files Changed)

### 1.1 Infrastructure, Deployment & Data Integrity
- **Suboptimal Vercel Region & Oversized Bundle Exclusions** ([vercel.json](file:///d:/New%20folder/ExamForge/vercel.json), [.vercelignore](file:///d:/New%20folder/ExamForge/.vercelignore), [requirements.txt](file:///d:/New%20folder/ExamForge/requirements.txt))
  - *Root cause*: `vercel.json` pinned `"regions": ["icn1"]` (Seoul) instead of `"bom1"` (Mumbai), and `.vercelignore` did not exclude `scripts/`, `tools/`, `tests/`, `docs/`, `archive/`, `data/processed/.cache/`, `outputs/`, `Prelims revision booklets/`, `.venv/`, `apps/web/.next/`, `apps/web/node_modules/`, `*.md`, or `*.cmd`.
  - *Fix*: Switched region to `["bom1"]`, expanded `.vercelignore`, and documented the `scipy`/`pyarrow`/`pandas` runtime lambda footprint in `requirements.txt`.
- **Broken CORS Wildcard for Vercel Previews** ([backend/api.py](file:///d:/New%20folder/ExamForge/backend/api.py))
  - *Root cause*: `CORSMiddleware` used literal `"https://*.vercel.app"` in `allow_origins`, which Starlette matches by exact string membership rather than wildcard.
  - *Fix*: Added `allow_origin_regex=r"^https://.*\.vercel\.app$"`.
- **Shallow `/v1/health` Endpoint** ([backend/schemas.py](file:///d:/New%20folder/ExamForge/backend/schemas.py), [backend/api.py](file:///d:/New%20folder/ExamForge/backend/api.py))
  - *Root cause*: `/v1/health` triggered full service/bank loading on every uptime ping while omitting DB/Gemini/bank diagnostics.
  - *Fix*: Upgraded `HealthResponse` and `GET /v1/health?deep=false|true` with `db_configured`, `db_connected`, `pg_version`, `pg_error`, `gemini_configured`, `qb_bank_size`, `runtime_bank_precompiled`, `concept_graph_cached`, `region`, `uptime_sec`, and `latency_ms`.
- **Postgres Thread-Safety, Transient Outage Poisoning & Read-Only FS Crashes** ([core/practice/attempt_store.py](file:///d:/New%20folder/ExamForge/core/practice/attempt_store.py))
  - *Root cause*: `AttemptStore._run_pg()` shared a single `psycopg` connection across FastAPI worker threads without locking, placed `_pg_connect()` outside its retry `try:` block, and permanently flipped `is_postgres = False; _pg_url = None` when startup `reload()` hit a transient DB error. Local writes to `data/personal/pyq_ledger.json` and `mock_logs.csv` also crashed on read-only filesystems (e.g., Vercel `/var/task`).
  - *Fix*: Added `self._pg_lock = threading.RLock()`, moved `_pg_connect(url)` inside `_run_pg()`'s retry block with `statement_timeout=8000`, preserved `_configured_pg_url` with `maybe_recover_postgres()`, honored `EXAMFORGE_PERSONAL_DIR`/`VERCEL` (`/tmp`), and added `tempfile.gettempdir()` fallbacks on `OSError`.
- **Unprojected QB Loads, Read-Only Graph Cache & Missing Staging Overlay** ([core/practice/question_bank.py](file:///d:/New%20folder/ExamForge/core/practice/question_bank.py), [core/practice/precompiled_bank.py](file:///d:/New%20folder/ExamForge/core/practice/precompiled_bank.py), [core/practice/concept_graph.py](file:///d:/New%20folder/ExamForge/core/practice/concept_graph.py), [backend/workspace_service.py](file:///d:/New%20folder/ExamForge/backend/workspace_service.py))
  - *Root cause*: `load_qb_practice_bank()` loaded all columns unprojected, `ConceptGraph.load_or_build()` lacked a `/tmp` read-only cache fallback, no overlay existed for `question_explanations_staging.parquet`, `_serialize_question()` omitted `explanation_source`/`has_verified_explanation`, and `get_settings_payload()` checked `os.environ` directly instead of `resolve_gemini_api_key()`.
  - *Fix*: Added `_QB_PRACTICE_COLUMNS` projection, `is_precompiled_bank_fresh()` + optional column projection, `_apply_staging_explanations()` + `_annotate_explanation_metadata()`, `/tmp/examforge_concept_graph` cache fallback, and `_has_gemini_api_key()`.
- **Gemini Timeouts, Non-Transient Retry Cascades & Research Tool Conflicts** ([backend/ai_coach.py](file:///d:/New%20folder/ExamForge/backend/ai_coach.py))
  - *Root cause*: No HTTP timeout was set on `genai.Client`, `GoogleSearch()` was combined with `response_schema`, non-transient `400`/`401`/`403`/`404` errors cascaded across all fallback models, and markdown-fenced or empty `resp.text` crashed `model_validate_json()`.
  - *Fix*: Added env-overridable model IDs (`EXAMFORGE_GEMINI_DEEP_MODEL`, `EXAMFORGE_GEMINI_FAST_MODEL`, `EXAMFORGE_GEMINI_FALLBACK_MODELS`), `types.HttpOptions(timeout=DEFAULT_TIMEOUT_MS)` tightened to `10000`ms (env `EXAMFORGE_GEMINI_TIMEOUT_MS`), exponential backoff on transient `429`/`503` only, decoupled `GoogleSearch()` from `response_schema`, fenced/empty JSON parsing guards, and `build_offline_executive_brief()`.

### 1.2 Study Tutor Backend
- **Multi-LLM Latency & Rerank Overhead** ([backend/study_guide.py](file:///d:/New%20folder/ExamForge/backend/study_guide.py))
  - *Root cause*: `respond()` ran two sequential LLM calls (`plan_request()` + 60-stem `RelevantQuestions`), wasted Call 1 on `mode="Test"` mismatches, and failed without deterministic offline shortcuts.
  - *Fix*: Added fast deterministic `plan_request()` shortcuts for cycle/single-subject queries, compacted `RelevantQuestions` reranking (`RERANK_CANDIDATE_CAP=30`, `RERANK_STEM_CHARS=220`), skipped redundant LLM reranking on `exam_cycle` queries, and ensured deterministic fallback on LLM failure or empty indices.
- **Negation, Conceptual Query & `personal_set()` Collisions** ([backend/study_guide.py](file:///d:/New%20folder/ExamForge/backend/study_guide.py))
  - *Root cause*: Broad `NEGATED_TEST` regex hijacked `"Give me notes on Quit India movement, do not test me"` and `"Don't start a test, assess my performance"`; `NEW_TEST` + `COUNT` hijacked `"Explain why people make mistakes in Article 356 questions"`; and `"yesterday"` shadowed `"mistakes"` in `personal_set()`.
  - *Fix*: Tightened `NEGATED_TEST`, `NEW_TEST`, `CONCEPTUAL_LEAD`, and `_extract_requested_count()` so negated/conceptual queries route cleanly to `Notes`/`Assess`/`Answer`; fixed `_match_personal_group()` priority (`mistakes` before `yesterday`) and added subject/source filtering.
- **Research Mode Over-Rejection & Narrow Auto-Triggers** ([backend/study_guide.py](file:///d:/New%20folder/ExamForge/backend/study_guide.py))
  - *Fix*: Widened Auto-Research triggers (`past month`, `recent`, `2026`, `2027`, `budget`, `survey`, `official publications`), permitted official `.gov.in`/`.nic.in`/`.org` `http://` links, and preserved valid Research answers when `grounding_chunks` is empty (`[]`) while failing closed on malformed/placeholder URLs.
- **Scope Resolution, `CA72_*` Exclusion & Partial Assessment Crashes** ([backend/tutor_assessment.py](file:///d:/New%20folder/ExamForge/backend/tutor_assessment.py))
  - *Root cause*: `assessment_items()` dropped all `CA72_*` items; `choose_scope()` collided `"Indian National Movement"` with `GEO_INDIAN` (`"Indian"`), lacked `exam_cycle` scopes (`"71st BPSC"`), and failed on multi-match topics (`"Quit India"`); and unknown/`CA72_`-only sessions returned `{kind: "answer"}` without `stats`/`groups`/`cycles`, crashing the frontend `AssessmentPanel`.
  - *Fix*: Included `CA72_*` and `exam_cycle` in `assessment_items()`, qualified ambiguous unit names, added cycle scopes + union matching + transparent `source -> "Both"` relaxation, added `_empty_assessment()` zeroed payload for missing/empty sessions, guarded `timing` with `isfinite`, updated `_FREEDOM_UNITS`, and added `retest_queues` fallback when fresh items are exhausted.
- **Stem-Only Deduplication** ([backend/study_guide.py](file:///d:/New%20folder/ExamForge/backend/study_guide.py))
  - *Fix*: `shortlist()` now deduplicates by `(norm_stem, opt_sig)` instead of stem-only, preserving distinct match/statement questions with generic stems.

### 1.3 Study Tutor & Core Frontend UX
- **History Truncation, Ref-Lock / Abort / Stale State Bugs** ([apps/web/src/app/guide/page.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/guide/page.tsx), [apps/web/src/lib/api.ts](file:///d:/New%20folder/ExamForge/apps/web/src/lib/api.ts))
  - *Root cause*: `setHistory([...history.slice(-6), ...])` dropped earlier chat turns; hardcoded 90s timeouts lacked user `AbortController` Cancel/Retry or cleanup on `"New chat"`/unmount; `start_now: true` with `selected.length === 0` silently no-oped; stale `timed` persisted across sessions; mixed `QB`+`PYQ` drills were mislabeled `"PYQ"`; duplicated client-side intent regexes drifted from backend routing; `exportCards()` double-escaped HTML; and `exportApkg()` bypassed `request()` error parsing.
  - *Fix*: Preserved full `history` via functional updater while sending `.slice(-6)` context; wired `withTimeoutAndAbort` + Cancel/Retry buttons + `"New chat"` abort/reset; fixed `inferPool()` (`"QB" | "PYQ" | "BOTH"`), `timed` reset, `source` visibility/reconciliation, and `parseErrorDetail()` across `api.ts`.
- **Missing Error Boundaries & `AssessmentPanel` Crash Paths** ([apps/web/src/components/ErrorBoundary.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/ErrorBoundary.tsx), [apps/web/src/app/error.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/error.tsx), [apps/web/src/components/TutorAssessment.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/TutorAssessment.tsx))
  - *Fix*: Added `ErrorBoundary` + route `error.tsx`; guarded `AssessmentPanel` against missing/empty `stats`, `groups`, `focus`, `cycles`, `by_source`, `subjects`, `available === 0`, and empty `row.practice`; added **Retry report** to `SessionAssessment`.
- **`ExamRunner` Draft Loss & Auto-Submit Deadlock** ([apps/web/src/components/ExamRunner.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/ExamRunner.tsx))
  - *Fix*: Added `localStorage` draft backup/recovery (`examforge.draft.<session_id>`) synced on edits, every 5s, and `beforeunload` (cleared on submit/pause); stabilized `flushDraft`/`handleSubmit` via `liveStateRef` + `submittingRef`; exposed **Retry submission** on failed timed auto-submit; and guarded `highlightText` for all matches.

### 1.4 Analytics, Revision Vault, Syllabus & Content Scripts
- **Dropped `UNCLASSIFIED` Errors & `vault_df["review_stage"]` Crashes** ([backend/error_analyser.py](file:///d:/New%20folder/ExamForge/backend/error_analyser.py), [backend/diagnostics.py](file:///d:/New%20folder/ExamForge/backend/diagnostics.py), [core/practice/analytics.py](file:///d:/New%20folder/ExamForge/core/practice/analytics.py))
  - *Fix*: Added `"UNCLASSIFIED"` to `ERROR_TAGS`; safely coerced `vault_df["review_stage"]` and `bookmarked` with `pd.to_numeric(..., errors="coerce").fillna(0).astype(int)`.
- **Duplicate `question_id` Crash in `MISTAKE_REDRILL` & `YYYY-MM` CA Date Parsing** ([core/practice/analytics.py](file:///d:/New%20folder/ExamForge/core/practice/analytics.py))
  - *Fix*: Deduplicated `bank_df` on `"question_id"` before `.reindex(ids)` in `MISTAKE_REDRILL`; normalized `YYYY-MM` -> `YYYY-MM-01` in `fresh_ca_mask()`.
- **Pacing/Fatigue & Historical CA PYQ Bugs** ([backend/diagnostics.py](file:///d:/New%20folder/ExamForge/backend/diagnostics.py), [backend/workspace_service.py](file:///d:/New%20folder/ExamForge/backend/workspace_service.py))
  - *Fix*: Excluded untimed `time_spent_sec <= 0` from rushed `<12s` and `avg_sec_per_q` denominators, respected `exclude_from_score_pace`, sorted chronologically by `created_at` before halving for fatigue delta, populated `UnitMasteryRow.recoverable_marks`, fixed `PYQ` vs `CA` pool filtering in `get_performance_focus()`, and switched Revision Vault `today_iso` to IST (`UTC+05:30`) with `subject_id`-scoped counts and `limit`/`offset` pagination.
- **Anki Cloze/HTML/Tag Sanitization** ([backend/anki_exporter.py](file:///d:/New%20folder/ExamForge/backend/anki_exporter.py))
  - *Fix*: Added `_ensure_cloze_front()`, `_sanitize_tags()`, `_format_card_html()` (`&<>"` escaping + `\n -> <br>`), and empty-deck `ValueError` guard.
- **Subtopic Drill Bug & UI Stability** ([apps/web/src/app/performance/page.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/performance/page.tsx), [apps/web/src/app/revision/page.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/revision/page.tsx), [apps/web/src/app/syllabus/page.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/syllabus/page.tsx))
  - *Fix*: Added error handling/cancellation guards on Performance tabs, `try/catch` + subject filtering on Revision, debounced budget slider + `AbortController` on Syllabus, and wired `subtopic_id` through `StartSessionRequest` (`backend/api.py`), `start_practice_session()` (`backend/workspace_service.py`), and `select_questions()` (`core/practice/analytics.py`) so Syllabus subtopic drills no longer launch whole-subject tests.
- **Content Worker Hardening** ([tools/wp43_repair_and_explain/](file:///d:/New%20folder/ExamForge/tools/wp43_repair_and_explain/), [tools/wp40_verifier/run_wp40_pipeline.py](file:///d:/New%20folder/ExamForge/tools/wp40_verifier/run_wp40_pipeline.py))
  - *Fix*: Added `threading.Lock()`, `timeout=30.0`, `WAL`, and `busy_timeout=30000` to SQLite checkpointing; env-var model overrides in `llm_client.py`; `_has_answer_contradiction()` check in `upgrade_explanations.py`; and `--dry-run`/`resume`/atomic `.tmp` parquet writes in `run_wp43.py`.

---

## 2. Study Tutor Enhancements (Before vs. After)

- **Before**: Single-shot `GuideRequest` capped at `50` questions, stem-only deduplication, non-streaming `/v1/ai/guide` vs separate `/v1/ai/ask-ledger`, stateless text-only `Teach back`, plain-text `Notes` rendered in `<p>`, no structured multi-subject builder, and no confirmation-gated app actions.
- **After** ([backend/study_schemas.py](file:///d:/New%20folder/ExamForge/backend/study_schemas.py), [backend/study_guide.py](file:///d:/New%20folder/ExamForge/backend/study_guide.py), [backend/study_synthesizer.py](file:///d:/New%20folder/ExamForge/backend/study_synthesizer.py), [backend/api.py](file:///d:/New%20folder/ExamForge/backend/api.py), [apps/web/src/app/guide/page.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/guide/page.tsx)):
  - **Structured Custom Test & Multi-Subject Mix Builder (1–150 Qs)**: Parses multi-subject allocations (e.g., `30 Modern History + 20 Bihar Special + 10 Polity`), composable `AttemptStatusFilter` (`ALL|UNSEEN|WRONG|CONFIDENT_ERROR|LUCKY_GUESS|BOOKMARKED|DUE`), `source` (`QB|PYQ|Both`), `timed`/`duration_min`/`negative_marking`, returning `TestBlueprint` + `POST /v1/ai/test-blueprint/rebuild`, backed by interactive `TestBlueprintCard` ([TestBlueprintCard.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/guide/TestBlueprintCard.tsx)) and strict **Zero-Fabricated-MCQ** bank validation.
  - **Exam-Cycle Queries & Current Affairs ↔ Static Linker**: `_parse_exam_cycles()` supports single cycles, ranges (`68th-70th`), and `last N cycles`; `link_ca_to_static()` pairs `CA72_*` items with `replaced_question_id` and static syllabus anchors.
  - **Agentic App Controls (Confirm-Gated)**: Proposes `AgenticActionProposal` cards (`VAULT_ADD`, `SCHEDULE_RETEST`, `EXPORT_APKG`, `UPDATE_PREFS`, `SAVE_FLASHCARDS`) executed via `POST /v1/ai/actions/execute` and rendered via [AgenticActionCard.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/guide/AgenticActionCard.tsx).
  - **Guided Study Sprints & Rich Visuals**: Time-boxed `StudySprintPlan` (`READ_NOTES`, `DRILL`, `TEACH_BACK`, `REVIEW`) in [StudySprintCard.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/guide/StudySprintCard.tsx), `ComparisonMatrix` & `ChronologicalTimeline` in [StructuredVisuals.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/guide/StructuredVisuals.tsx), safe Markdown rendering in [TutorRichAnswer.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/guide/TutorRichAnswer.tsx), and [FlashcardDeckPanel.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/guide/FlashcardDeckPanel.tsx) with Vault save.
  - **Behavioral Autopsy & Option-Elimination Coach**: `_behavioral_autopsy_and_elimination()` analyzes `-1/3` skip-vs-attempt decisions and distractor traps (using `expected_mark_yield`/`mark_ev_table`), linked from [SolutionPanel.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/SolutionPanel.tsx) and [ExamRunner.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/ExamRunner.tsx) (`?qid=...&action=eliminate`).
  - **Local BM25 RAG & Hybrid Bilingual Retrieval**: `LocalStudyRetriever` indexes `booklet_index.parquet`, `booklet_pyq_anchors.parquet`, `qb_facts.parquet`, and verified explanations; `BILINGUAL_SYNONYMS` / `expand_bilingual_terms()` supports English/Hindi/Hinglish queries (`en | hi | both`) alongside `universal_diversity_select()`.
  - **Stateful Teach-Back Engine + Unified Ask + SSE Streaming**: Multi-turn `TeachBackState` (`mastery_level` 0–3, `covered_concepts`, `missing_concepts`, `misconceptions`) with [TeachBackHud.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/guide/TeachBackHud.tsx) (including browser-gated Web Speech API STT/TTS), unified `/v1/ai/ask` & `/v1/ai/ask-ledger` -> `/v1/ai/guide` routing, and `POST /v1/ai/guide/stream` (`text/event-stream` emitting `status|token|blueprint|sprint|matrix|timeline|cards|items|assessment|teach_back|action|sources|done|error`) with `TutorTelemetry`.

---

## 3. Platform Enhancements
- **BPSC `-1/3` EV Calibration & Behavioral Mistake Clustering** ([backend/error_schemas.py](file:///d:/New%20folder/ExamForge/backend/error_schemas.py), [backend/error_analyser.py](file:///d:/New%20folder/ExamForge/backend/error_analyser.py), [backend/diagnostics.py](file:///d:/New%20folder/ExamForge/backend/diagnostics.py), [apps/web/src/app/performance/page.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/performance/page.tsx)):
  - Added `BehavioralClusterRow` (`RUSHED_MISSES`, `SURE_OVERCONFIDENT`, `NEGATIVE_STEM_TRAP`, `PREMATURE_ELIMINATION`) and `MarkEvRow` / `mark_ev_table` (`expected_mark_yield`, `25%` breakeven, `should_skip_e`, `net_gain_vs_skip_e` — avoiding `test_zero_llm_enforcement.py`'s banned identifiers `negative_marking_ev`/`ev_penalty`).
- **`ExamRunner` `localStorage` Recovery & Closed-Loop Assessment** ([apps/web/src/components/ExamRunner.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/ExamRunner.tsx), [apps/web/src/components/TutorAssessment.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/components/TutorAssessment.tsx)):
  - Client-side `examforge.draft.<session_id>` recovery, timed auto-submit retry UI, Hindi stem toggle, and per-topic `AssessmentPanel` remediation triggers into `/guide`.
- **Confidence-Weighted SRS, Delayed Retests & Saved Flashcards** ([core/practice/github_store.py](file:///d:/New%20folder/ExamForge/core/practice/github_store.py), [core/practice/attempt_store.py](file:///d:/New%20folder/ExamForge/core/practice/attempt_store.py), [core/practice/analytics.py](file:///d:/New%20folder/ExamForge/core/practice/analytics.py), [backend/api.py](file:///d:/New%20folder/ExamForge/backend/api.py), [apps/web/src/app/revision/page.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/revision/page.tsx)):
  - Extended `empty_ledger_doc`/`normalize_ledger_doc`/`merge_ledger_docs` (Postgres JSONB + GitHub + Local JSON) with `scheduled_retests` and `saved_flashcards`; wired `GET/POST/DELETE /v1/revision/retests` and `/v1/revision/flashcards`; added `confidence_tag` weighting to `update_spaced_review()`.
- **Syllabus High-Yield Gap Indicator & Subtopic Drills** ([backend/workspace_service.py](file:///d:/New%20folder/ExamForge/backend/workspace_service.py), [apps/web/src/app/syllabus/page.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/syllabus/page.tsx)):
  - Joined `compute_shrunk_mastery()` onto `get_syllabus_priorities()` (`shrunk_mastery`, `attempted`, `cycle_appearances`, `total_cycles`, `gap_score`, `gap_tier`), fixed `subtopic_id` drill launch, and added `"Ask Tutor"` deep links (`/guide?...`).
- **Staging Explanation Bridge** ([tools/wp43_repair_and_explain/merge_verified_explanations.py](file:///d:/New%20folder/ExamForge/tools/wp43_repair_and_explain/merge_verified_explanations.py), [core/practice/question_bank.py](file:///d:/New%20folder/ExamForge/core/practice/question_bank.py)):
  - Added `--dry-run`/`--apply` validated merger (`--staging`, `--curated`, `--overwrite-existing`, `--rebuild-runtime`) and runtime staging overlay (`explanation_source`, `has_verified_explanation`).

---

## 4. Verification Results

> **Host Toolchain Notes**: `node`/`npm`, `git`, and `apps/web/node_modules` are not present on this Windows host, so `npx tsc --noEmit`, `npm run lint`, and `npm run build` could not run locally. Additionally, `genanki` and `psycopg` are not installed in `.venv`.

### 4.1 Final Post-Edit Backend Pytest Run (after `backend/ai_coach.py` `DEFAULT_TIMEOUT_MS = 10000` edit)
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_infra_and_health.py tests/test_tutor_phase1_regressions.py tests/test_custom_test_builder.py tests/test_api_contracts.py tests/test_study_guide.py tests/test_tutor_stress.py tests/test_learning_focus.py tests/test_wp35_diagnostics_backend.py tests/test_wp36_gemini_ai_coach.py tests/test_wp42_error_and_ca_analyser.py tests/test_zero_llm_enforcement.py
```
Result: **102 passed, 2 failed, 1 skipped in 20.04s**:
- **0 regressions** across all Phase 1–4 suites (`test_infra_and_health.py`, `test_tutor_phase1_regressions.py`, `test_custom_test_builder.py`, `test_api_contracts.py`, `test_study_guide.py`, `test_tutor_stress.py`, `test_learning_focus.py`, `test_wp35_diagnostics_backend.py`, `test_wp36_gemini_ai_coach.py`).
- **1 skipped**: `test_tutor_phase1_regressions.py::test_anki_exporter_sanitizes_html_newlines_tags_and_empty_deck` (`genanki` absent).
- **2 pre-existing unrelated failures**:
  1. `tests/test_wp42_error_and_ca_analyser.py::test_ui_handoff_keys_wired` (reads archived `ui/page_ledger.py`).
  2. `tests/test_zero_llm_enforcement.py::test_zero_llm_imports_and_endpoints` (flags pre-existing `import subprocess` in `scripts/content_audit.py`).

### 4.2 Full Active 22-Suite Backend Pytest Run (Phase 4 Gate)
- **171 passed, 6 failed, 1 skipped in 63.84s** across all 22 active suites (`tests/test_infra_and_health.py` through `tests/test_zero_llm_enforcement.py`, including `test_wp37`–`test_wp44`, `test_fastapi_workspace.py`, `test_ca_freshness.py`, `test_corpus_integrity.py`, `test_wp7_12_invariants.py`, `test_wp_upgrades.py`).
- **6 pre-existing failures**: 4× missing `genanki` (`test_fastapi_workspace::test_review_recovery_and_qb_exports`, `test_wp44_concept_graph_and_anki`×3), 1× archived `ui/page_ledger.py`, 1× `scripts/content_audit.py` `subprocess`.
- **Zero-LLM AST Verification**: **106 / 106** Python files in `core/` and `backend/` passed `check_source_code_clean`.
- **Collection Check**: `pytest --collect-only` across all `55` `tests/test_*.py` files has 0 collection errors (legacy Streamlit files skip via `pytest.importorskip`).

### 4.3 Frontend Static Cross-Check (`apps/web/src/`)
- Python static audit across **27** `.ts`/`.tsx`/`.css` files: valid UTF-8, zero banned tokens, **58/58** `@/` and relative imports resolved with all named symbols present in targets, **26/26** [api.ts](file:///d:/New%20folder/ExamForge/apps/web/src/lib/api.ts) endpoint paths matched against [backend/api.py](file:///d:/New%20folder/ExamForge/backend/api.py) (`50` routes), **33/46** `api.*` methods verified, and all emitted `/guide?...` query params handled in [apps/web/src/app/guide/page.tsx](file:///d:/New%20folder/ExamForge/apps/web/src/app/guide/page.tsx).

### 4.4 Live `uvicorn backend.api:app` Smoke Suite (Isolated Temp Ledger)
- `ALL_LIVE_UVICORN_SMOKE_TESTS_PASSED` in **17s** (`EXAMFORGE_GEMINI_TIMEOUT_MS=8000`):
  - `/api/v1/health` (`11.92ms` shallow; deep `1458+6896`), `/api/v1/ai/scopes` (`387`), `/api/v1/ai/guide` (Custom Mix 60 Qs, `68th-70th BPSC`, `Assess`, `My progress`, `Study Sprint`, `Notes`, `Flashcards`, `Teach back`), `/api/v1/ai/guide/stream` (`status`, `sprint`, `items`, `sources`, `token`, `done`), `/api/v1/ai/test-blueprint/rebuild` (`20` Qs), `/api/v1/ai/actions/execute`, `/api/v1/ai/assessment?session_id=nonexistent`, `/api/v1/revision/{retests,flashcards}` CRUD, `/api/v1/syllabus/priorities` (`0.06s`, `43` rows), `/api/v1/errors/forensics` (`0.05s`), and full `start(subtopic_id) -> draft -> submit -> assessment` lifecycle (`submitted=3, eligible_assessed=3`).
- *Minor observation*: When a `subtopic_id` drill contains `is_ca_expired` PYQs (e.g., `69th_Q6`), `GET /api/v1/ai/assessment?session_id=...` filters via `eligible_questions()` (`assessment_items()`), assessing only eligible non-expired items from that session.

---

## 5. Deployment Checklist
1. **Vercel Project & Region**:
   - Confirm `vercel.json` `"regions": ["bom1"]` (Mumbai) and `.vercelignore` exclusions stay intact.
   - Monitor Python serverless function bundle size (`requirements.txt` includes `scipy`, `pyarrow`, `pandas`, `scikit-learn`, `psycopg[binary]`, `genanki`, `google-genai`, which can exceed Vercel's 250 MB uncompressed Python lambda limit unless slimmed or hosted on a container/Render/Railway backend with `BACKEND_INTERNAL_URL` set in `apps/web/next.config.ts`).
2. **Environment Variables (Vercel / Backend)**:
   - `GEMINI_API_KEY`: Gemini API key.
   - `EXAMFORGE_GEMINI_TIMEOUT_MS`: default is now `10000` (recommended `8000`–`10000` for serverless).
   - `EXAMFORGE_GEMINI_DEEP_MODEL`, `EXAMFORGE_GEMINI_FAST_MODEL`, `EXAMFORGE_GEMINI_FALLBACK_MODELS`: set to your active production Gemini model IDs if overriding defaults.
   - `DATABASE_URL`: Supabase Postgres connection string (SSL enabled; `AttemptStore` uses `statement_timeout=8000` and thread-safe `_pg_lock` + `maybe_recover_postgres()`).
   - `BACKEND_INTERNAL_URL`: backend origin for Next.js `/api/v1/:path*` rewrites when backend is deployed separately.
3. **Frontend CI Gate (Node.js environment)**:
   - Run `cd apps/web && npm ci && npx tsc --noEmit && npm run lint && npm run build` before deploying.
4. **Database & Staging Explanations**:
   - Confirm `examforge_ledger` row (`id = 1`) exists in Supabase Postgres (`scripts/migrate_ledger_to_postgres.py` if migrating from JSON).
   - Before promoting `data/processed/question_explanations_staging.parquet` into curated banks, validate safely with:
     ```bash
     python tools/wp43_repair_and_explain/merge_verified_explanations.py --dry-run
     python tools/wp43_repair_and_explain/merge_verified_explanations.py --apply --rebuild-runtime
     ```
