# ExamForge Changelog

All notable modifications to the repository are recorded here chronologically.

---

## [QB Practice] — 2026-12-11 — EduTeria Question-Bank Practice Section

### Added
- **QB Practice segment** between Mock and Current affairs on Practice: subject/unit/difficulty filters over the EduTeria question bank, exposure-balanced sampler draws, optional safe option shuffling, and a searchable **Facts to Remember** companion panel (2,176 facts).
- `scripts/ingest_qb_practice_bank.py` → `data/processed/qb_practice_bank.parquet` (**7,094 questions** after dropping 20 answer-conflicts, 10 outdated-CA, 100 duplicate stems, 86 garble-gate hard fails) + `qb_facts.parquet` (2,176 facts). Subjects map onto the existing taxonomy; QB pool is kept separate from PYQ denominators (pacing/coverage/diagnostics stay PYQ-only) while Revision lookup includes QB rows so QB mistakes render and re-drill correctly.

---

## [WP44] — 2026-12-11 — Connected-Concept PPR Knowledge Graph, Mistake-Driven Notes & Atomic Anki Synthesizer

### Added
- **`core/practice/concept_graph.py`** (zero-LLM): weighted graph over 1,506 playable PYQs — distractor-entity bridges (0.40), TF-IDF semantic (0.30, `DIRECT_REPEAT` ≥0.72 / `SIBLING_CONCEPT` 0.28–0.72), WP22 co-page (0.18), subtopic/article/chronology adjacency (0.12); top‑15 pruning, cached `concept_graph_v2` CSR artifact (bank-hash keyed, ~1s rebuild, gitignored). Mistake-seeded Personalized PageRank (α=0.20 teleport, 20 iterations, severity SURE 1.6 / repeat ×1.5 / FIFTY_FIFTY 1.1 / GUESS 0.9) returning direct 1-hop PYQs with edge reasons, 2-hop unseen angles, and shared booklet refs. Live stats: 9,663 edges (co-page 8,201 · subtopic 3,986 · distractor bridge 3,415 · chronology 247 · article 33 · semantic 161); queries ~1–2ms.
- **`backend/study_schemas.py` / `study_synthesizer.py` / `anki_exporter.py`**: `RevisionNotePacket` (core distillate, confusable-pair table, connected links, 72nd angles), atomic `CLOZE/CONTRAST_QA/TRAP_ALERT` cards, Gemini synthesis (3.8-flash → 3.5-flash-lite) grounded strictly in errored questions + PPR subgraph + WP43 structured explanations, with deterministic zero-LLM fallback notes/cards on missing key or 429. `.apkg` export via `genanki` with stable hashed deck/model ids and cloze+basic models; Markdown notes export with pipe tables + WP22 citations.
- **Ledger cache**: `study_artifacts_cache` in Postgres/GitHub doc (union-merged), keyed by `(type, sorted source qids)` hash — zero token burn on cache hits; synthesis is button-triggered only.
- **FastAPI**: `GET /v1/concepts/connected`, `GET /v1/concepts/mistake-cluster`, `POST /v1/study/synthesize`, `POST /v1/study/export-apkg` (octet-stream download).
- **UI**: “Connected Concepts & Possible 72nd Angles” expander in the shared solution viewer (edge-reason badges, Practise Connected Set in post-test review), and a **Notes & Anki Studio** section on Revision (scope: recent errors / overdue+repeated / by subject; generate → structured note + card preview + `.md`/`.apkg` downloads, with generation-mode/cache labelling).

### Verification
- `verify_parity.py` PASSED (frozen forecasting core untouched); `pytest test_wp44 + test_wp43 + test_zero_llm + wp35/wp36/wp38/wp31/wp34/ui_overhaul` — **56 passed**. Zero-LLM allowlist extended to `backend/study_synthesizer.py` only. Live Gemini synthesis smoke-tested end-to-end.

---

## [WP43] — 2026-12-11 — Online-Grounded Garble Reconstruction, Structured Explanations & Exposure-Balanced Randomizer

### Added
- **`core/practice/garble_gate.py`**: strict deterministic hard-fail gate (duplicate options, multi-question bleed, orphaned Match/statement stems, truncated text, mangled code strings) wired into bank load — hard-fail rows are quarantined from playable tests. Pass 0 audit: 129 hard-flagged rows (incl. `69th_Q4` “Human Space-flight—Moon to Mars” with triple-duplicate mangled codes + bleed); garble score also gained interleaved-column token signals.
- **`tools/wp43_repair_and_explain/`** (offline-only; zero-LLM runtime gate stays green): grounded Gemini reconstruction (`gemini-3.8-flash` → `gemini-4-hydrogen`, Google Search grounding, Groq ungrounded overflow capped below acceptance), strict verification (confidence ≥ 0.85 + zero gate errors + distinct options, else quarantine), SQLite checkpointing (`data/personal/wp43_repair_checkpoint.sqlite`), structured 4-part explanation upgrade in batches of 15 (`Core Answer / Key Facts / Option Breakdown / Memory Hook`, lite→full model escalation), and `run_wp43.py --pass all|0|reconstruct|explain|apply --dry-run --limit`.
- **`core/practice/random_sampler.py`**: per-session 64-bit entropy seeds, exposure-balanced Efraimidis–Spirakis weighted sampling (`w_mode/(1+impressions)^2.5`, 0.02 cooldown for last-3-session draws), max-spread anti-clumping ordering, strata quotas for 2-subject days, and a safe option shuffler (refuses letter-dependent options). Wired into Practice/Today launches (past-paper mocks keep original order; re-drills keep due order); draws persist in the ledger (`record_question_draws`, last 20 sessions).

### Changed
- Explanation UI renders structured JSON as an exam card (core-answer callout, key-facts bullets, option breakdown, memory-hook pill) with clean Markdown fallback; stems with Markdown pipe tables render via `st.markdown` in runner and report. Options can be shuffled in Learn/Revision via a Settings toggle (default off; mocks never shuffled).
- Bank load preserves structured explanation text through segmentation.

### Live-run status
- Pass 0: 134 rows queued for reconstruction, 118 garbled explanations in playable bank, 101 explain batches projected.
- Explanation upgrade **completed live: 1506/1506 playable questions** checkpointed and applied to `practice_bank_curated.parquet` (new `explanation_structured_json` column).
- Reconstruction live pass **blocked by Gemini grounding quota (429 RESOURCE_EXHAUSTED on all models — same pool WP39 exhausted)**; Groq overflow honestly returns unverifiable nulls. All 134 rows remain quarantined from tests via the gate (playable 1506) and resume automatically once grounding quota resets: `python tools/wp43_repair_and_explain/run_wp43.py --pass reconstruct` then `--pass apply`.

### Verification
- `python scripts/verify_parity.py` — PASSED (frozen forecasting core untouched).
- `pytest tests/test_wp43_repair_and_sampler.py tests/test_zero_llm_enforcement.py tests/test_wp38_cbt_ui_overhaul.py tests/test_screenshot_fixes.py tests/test_ui_overhaul_v2.py tests/test_wp31_studio_overhaul.py tests/test_wp34_runner_and_settings.py tests/test_wp37_curated_bank.py -q` — **63 passed**.

---

## [UI Revamp] — 2026-12-10 — CA Topics Limited to Source Pool

### Fixed
- Practice → Current affairs offered all 10 CA topics for every source, so e.g. “72nd Updated” (3 questions in Awards/Sports + Summits/International only) + “Sci Space Defence” produced a dead disabled “0 questions” Start button with no explanation. Topics now list only units present in the selected source pool, with an explanatory caption when a combination is empty.

---

## [UI Revamp] — 2026-12-10 — Postgres Ledger Backend (Supabase/Neon)

### Added
- **Postgres AttemptStore backend** (`DATABASE_URL` env/secret, or `[connections.postgres|neon|supabase] url`): the ledger document lives in a single versioned JSONB row (`examforge_ledger`) with optimistic-version writes and merge-retry on conflict (reusing `merge_ledger_docs`). Single-row UPDATEs replace whole-file GitHub Contents API commits (seconds → tens of ms; first connect may pay pooler cold-start). On a fresh database it auto-seeds from the existing GitHub ledger (else local JSON) — that seed is the migration; `scripts/migrate_ledger_to_postgres.py` verifies connectivity/counts and can force-import a ledger file. If Postgres is unreachable it falls back to GitHub/local automatically. Explicit local-only construction and preview mode never touch Postgres. Dependency: `psycopg[binary]>=3.2.0` (lazy import; app still boots via fallback without it).

---

## [UI Revamp] — 2026-12-10 — Background Ledger Commits (No Click-Blocking GitHub PUTs)

### Fixed
- **Ledger latency**: on the GitHub backend every bursty write (draft autosave, vault/bookmark, settings, AI cache/usage, error tags, overrides) synchronously PUT the whole ledger via the Contents API (2 sequential API calls with branch check). These now mark the doc dirty and flush coalesced from a single background thread — clicks never wait on GitHub; the runner’s 15s draft throttle remains, and submit/`push_sync` still commit synchronously. Local-JSON behaviour is unchanged (instant file writes, so tests/dev are unaffected). `GitHubLedgerClient` also caches branch verification instead of a GET-ref round trip per save. Evidence: the `ledger-data` branch recorded 20 autosave commits in 2 minutes during one user session.

---

## [UI Revamp] — 2026-12-10 — Always-Available Submit & Snappy Option Clicks

### Fixed
- **Submit visibility**: the runner header button is now labelled **Submit Test** (was “Review”), a second always-visible **Submit Test** button sits in the palette rail, and the last-question action reads “Review & Submit” — submission no longer requires reaching the final question to discover it. All open the existing review/confirm screen.
- **Click latency**: every option click previously triggered a draft autosave that, on the GitHub-backed ledger, commits the *entire ledger* via API (seconds per click), with full question records embedded in the draft. Autosaves are now rate-limited to one commit per 15s of clicking (navigation/check/pause/submit force an immediate save so refreshes still lose nothing beyond the current question’s unflushed clicks), and drafts store question IDs only — resume already rehydrated full records from the bank by ID. Local/file-store behaviour is unchanged.

---

## [UI Revamp] — 2026-12-10 — Modern Question Palette & Algebra Formatting

### Changed
- **Question palette redesign**: number-only tiles (state via colour/border/ring — removed symbol suffixes that clipped unevenly), soft translucent tints with emerald/violet gradient answered/marked tiles, translucent dashed-amber skipped tile (replacing the solid cream block), rose-tint seen-blank, indigo current ring, hover lift. Nested expander/grid borders removed (single drawer card), fixed 320px scroll box replaced by content height capped at `min(54vh, 560px)` with a thin styled scrollbar, compact legend/selectbox text.
- **Algebra display formatting** (`_clean_display_text`): collapsed powers restored (`x2` → `x²`, `y3` → `y³` — 4 genuine algebra stems bank-wide) and fused variable-units spaced (`ycm` → `y cm`); chemistry tokens (H2O, CO2) untouched.

---

## [UI Revamp] — 2026-12-10 — Interleaved-Column Garble Quarantine

### Fixed
- `garble_score_text` gained token-level signals (Latin-1 letters in English tokens, letter-`*`-letter joins, ≥19-char tokens, ≥9-char tokens with <22% vowels) for column-interleaved OCR text, which carries no classic artifact characters and previously scored 0 (e.g. `71st_Q84`: “Who wasnnrdQdw ehoisüngffenational Qam flag…” reached timed tests). Load-time quarantine (≥6.0) now excludes it and `71st_Q67` from `playable_questions` (bank-wide: exactly 2 newly quarantined, both genuinely garbled; playable 1635 → 1633). Bank text itself is unchanged — quarantined rows need a content-repair pass before returning.

---

## [UI Revamp] — 2026-12-10 — Question Palette Restored Expanded

### Changed
- Numbered question palette is expanded by default again (`default_palette_expanded` default back to `"1"` in `app.py`, `page_test_studio.py`, `page_settings.py`; an explicitly stored `"0"` from Settings is still respected). Drawer restyled as a themed card (0.95rem radius, theme border/secondary tint) matching the current workspace. Palette header now shows live per-state counts (`✓ answered · ! seen blank · ⚑ marked · – skipped · N to visit`) and the progress bar is labelled `done of total`.

---

## [UI Revamp] — 2026-12-10 — 6-Page Study Workspace, Playable-Bank Filter & Recall Ratings

### Added
- **Six-page IA**: Test Studio → Today, Diagnostics & Ledger → Performance, Mistake Vault → Revision, Syllabus & Booklet Pages → Syllabus, plus a new **Practice** page (Learn / Timed / Mock / Current affairs). Native nav hidden; custom `study_nav` with due-count badge, quick-access jumps, collapsible compact rail, and Syllabus/Settings under a single **More** popover (no duplicated links).
- **`ui/components/progress.py`**: Ledger-derived goal ring, 12-week activity calendar (accessible `role="img"` summary), accuracy/subject/pace trends, and a Performance insights explorer (Accuracy, Subjects, Pace, Mistakes, Penalties, Coverage, Mocks). No synthetic attempts.
- **`ui/components/solution.py`**: Shared checked-answer presentation (preview/full explanation, distractor and key-takeaway expanders, validated http(s) source link, booklet caption with `EXTERNAL_PREP` normalised); `preview_explanation` now lives here and is re-exported by `exam_runner` (no circular import).
- **`core/practice/analytics.py::playable_questions()`**: Only complete questions enter a test — requires stem + options A–D, a valid A–D key (or `E` with a substantive option E), and excludes `garble_quarantined` rows (real bank: 1679 → 1635). Applied in both the runtime bank load and `build_studio_payloads`.
- **Reconstructed Mock** (`RECONSTRUCTED_MOCK`): stem-deduped, mixed-year 150-question sample excluding pre‑66 and `_CA_` cycles; reported **separately** from past-paper scores everywhere (Today average/best, Performance “Last 5”, Mocks insight) — never blended into past-paper averages.
- **Recall ratings** (Again/Hard/Good/Easy) after correct redrill answers, driving `update_spaced_review`; `WEAK_UNIT_SNIPER`/feedback drills deliberately excluded from the timed “mixed” daily-progress count (documented in code).
- **Preview mode**: `--preview` / `EXAMFORGE_PREVIEW=1` / `Preview-ExamForge.cmd` (prefers `.venv\Scripts\python.exe`) runs against an isolated, gitignored ledger in `scratch/preview/` with GitHub sync disabled; `load_practice_bundle` gained `ledger_path`/`mock_logs_path`/`local_only` so headless payloads respect it too.
- Distinct `SKIPPED` palette state (dashed amber + `⊘` prefix; `◆` prefix for MARKED) so state is not colour-only.

### Changed
- Performance separates first-attempt / revision / timed accuracy; Revision adds overdue/repeated/high-confidence-miss filters, sorting and paging; Syllabus reliability labels are plain English with per-unit Practise handoffs; Settings gains display name (HTML/markdown-escaped in the Today greeting) and a keyboard-shortcuts toggle; palette default collapsed.
- Paused/review screens replace dialogs in the exam runner; autosave and mock-log sync failures surface as warnings instead of crashing. Theme: indigo `#6366F1`, font 16, radius 0.95rem.
- `streamlit` pinned to `>=1.67.0,<1.68.0` (new APIs: `width="stretch"`, hidden navigation, `st.html`); classification-override bank caching uses a frozen JSON cache key.

### Fixed
- Removed temporary `?ui_check=1` module-reload preview hack and hardcoded scratch test paths from `app.py`.
- Today/Performance tolerate cold or partial master dicts (`target_exam`, unit briefs) instead of raising `KeyError`; `daily_counts` tolerates attempts frames without `created_at`.

---

## [WP39] — 2026-12-09 — Curated Practice Bank Independent Verification Audit

### Added
- **`scripts/wp39_verify_curated_bank.py`**: Offline, resumable Gemini (`google-genai`) verification audit CLI (`--pass all|0|1|2|3|4`, `--dry-run`, `--apply-fixes`, `--limit N`, `--no-resume`) backed by SQLite checkpointing (`data/personal/wp39_verify_checkpoint.sqlite`).
  - **Pass 0**: Deterministic diff & integrity audit against baseline `load_unified_question_bank` (parent-child taxonomy validation across 8 Subjects / 43 Units / 134 Subtopics, answer-vs-explanation contradiction regex, duplicate options, stale CA leaks, empty explanations, counterpart URL syntax).
  - **Pass 1**: Blind cross-model classification (`15` Qs/batch, Pydantic structured output) — Track 1A 3-way consensus routing and Track 1B stratified active sample (`n=150`, `seed=42`, `>=18`/subject) with exact 95% Wilson CI.
  - **Pass 2 & Pass 3**: Grounded Google Search verification interfaces for `is_72nd_ca_counterpart==True` rows (`VERIFIED_PASS` / `FIXED_ANSWER_OR_TEXT` / `QUARANTINE_UNVERIFIED`) and conservative `ai_key_override_ids` adjudication (`>= 0.90` confidence threshold).
  - **Pass 4**: Report/queue generation (`outputs/wp39_verification_report.json`, `outputs/wp39_verification_summary.md`, `outputs/wp39_human_adjudication_queue.csv`) and `--apply-fixes` Parquet updater (`wp39_verified_status`).
- **`tests/test_wp39_verification_audit.py`**: 11 unit and mocked-`google.genai.Client` tests covering Pass 0 validators, 3-way consensus, 95% Wilson CI, 2-step search->JSON fallback, Pass 2/3 conservative gating, SQLite checkpoint resume, and Pass 4/`--apply-fixes` on temporary copies.
- **Generated Audit Artifacts** (in gitignored `outputs/`): `outputs/wp39_verification_report.json`, `outputs/wp39_verification_summary.md`, `outputs/wp39_human_adjudication_queue.csv`.

### Changed
- **`.gitignore`**: Added `data/personal/wp39_verify_checkpoint.sqlite`.
- **`tests/test_zero_llm_enforcement.py`**: Allowlisted `scripts/wp39_verify_curated_bank.py` in `ALLOWED_GENAI_FILES`.

### Audit & Gate Results
- **Pass 0 (`1694` curated vs `1691` baseline; `1679` active, `15` inactive)**: `0` hierarchy mismatches, `0` AI reclassified IDs, `1` AI key override (`66th_Q2`), `3` 72nd CA counterparts (`0` malformed URLs), `4` answer-explanation contradictions (written to `outputs/wp39_human_adjudication_queue.csv`), `64` stale CA leaks in active rows, `46` duplicate options, `171` empty explanations.
- **Pass 1B (`n=150` stratified active sample)**: `20.00%` overall subject residual error (`95% CI: [14.38%, 27.11%]`), `36.00%` overall unit residual error (`95% CI: [28.76%, 43.94%]`), executed across `10` batches (`8` on `gemini-3.8-flash`, `2` on `gemini-4-hydrogen`).
- **Pass 2 & Pass 3 (`--apply-fixes` withheld)**: Google Search grounding returned `429 RESOURCE_EXHAUSTED` across all available Gemini models on the configured key; `--pass 4` materialized reports without modifying `data/processed/practice_bank_curated.parquet`.
- **Release Gates**: `scripts/verify_parity.py` passed (`PDF pages=7, guide_pages=17, schedule_days=31, max_daily_hours=8.02`); `pytest tests/test_wp39_verification_audit.py tests/test_wp37_curated_bank.py tests/test_zero_llm_enforcement.py -q` passed (`18 passed in 3.78s`).

---

## [WP38] — 2026-12-09 — Complete CBT-Grade UI/UX Overhaul

### Added
- **`ui/components/__init__.py`**: Package marker for modular CBT UI components.
- **`ui/components/exam_runner.py`**: Extracted active CBT exam workspace (`@st.fragment`) featuring:
  - Sticky Exam Topbar with live pause-aware monospace timer (`<20%` amber, `<5%` red urgency chips), `@st.dialog` Pause Modal, and `@st.dialog` Submit Test Summary Modal.
  - Formatted Question Stem Card (`format_question_stem_html`) that detects `List-I / List-II` and numbered statement lists cleanly while escaping HTML and leaving stored stems/answer keys untouched.
  - Full-width tactile option cards with strike-through toggle (`⊘`), click-again deselect, and clear 4-option (`E = Skip`) vs. 5-option (`SKIP`) controls.
  - 5-State Question Palette (`NOT_VISITED`, `UNANSWERED`, `ANSWERED`, `MARKED`, `ANSWERED_MARKED`) with live counts, legend, and current-question ring.
  - Safe silent CBT keyboard shortcuts (`1–4`/`A–D`, `5`/`E`, `M`, `←`/`→`/`Enter`) guarded against `<input>`, `<textarea>`, `<select>`, and `contentEditable` focus and active only inside the CBT runner.
- **`ui/components/report_card.py`**: Post-submission Exam Scorecard (`Net Score`, `Scaled-150`, `Accuracy`, `Wrong/Skipped`, `-1/3 Bleed & Pace`), Subject-Wise Breakdown table, WP36 `AI Micro-Debrief (Fast)` integration, and filtered Solution Explorer (`All | Wrong | Correct | Skipped | Marked`) with Error Tag pills & inline Personal Flash Notes.
- **`tests/test_wp38_cbt_ui_overhaul.py`**: Unit and headless `AppTest` verification for 5-state palette transitions, stem formatting, timer urgency, keyboard input guards, report card filters, and cold/populated ledger smoke tests.
- **`CHANGELOG.md`**: Repository change log created in the root directory.

### Changed
- **`.streamlit/config.toml`**: Enabled native dual-mode theming (`[theme.dark]` Night Study default + `[theme.light]` Exam Paper mode), Plus Jakarta Sans & JetBrains Mono Google Fonts, `baseFontSize = 15`, `baseRadius = "0.625rem"`, `buttonRadius = "0.5rem"`, and `showSidebarBorder = true`.
- **`ui/styles.py`**: Rewrote CSS using theme-adaptive `var(--st-*)` tokens and scoped `.st-key-*` rules for option cards (`opt_row_*`, `opt_sel_*`, `opt_cor_*`, `opt_wrg_*`, `opt_strk_*`), 5-state palette tiles (`pal_nv_*`, `pal_unans_*`, `pal_ans_*`, `pal_mrk_*`, `pal_ansmrk_*`, `*_cur_*`), pacing strips, badges, and mobile `<= 768px` ergonomics.
- **`app.py`**: Switched to top navigation (`st.navigation(..., position="top")` when supported) across all 5 pages with Material Symbols icons, collapsed/empty sidebar, and Exam Focus Mode compatibility.
- **`ui/page_test_studio.py`**: Redesigned idle view into a calm CBT launchpad (compact pacing strip, 3 equal Daily Routine hero cards, 3 quick-action chips, and collapsed `Custom Test Builder` expander) and delegates active/submitted sessions cleanly to `render_exam_runner`.
- **`ui/page_ledger.py`**: Reorganized into 4 tabs (`Action Center`, `Unit & Subtopic Matrix`, `AI Coach & Autopsy`, `Session History & Export`), added mastery-tier count badges, read `exam_date` from `master`, and fixed duplicate user message appending in `Ask My Ledger`.
- **`ui/page_mistake_vault.py`**: Added due-date pills (`Due Today`, `+Nd`, `Mastered`), bordered card layout, empty-state guidance, and `active_session` tracking on Re-Drill.
- **`ui/page_syllabus_ref.py`**: Replaced flat tables with a searchable subject & unit accordion showing `INFORMATIVE-ROBUST` / `PRIOR-DRIVEN` / `FRAGILE` badges and WP22 booklet citations, alongside `Booklet Blind Spots` and `Distractor Watchlist` tabs (replacing deprecated `use_container_width=True` with `width="stretch"`).
- **`ui/page_settings.py`**: Reorganized into 2-column settings cards (`Storage & GitHub Sync`, `Daily Pacing & Bank Progress`, `Exam Runner Defaults`, `Appearance Guide`, and `AI Coach (Gemini) Settings`).
