# ExamForge Changelog

All notable modifications to the repository are recorded here chronologically.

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
