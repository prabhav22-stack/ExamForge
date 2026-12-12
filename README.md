# ExamForge — Deterministic Exam Forecasting & Syllabus Weighting Engine

**Scope:** Multi-Cycle Past-Paper Classification, Hierarchical Count Forecasting & Syllabus Weighting  
**Architecture:** Zero-LLM Deterministic Runtime Core (`seed=42`; 127 historical PYQ overrides promoted via offline Groq-assisted / human audit in `verified_labels.csv`)

---

## 1. Non-Negotiable Architectural Invariants

1. **Zero-LLM Runtime Core & Offline Audit:** Zero external inference SDKs, prompts, or API keys in `core/`, `scripts/`, or `app.py`. Classification runs 3 active tiers (verified overrides + regex routers + BM25/TF-IDF/Entity/Booklet; Tier 4 `LinearSVC` dormant below `loeo_min_labeled=250`). `127` historical PYQ overrides were curated via offline Groq-assisted / human-promoted audit (`tools/groq_label_auditor.py`).
2. **Dynamic Schema & Dual SHA-256 Locks:** All subjects, units, and subtopics load dynamically from SHA-256-verified CSVs/YAMLs in `data/registry/` (`registry_manifest.json`), with secondary input locking in `data/processed/inputs_manifest.json`.
3. **Nested Bayesian Stacking & Exploratory Subtopics:** Cycle-grouped rolling-origin CV (`N_eff_unweighted=6.0`, `Kish ESS=5.6115`, `4` evaluation cycle groups) fits strictly nested out-of-sample `M_STACK` weights; 134-subtopic ranking is exploratory and cold-start net marks are prior-conditional until `>=2` mock logs are added.
4. **Exhaustive 5-Stage Parity Gate:** All Streamlit tabs, Markdown dossiers, CSVs, and byte-identical ReportLab PDFs render exclusively from the master forecast JSON (`data/processed/*_FORECAST_MASTER.json`).

---

## 2. Quick Start

```powershell
# Install dependencies
pip install -r requirements.txt

# Phase 1: Acquire & parse historical examination papers
python scripts/acquire_pyqs.py

# Phase 3: Run 100% Zero-LLM deterministic classification & audits
python scripts/classify_corpus.py

# Full Pipeline: Classification, Walk-Forward Ablation, MC/MILP Frontiers, MASTER JSON & PDF
python scripts/run_pipeline.py

# Verify JSON-to-PDF parity & cleanroom invariants
python scripts/verify_parity.py

# Run full pytest cleanroom suite
python -m pytest tests/ -v

# Launch interactive 6-page study workspace (Today, Practice, Performance, Revision, Syllabus, Settings)
streamlit run app.py

# Isolated local preview (separate gitignored ledger in scratch/preview/, no GitHub sync):
#   Preview-ExamForge.cmd        (Windows; prefers .venv\Scripts\python.exe, port 8589)
#   python -m streamlit run app.py -- --preview
```

Requires Streamlit 1.67 (`streamlit>=1.67.0,<1.68.0` in `requirements.txt`).

Run `python -m scripts.build_runtime_pyq` after updating the curated PYQ bank or its text cleanup rules. Include the regenerated `data/processed/practice_bank_runtime.parquet` with the release. ExamForge validates its source fingerprint and falls back to the regular loader when the prepared bank is unavailable or stale.

The answer controls and question palette use Streamlit Components v2. Settings offers standard Streamlit controls as an alternative. The browser Performance timeline records `examforge:choices:feedback`, `examforge:choices:result` and the corresponding `navigate` measures for local profiling.

**Ledger backend (optional Postgres):** set `DATABASE_URL` in Streamlit secrets (Supabase/Neon pooler connection string) and the ledger moves from the GitHub `ledger-data` branch to Postgres — single-row writes in tens of ms instead of whole-file GitHub API commits. On a fresh database it auto-seeds from the existing GitHub/local ledger; if Postgres is unreachable it falls back to GitHub/local automatically. Verify with `python scripts/migrate_ledger_to_postgres.py`. Settings shows the active backend label.

### Running the Diagnostics API

```powershell
uvicorn backend.api:app --reload --port 8000
```

Endpoints: `/v1/health`, `/v1/diagnostics/summary`, `/v1/diagnostics/units`, `/v1/diagnostics/subtopics`, and `/v1/prescriptions/action-plan`.

---

## 3. Repository Layout

- `config/engine_config.yaml`, `config/*_cycle_rules.yaml` — Engine hyperparameters & read-only cycle audit metadata
- `data/registry/` — Dynamic canonical taxonomy CSVs, domain lexicons, cutoff records, and `registry_manifest.json`
- `core/syllabus/registry.py` — Consolidated fail-loud canonical syllabus registry
- `core/historical_data/` — Multi-source PYQ fetcher (`acquire.py`), bilingual column parser (`pdf_parser.py`), corpus validator (`corpus.py`)
- `core/classification/` — Zero-LLM text cleaner, CA detector, BM25+TF-IDF classifier, regional context tagger, 7-archetype detector, margin audit queue
- `core/forecasting/` — Dirichlet-Multinomial (`150` conserved), Empirical Bayes Gamma-Poisson / NegBin + Hurdle, Beta-Binomial, permutation regime-shift & BH-FDR trends, LSA repeat-concept miner
- `core/calibration/evaluator.py` — Rolling-origin walk-forward count (`NLL`, `RPS`, `MAE`, `PI80`) & binary (`Brier`, `BSS`, `ECE`) evaluator
- `core/portfolio_optimisation/coverage_optimizer.py` — 25,000-draw joint hierarchical MC + HiGHS MILP worst-case & CVaR-10% frontiers
- `core/preparation/` — Empirical CA lookback window & data-derived unit briefs
- `core/reporting/pdf_builder.py`, `core/reporting/hierarchy_pdf_builder.py` — Deterministic ReportLab PDF report & syllabus weighting guide generators
- `outputs/` — Generated PDFs, Markdown summary, diagnostic reports, and review CSVs
- `app.py` — 6-page Streamlit study workspace: Today, Practice, Performance, Revision, Syllabus, Settings (`core/reporting/portal_loaders.py` payloads preserved for parity tests)
- `tests/` — Automated cleanroom, statistical, and metamorphic audit verification tests
