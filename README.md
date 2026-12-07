# ExamForge — 72nd BPSC Prelims CCE Forecasting & Coverage Platform

**Target Examination:** 72nd BPSC Combined Competitive Examination (CCE) Prelims  
**Tentative Exam Date:** `2027-01-17`  
**Architecture:** Zero-LLM Deterministic Runtime Core (`seed=42`; 127 historical PYQ overrides promoted via offline Groq-assisted / human audit in `verified_labels.csv`)

---

## 1. Non-Negotiable Architectural Invariants

1. **Zero-LLM Runtime Core & Offline Audit:** Zero external inference SDKs, prompts, or API keys in `core/`, `scripts/`, or `app.py`. Classification runs 3 active tiers (verified overrides + regex routers + BM25/TF-IDF/Entity/Booklet; Tier 4 `LinearSVC` dormant below `loeo_min_labeled=250`). `127` historical PYQ overrides were curated via offline Groq-assisted / human-promoted audit (`tools/groq_label_auditor.py`).
2. **Dynamic Schema & Dual SHA-256 Locks:** All subjects, units, and subtopics load dynamically from SHA-256-verified CSVs/YAMLs in `data/registry/` (`registry_manifest.json`), with secondary input locking in `data/processed/inputs_manifest.json`.
3. **Nested Bayesian Stacking & Exploratory Subtopics:** Cycle-grouped rolling-origin CV (`N_eff_unweighted=6.0`, `4` evaluation cycle groups) fits strictly nested out-of-sample `M_STACK` weights; 134-subtopic ranking is exploratory (`OOS Top-10 ~18%`) and cold-start net marks are prior-conditional until `>=2` mock logs are added.
4. **Exhaustive 5-Stage Parity Gate:** All Streamlit tabs, Markdown dossiers, CSVs, and byte-identical ReportLab PDFs render exclusively from `data/processed/72ND_BPSC_FORECAST_MASTER.json`.

---

## 2. Quick Start

```powershell
# Install dependencies
pip install -r requirements.txt

# Phase 1: Acquire & parse official BPSC Prelims papers (66th–71st verified)
python scripts/acquire_pyqs.py

# Phase 3: Run 100% Zero-LLM deterministic classification & audits
python scripts/classify_corpus.py

# Full Pipeline: Classification, Walk-Forward Ablation, MC/MILP Frontiers, MASTER JSON & PDF
python scripts/run_pipeline.py

# Verify JSON-to-PDF parity & cleanroom invariants
python scripts/verify_parity.py

# Run full pytest cleanroom suite
python -m pytest tests/ -v

# Launch interactive 6-tab portal
streamlit run app.py
```

---

## 3. Repository Layout

- `config/engine_config.yaml`, `config/bpsc_cycle_rules.yaml` — Engine hyperparameters & read-only cycle audit metadata
- `data/registry/` — Dynamic canonical CSVs, `ca_lexicons.yaml`, `bihar_gazetteer.yaml`, `official_cutoffs.csv`, `registry_manifest.json`
- `core/syllabus/registry.py` — Consolidated fail-loud `CanonicalBPSCRegistry`
- `core/historical_data/` — Multi-source PYQ fetcher (`acquire.py`), bilingual column parser (`pdf_parser.py`), corpus validator (`corpus.py`)
- `core/classification/` — Zero-LLM text cleaner, 6-signal CA engine, BM25+TF-IDF classifier, Bihar tagger, 7-archetype detector, margin audit queue
- `core/forecasting/` — Dirichlet-Multinomial (`150` conserved), Empirical Bayes Gamma-Poisson / NegBin + Hurdle, Beta-Binomial, permutation regime-shift & BH-FDR trends, LSA repeat-concept miner
- `core/calibration/evaluator.py` — Rolling-origin walk-forward count (`NLL`, `RPS`, `MAE`, `PI80`) & binary (`Brier`, `BSS`, `ECE`) evaluator
- `core/portfolio_optimisation/coverage_optimizer.py` — 25,000-draw joint hierarchical MC + HiGHS MILP worst-case & CVaR-10% frontiers
- `core/preparation/` — Empirical CA lookback window (`2027-01-17`-anchored) & data-derived unit briefs
- `core/reporting/pdf_builder.py` — ReportLab `NumberedCanvas` PDF report generator
- `outputs/` — Generated PDF, Markdown summary, `ca_audit_report.md`, `taxonomy_gap_report.md`, and `manual_review_queue.csv`
- `app.py` — 6-tab Streamlit intelligence portal (`core/reporting/portal_loaders.py`)
- `tests/` — Automated cleanroom, statistical, and WP22–WP28 audit verification tests
