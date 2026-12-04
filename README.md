# ExamForge — 72nd BPSC Prelims CCE Forecasting & Coverage Platform

**Target Examination:** 72nd BPSC Combined Competitive Examination (CCE) Prelims  
**Tentative Exam Date:** `2027-01-17`  
**Architecture:** 100% Deterministic, Zero-LLM, Assumption-Free Cleanroom Engine (`seed=42`)

---

## 1. Non-Negotiable Architectural Invariants

1. **Strictly Zero LLMs:** Zero external inference SDKs, prompts, or API keys. All bilingual PDF parsing, exam-date-anchored Current Affairs detection, BM25 + TF-IDF classification, Bihar gazetteer tagging, structural archetype detection, and LSA concept clustering run 100% locally and deterministically.
2. **Dynamic Schema (No Fixed Subject/Unit Counts):** All subjects, units, and subtopics are loaded dynamically from SHA-256-verified CSVs in `data/registry/` (`registry_manifest.json`).
3. **Assumption-Free Score Maximization Objective:** Optimizes total achievable marks toward 150 under $M(S) = \sum_{u \in S} Q_u$ across the unconstrained trajectory $k = 1 \dots |\mathcal{U}|$ (expected-yield, worst-case historical MILP, and tail-risk CVaR-10% MILP). Verified official cutoffs in `data/registry/official_cutoffs.csv` serve strictly as milestone goalposts, never as a stopping ceiling.
4. **Zero Data Leakage & JSON-to-PDF Parity:** Chronological rolling-origin walk-forward validation (`M01–M08`) selects the production model strictly out of sample. All Streamlit tables, Markdown exports, and ReportLab PDFs render exclusively from `data/processed/72ND_BPSC_FORECAST_MASTER.json`.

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

# Launch interactive 4-tab portal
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
- `app.py` — Lean 4-tab Streamlit portal
- `tests/` — 12 automated cleanroom verification tests
