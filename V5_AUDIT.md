# ExamForge V5 statistical audit

**Keep the current study plan.** V5-B passed the effort and regret checks. It failed the joint forecast and calibration checks. The comparison is available in Syllabus → Forecast → How the forecast works. The app reads a small summary only when the V4 input fingerprint matches. The experiment never writes to the personal ledger or replaces the active forecast.

## What was already implemented

The 12 rows below follow the final action table on pages 61–64 of *ExamForge V5 Statistical Audit*. At commit `c207c18`, **1 was complete, 8 were partial and 3 were absent**. A row counts as partial when an identifiable component existed but the full recommendation had yet to be delivered. This counts each bundled action once. It excludes speculative model variants elsewhere in the PDF.

| Priority and action | Before | Evidence and disposition |
|---|---|---|
| P0 · Common comparator, labels and missing information | Partial | V4 named several baselines and kept a slot manifest. V5 uses A for all gates, reports paired differences and separates label variance from posterior uncertainty. |
| P0 · Option E, blank protection and mock calibration | Partial | The [existing scorer](core/practice/attempt_store.py) handles explicit skips, substantive E and penalized blanks. The runner now shows total blank cost and a final review prompt, with no automatic answer changes. Individual calibration still requires timed mock history. |
| P0 · Answer risk and cutoff | Partial | The existing planner offers a conditional normal approximation. V5 simulates independent answers conditional on the drawn paper and a hypothetical cutoff. |
| P1 · Replace DTM with a two-level hierarchy | Absent | V5-B implemented as an experimental challenger. No promotion. |
| P1 · Older papers and value-ranked adjudication | Partial | V4 already had a review queue and adjudication tools. V5 ranks unresolved labels by expected value for one decision. The 56th–65th papers need verified keys and double review. No historical results or labels were invented. |
| P1 · Minimax regret | Absent | Implemented a constrained optimization over five cost scenarios. This gives no guarantee over the entire continuous cost box. |
| P2 · Independent current-affairs and Bihar attributes | Partial | The corpus contains overlapping attributes and a [dated event registry](data/registry/primary_events.csv) exists. Lag survival and prospective calibration remain open. V5 preserves the common historical taxonomy for comparison. |
| P2 · Elo/1PL, mock calibration and FSRS | Partial | The current tracker has mastery estimates, mock-aware penalties and review scheduling. Difficulty, retention and hours-to-learning require real exposure histories. These models remain deferred. |
| P3 · Isolate complex challengers | Partial | V4 supports ablations. V5 tests slow decay separately and excludes label-shift correction from the main estimates. Logistic-normal and multi-annotator models need more cycles or independent labels. |
| P4 · Fewer predictive draws and conditional hit estimates | Partial | V4 included analytic means. V5 uses 10,000 draws per variant and averages conditional hit probabilities for leaves. Simulation error still matters for rare events. |
| P5 · Simplify the count model | Absent | V5 omits the legacy shock, transfer matrix, count caps and hurdle/dispersion adjustments. Earlier models remain available for reproducibility. |
| P5 · Avoid deep learning for six-cycle counts | Complete | The existing paper models already used statistical counts. Question-text classification is a separate task. |

## Corrections to the audit

- The [frozen V4 results](data/processed/paper_forecast.json) record **two of six** checks passed. Relative to Historical Mean the simulated mark differences at 170, 250, 350 and 450 hours are +0.017, −0.093, −0.175 and −0.078. At 250 hours V4 gained 0.774 over V3. Those statements use different reference models. All V5 gates use one reference.
- Of 1,200 slots, 150 belonged to the cancelled paper. The 1,050 remaining include 17 deleted, 2 held, 16 outside the taxonomy, 8 quarantined and 1 unusable. Of 1,006 usable items, 912 were curated and 94 came from the corpus only. There are 957 recorded leaves and 49 unit-only records. The old 100-item queue was a review shortlist. It was never a count of missing leaves.
- The hard classifier abstains on 77.90% of slots. The reported Hard capture of 33.67 depends on normalizing a selected subset. A high capture number by itself cannot establish an advantage.
- [V4 imputation statistics](scripts/run_v4_validation.py) use variability across five simulation batches to estimate Monte Carlo error. Interpreting the resulting 0.8207 as the fraction of information lost to missing data is unjustified. V5-A separately computes the expected conditional posterior variance and variance of conditional means of the latent expected counts. The mean per-leaf share due to labels is **5.21%** under independent categorical imputations and fixed classifier probabilities. This is a different estimand. It excludes classifier parameter uncertainty, dependence between labels and future-paper noise.

## Historical comparison

The first four rows use the locked V4 evaluation. The last two use the new chronological replay. Train on the 66th first, predict the 67th re-exam and advance one cycle at a time through the 71st. Average the two 70th papers within one test cycle. Training assigns each half weight. Score against recorded labels, even though some slots have no observed leaf. Top-k is the mean number of observed questions covered by those k subtopics. CRPS and its tail-weighted variant measure distribution error, with lower values preferred.

| Model | Top 20 | Top 30 | Top 50 | Leaf CRPS | Tail CRPS ≥1 | Simulated marks at 250 h |
|---|---:|---:|---:|---:|---:|---:|
| Historical Mean | 31.47 | 44.86 | 67.12 | 0.6712 | 0.3878 | 59.27 |
| Robust trend | 32.50 | 44.30 | 66.00 | 0.5863 | 0.3427 | 59.97 |
| V3 | 30.40 | 42.40 | 66.90 | 0.5752 | 0.3373 | 58.40 |
| V4 | 31.07 | 43.17 | 63.08 | 0.6013 | 0.3518 | 59.17 |
| V5-A | 30.60 | 43.70 | 67.60 | 0.6176 | 0.3578 | 59.28 |
| V5-B | 30.90 | 44.90 | 69.10 | 0.6251 | 0.3634 | 59.36 |

The planning algorithms and reconstruction assumptions differ across versions. Marks describe a simulated workflow, not demonstrated learning gains. Only the A/B pair uses the new matched evaluation. Five targets are too few to claim a reliable improvement or to select a winning hyperparameter after a sweep.

| V5-B gate | A | B | Decision |
|---|---:|---:|---|
| Unit energy / mean-composition log loss | 10.093 / 3.762 | 10.479 / 3.787 | Fail. Both must improve on average and in at least four cycles, with no log loss increase above 0.05. |
| Questions covered per 100 hours | 18.417 | 18.883 | Pass. Permitted drop at most 0.5. |
| Unit weighted interval score / subject 80% coverage | 1.205 / 87.5% | 1.243 / 90.0% | Fail. WIS increased. Coverage tolerance is 70–90%. |
| Mean of worst scenario regret at 250 hours | 12.789 | 12.620 | Pass. Regret decreased at all four budgets. Worst cycle-averaged stress difference was −0.015 marks against a floor of −0.1. |

## What the experiment computes

1. **Inputs.** Use the [historical classifier](core/forecasting/quantification.py) with prefix-only training and temperature fitting. Preserve recorded leaves, mask unit-only items and fractionally allocate remaining gaps to reconstruct 150 slots. This assumes missing slots resemble the available text evidence. Scoring those slots as known ground truth would introduce bias.
2. **V5-A.** Add ½ to each weighted leaf count, draw a Dirichlet composition, then draw 150 multinomial questions. For uncertain label i with probability p and weight w, the contribution to variance of the fitted share is w²p(1−p)/α₀². For each unresolved slot, compute expected improvement in top-30 coverage after observing that label and reselecting the list. The resulting 93-slot queue is a sensitivity diagnostic. Check exclusions and final keys before any review. Its values cannot be added across slots.
3. **V5-B.** Pool leaves with fewer than ten weighted observations within their unit, leaving 69 bins in the final fit. Model subject counts and conditional bin counts with Dirichlet-multinomial distributions. Fit concentrations on a 120-point log grid from 5 to 500. Use lognormal priors with medians 80 and 40 and log standard deviations 0.7 and 0.8. Share the second concentration across subjects. This is an empirical Bayes approximation with fitted means. Expand pooled bins using smoothed within-bin shares. Mix 75% equal history with 25% four-cycle half-life weighting. Sensitivities include pooling thresholds 0, 5 and 15, equal and decay-only fits, six-cycle decay and either 70th sitting alone.
4. **Validation.** Each predictive paper sums to 150. Compute leaf hits as the average of 1−(1−p)¹⁵⁰, sample central intervals and randomized tie ranks. Joint energy score uses paired draws. Composition log loss is the cross-entropy of the mean shares. It does not test the entire joint count distribution. Save randomized PIT values and interval scores for both aggregation levels.
5. **Planning.** Assume accuracy 0.92−0.42 exp(−h/c) and penalize every miss by ⅓. A equalizes marginal gain per hour. B minimizes maximum regret versus the best allocation in each of five scenarios using SLSQP. Vary costs by ±30% together and in opposing high/low count groups. Hold evaluation scenarios common to A and B. Hours are continuous. Small blocks need scheduling before use.
6. **Risk.** For each drawn paper, simulate a binomial number correct per leaf. At 250 hours the conditional answer standard deviation is about 7.83 marks for each model. The independent normal cutoff with mean 90 and SD 3 is a stress assumption. The resulting clearance fractions are unsuitable as personalized probabilities. Real learners can skip, and both accuracy and the cutoff can vary with paper difficulty.

## Reproduction

From the repository root run `python -m scripts.validate_v5` and `python -m pytest -q tests/test_v5.py tests/test_bpsc_help.py`. The [research output](data/processed/v5_research.json) stores seed 7291, all fold differences, variant metrics, predictive intervals, the label audit and four hour budgets. The [live model documentation](PAPER_MODEL.md) remains the reference for deployed forecasts. Revalidate on a genuinely new cycle before promotion.
