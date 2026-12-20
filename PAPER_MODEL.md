# BPSC paper model

The default Syllabus ranking estimates appearance. **Question counts** ranks static subtopics by the selected yield model and units by historical mean. **Plan my time** allocates an hour at a time within the visible filters. Current Affairs is available by unit. The original study planner stays separate. Switching levels recalculates the allocation. Adding the unit and subtopic plans together would count questions twice.

## Current model and evidence

Version 3 uses seven papers from six cycles. Each number below averages five chronological tests. Labels are held fixed within each comparison. The original v2 forecast and both 20 December 2026 comparisons are saved separately.

| Count distribution error (lower is better) | v2 on original labels | v3 on original labels | v2 on revised labels | v3 on revised labels |
|---|---:|---:|---:|---:|
| Subject | 1.93364 | 1.93364 | 1.93334 | 1.93334 |
| Unit | 1.14345 | 1.13781 | 1.14331 | 1.13795 |
| Subtopic | 0.57503 | 0.57248 | 0.57785 | 0.57524 |

The score is the sum of squared differences between forecast and observed cumulative probabilities over counts 0 through 150, averaged over items and then cycles. The adjustment reduced this score in five unit tests and four subtopic tests. The improvement is small. The subject model and point predictions have the same values as v2 when the labels are identical. The changed subject results after relabelling reflect a change in the target.

| Revised labels, subtopic ranking | Top 5 | Top 10 | Top 20 | Top 30 |
|---|---:|---:|---:|---:|
| Calibrated counts | 10.40 | 18.40 | 30.40 | 42.40 |
| Robust trend | 10.60 | 17.80 | 32.30 | 44.90 |
| Appearance | 8.40 | 16.60 | 33.13 | 43.93 |
| Previous joint model | 9.30 | 18.20 | 31.60 | 46.30 |
| Historical mean | 9.59 | 16.46 | 31.47 | 44.86 |

### Selecting a ranking for study time

The all-subtopic comparison gives the calibrated model 66.90 questions at Top 50, historical mean 67.12 and robust trend 66.90. The simple trend ablation gives 32.50, 44.30 and 66.00 at Top 20, 30 and 50. It transforms each paper separately, weights cycles with a two-cycle half-life, shrinks rates toward the level mean and reconciles the hierarchy. It uses equal-history subject means and omits the regression, occurrence tilt and fitted dispersion. The separate rebound detector is outside this pipeline.

The planning comparison covers 106 static subtopics. Current Affairs stays at unit level. Before each fold, use historical means until two earlier tests exist. Then choose the model with the highest sum of Top 30 and Top 50 capture on completed folds, with historical means first in a tie. The next-paper choice is simple trend.

| Static ranking | Top 20 | Top 30 | Top 50 |
|---|---:|---:|---:|
| Historical mean | 29.56 | 41.88 | 62.87 |
| Reconciled pooled rates | 29.67 | 43.30 | 62.60 |
| Simple trend | 29.67 | 43.50 | 65.40 |
| Robust trend | 29.87 | 42.90 | 64.30 |
| Calibrated counts | 28.27 | 43.10 | 63.60 |
| Rolling choice | 29.16 | 42.76 | 64.25 |

The rolling choice describes how the selection rule performed. Five folds provide little evidence about how well the chosen ranking will generalize. Probability and count distribution diagnostics still use the original models.

### How time is allocated

The planner estimates correctness per presented question. A skip counts as an opportunity to improve. Among misses it estimates the share that incurred a penalty, preferring mock observations for that topic and falling back to practice. With no misses it assumes a skip. Under the [BPSC Option E notice](https://bpsc.bihar.gov.in/wp-content/uploads/BPSC_content/Notices/Kaagaz_20260502_160639877178_BPSC-20260502-zjmn51.pdf), a corrected skip gains 1, and a corrected wrong answer or penalized blank gains 4/3. Older practice records can group free blanks with skips.

At each hour the mastery increment is the remaining learnable gap times the learning fraction divided by the effort multiplier (small 0.5, medium 1, large 2). The defaults use syllabus breadth, with Mental Ability small and Current Affairs and world mapping large. These are editable assumptions. Conservative planning limits the initial gap using the upper accuracy estimate. Expected gain multiplies the increment by question yield and by 1 plus the penalized share divided by 3.

For the target-score scenario, the offline job retains 1,024 of 50,000 seeded equal-history joint draws. It samples a Mental Ability quota from the cycle-balanced paper counts and splits the remaining slots conditionally. The earlier regime weights are a benchmark only. Each paper retains unit-level questions without a subtopic, and unclassified or excluded slots contribute zero. Filters limit eligible study hours while preserving the whole score baseline.

For each paper the planner adds the means and variances of independent correct, penalized and skipped outcomes. It uses a conditional normal approximation and averages the probability of reaching the chosen target over papers. It assigns each next hour to the best marginal probability, using expected gain to break ties. This greedy heuristic can miss a global optimum. The target defaults to 97 as an example. The results depend on assumed learning, coverage, and student accuracy, especially the 50% prior on untried topics. The scenario has no prospective calibration.

### How the model works

1. The v2 baseline estimates sparse item rates using Gamma-Poisson pooling. After three cycles it learns common coefficients for log counts, frequency, recent counts and volatility from earlier one-step predictions. Subject rates use a one-cycle half-life. Nonnegative weighted least squares reconciles expected totals, allowing unassigned subtopics. The count distribution uses a finite Conway-Maxwell-Poisson family with its mean solved numerically.
2. The appearance model blends pooled binary and count hit estimates. Each level learns a penalised logistic slope from earlier out-of-fold predictions. The offset is the training hit rate. A subtopic's probability cannot exceed its parent unit's probability.
3. Version 3 adjusts the zero count mass to reflect the separately calibrated hit estimate. A distribution with mean m on 0 to 150 can have a hit probability only between m/150 and min(m,1). After clipping to that interval, exponentially tilting the positive counts recovers the same mean. The deployed count forecast is an equal mixture of the original distribution and this adjustment. This preserves the mean and avoids estimating another weight from only five tests. The zero probability on the count tab can therefore differ from one minus the separate appearance estimate.
4. Robust trend averages log-transformed counts with a two-cycle half-life and two pseudo-cycles at the level mean. A nonnegative projection reconciles the means before an equal mixture with the v2 model and the occurrence adjustment. A square-root alternative is also scored. These are marginal distributions with reconciled means. Only the older joint simulator produces complete 150-slot draws.

### Classification and label review

The taxonomy has eight subjects, 43 units and 134 subtopics. The model combines word and character TF-IDF, syllabus profiles, multi-output kernel ridge regression and domain cues. At each level it compares candidates within the chosen parent and stops on a weak margin. Margins are screening rules, not probabilities. A classifier suggestion cannot change a reviewed question or reactivate a held row.

| Level | Profile-only matches | Best guess | Retained after screening | Matches among retained |
|---|---:|---:|---:|---:|
| Subject | 649/859 | 721/859 | 480/859 | 462/480 |
| Unit | 551/859 | 588/859 | 233/859 | 228/233 |
| Subtopic | 476/816 | 516/816 | 198/816 | 189/198 |

Each fold fits the vocabulary and model on earlier cycles plus the registry. Exact normalised text matches to the evaluation batch are excluded from training. Both 70th papers stay together. The comparator uses the closest syllabus profile and its ancestors. These scores measure agreement with current reviewed labels. The registry, routing rules, margins and labels were developed with access to historical questions. The results are retrospective and need independent confirmation on a new paper. Unlabelled subtopics do not enter leaf accuracy.

An offline review of the five held-out cycles found that 618 of 659 subtopic abstentions nevertheless had reviewed subtopics. Of the 43 unit-only items in those cycles, 15 were Geography. The classifier screen does not gate the reviewed forecast counts. The concentration of missing leaf labels warrants caution when comparing subjects.

The ten evidence-based path changes are recorded in `data/registry/syllabus_changes_v3.json`. The 49 unit-only questions have text-bound study details in `data/registry/study_concepts.csv`. They contribute to unit counts once. The exact subject, unit and subtopic sources remain in `pyq_labels.csv`. The original v2 comparison is preserved in `forecast_v3_fixed_labels.json`. The test suite reverses the ten changes in memory to reproduce v2 expected counts.

Run `python -m scripts.review_syllabus` for the per-question review queue and score report. For new material, pass `--new path/to/questions.csv` with unique `question_id`, `stem_en` and optional `option_a` through `option_d`. In `outputs/proposed_labels.csv`, best columns always give a path. Suggested columns can be blank. Review the text before updating the decision registry. Rebuild the runtime bank with `python -m scripts.build_runtime_pyq`, run `python -m scripts.audit_pyq_labels`, then rebuild the dashboard.

### Research used

- [BPSC combined syllabus](https://bpsc.bihar.gov.in/wp-content/uploads/BPSC_content/Misc/Syllabus-CC-Exam-Updated.pdf) provides the broad domain scope. The detailed taxonomy is ExamForge's interpretation.
- [Montero-Manso and Hyndman](https://arxiv.org/abs/2008.00444) discuss forecasting across groups of series. [Shmueli et al.](https://academic.oup.com/jrsssc/article-abstract/54/1/127/7112988) describe the flexible count family.
- [Tallman and West](https://arxiv.org/abs/2207.10013) describe entropic tilting. [Qian et al.](https://arxiv.org/abs/1505.00475) motivate keeping a simple combination in the benchmark.
- [Goren et al.](https://arxiv.org/abs/2405.11533) study hierarchical abstention. [Northcutt et al.](https://arxiv.org/abs/1911.00068) motivate using out-of-sample predictions to flag noisy labels. The local implementation uses a direct margin screen and chronological review.

## Historical baseline from the first snapshot

Each number is the mean count of matching questions in a held-out paper, with one vote per cycle and fractional credit for ties. The five test cycles run from the 67th through the 71st. Both 70th papers stay together, with half weight each. The earliest fit has one training cycle.

| Subtopic ranking | Top 5 | Top 10 | Top 20 | Top 30 |
|---|---:|---:|---:|---:|
| Original appearance | 7.70 | 16.30 | 33.26 | 43.61 |
| Historical mean | 9.39 | 16.26 | 31.33 | 44.56 |
| Last three cycles | 8.35 | 17.15 | 32.61 | 46.21 |
| Joint ensemble | 8.90 | 18.00 | 30.40 | 46.20 |

The joint model beat historical means in three of five top-10 comparisons, tied once and lost once. Its top-10 coverage ranged from 7 to 28 questions. The original appearance model had a lower subtopic Brier score (0.2385 versus 0.2725). The marginal hurdle model had lower count distribution error than the joint ensemble (CRPS 0.5876 versus 0.6174). The experimental ranking has no established general advantage.

The labels reflect current retrospective corrections. Historical event and label archives are incomplete. Time-ordered fitting controls which exam counts reach each fit. It cannot reconstruct the exact taxonomy an analyst would have used in earlier years. Topic-level observations in the same paper are dependent. Treat the next untouched paper as the prospective test.

## Statistical design

- Every draw starts with 150 slots. The tree splits them by subject, unit and subtopic. Root residuals absorb unusable or excluded slots. Unit residuals absorb missing subtopic labels. Their expected totals can be recovered by subtracting adjacent level sums.
- Each split uses a Dirichlet prior of 0.5 per child, including residual children where applicable. Posterior predictive draws use sequential beta-binomial splits. A cycle contributes average counts across its papers. With non-integer weights this is a power likelihood. The predictive distribution assumes stable category shares within a model and can underestimate structural change.
- The three histories use equal weights, a two-cycle half-life, and weight 0.35 for cycles with different marking rules. These settings are hypotheses. They have not been optimised. Expected counts use exact conditional means. Zero, three-plus, median, variance and central 50%, 80% and 95% intervals use 50,000 draws per variant per origin.
- Common mixture weights preserve the full-paper constraints. Equal weights apply until two completed validation folds exist. Later weights minimise earlier out-of-fold discrete CRPS averaged across units and subtopics plus 0.01 times squared distance to equal weights. The target regime comes from the cycle configuration.
- Comparators include a uniform allocation (expected random ranking), historical mean, previous cycle and last-three-cycle Poisson models, a Gamma-Poisson negative binomial and a hurdle model with a shifted Poisson positive count. These marginal models do not generate joint papers.
- Diagnostics include count MAE, CRPS, occurrence Brier and log loss, interval width and coverage, linear-gain NDCG, recall, regret, paired coverage deltas, weighted Jaccard across successive selections and five-bin appearance calibration error. Tied budgets use fractional membership. Regret compares coverage with perfect knowledge of that paper.
- The recurring themes come from retrospective text clustering on included stems. Inspect the question IDs before trusting a match. The dated event audit checks a 365-day window ending before each exam, capped at the snapshot date. Neither source affects the numerical model.

## Rebuild and verify

Run from the repository root with the backend dependencies installed.

```powershell
python -m scripts.paper_forecast --as-of 2026-12-20
python -m scripts.paper_replay
python -m scripts.export_bpsc_dashboard
python -m pytest tests/test_syllabus_review.py tests/test_paper_model.py tests/test_appearance.py tests/test_priorities.py tests/test_fastapi_workspace.py tests/test_pyq_labels.py -q
node --test tests/paper_plan.mjs
```

The Node tests use native TypeScript support in Node 24. Rebuilding replaces the dashboard JSON in data/processed. Restart a running API after rebuilding. Changed inputs disable the experimental views until a matching snapshot is available. The offline job uses no personal attempt data. The API computes mastery per request.

Use the actual information cutoff for a new forecast. Add `--freeze` once to create a dated record under data/registry. The command refuses to replace an existing freeze. The supplied dated copy preserves the projected counts, intervals, appearance estimates, model settings and benchmarks for prospective scoring. Version control is needed for an independent timestamp.

## Review earlier papers and score the target

The reference audit checks 150-slot coverage and excludes CDPO. The 64th and 65th reference groups cover only 65 and 87 distinct in-range slots respectively. Question numbers may be local to source sections. Do not fill missing slots with zeros.

To run an isolated historical replay, supply one folder per reviewed paper. Each folder contains paper.pdf, final_key.pdf, labels.csv and manifest.json. The manifest names the configured paper ID, booklet series, reviewer, official paper_url and key_url, and a sha256 object mapping each of the three filenames to its exact file digest. The field names for the first three values are paper, series and reviewer.

The labels CSV header is `q_num,series,status,subject_id,unit_id,subtopic_id,evidence`. Include all 150 slots exactly once. Use reviewed for included rows. A missing subtopic is allowed. Exclusions use deleted, outside_taxonomy, unusable or held with blank labels and documented evidence. A reviewer must verify booklet alignment and source authenticity. Hashes detect subsequent changes only.

```powershell
python -m scripts.paper_replay scratch/64th scratch/65th
python -m scripts.paper_replay --score data/registry/forecast_72nd_2026-12-20_v3.json scratch/72nd
```

These commands require the corresponding reviewed folders. The earlier-paper replay prints separate results and leaves production untouched. For comparisons against the original benchmark, compare the same held-out cycles. Later target scoring reads the frozen forecast without fitting it to the observed answers.
