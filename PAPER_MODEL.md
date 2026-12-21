# BPSC paper model

## 72nd prelims • v4 evaluation

**Keep v4 experimental.** The Syllabus audit shows the results of the five chronological tests. The v4 CLI writes a separate portfolio. See the [PDF audit](#pdf-recommendation-audit) for the differences from revision 93cc2d3.

Run locally from the repository root. The reference run used Python 3.13 with optional CVXPY 1.10.0 and Clarabel 0.11.1 for the independent solver check. Without them the gap is unavailable and phase 4 cannot pass.

```sh
python -m scripts.audit_low_margin_pyqs
python -m scripts.run_v4_validation --execution
python -m scripts.paper_forecast --as-of 2026-12-20 --validation outputs/v4_validation.json
python -m scripts.run_pipeline --budget 250
```

The seed is 7291. The validation JSON includes the fold records and runtime. The version 4 snapshot carries the research results under v4 alongside the compatibility data. Use --legacy-v3 for the old pipeline. New human decisions change the inputs and require a rebuild.

Use --mock-logs with a local CSV for a personalized CLI plan. To limit hours, pass --config with a copy of data/syllabus_effort_config.json containing an optional top-level `"hour_bounds": {"MENTAL_ABILITY": {"min": 8, "max": 24}}`. Subject limits apply to sums. A subtopic ID limits a single leaf. The projection clips the subject sums at each shared budget multiplier and bisects until feasible. Conflicting minimums or caps raise an error. Import human decisions by filling reviewed_id in outputs/v4_review.csv and running `python -m scripts.audit_low_margin_pyqs --reviewed outputs/v4_review.csv`.

### Changes since 93cc2d3

| Five-cycle measure | Prior v4 | Revised v4 |
| --- | ---: | ---: |
| Top-20 questions | 27.60 | 31.07 |
| Top-30 questions | 40.90 | 43.17 |
| Top-50 questions | 62.10 | 63.08 |
| Subtopic twCRPS from 1, lower is better | 0.3803 | 0.3518 |
| Expected marks across four budgets | 60.00 | 61.07 |
| Regret across four budgets | 12.18 | 11.11 |
| Subject 80% interval coverage | 83.75% | 87.50% |
| Label error reduction vs hard counts, original resampling stream | −0.43% | 27.19% |

The original stream gives a like-for-like comparison. The expanded 20-shift evaluation lowered mean L1 error from 1.2823 to 0.8446. Each paired replicate cleared the 20% threshold. This comparison uses hidden labels during classification. Historical reconstruction separately conditions on all available observations once the corresponding paper joins the training set.

The branch with concept costs improved the 250-hour model's advantage over historical mean from −0.09 to +0.05 under its own cost assumptions. Actual study times are unavailable, so it remains optional. None of the four models cleared the historical cutoffs with the default assumptions. The estimated probability of a gain larger than half a mark over v3 is 66.7%, below the 80% threshold.

### Acceptance

Five expanding windows predict 67 through 71. Both 70 papers use only history through 69 and each gets half the cycle weight. Scoring uses available reviewed counts at each level. The 150-slot simulator also models unknown slots, including exclusions. This creates a mismatch with incomplete leaf targets. Imputations never become observed outcomes. Marks are expectations on those held-out counts under assumed learning curves, not candidate exam results.

| Phase | Result | Evidence |
| --- | --- | --- |
| 0 | PASS | Repeated baseline rates, samples and forecast metrics agree on strict prefixes. |
| 1 | PASS | Residual 0.0%. Shift L1 improvement 34.14% vs 20% required. |
| 2 | FAIL | Top-20 31.07 vs 31.5 and Top-30 43.17 vs 45. Cycle 69 Top-30 difference vs mean +1.91. |
| 3 | FAIL | Subject 80% coverage 87.50%. 50,000 simulated papers in 1.373 s. |
| 4 | FAIL | 3,000-scenario objective gap 0.00000500 marks. Full solve 0.682 s. 4/5 wins, posterior P(gain > 0.5) 0.667. |
| 5 | FAIL | Minimum locked-plan gain across cost shifts, budgets and comparators -0.279 marks. |

### Held-out performance

| subtopic | top5 | top10 | top20 | top30 | top50 | ndcg10 | recall10 | regret10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean | 9.5900 | 16.4619 | 31.4675 | 44.8614 | 67.1236 | 0.3919 | 0.1203 | 22.7381 |
| robust | 10.5000 | 19.2000 | 32.5000 | 44.3000 | 66.0000 | 0.4208 | 0.1400 | 20.0000 |
| v3 | 10.4000 | 18.4000 | 30.4000 | 42.4000 | 66.9000 | 0.4147 | 0.1352 | 20.8000 |
| v4 | 10.5000 | 17.1333 | 31.0667 | 43.1667 | 63.0778 | 0.4051 | 0.1249 | 22.0667 |

| subtopic | crps | tw1 | tw2 | mae | brier | log_loss | coverage50 | width50 | coverage80 | width80 | coverage95 | width95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean | 0.6712 | 0.3878 | 0.1819 | 0.9678 | 0.2834 | 0.8625 | 0.7067 | 1.3358 | 0.8194 | 2.1418 | 0.9515 | 3.2448 |
| robust | 0.5863 | 0.3427 | 0.1538 | 0.8817 | 0.2435 | 0.6931 | 0.7873 | 1.4478 | 0.9254 | 2.4701 | 0.9769 | 3.4836 |
| v3 | 0.5752 | 0.3373 | 0.1515 | 0.8726 | 0.2380 | 0.6697 | 0.8261 | 1.5493 | 0.9328 | 2.3851 | 0.9746 | 3.4388 |
| v4 | 0.6013 | 0.3518 | 0.1575 | 0.9118 | 0.2495 | 0.9250 | 0.7873 | 1.5403 | 0.9284 | 2.5672 | 0.9694 | 3.8463 |

| unit | top5 | top10 | top20 | top30 | ndcg10 | recall10 | regret10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mean | 26.5667 | 45.7000 | 79.2048 | 106.7524 | 0.7195 | 0.3197 | 18.8000 |
| robust | 28.4000 | 45.1000 | 78.8000 | 108.1000 | 0.7249 | 0.3157 | 19.4000 |
| v3 | 28.4000 | 45.2000 | 77.3000 | 108.7000 | 0.7340 | 0.3163 | 19.3000 |
| v4 | 26.3000 | 44.2500 | 76.8111 | 106.1667 | 0.7059 | 0.3093 | 20.2500 |

| unit | crps | tw1 | tw2 | mae | brier | log_loss | coverage50 | width50 | coverage80 | width80 | coverage95 | width95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean | 1.3168 | 1.2060 | 1.0080 | 1.8532 | 0.1107 | 0.4227 | 0.5256 | 2.3302 | 0.7953 | 4.5302 | 0.9023 | 6.7953 |
| robust | 1.1675 | 1.0771 | 0.9089 | 1.6827 | 0.0904 | 0.3682 | 0.5628 | 2.3814 | 0.8349 | 4.6186 | 0.9465 | 7.0093 |
| v3 | 1.1379 | 1.0498 | 0.8854 | 1.6591 | 0.0882 | 0.3269 | 0.6186 | 2.6000 | 0.8512 | 4.8744 | 0.9791 | 7.5674 |
| v4 | 1.2119 | 1.1187 | 0.9418 | 1.7107 | 0.0932 | 0.3678 | 0.6326 | 2.8605 | 0.8302 | 5.3256 | 0.9628 | 8.2791 |

| subject | top5 | ndcg10 | recall10 | regret10 |
| --- | --- | --- | --- | --- |
| mean | 114.9000 | 0.9814 | 1.0000 | 0.0000 |
| robust | 115.5000 | 0.9822 | 1.0000 | 0.0000 |
| v3 | 116.6000 | 0.9825 | 1.0000 | 0.0000 |
| v4 | 115.5000 | 0.9820 | 1.0000 | 0.0000 |

| subject | crps | tw1 | tw2 | mae | brier | log_loss | coverage50 | width50 | coverage80 | width80 | coverage95 | width95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean | 2.6002 | 2.6002 | 2.5997 | 3.6030 | 0.0000 | 0.0012 | 0.5500 | 5.2250 | 0.7875 | 9.5500 | 0.9000 | 14.6250 |
| robust | 2.1770 | 2.1770 | 2.1769 | 2.8018 | 0.0000 | 0.0002 | 0.6500 | 5.2500 | 0.8625 | 9.8250 | 0.9000 | 14.9000 |
| v3 | 1.9333 | 1.9333 | 1.9333 | 2.5570 | 0.0000 | 0.0003 | 0.7000 | 4.7000 | 0.8375 | 9.0250 | 0.9375 | 13.7000 |
| v4 | 2.5242 | 2.5240 | 2.5224 | 3.1866 | 0.0002 | 0.0051 | 0.7625 | 6.9750 | 0.8750 | 13.2750 | 0.9625 | 20.1750 |

Each Top-k value counts questions captured with fractional tie credit. For integer z, CRPS sums (F(z) − 1[y ≤ z])² from zero. tw1 and tw2 start at 1 and 2. The historical baseline normalizes cycle means plus 0.05. Robust Trend reconciles a half-life-two log1p trend shrunk by two cycles toward the mean. Both use 150 multinomial slots. V3 uses the prefix panel and calibrated appearance blend for distribution scores and panel rates for greedy planning. Greedy multiplies the chosen marginal return by 0.85 each hour.

Held-out scores use official UR male cutoffs. Regret is the difference from an allocation fitted with the observed counts. Clear is the share meeting the cutoff.

| Hours / model | score | regret | clear | gain_mean | gain_v3 |
| --- | --- | --- | --- | --- | --- |
| 170/mean | 55.9434 | 8.5225 | 0.0000 | 0.0000 | 0.9042 |
| 170/robust | 56.4035 | 8.0624 | 0.0000 | 0.4601 | 1.3643 |
| 170/v3 | 55.0391 | 9.4267 | 0.0000 | -0.9042 | 0.0000 |
| 170/v4 | 55.9599 | 8.5059 | 0.0000 | 0.0165 | 0.9208 |
| 250/mean | 59.2668 | 10.4707 | 0.0000 | 0.0000 | 0.8669 |
| 250/robust | 59.9659 | 9.7716 | 0.0000 | 0.6991 | 1.5660 |
| 250/v3 | 58.3999 | 11.3376 | 0.0000 | -0.8669 | 0.0000 |
| 250/v4 | 59.1734 | 10.5641 | 0.0000 | -0.0934 | 0.7735 |
| 350/mean | 63.0338 | 12.0083 | 0.0000 | 0.0000 | 0.9078 |
| 350/robust | 63.8310 | 11.2112 | 0.0000 | 0.7972 | 1.7050 |
| 350/v3 | 62.1260 | 12.9161 | 0.0000 | -0.9078 | 0.0000 |
| 350/v4 | 62.8584 | 12.1837 | 0.0000 | -0.1754 | 0.7324 |
| 450/mean | 66.3563 | 13.1153 | 0.0000 | 0.0000 | 0.7305 |
| 450/robust | 67.2048 | 12.2669 | 0.0000 | 0.8484 | 1.5789 |
| 450/v3 | 65.6258 | 13.8458 | 0.0000 | -0.7305 | 0.0000 |
| 450/v4 | 66.2786 | 13.1930 | 0.0000 | -0.0777 | 0.6528 |

Positive differences favor v4. Compare capture and tw1 with Mean, and marks averaged across budgets with v3. With K = 5, DM = √K mean(d)/sd₀(d), HLN = √(4/5) DM. The one- and two-sided tests use t₄. The posterior uses t₄ centered at mean(d) with scale sd₁(d) √(1/K + mean(1/j)), j = 1…5. Below, inside and above refer to the symmetric equivalence interval. The tiny sample limits inference.

| Gain | mean | dm | hln | one | two | rope | below | inside | above |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top30 | -1.6948 | -1.0550 | -0.9436 | 0.8006 | 0.3988 | 0.7500 | 0.6070 | 0.1459 | 0.2472 |
| tw1 | 0.0361 | 2.5986 | 2.3243 | 0.0404 | 0.0808 | 0 | 0.1344 | 0.0000 | 0.8656 |
| marks | 0.7699 | 2.6882 | 2.4044 | 0.0370 | 0.0740 | 0.5000 | 0.0469 | 0.2861 | 0.6670 |

### Labels and imputation

Temperature minimizes earlier out-of-fold log loss, starting at 0.1. For calibrated g = softmax(logits/T) and normalized historical prior p with one pseudocount per leaf, iterate qᵢⱼ ∝ gᵢⱼ πⱼ/pⱼ across allowed classes and πⱼ = (Σᵢ qᵢⱼ + 15pⱼ)/(n+15). All recorded historical leaves stay one-hot during reconstruction. Explicit judgments take priority and recorded unit-only rows restrict the admissible leaves. The simulated shift resamples 150 labeled questions per target using lognormal class weights and hides their labels during prediction. Hard counts normalize assigned questions. The table averages 20 paired shifts per paper. Replicate zero uses the previous benchmark’s resampling stream.

With L=20 completed histories and 2,500 draws each, Q̄ = mean(Qₗ), Ū = mean(Uₗ), B = sample variance(Qₗ), T = Ū + (1+1/L)B and FMI = (1+1/L)B/T. Uₗ uses five independent batch estimates with sample variance divided by five. FMI includes Monte Carlo variation, especially for discrete endpoints.

| Method | Residual | Shift L1 |
| --- | --- | --- |
| Hard | 0.7790 | 1.2823 |
| Fractional | 0 | 0.8446 |
| 20 imputations | 0.0000 | 0.8464 |

| Estimand | Average leaf FMI |
| --- | --- |
| mean | 0.8207 |
| hit | 0.7570 |
| 2.5 | 0.0000 |
| 10 | 0.0059 |
| 25 | 0.1156 |
| 75 | 0.3135 |
| 90 | 0.4588 |
| 97.5 | 0.5487 |

### Block and tree simulation

Use static subject shares with zero replacement 0.0001. Let d be the Euclidean norm of the centered log ratio to componentwise medians. Set s = max(0.05, 1.4826 median(d)). The weight is a × min(1,1.65s/d) divided by 1+ρ for each 70 replicate. Power a equals 0.5 before 68, 0.85 at 68 and 1 thereafter. Disable Huber below three papers. Enable shocks once cycle 69 is in training. Estimate ρ by clipping between-cycle variance divided by total between plus within-70 variance to [0.25,0.75], summing variances over subjects.

Use weighted population moments. Draw M on 8…12 with mass proportional to exp(−(M−μ)²/(2 max(0.75²,v))). For CA shares among remaining slots use mean p clipped to [0.001,0.999], variance V and n = 150−μ. Set f = 3.5²/(138p(1−p)), r = max(nV/(p(1−p)),f), k = clip((n−r)/max(10⁻⁸,r−1),0.001,10⁶) capped at 137/max(10⁻⁸,f−1)−1. Draw C from Binomial(150−M, Beta(pk,(1−p)k)). Allocate M by unit and C by six groups, then to leaves via multinomials with shrinkage ≥ 0.5.

Allocate 150−M−C down the static tree. For weighted child totals with sum N, proportions u and J children, λ = clip((1−Σu²)/((N−1)Σ(u−1/J)²),0,1), using 1 for degenerate nodes. Normalize max(10⁻⁶,(1−λ)u+λ/J) to get m. At each depth pool node and paper terms with weights w. With child counts x and parent totals X, set A = Σ w Σ mⱼ[ψ(xⱼ+κmⱼ)−ψ(κmⱼ)], D = Σ w [ψ(X+κ)−ψ(κ)]. Iterate κ ← clip((κA+1)/(D+0.05),0.5,500) with bounded penalized likelihood fallback. Sample child shares from Dirichlet(κm), then multinomial counts conditional on the parent. With probability 0.12 replace root m by its midpoint with the observed cycle 69 share vector. Sum the 134 leaves into 43 units and 8 subjects.

The parameter sweeps use the same 20 imputations as the primary forecast. Compute expected counts analytically down the tree, averaging over imputations. Use these means to rank tied nodes and the 50,000 scenarios for distribution scores and optimization.

| Setting | top20 | top30 | top50 | tw1 | tw2 | crps | subject80 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fractional | 31.0000 | 42.3467 | 62.6000 | 0.3512 | 0.1573 | 0.6009 | 0.8750 |
| hard | 21.6978 | 33.6667 | 54.7111 | 0.4391 | 0.2111 | 0.7245 | 0.6000 |
| multiple_imputation | 31.0667 | 43.1667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| pooling=global | 31.0667 | 43.1667 | 63.0778 | 0.3521 | 0.1572 | 0.6014 | 0.8750 |
| pooling=depth | 31.0667 | 43.1667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| a0=0.35 | 29.5567 | 41.6067 | 61.6733 | 0.3517 | 0.1584 | 0.5986 | 0.9000 |
| a0=0.5 | 31.0667 | 43.1667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| a0=0.7 | 30.1000 | 44.0667 | 65.1267 | 0.3513 | 0.1577 | 0.6044 | 0.8750 |
| a0=1.0 | 29.5000 | 41.8333 | 67.4000 | 0.3522 | 0.1587 | 0.6091 | 0.8750 |
| c=1.5 | 31.0667 | 43.1667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| c=1.65 | 31.0667 | 43.1667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| c=2.0 | 31.0667 | 43.1667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| c=inf | 31.0667 | 43.1667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| shock=0.0 | 31.0667 | 43.2667 | 62.8444 | 0.3517 | 0.1575 | 0.6013 | 0.8750 |
| shock=0.1 | 31.0667 | 43.1667 | 62.9778 | 0.3517 | 0.1575 | 0.6013 | 0.8750 |
| shock=0.12 | 31.0667 | 43.1667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| shock=0.15 | 31.0667 | 42.7667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| rho_mode=empirical | 31.0667 | 43.1667 | 63.0778 | 0.3518 | 0.1575 | 0.6013 | 0.8750 |
| rho_mode=fixed | 31.0667 | 43.1667 | 63.0111 | 0.3516 | 0.1575 | 0.6011 | 0.8750 |

For each intervention, compare absolute error from 80% subject coverage against the indicated control. A positive calibration change and a Top-30 gain of at least −0.5 are required for eligibility. The fixed candidate is evaluated without selecting a winning configuration on its own test folds. The global control fits one concentration to all nodes. The proposed model fits a separate concentration at each depth. Across the tested settings, no intervention met both criteria. Global and depth-specific pooling tied on coverage and capture. The reported model stays experimental.

| Setting | control | gain | calibration | eligible |
| --- | --- | --- | --- | --- |
| a0=0.35 | a0=1.0 | -0.2267 | -0.0250 | False |
| a0=0.5 | a0=1.0 | 1.3333 | 0.0000 | False |
| a0=0.7 | a0=1.0 | 2.2333 | 0.0000 | False |
| c=1.5 | c=inf | 0.0000 | 0.0000 | False |
| c=1.65 | c=inf | 0.0000 | 0.0000 | False |
| c=2.0 | c=inf | 0.0000 | 0.0000 | False |
| shock=0.1 | shock=0.0 | -0.1000 | 0.0000 | False |
| shock=0.12 | shock=0.0 | -0.1000 | 0.0000 | False |
| shock=0.15 | shock=0.0 | -0.5000 | 0.0000 | False |
| rho_mode=empirical | rho_mode=fixed | 0.0000 | 0.0000 | False |
| pooling=depth | pooling=global | 0.0000 | 0.0000 | False |

Use `python -m scripts.run_pipeline --concept-costs` to explore a proxy for syllabus breadth. Count distinct registry terms matched in each training leaf’s stems. Divide the square root of one plus each count by the across-leaf mean of those square roots, then cap that cost multiplier at 0.75 and 1.25. Repeated mentions count once. This sensitivity analysis assumes broader topics require more study. It has no learner timing data to calibrate that relationship.

Held-out expected marks at 250 hours with the alternative effort assumptions

| Model | Expected marks |
| --- | --- |
| mean | 59.4041 |
| robust | 60.1040 |
| v3 | 58.1970 |
| v4 | 59.4573 |

### Study allocation

With transfer matrix W, cost c, baseline b, ceiling u and retention R = 2^(−days/(half_life × 2^revisions)), accuracy is a = 0.25 + R[u−0.25−(u−b)exp(−Wh/c)]. Attempt at a ≥ ℓ/(3+ℓ). Each attempt gives expected marks (4a−1)/3 and variance 16a(1−a)/9. Option E earns zero. Threshold sweeps rescore the smooth solution. For cutoff C = C₀−0.15(CA−mean(CA))−1.5 shock + Normal(0,1.5²), margin z equals total expected marks minus C.

Maximize (1−β) mean(z) + β maxₜ [t−mean(max(t−z,0))/0.1] over h ≥ 0, Σh ≤ budget. Use the mean gradient and the mean gradient of the worst tenth, then project onto the budget simplex. The independent cone program uses 3,000 scenarios stratified by cutoff. Execution sensitivity freezes Gaussian marking noise for each of two solves. Report empirical clearance across scenarios. This probability depends on the chosen learning and cutoff assumptions.

Locked-plan held-out gains under uniform −25%, uniform +25% and random cost changes follow.

| Cost / hours | mean | v3 |
| --- | --- | --- |
| low/170 | 0.1028 | 0.6601 |
| low/250 | 0.0949 | 0.4218 |
| low/350 | 0.0665 | 0.2802 |
| low/450 | 0.2616 | 0.1604 |
| high/170 | -0.0223 | 0.9866 |
| high/250 | -0.1731 | 0.8930 |
| high/350 | -0.2792 | 0.9047 |
| high/450 | -0.2352 | 0.8521 |
| random/170 | 0.1601 | 0.9429 |
| random/250 | -0.1110 | 0.6910 |
| random/350 | -0.1077 | 0.6903 |
| random/450 | 0.0660 | 0.7232 |

Final forecast, by hours and risk weight. VaR and CVaR use the lower 10% of margins.

| Hours / β | score | margin | var | cvar | clear |
| --- | --- | --- | --- | --- | --- |
| 170/0.0 | 62.5782 | -28.2507 | -31.1175 | -32.1544 | 0.0000 |
| 170/0.5 | 62.5348 | -28.2941 | -31.0234 | -32.0225 | 0.0000 |
| 170/0.75 | 62.4788 | -28.3501 | -31.0094 | -31.9894 | 0.0000 |
| 170/1.0 | 62.4029 | -28.4259 | -31.0298 | -31.9782 | 0.0000 |
| 250/0.0 | 66.3941 | -24.4348 | -27.3510 | -28.4008 | 0.0000 |
| 250/0.5 | 66.3372 | -24.4916 | -27.2262 | -28.2218 | 0.0000 |
| 250/0.75 | 66.2716 | -24.5572 | -27.2137 | -28.1819 | 0.0000 |
| 250/1.0 | 66.1887 | -24.6402 | -27.2239 | -28.1698 | 0.0000 |
| 350/0.0 | 70.6123 | -20.2165 | -23.1236 | -24.1774 | 0.0000 |
| 350/0.5 | 70.5582 | -20.2706 | -23.0074 | -24.0048 | 0.0000 |
| 350/0.75 | 70.5008 | -20.3281 | -22.9933 | -23.9701 | 0.0000 |
| 350/1.0 | 70.4218 | -20.4071 | -23.0055 | -23.9588 | 0.0000 |
| 450/0.0 | 74.3946 | -16.4342 | -19.3414 | -20.3998 | 0.0000 |
| 450/0.5 | 74.3444 | -16.4844 | -19.2424 | -20.2495 | 0.0000 |
| 450/0.75 | 74.2810 | -16.5479 | -19.2360 | -20.2112 | 0.0000 |
| 450/1.0 | 74.1980 | -16.6309 | -19.2530 | -20.1991 | 0.0000 |

At 250 hours and β = 0.75, loss multipliers 1, 1.5 and 2 imply attempt thresholds 0.25, 1/3 and 0.40.

| Cutoff / loss | score | margin | var | cvar | clear |
| --- | --- | --- | --- | --- | --- |
| 86/1.0 | 66.2716 | -19.5572 | -22.2137 | -23.1819 | 0.0000 |
| 86/1.5 | 66.2716 | -19.5572 | -22.2137 | -23.1819 | 0.0000 |
| 86/2.0 | 66.2716 | -19.5572 | -22.2137 | -23.1819 | 0.0000 |
| 88/1.0 | 66.2716 | -21.5572 | -24.2137 | -25.1819 | 0.0000 |
| 88/1.5 | 66.2716 | -21.5572 | -24.2137 | -25.1819 | 0.0000 |
| 88/2.0 | 66.2716 | -21.5572 | -24.2137 | -25.1819 | 0.0000 |
| 91/1.0 | 66.2716 | -24.5572 | -27.2137 | -28.1819 | 0.0000 |
| 91/1.5 | 66.2716 | -24.5572 | -27.2137 | -28.1819 | 0.0000 |
| 91/2.0 | 66.2716 | -24.5572 | -27.2137 | -28.1819 | 0.0000 |
| 94/1.0 | 66.2716 | -27.5572 | -30.2137 | -31.1819 | 0.0000 |
| 94/1.5 | 66.2716 | -27.5572 | -30.2137 | -31.1819 | 0.0000 |
| 94/2.0 | 66.2716 | -27.5572 | -30.2137 | -31.1819 | 0.0000 |
| 96/1.0 | 66.2716 | -29.5572 | -32.2137 | -33.1819 | 0.0000 |
| 96/1.5 | 66.2716 | -29.5572 | -32.2137 | -33.1819 | 0.0000 |
| 96/2.0 | 66.2716 | -29.5572 | -32.2137 | -33.1819 | 0.0000 |
| 98/1.0 | 66.2716 | -31.5572 | -34.2137 | -35.1819 | 0.0000 |
| 98/1.5 | 66.2716 | -31.5572 | -34.2137 | -35.1819 | 0.0000 |
| 98/2.0 | 66.2716 | -31.5572 | -34.2137 | -35.1819 | 0.0000 |
| execution | 66.3861 | -24.4428 | -34.9836 | -38.8421 | 0.0013 |

### Six papers with equal weight

This alternative treats the two 70 papers as separate targets. The acceptance tests above use equal cycle weights.

| Model | subtopic_top20 | subtopic_top30 | subtopic_top50 | subtopic_tw1 | subtopic_tw2 | subject_coverage80 |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 31.4729 | 45.7734 | 67.3634 | 0.3786 | 0.1743 | 0.7917 |
| robust | 33.3333 | 44.8333 | 65.9167 | 0.3384 | 0.1497 | 0.8542 |
| v3 | 30.5833 | 43.1667 | 66.8333 | 0.3339 | 0.1483 | 0.8333 |
| v4 | 31.9167 | 43.7222 | 63.4815 | 0.3467 | 0.1534 | 0.8750 |

| Hours / model | score | regret | clear | gain_mean | gain_v3 |
| --- | --- | --- | --- | --- | --- |
| 170/mean | 56.0901 | 8.2733 | 0.0000 | 0.0000 | 1.0172 |
| 170/robust | 56.5049 | 7.8586 | 0.0000 | 0.4147 | 1.4319 |
| 170/v3 | 55.0729 | 9.2905 | 0.0000 | -1.0172 | 0.0000 |
| 170/v4 | 56.0082 | 8.3553 | 0.0000 | -0.0820 | 0.9352 |
| 250/mean | 59.4088 | 10.2049 | 0.0000 | 0.0000 | 1.0103 |
| 250/robust | 60.0451 | 9.5687 | 0.0000 | 0.6363 | 1.6466 |
| 250/v3 | 58.3985 | 11.2153 | 0.0000 | -1.0103 | 0.0000 |
| 250/v4 | 59.2530 | 10.3607 | 0.0000 | -0.1558 | 0.8546 |
| 350/mean | 63.1402 | 11.7655 | 0.0000 | 0.0000 | 1.0148 |
| 350/robust | 63.8950 | 11.0108 | 0.0000 | 0.7548 | 1.7696 |
| 350/v3 | 62.1254 | 12.7803 | 0.0000 | -1.0148 | 0.0000 |
| 350/v4 | 62.9825 | 11.9233 | 0.0000 | -0.1578 | 0.8571 |
| 450/mean | 66.4896 | 12.8421 | 0.0000 | 0.0000 | 0.8076 |
| 450/robust | 67.2730 | 12.0587 | 0.0000 | 0.7834 | 1.5909 |
| 450/v3 | 65.6820 | 13.6497 | 0.0000 | -0.8076 | 0.0000 |
| 450/v4 | 66.4436 | 12.8881 | 0.0000 | -0.0460 | 0.7616 |

### PDF recommendation audit

The nine rows below follow the component verdicts on pages 22–25 of *72nd BPSC Forecasting and Optimization*. Baseline means the v4 command-line path in commit 93cc2d3. The inventory counts each explicit row once. The six empirical gates and the paper’s survey of alternative models are evaluated separately.

| Component | Before | After | Implementation and scope |
| --- | --- | --- | --- |
| Gamma-Poisson regression | Complete | Complete | The v4 path uses the power-prior tree in `bp_pp_dtm.py`. |
| Per-node CMP | Complete | Complete | Removed from v4 simulation. |
| Zero tilting | Complete | Complete | V4 samples integer counts directly. |
| Rebound heuristic | Partial | Complete | Huber weights were present. The shock now uses cycle 69 only after it is observed, replacing the most distant training paper. |
| Unpartitioned tree | Complete | Complete | Separate mental ability and current affairs totals, then depth-pooled static allocation. |
| Fitted stacking | Complete | Complete | Fixed power schedule with replicate likelihood weights. |
| Greedy study allocation | Complete | Complete | Continuous mean-CVaR with bounded hours, transfer, retention and an independent solver check. |
| Classifier and adjudication | Partial | Partial | KRR, temperature, EM, imputation and review tools exist. The 100 shortlisted items in [the locally generated review queue](outputs/v4_review.csv) still require human decisions. |
| Robust Trend | Complete | Complete | Preserved alongside historical mean for comparison. |

At 93cc2d3, seven component verdicts were complete and two partial. The updated path completes eight, with human adjudication outstanding. The historical dashboard comparison and the CLI's --legacy-v3 path still expose earlier models.

The research argues for pooling sparse counts across the syllabus, limiting the influence of atypical papers, and evaluating how forecasts change study decisions. Its synthetic examples motivate tests. Its performance targets require independent evidence. The previous snapshot had 957 observed leaves but only 294 explicit locks. The prior implementation discarded the other 663 recorded leaves during estimation. Historical counts now use the same observed records available to the baselines. Missing slots still require assumptions.

### Limits of the evidence

- Accuracy quoted on page 24 describes accepted suggestions. Only 198 of 816 scored subtopics passed the classifier’s margin threshold. Of these, 189 were correct. Reporting 95.5% alone hides the 75.7% abstention rate.
- The displayed page 18 payoff has a denominator error. An attempted question yields a − (1−a)/3 = (4a−1)/3. The variance is 16a(1−a)/9. The existing implementation uses these identities.
- The solver optimizes average and lower-tail margins. A positive clearance guarantee requires a separate constraint. Adding a constant to the cutoff translates the objective uniformly and leaves the mathematical optimum invariant. Page 21’s proximity argument needs additional mechanisms. See [Rockafellar on risk optimization](https://sites.math.washington.edu/~rtr/papers/rtr206-RiskTutorial_INFORMS2007.pdf).
- Label shift assumes stable wording conditional on the class. Source probabilities matter for EM. The move to Laplace smoothing followed an exploratory comparison on this corpus. Simulated shifts reuse the same questions, and the reported improvement needs validation on new papers. See [Alexandari et al. on calibration under label shift](https://proceedings.mlr.press/v119/alexandari20a/alexandari20a.pdf).
- Five cycles give limited precision. The overlap correction and replicate correlation are assumptions. The single re-exam pair gives little information about that correlation. The chance of a shock and the learning curves need independent observations. Absolute cutoffs applied to incomplete leaf totals and current scoring rules across historic regimes give only a scenario comparison.
- Human review can correct historical inputs. To preserve comparability the benchmark scores against the existing registry. Corrections to the evaluation targets require the regular registry process.

### Implementation files

Created

- `core/calibration/stats_gates.py`
- `core/forecasting/bp_pp_dtm.py`
- `core/forecasting/quantification.py`
- `core/portfolio_optimisation/cvar_optimizer.py`
- `data/syllabus_effort_config.json`
- `scripts/audit_low_margin_pyqs.py`
- `scripts/run_v4_validation.py`
- `tests/test_v4.py`

Modified

- `PAPER_MODEL.md`
- `apps/web/src/app/syllabus/AppearanceForecast.tsx`
- `apps/web/src/app/syllabus/PaperAudit.tsx`
- `apps/web/src/app/syllabus/paperPlan.ts`
- `backend/workspace_service.py`
- `core/calibration/evaluator.py`
- `core/classification/syllabus_review.py`
- `core/forecast_snapshot.py`
- `core/forecasting/master_forecaster.py`
- `core/portfolio_optimisation/exam_day_simulator.py`
- `data/processed/paper_forecast.json`
- `data/processed/practice_bank_runtime.parquet` (source fingerprint refresh in 93cc2d3, identical content)
- `scripts/paper_forecast.py`
- `scripts/run_pipeline.py`
- `tests/test_fastapi_workspace.py`

The legacy pipeline remains accessible via --legacy-v3. Generated local files are `outputs/v4_review.csv`, `outputs/v4_validation.json` and `outputs/v4_plan.json`. Human imports create `data/registry/v4_gold.json` on demand.

## Earlier dashboard and v3 evidence

The default Syllabus ranking estimates appearance. **Question counts** ranks static subtopics by the selected yield model and units by historical mean. **Plan my time** allocates an hour at a time within the visible filters. Current Affairs is available by unit. The original study planner stays separate. Switching levels recalculates the allocation. Adding the unit and subtopic plans together would count questions twice.

### V3 model and evidence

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
