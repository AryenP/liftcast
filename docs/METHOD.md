# Method

This document defines every quantity the project reports, the rules that keep the numbers
honest, and the outcome of each validation gate. Tables between `BEGIN`/`END` markers are
written by `make report` from `results/rows/`; nothing in them is typed by hand.

## 1. Rules

1. **Measured, on this machine, from this repository.** Every number is a row in
   `results/results.csv` with its sample size, seed range, wall time and commit.
2. **Monte Carlo error is always shown.** A simulated rate carries a binomial interval; a
   simulated variance ratio carries a bootstrap interval over runs. A difference smaller than its
   Monte Carlo error is not a difference.
3. **Held-out data is scored once.**
   - *M5*: every model, feature and ensemble choice is made on four rolling-origin backtests
     ending at or before `d_1941`. The evaluation window `d_1942–d_1969` is scored only through
     `scripts/m5_final.py`, which logs every invocation to `results/m5_final_log.csv`.
   - *Criteo*: buckets 0–699 are train, 700–999 are test (`bucket = xxhash64(user_id) % 1000`).
     Uplift models are selected inside train; every test scoring is logged in
     `results/p6_test_log.csv`.
   - *Upworthy*: all modelling choices come from the exploratory set and are written in
     `docs/PREREGISTRATION.md`. The loader refuses to read the confirmatory set until that file
     is in a pushed commit.
   - *ASOS*: an evaluation set only. Sequential-test parameters are fixed in advance.
4. **A failed gate is reported as failed**, with the measured value, and the affected estimator
   is excluded from any headline.

Bands used by gates: for `R` runs at nominal rate `p` the 99% band is
`p ± 2.576·sqrt(p(1−p)/R)`: `[0.0444, 0.0556]` for a 5% rate at 10,000 runs,
`[0.0482, 0.0518]` at 100,000 runs.

## 2. Estimators

Notation: arms `c` (control) and `t` (treatment) with `n_c`, `n_t` units, outcome `y`,
pre-treatment covariate(s) `x`.

**Difference in means (Welch).** `Δ = ȳ_t − ȳ_c`, `SE² = s_t²/n_t + s_c²/n_c`. This equals the
HC2 standard error of the treatment coefficient in `y ~ 1 + t`. Inference uses the normal
distribution; section 4 measures where that stops being adequate.

**Relative lift.** `Δ/ȳ_c` with a delta-method interval,
`Var(ȳ_t/ȳ_c) ≈ Var(ȳ_t)/ȳ_c² + ȳ_t²·Var(ȳ_c)/ȳ_c⁴`.

**CUPED** (Deng, Xu, Kohavi & Walker 2013). `y' = y − θ(x − x̄)` with
`θ = cov(x, y)/var(x)`, pooled across arms from within-arm centred moments. The adjusted
estimate is `Δy − θ·Δx`. Because `x` is fixed before assignment, `E[Δx] = 0` and the estimand is
unchanged, while `Var(Δ') = Var(Δ)(1 − ρ²)`. `θ` is pooled, not estimated per arm, so a treatment
effect cannot leak into the slope. With several covariates `θ` is the pooled within-arm OLS
coefficient vector and `ρ²` becomes the multiple correlation.

**ANCOVA and Lin (2013).** `y ~ 1 + t + x` and `y ~ 1 + t + x + t·x` with `x` centred at its
overall mean and HC2 standard errors. Lin's interacted form is asymptotically never less precise
than the difference in means, whatever the true relationship between `x` and `y`, which makes it
the safe default when arms are unbalanced or effects vary with `x`.

**CUPAC.** The covariate is an out-of-fold machine-learning prediction of `y` from
pre-treatment features (LightGBM, 5 folds by hash bucket). Treatment is never a feature. The
prediction is then an ordinary CUPED covariate, so the estimate stays unbiased however good or
bad the model is; a better model only buys more variance reduction.

**Forecast as covariate.** The same idea with a time-series forecast of each unit's
post-period outcome, made at the experiment start from pre-period data only (section 6).

**Ratio metrics (delta method;** Deng, Knoblich & Lu 2018**).** For `R = Σnum/Σden` over users,
`Var(R) ≈ (σ_N² − 2R·σ_ND + R²·σ_D²)/(n·μ_D²)`. Needed whenever the denominator is not the
randomisation unit.

**Sample ratio mismatch.** χ² goodness-of-fit of arm counts against the designed split, flagged
at `p < 0.001` (Fabijan et al., KDD 2019).

**Power and MDE.** Two-sided z-test:
`n = (z_{1−α/2} + z_{power})²·σ²(1 − ρ²) / (δ²·π(1 − π))` for treatment share `π`.

**Multiple testing.** Holm across arms × primary metric (family-wise error); Benjamini–Hochberg
across secondary metrics (false discovery rate).

**Sufficient statistics.** Every estimator above except the HC2 regressions is computed from
per-arm sums (`n, Σy, Σy², Σx, Σxx', Σxy`; numerator/denominator sums for ratios). One scan of
the data in DuckDB produces them, so an analysis costs `O(arms × metrics)` whether the experiment
has ten thousand users or fourteen million, and a batch of simulated assignments reduces to one
matrix product.

## 3. Data fidelity (gate G1)

<!-- BEGIN p1_g1 -->
**G1 (Criteo fidelity): pass.** Rows 13,979,592 (published 13,979,592); treatment share 0.8500 (0.85); visit rate 4.70% (4.70%); conversion rate 0.29% (0.29%).

- **Sample ratio:** observed 11,882,655 / 2,096,937 against the designed 85/15: χ² = 1.8e-06, p = 0.9989. No mismatch. The split is closer to 85/15 than random assignment would give (a binomial draw would be off by thousands of users), which is consistent with the dataset having been subsampled to an exact ratio.
- **Covariate balance:** the largest standardised mean difference between arms is 0.049 (f3). That is small in absolute terms but far outside sampling error at 14M rows. A classifier predicting treatment from the 12 features reaches AUC 0.5085 on a 2M-row sample (shuffled-label reference 0.4998). The arms are therefore *not* perfectly exchangeable on covariates.
- **How the engine handles it:** the A/A simulations split users *within* one arm, so they are unaffected. For the real treatment-versus-control comparison, the unadjusted and covariate-adjusted estimates differ because the covariate means differ between arms; both are reported, and the difference is attributed to this imbalance rather than averaged away.
<!-- END p1_g1 -->

## 4. A/A calibration and real-effect power (gates G3–G5)

<!-- BEGIN p1_g3 -->
**G3 (parity with statsmodels HC2 and with a bootstrap): FAIL.** Checked on 5 outcomes: Hillstrom (visit, conversion, spend; men's e-mail vs no e-mail) and a 1,000,000-user Criteo sample (visit, conversion).

| Estimator | Largest relative difference, point estimate | Largest relative difference, standard error | Within tolerance (1e-10 / 1e-8) |
|---|---:|---:|:--:|
| Welch | 5.1e-12 | 5.2e-12 | yes |
| CUPED | 6.4e-12 | 3.9e-03 | no |
| ANCOVA | 6.1e-12 | 2.1e-11 | yes |
| Lin | 6.0e-12 | 6.0e-12 | yes |

Welch, ANCOVA and Lin reproduce statsmodels to floating-point precision. CUPED's point estimate does too, but its standard error misses the 1e-8 tolerance. This is a difference in definition, not arithmetic: the CUPED formula treats θ as a known constant and pools one residual variance per arm, while HC2 on the ANCOVA regression accounts for estimating θ and for leverage. The two agree to first order (within 0.4% here). The A/A table is the evidence that CUPED's interval is still calibrated; where an exact match to a regression package matters, use `ancova` or `lin`.

Delta-method standard error against a 5,000-replicate Poisson bootstrap (tolerance 2%): hillstrom spend per visit 0.71%; criteo conversion per visit 0.93%. Both within tolerance.
<!-- END p1_g3 -->

Within one arm of the Criteo experiment every user received the same treatment, so any random
split of those users has a true effect of zero. `liftcast.sim.aa` draws such splits (Bernoulli
assignment at 50/50 and at the real 85/15), runs every estimator on each and records the
p-value. Full-population cells use every control user (2,096,937) or every treated user
(11,882,655); subsample cells draw `n` users with replacement afresh for each run.

<!-- BEGIN p1_table1_aa -->
| Population | Split | n per experiment | Metric | Welch | CUPED | CUPAC | Delta (ratio) | Naive ratio SE | SRM test | Runs |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| control | 50/50 | 2,096,937 | visit | 0.0466 | 0.0504 | 0.0490 |  |  | 0.0519 | 10,000 |
| control | 50/50 | 2,096,937 | conversion | 0.0487 | 0.0528 | 0.0511 |  |  |  | 10,000 |
| control | 50/50 | 2,096,937 | conversion / visit |  |  |  | 0.0509 | 0.0509 |  | 10,000 |
| control | 50/50 | 2,096,937 | visit | 0.0486 | 0.0481 † | 0.0488 |  |  | 0.0498 | 100,000 |
| control | 50/50 | 2,096,937 | conversion | 0.0498 | 0.0496 | 0.0486 |  |  |  | 100,000 |
| control | 50/50 | 2,096,937 | conversion / visit |  |  |  | 0.0505 | 0.0505 |  | 100,000 |
| control | 85/15 | 2,096,937 | visit | 0.0477 | 0.0479 | 0.0442 † |  |  | 0.0522 | 10,000 |
| control | 85/15 | 2,096,937 | conversion | 0.0520 | 0.0501 | 0.0507 |  |  |  | 10,000 |
| control | 85/15 | 2,096,937 | conversion / visit |  |  |  | 0.0524 | 0.0524 |  | 10,000 |
| control | 85/15 | 2,096,937 | visit | 0.0496 | 0.0501 | 0.0495 |  |  | 0.0497 | 100,000 |
| control | 85/15 | 2,096,937 | conversion | 0.0497 | 0.0495 | 0.0492 |  |  |  | 100,000 |
| control | 85/15 | 2,096,937 | conversion / visit |  |  |  | 0.0499 | 0.0499 |  | 100,000 |
| treated | 50/50 | 11,882,655 | visit | 0.0511 | 0.0466 | 0.0494 |  |  | 0.0508 | 10,000 |
| treated | 50/50 | 11,882,655 | conversion | 0.0476 | 0.0502 | 0.0481 |  |  |  | 10,000 |
| treated | 50/50 | 11,882,655 | conversion / visit |  |  |  | 0.0471 | 0.0471 |  | 10,000 |
| treated | 85/15 | 11,882,655 | visit | 0.0512 | 0.0530 | 0.0530 |  |  | 0.0534 | 10,000 |
| treated | 85/15 | 11,882,655 | conversion | 0.0511 | 0.0508 | 0.0490 |  |  |  | 10,000 |
| treated | 85/15 | 11,882,655 | conversion / visit |  |  |  | 0.0498 | 0.0498 |  | 10,000 |
| control | 50/50 | 1,000 | visit | 0.0479 | 0.0480 | 0.0497 |  |  | 0.0515 | 10,000 |
| control | 50/50 | 1,000 | conversion | 0.0138 † | 0.0171 † | 0.0127 † |  |  |  | 10,000 |
| control | 50/50 | 1,000 | conversion / visit |  |  |  | 0.0149 † | 0.0149 † |  | 10,000 |
| control | 50/50 | 10,000 | visit | 0.0491 | 0.0506 | 0.0506 |  |  | 0.0518 | 10,000 |
| control | 50/50 | 10,000 | conversion | 0.0498 | 0.0490 | 0.0482 |  |  |  | 10,000 |
| control | 50/50 | 10,000 | conversion / visit |  |  |  | 0.0492 | 0.0492 |  | 10,000 |
| control | 50/50 | 100,000 | visit | 0.0447 | 0.0475 | 0.0480 |  |  | 0.0493 | 10,000 |
| control | 50/50 | 100,000 | conversion | 0.0519 | 0.0497 | 0.0521 |  |  |  | 10,000 |
| control | 50/50 | 100,000 | conversion / visit |  |  |  | 0.0508 | 0.0508 |  | 10,000 |
| control | 50/50 | 1,000,000 | visit | 0.0479 | 0.0473 | 0.0488 |  |  | 0.0494 | 10,000 |
| control | 50/50 | 1,000,000 | conversion | 0.0513 | 0.0507 | 0.0515 |  |  |  | 10,000 |
| control | 50/50 | 1,000,000 | conversion / visit |  |  |  | 0.0514 | 0.0514 |  | 10,000 |
| control | 85/15 | 1,000 | visit | 0.0759 † | 0.0607 † | 0.0622 † |  |  | 0.0481 | 10,000 |
| control | 85/15 | 1,000 | conversion | 0.0664 † | 0.0283 † | 0.0278 † |  |  |  | 10,000 |
| control | 85/15 | 1,000 | conversion / visit |  |  |  | 0.0692 † | 0.0692 † |  | 10,000 |
| control | 85/15 | 10,000 | visit | 0.0535 | 0.0508 | 0.0519 |  |  | 0.0498 | 10,000 |
| control | 85/15 | 10,000 | conversion | 0.0941 † | 0.0888 † | 0.0938 † |  |  |  | 10,000 |
| control | 85/15 | 10,000 | conversion / visit |  |  |  | 0.0954 † | 0.0954 † |  | 10,000 |
| control | 85/15 | 100,000 | visit | 0.0486 | 0.0487 | 0.0503 |  |  | 0.0494 | 10,000 |
| control | 85/15 | 100,000 | conversion | 0.0554 | 0.0540 | 0.0529 |  |  |  | 10,000 |
| control | 85/15 | 100,000 | conversion / visit |  |  |  | 0.0520 | 0.0520 |  | 10,000 |
| control | 85/15 | 1,000,000 | visit | 0.0463 | 0.0492 | 0.0465 |  |  | 0.0476 | 10,000 |
| control | 85/15 | 1,000,000 | conversion | 0.0496 | 0.0476 | 0.0519 |  |  |  | 10,000 |
| control | 85/15 | 1,000,000 | conversion / visit |  |  |  | 0.0501 | 0.0501 |  | 10,000 |

Nominal rate 0.05. 99% Monte Carlo band (10,000 runs: 0.0444–0.0556; 100,000 runs: 0.0482–0.0518). † = outside the band for that run count. Degenerate runs (an arm with no events, possible only at small n) count as non-rejections.
<!-- END p1_table1_aa -->

<!-- BEGIN p1_g4 -->
**G4 (A/A calibration, n ≥ 100k) at 10,000 runs per cell: FAIL.** 64 estimator × metric × cell false-positive rates range from 0.0442 to 0.0554 against a 99% Monte Carlo band of 0.0444–0.0556. Outside: control_85-15_full cupac:visit = 0.0442 (10,000 runs). KS tests of p-value uniformity: 64 tests, smallest Holm-adjusted p = 1.000, 0 rejections at 0.01.

**G4 (A/A calibration, n ≥ 100k) at 100,000 runs per cell: FAIL.** 16 estimator × metric × cell false-positive rates range from 0.0481 to 0.0505 against a 99% Monte Carlo band of 0.0482–0.0518. Outside: control_50-50_full cuped:visit = 0.0481 (100,000 runs). KS tests of p-value uniformity: 16 tests, smallest Holm-adjusted p = 0.097, 0 rejections at 0.01.
<!-- END p1_g4 -->

Real-effect power draws `n` users at the real 85/15 split (stratified by arm, with replacement)
and counts rejections. Variance reduction is measured as the ratio of the estimators' sampling
variances across draws, not read off a formula.

<!-- BEGIN p1_table2_sensitivity -->
| Metric | Estimator | ρ², control arm | Measured variance reduction (95% CI) | Mean estimate of the real effect | vs Welch | n for 80% power on the real arms (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| visit | Welch | — | — | 1.0345 pp | — | 21,171 (20,752–21,617) |
| visit | CUPED (best single feature, f9) | 22.1% | 21.6% (20.1–23.1) | 0.7861 pp | -24.0% | 29,816 (29,051–30,359) |
| visit | CUPAC (12 features, 5-fold cross-fitted LightGBM) | 30.4% | 30.4% (28.9–32.0) | 0.6344 pp | -38.7% | 37,973 (37,344–38,576) |
| conversion | Welch | — | — | 0.1151 pp | — | 102,720 (101,166–104,445) |
| conversion | CUPED (best single feature, f4) | 8.0% | 7.3% (5.9–8.5) | 0.1023 pp | -11.1% | 114,524 (112,741–116,228) |
| conversion | CUPAC (12 features, 5-fold cross-fitted LightGBM) | 7.1% | 6.8% (5.6–8.0) | 0.1000 pp | -13.1% | 119,836 (117,967–121,725) |

10,000 stratified draws per sample size at the experiment's real 85/15 split; variance reduction and mean estimates are at n = 1,000,000. Variance reduction is 1 − Var(adjusted estimate)/Var(Welch estimate) across draws. At a fixed effect size the required sample scales with the variance, so the variance reduction *is* the sample-size saving.

**The last two columns do not show that saving, and that is the finding.** Covariate adjustment lowers the estimate of the real effect, because the treated and control users differ on pre-treatment features (section 3): part of the raw difference in visit rates is predicted by features alone. A smaller estimated effect needs more users to detect, which outweighs the variance reduction. The adjusted and unadjusted estimators are answering different questions on this dataset, so their sample sizes are not comparable. The variance reduction matches ρ² within the control arm, which carries most of the variance at 85/15.
<!-- END p1_table2_sensitivity -->

<!-- BEGIN p1_g5 -->
**G5 (Welch empirical vs analytic power): FAIL.** 5 of 10 (metric, n) cells agree within the 99% Monte Carlo half-width.

| Metric | n | Empirical power | Analytic power | 99% MC half-width | Within |
|---|---:|---:|---:|---:|:--:|
| visit | 10,000 | 0.4807 | 0.4724 | 0.0129 | yes |
| visit | 30,000 | 0.8953 | 0.9057 | 0.0075 | no |
| visit | 100,000 | 0.9999 | 1.0000 | 0.0001 | yes |
| visit | 300,000 | 1.0000 | 1.0000 | 0.0000 | yes |
| visit | 1,000,000 | 1.0000 | 1.0000 | 0.0000 | yes |
| conversion | 10,000 | 0.2502 | 0.1459 | 0.0091 | no |
| conversion | 30,000 | 0.3901 | 0.3420 | 0.0122 | no |
| conversion | 100,000 | 0.7866 | 0.8091 | 0.0101 | no |
| conversion | 300,000 | 0.9967 | 0.9984 | 0.0010 | no |
| conversion | 1,000,000 | 1.0000 | 1.0000 | 0.0000 | yes |

The gate fails and is reported as failed. The largest miss is conversion at n = 10,000 (0.250 empirical against 0.146 analytic). That is not extra power: the A/A table shows the same test rejecting a true null about 9% of the time in that cell, because the 15% arm holds only a handful of conversions and the normal approximation breaks. From n = 30,000 up the largest gap is 0.048 (conversion, n = 30,000). The textbook formula treats the standard error as known; with a rare binary outcome in a small arm the estimated standard error moves with the estimate, and the formula is off by one to five points of power. Use the simulated curve, not the formula, when the smaller arm expects fewer than a few hundred events.

An independent check (`scripts/p1_g5_check.py`) confirms the gap is the formula's and not the engine's: Welch tests on 400,000 exact binomial draws per cell, with no engine code and no Criteo rows involved, reproduce the engine's simulated power to within 0.005 in every cell, and disagree with the formula in the same cells.
<!-- END p1_g5 -->

## 5. Sequential testing (gate G7)

Formulas, the rule used to fix each method's tuning parameter in advance, and the gate results
are in [`SEQUENTIAL.md`](SEQUENTIAL.md).

## 6. Forecasts as control variates (gate G8)

Units are the 30,490 M5 item-store series. An experiment lasts 28 days; the outcome is units
sold in the window. Six historical windows are used, all ending before `d_1914`, so the M5
validation and evaluation windows are never read. Each run re-randomises the units (complete
50/50, or stratified by store × department), multiplies treated units' realised outcome by
`1 + δ`, and runs every estimator. The truth is `δ·ȳ`, so bias, coverage, false-positive rate and
power are measured directly.

A multiplicative injected effect is a simplification: real effects are heterogeneous. One
robustness row varies the effect threefold across strata with the mean held fixed.

Every covariate is a function of days strictly before the window start. The direct LightGBM
model is trained on earlier 28-day windows only (an assertion in `liftcast/bridge/panel.py`
checks the last training target ends before the window starts).

<!-- BEGIN p5_table5 -->
**Complete randomisation** (6 windows × 5,000 re-randomisations; variance reduction, bias and units are means across windows, coverage and FPR are pooled)

| Estimator | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, units | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | — | 0 | +0.0073 (6/6 windows within MC error) | 95.12% | 4.89% | 95.13% | 1,554,993 |
| CUPED, prior-28-day mean | 0.911 | 83.1% (69.7–89.0) | +0.0014 (6/6 windows within MC error) | 95.06% | 4.95% | 95.04% | 259,491 (83% fewer) |
| CUPED, 7/28/91-day means | — | 87.5% (83.1–90.2) | -0.0008 (6/6 windows within MC error) | 94.98% | 5.00% | 94.99% | 192,901 (88% fewer) |
| Seasonal-naive forecast as covariate | 0.909 | 82.6% (68.4–86.6) | -0.0000 (6/6 windows within MC error) | 94.99% | 5.00% | 94.99% | 268,889 (83% fewer) |
| CUPAC (LightGBM on pre-window features) | 0.931 | 86.7% (75.0–91.0) | +0.0018 (6/6 windows within MC error) | 95.12% | 4.89% | 95.14% | 204,981 (87% fewer) |

Gate G8 bands for 30,000 pooled runs: coverage 94.68–95.32%, FPR 4.68–5.32%. † = outside the band.

**Stratified randomisation** (6 windows × 5,000 re-randomisations; variance reduction, bias and units are means across windows, coverage and FPR are pooled)

| Estimator | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, units | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | — | 0 | -0.0040 (6/6 windows within MC error) | 95.78% | 4.21% | 95.79% | 1,445,572 |
| CUPED, prior-28-day mean | 0.911 | 82.1% (70.1–87.3) | -0.0062 (5/6 windows within MC error) | 95.03% | 4.97% | 95.02% | 258,283 (82% fewer) |
| CUPED, 7/28/91-day means | — | 86.8% (82.8–89.7) | -0.0056 (5/6 windows within MC error) | 95.08% | 4.92% | 95.08% | 190,350 (87% fewer) |
| Seasonal-naive forecast as covariate | 0.909 | 81.8% (67.9–86.2) | -0.0051 (5/6 windows within MC error) | 95.21% | 4.78% | 95.21% | 263,322 (82% fewer) |
| CUPAC (LightGBM on pre-window features) | 0.931 | 86.0% (74.9–90.6) | -0.0056 (5/6 windows within MC error) | 95.17% | 4.83% | 95.18% | 201,831 (86% fewer) |

Gate G8 bands for 30,000 pooled runs: coverage 94.68–95.32%, FPR 4.68–5.32%. † = outside the band.
<!-- END p5_table5 -->

## 7. Forecast accuracy

**WRMSSE.** For each of the 42,840 series, `RMSSE = sqrt(mean_h (y_h − ŷ_h)² / scale)` where
`scale` is the mean squared one-step naive error over the series' history from its first
non-zero sale. Series are weighted by their dollar sales in the 28 days before the window, and
the 12 hierarchy levels are weighted equally. Gate G2 checks our implementation against the
reference scorer.

Post-hoc caveat: the M5 leaderboard and the winning methods are public. A score here is not
comparable to a rank in the live competition.

## 8. Known limits

- Unit-level independence is assumed everywhere. Marketplace or store-level experiments where
  one unit's treatment affects another's outcome (interference) need cluster or switchback
  designs, which are out of scope.
- Criteo's features are anonymised, so nothing here says *why* a covariate predicts the outcome.
- The Criteo arms are not perfectly balanced on covariates (section 3). A/A tests inside one arm
  are unaffected; comparisons between the real arms are, and adjusted and unadjusted estimates
  of the real effect differ for that reason.
- The ASOS authors state that their dataset does not represent ASOS's overall business or
  experimentation programme.

## 9. Gate summary

<!-- BEGIN gates -->
| Gate | Checks that | Verdict | Evidence |
|---|---|:--:|---|
| G1 | Criteo matches its published statistics | pass | 13,979,592 rows, visit 4.70%, conversion 0.29%; SRM p = 0.999; max covariate SMD 0.049 (imbalance, see section 3) |
| G2 | Our WRMSSE reproduces the M5 winner's published 0.520 | pass | ours 0.520438, reference scorer 0.520438 |
| G3 | Estimators match statsmodels HC2 (1e-8) and a bootstrap (2%) | FAIL | outside tolerance: cuped se (largest relative difference 3.9e-03); everything else passes |
| G4 | A/A false-positive rate inside the 99% band at n ≥ 100k; p-values uniform | FAIL | 10,000 runs: 63/64 cells in band (range 0.0442–0.0554); 100,000 runs: 15/16 cells in band (range 0.0481–0.0505); KS uniformity never rejected |
| G5 | Simulated Welch power equals the analytic formula within Monte Carlo error | FAIL | 5/10 cells agree; misses are rare-event, small-arm cells |
| G6 | Every look at the M5 evaluation window is logged | not run | no model has been scored on it |
| G7 | Sequential boundaries match published values; valid methods keep FPR ≤ 5.56% | pass | 10 boundaries within 5e-4 of Jennison & Turnbull; FPR 0.0105–0.0485 |
| G8 | Bridge estimators: coverage and FPR inside the Monte Carlo band | pass | coverage 94.98–95.78%, FPR 4.21–5.00% over 30,000 runs |
| G9 | Qini and AUUC match scikit-uplift | not run | uplift phase not completed |
| G10 | Forecast interval coverage is measured, not assumed | not run |  |
| G11 | Preregistration committed before the confirmatory data is read | not run | Upworthy phase not completed; the confirmatory file has never been downloaded |
| G12 | Every backend returns the same p-values for the same assignments | not run |  |
<!-- END gates -->
