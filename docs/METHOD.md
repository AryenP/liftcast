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

**Covariates.** Prior 7, 28 and 91-day means; seasonal naive (the last seven days repeated,
summed over the window); CUPAC, the direct LightGBM model above; and two forecasts summed over
the window (`scripts/p5_forecasts.py`): `LGBM_nonrec` from section 7, retrained at each window's
origin, and Chronos-Bolt (small) zero-shot on 512 days of context, using the mean of its
deciles. Both forecasters were fixed before these runs, and their forecasts were written before
the M5 evaluation window was scored. The LightGBM forecasts for the last three windows are its
BT1-BT3 backtest forecasts, and those dates were also used to choose the shipped M5 model; its
mean variance reduction is 86.2% in the first three windows and in the last three.

<!-- BEGIN p5_by_window -->
**Variance reduction by window, complete randomisation.**

| Covariate | Nov 9-Dec 6, 2015 (d_1746-1773) | Dec 7, 2015-Jan 3, 2016 (d_1774-1801) | Jan 4-Jan 31, 2016 (d_1802-1829) | Feb 1-Feb 28, 2016 (d_1830-1857) | Feb 29-Mar 27, 2016 (d_1858-1885) | Mar 28-Apr 24, 2016 (d_1886-1913) |
|---|---:|---:|---:|---:|---:|---:|
| CUPED, prior-28-day mean | 88.0% | 75.8% | 69.7% | 88.2% | 88.1% | 89.0% |
| CUPED, 7/28/91-day means | 90.0% | 83.5% | 83.1% | 89.6% | 88.8% | 90.2% |
| Seasonal-naive forecast as covariate | 86.6% | 82.7% | 68.4% | 85.7% | 85.7% | 86.3% |
| CUPAC (LightGBM on pre-window features) | 90.9% | 86.5% | 75.0% | 88.1% | 88.8% | 90.7% |
| Forecast as covariate (M5 LightGBM forecaster) | 90.5% | 85.8% | 82.2% | 85.1% | 82.7% | 90.8% |
| Forecast as covariate (Chronos, zero-shot) | 90.7% | 87.7% | 83.1% | 89.8% | 84.6% | 90.4% |
| Forecast + prior-28-day mean (Lin) | 90.7% | 85.4% | 82.0% | 88.8% | 88.2% | 91.0% |
<!-- END p5_by_window -->

<!-- BEGIN p5_table5 -->
**Complete randomisation** (6 windows × 5,000 re-randomisations; variance reduction, bias and units are means across windows, coverage and FPR are pooled)

| Estimator | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, units | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | — | 0 | +0.0073 (6/6 windows within MC error) | 95.12% | 4.89% | 95.12% | 1,554,993 |
| CUPED, prior-28-day mean | 0.911 | 83.1% (69.7–89.0) | +0.0014 (6/6 windows within MC error) | 95.06% | 4.95% | 95.04% | 259,491 (83% fewer) |
| CUPED, 7/28/91-day means | — | 87.5% (83.1–90.2) | -0.0008 (6/6 windows within MC error) | 94.98% | 5.00% | 95.00% | 192,901 (88% fewer) |
| Seasonal-naive forecast as covariate | 0.909 | 82.6% (68.4–86.6) | -0.0000 (6/6 windows within MC error) | 94.99% | 5.00% | 95.00% | 268,889 (83% fewer) |
| CUPAC (LightGBM on pre-window features) | 0.931 | 86.7% (75.0–90.9) | +0.0018 (6/6 windows within MC error) | 95.08% | 4.89% | 95.06% | 205,076 (87% fewer) |
| Forecast as covariate (M5 LightGBM forecaster) | 0.929 | 86.2% (82.2–90.8) | -0.0001 (5/6 windows within MC error) | 95.24% | 4.76% | 95.25% | 213,900 (86% fewer) |
| Forecast as covariate (Chronos, zero-shot) | 0.936 | 87.7% (83.1–90.7) | +0.0013 (6/6 windows within MC error) | 95.01% | 4.99% | 95.01% | 189,646 (88% fewer) |
| Forecast + prior-28-day mean (Lin) | — | 87.7% (82.0–91.0) | -0.0006 (5/6 windows within MC error) | 94.96% | 5.03% | 94.96% | 190,193 (88% fewer) |

Gate G8 bands for 30,000 pooled runs: coverage 94.68–95.32%, FPR 4.68–5.32%. † = outside the band.

**Stratified randomisation** (6 windows × 5,000 re-randomisations; variance reduction, bias and units are means across windows, coverage and FPR are pooled)

| Estimator | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, units | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | — | 0 | -0.0040 (6/6 windows within MC error) | 95.78% | 4.21% | 95.79% | 1,445,572 |
| CUPED, prior-28-day mean | 0.911 | 82.1% (70.1–87.3) | -0.0062 (5/6 windows within MC error) | 95.03% | 4.97% | 95.02% | 258,283 (82% fewer) |
| CUPED, 7/28/91-day means | — | 86.8% (82.8–89.7) | -0.0056 (5/6 windows within MC error) | 95.08% | 4.92% | 95.06% | 190,350 (87% fewer) |
| Seasonal-naive forecast as covariate | 0.909 | 81.8% (67.9–86.2) | -0.0051 (5/6 windows within MC error) | 95.21% | 4.78% | 95.20% | 263,322 (82% fewer) |
| CUPAC (LightGBM on pre-window features) | 0.931 | 86.0% (75.0–90.5) | -0.0053 (5/6 windows within MC error) | 95.16% | 4.84% | 95.17% | 201,960 (86% fewer) |
| Forecast as covariate (M5 LightGBM forecaster) | 0.929 | 85.2% (81.1–89.6) | -0.0054 (5/6 windows within MC error) | 95.07% | 4.93% | 95.08% | 213,654 (85% fewer) |
| Forecast as covariate (Chronos, zero-shot) | 0.936 | 87.0% (82.8–90.3) | -0.0053 (4/6 windows within MC error) | 95.15% | 4.86% | 95.16% | 187,992 (87% fewer) |
| Forecast + prior-28-day mean (Lin) | — | 86.8% (82.3–90.0) | -0.0052 (5/6 windows within MC error) | 94.97% | 5.04% | 94.97% | 190,085 (87% fewer) |

Gate G8 bands for 30,000 pooled runs: coverage 94.68–95.32%, FPR 4.68–5.32%. † = outside the band.

Under stratified assignment the difference in means is analysed without a stratum adjustment, so its interval is conservative by design (coverage above 95%, FPR below 5%); the gate there only fails an estimator that is anti-conservative.
<!-- END p5_table5 -->

## 7. Forecast accuracy

**WRMSSE.** For each of the 42,840 series, `RMSSE = sqrt(mean_h (y_h − ŷ_h)² / scale)` where
`scale` is the mean squared one-step naive error over the series' history from its first
non-zero sale. Series are weighted by their dollar sales in the 28 days before the window, and
the 12 hierarchy levels are weighted equally. Gate G2 checks our implementation against the
reference scorer.

**Gate G2: pass.** Our scorer and the reference `M5Evaluation` scorer both give 0.520438 for
the winning submission on the evaluation window (largest per-level difference 1.9e-10) and
0.869701 for seasonal naive on BT4 ([table](../results/tables/m5_g2.md)).

**Protocol.** Four backtest windows, BT1 d_1830-1857, BT2 d_1858-1885, BT3 d_1886-1913 and
BT4 d_1914-1941 (the official validation window). For each, models are trained on the days
before the window only. Model selection uses the mean WRMSSE over BT1-BT4, ties broken by BT4.
LightGBM's training settings were fixed in advance and not searched: each strategy was backtested
in exactly one configuration (one configuration hash per model across the backtest rows and the
evaluation log). Anything that was compared, such as Chronos's median against its decile mean,
was compared on the backtests. Only then is a model retrained on d_1-d_1941 and
scored on the evaluation window d_1942-1969, through `scripts/m5_final.py`, which appends a line
to [`results/m5_final_log.csv`](../results/m5_final_log.csv) on every invocation (gate G6). The
rule, the choice and the backtest scores were committed together (`d1539f3`) before any model
was scored on the evaluation window. Each of the seven models in Table 3 was then scored there once.
Three of them are LightGBM (two components and their blend), so that family was scored three
times, one run per configuration; the reported number is the blend's, chosen beforehand.

**Foundation-model training data.** Chronos-Bolt's model card says it had no exposure during
training to the 27 datasets of the Chronos paper's zero-shot benchmark, and Table 3 of that
paper (Ansari et al., 2024) lists M5 among them. We rely on the developers for this and cannot
check it.

**Intervals (gate G10).** Split-conformal: residuals of the four backtest forecasts, grouped
into bins of the point forecast because the spread of count demand grows with its level, give
the interval offsets. Coverage is measured on the evaluation window at the item-store level and
reported whatever it is.

<!-- BEGIN m5_table3 -->
**Table 3. M5 accuracy, WRMSSE (lower is better).** Backtests BT1-BT4 are d_1830-1941 in four
28-day blocks (BT4 is the official validation window), and every choice was made on their
mean. Eval is d_1942-1969, scored once per model through `scripts/m5_final.py`
(`results/m5_final_log.csv`). **Bold** is the model chosen on the backtests.

| Model | What it is | Mean BT1-4 | BT4 | Eval | Wall time | Peak RAM |
|---|---|---:|---:|---:|---|---:|
| Naive | last day's sales, repeated | 1.5869 | 1.4639 | 1.7520 | 0 s (4 backtests), 0 s (final fit) | 4.5 GiB |
| SeasonalNaive | same weekday last week | 0.9256 | 0.8697 | 0.8470 | 0 s (4 backtests), 0 s (final fit) | 4.4 GiB |
| ES_bu | exponential smoothing (AutoETS) per item-store, summed up the hierarchy | 0.7865 | 0.7741 | 0.6772 | 377 s (4 backtests), 34 s (final fit) | 3.7 GiB |
| Chronos_bolt_small_median | zero-shot foundation model, median forecast | 2.0465 | 2.0950 | n/a | 84 s (4 backtests) | 2.0 GiB |
| Chronos_bolt_small | zero-shot foundation model, mean of its deciles | 1.2011 | 1.2338 | 1.0400 | 81 s (4 backtests), 23 s (final fit) | 3.7 GiB |
| LGBM_nonrec | LightGBM, Tweedie loss, lags of 28-56 days, all 28 days at once | 0.6411 | 0.6330 | 0.6030 | 1235 s (4 backtests), 127 s (final fit) | 9.2 GiB |
| LGBM_rec | LightGBM, Tweedie loss, lags of 1-28 days, one day at a time | 0.7272 | 0.5223 | 0.8775 | 895 s (4 backtests), 173 s (final fit) | 9.8 GiB |
| **LGBM_blend** | average of the two LightGBM forecasts | 0.6067 | 0.5342 | 0.6674 | 3 s (4 backtests), 0 s (final fit) | 4.9 GiB |
| M5 winner (YJ_STU) | published score, reproduced by gate G2; not our model | n/a | n/a | 0.520 | n/a | n/a |

Peak RAM is the peak resident set size of the scoring process (it includes the data and
the WRMSSE scorer; statsforecast worker processes are not counted). Wall time is the
model call only, on a shared machine.
<!-- END m5_table3 -->

<!-- BEGIN m5_per_level -->
**Per-level WRMSSE, evaluation window d_1942-1969.**

| Level | ES_bu | Chronos_bolt_small | LGBM_nonrec | LGBM_rec | LGBM_blend | M5 winner (published) |
|---|---:|---:|---:|---:|---:|---:|
| 1 total | 0.4332 | 1.0590 | 0.3298 | 0.8787 | 0.4983 | 0.1989 |
| 2 state | 0.5162 | 1.0314 | 0.4046 | 0.8490 | 0.5298 | 0.3097 |
| 3 store | 0.5805 | 1.0365 | 0.4807 | 0.8319 | 0.5544 | 0.3997 |
| 4 category | 0.4879 | 1.0856 | 0.3748 | 0.8478 | 0.5095 | 0.2766 |
| 5 department | 0.5764 | 1.1357 | 0.4740 | 0.8512 | 0.5584 | 0.3651 |
| 6 state x cat | 0.5842 | 1.0513 | 0.4717 | 0.8392 | 0.5715 | 0.3896 |
| 7 state x dept | 0.6665 | 1.0877 | 0.5614 | 0.8481 | 0.6251 | 0.4741 |
| 8 store x cat | 0.6450 | 1.0247 | 0.5511 | 0.8209 | 0.6039 | 0.4799 |
| 9 store x dept | 0.7309 | 1.0445 | 0.6429 | 0.8405 | 0.6741 | 0.5728 |
| 10 item | 1.0153 | 1.0463 | 1.0433 | 1.0361 | 1.0163 | 0.9656 |
| 11 item x state | 0.9727 | 0.9719 | 0.9823 | 0.9753 | 0.9633 | 0.9289 |
| 12 item x store | 0.9175 | 0.9060 | 0.9195 | 0.9117 | 0.9046 | 0.8842 |

**Per-level WRMSSE, BT4 d_1914-1941.**

| Level | ES_bu | Chronos_bolt_small | LGBM_nonrec | LGBM_rec | LGBM_blend |
|---|---:|---:|---:|---:|---:|
| 1 total | 0.6987 | 1.4405 | 0.4885 | 0.2831 | 0.3043 |
| 2 state | 0.7073 | 1.3548 | 0.5025 | 0.3452 | 0.3537 |
| 3 store | 0.7418 | 1.3255 | 0.5737 | 0.4365 | 0.4619 |
| 4 category | 0.7207 | 1.4211 | 0.5152 | 0.3281 | 0.3583 |
| 5 department | 0.7950 | 1.4466 | 0.5499 | 0.4275 | 0.4254 |
| 6 state x cat | 0.7326 | 1.3259 | 0.5463 | 0.4020 | 0.4192 |
| 7 state x dept | 0.7897 | 1.3301 | 0.5804 | 0.4951 | 0.4894 |
| 8 store x cat | 0.7589 | 1.2559 | 0.6252 | 0.4975 | 0.5281 |
| 9 store x dept | 0.8105 | 1.2308 | 0.6764 | 0.5900 | 0.6032 |
| 10 item | 0.8405 | 0.9358 | 0.8475 | 0.8124 | 0.8152 |
| 11 item x state | 0.8465 | 0.8852 | 0.8471 | 0.8235 | 0.8248 |
| 12 item x store | 0.8475 | 0.8539 | 0.8431 | 0.8267 | 0.8266 |
<!-- END m5_per_level -->

Post-hoc caveat: the M5 leaderboard and the winning methods are public. A score here is not
comparable to a rank in the live competition.

## 8. Uplift models (gate G9)

Train on Criteo hash buckets 0-699, test on 700-999. Base-learner size is chosen by
cross-validation inside the train split on the log-loss of the outcome model, not on an uplift
metric. Each learner is scored on the test split once, and every scoring is a line in
[`results/p6_test_log.csv`](../results/p6_test_log.csv); a second scoring needs `--force` and
is logged too. The propensity is the design value 0.85. Qini and AUUC follow scikit-uplift's
definitions, and G9 checks equality on 200,000 test rows with a heavily tied score, so tie
handling is exercised. Intervals resample the 300 test buckets. Details and results:
[UPLIFT.md](UPLIFT.md).

## 9. Empirical Bayes on Upworthy (gate G11)

The analysis plan, the prior family and the primary outcome were fixed on the exploratory set
and committed and pushed in [PREREGISTRATION.md](PREREGISTRATION.md) (`39cc6f6`).
`liftcast.data.upworthy.load_confirmatory` runs `git fetch` and refuses to download the
confirmatory file unless that document is in a commit on `origin/main`. The confirmatory script
ran once. Results: [UPWORTHY.md](UPWORTHY.md).

## 10. Known limits

- Unit-level independence is assumed everywhere. Marketplace or store-level experiments where
  one unit's treatment affects another's outcome (interference) need cluster or switchback
  designs, which are out of scope.
- Criteo's features are anonymised, so nothing here says *why* a covariate predicts the outcome.
- The Criteo arms are not perfectly balanced on covariates (section 3). A/A tests inside one arm
  are unaffected; comparisons between the real arms are, and adjusted and unadjusted estimates
  of the real effect differ for that reason.
- The ASOS authors state that their dataset does not represent ASOS's overall business or
  experimentation programme.

## 11. Gate summary

<!-- BEGIN gates -->
| Gate | Checks that | Verdict | Evidence |
|---|---|:--:|---|
| G1 | Criteo matches its published statistics | pass | 13,979,592 rows, visit 4.70%, conversion 0.29%; SRM p = 0.999; max covariate SMD 0.049 (imbalance, see section 3) |
| G2 | Our WRMSSE reproduces the M5 winner's published 0.520 | pass | ours 0.520438, reference scorer 0.520438 |
| G3 | Estimators match statsmodels HC2 (1e-8) and a bootstrap (2%) | FAIL | outside tolerance: cuped se (largest relative difference 3.9e-03); everything else passes |
| G4 | A/A false-positive rate inside the 99% band at n ≥ 100k; p-values uniform | FAIL | 10,000 runs: 63/64 cells in band (range 0.0442–0.0554); 100,000 runs: 15/16 cells in band (range 0.0481–0.0505); KS uniformity never rejected |
| G5 | Simulated Welch power equals the analytic formula within Monte Carlo error | FAIL | 5/10 cells agree; misses are rare-event, small-arm cells |
| G6 | Every look at the M5 evaluation window is logged | pass | 7 logged runs over 7 models; no model scored twice; families scored more than once: LGBM 3 times (one run per configuration) |
| G7 | Sequential boundaries match published values; valid methods keep FPR ≤ 5.56% | pass | 10 boundaries within 5e-4 of Jennison & Turnbull; FPR 0.0105–0.0485 |
| G8 | Bridge estimators: coverage and FPR inside the Monte Carlo band | pass | coverage 94.96–95.78%, FPR 4.21–5.04% over 30,000 runs |
| G9 | Qini and AUUC match scikit-uplift | pass | largest relative difference 0.0e+00 on 200,000 Criteo rows with a heavily tied score (tolerance 1e-6) |
| G10 | Forecast interval coverage is measured, not assumed | pass | LGBM_blend (chosen on backtests), item-store level, split-conformal calibrated on BT1-4, measured on the evaluation window: nominal 50% → 49.8%, nominal 80% → 79.8%, nominal 95% → 95.0% |
| G11 | Preregistration committed before the confirmatory data is read | pass | registered in commit 39cc6f6 (2026-12-15 04:53 UTC); confirmatory results recorded 05:00 UTC; the loader refuses the file until the commit is on origin/main |
| G12 | Every backend returns the same p-values for the same assignments | pass | 6 backends vs NumPy on 11.9M users; largest relative difference 0.0e+00 |
<!-- END gates -->
