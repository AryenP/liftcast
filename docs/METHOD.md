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

**Panel B: online-retail customers.** Units are the 5,878 customers of the UCI Online Retail II
invoice data (1,067,371 lines, 2009-12-01 to 2011-12-09; the second worksheet repeats 22,523
lines of the first, and one copy is kept). Lines without a customer id, cancellations and
non-positive quantities or prices are dropped, leaving 791,045 sales lines, summed to a
customer × Monday-week revenue panel of 106 weeks; returns are not netted. An experiment lasts
8 weeks, the units are the customers with a purchase in the 26 weeks before the window, and the
outcome is the unit's revenue in the window, zero if it did not buy. Nine windows from June 2010
to October 2011 have 2,662-3,416 units each. Randomisation is complete 50/50 or stratified by
rank-based decile of prior-26-week spend, 5,000 re-randomisations per window and design
(`scripts/p5_panel_b.py`; the data cleaning and its counts are in `liftcast/data/retail.py` and
`results/rows/p5_retail_fidelity.csv`).

Covariates, all from weeks strictly before the window: prior 4, 8 and 26-week means; the same
8 weeks a year earlier (available from the fifth window); CUPAC, a Tweedie LightGBM trained on
earlier non-overlapping windows (available from the third); a per-customer AutoETS forecast on
the prior 52 weeks, summed over the window; and zero-shot Chronos-Bolt (small) on the same 52
weekly points, the mean of its deciles summed over the window. A customer with under four weeks
of history gets their mean week times eight from ETS; Chronos sees the short context as it is,
and a one-week context gives a flat forecast of that week. One choice was
made after looking at the outcome: the first ETS specification let a trend be searched, gave
negative 8-week sums for 15-22% of customers in a four-window check and a lower correlation
with the outcome than the no-trend specification, and was replaced before the 5,000-run
experiment. Estimates are unbiased either way; the ETS variance-reduction figures carry that
caveat. The Lin row (forecast plus the prior-8-week mean) was not in the plan and is reported
because it was run.

<!-- BEGIN p5_table5b -->
**Windows.** Units are customers with a purchase in the 26 weeks before the window; the outcome is each unit's revenue (GBP) in the 8-week window, zero if it did not buy.

| Window | Units | New customers | Mean revenue | Median | Skewness | Share with no purchase | Revenue share of top 1% | Covariates available |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Jun 7–Aug 1, 2010 | 2,662 | 506 | 361 | 0 | 31.2 | 60% | 34% | forecast_chronos, forecast_ets, pre_mean_26w, pre_mean_4w, pre_mean_8w |
| Aug 2–Sep 26, 2010 | 2,839 | 414 | 355 | 0 | 24.8 | 60% | 31% | forecast_chronos, forecast_ets, pre_mean_26w, pre_mean_4w, pre_mean_8w |
| Sep 27–Nov 21, 2010 | 2,871 | 333 | 538 | 98 | 16.0 | 49% | 30% | direct_lgbm, forecast_chronos, forecast_ets, pre_mean_26w, pre_mean_4w, pre_mean_8w |
| Nov 22, 2010–Jan 16, 2011 | 3,416 | 675 | 313 | 0 | 13.4 | 65% | 33% | direct_lgbm, forecast_chronos, forecast_ets, pre_mean_26w, pre_mean_4w, pre_mean_8w |
| Jan 17–Mar 13, 2011 | 3,388 | 199 | 223 | 0 | 21.5 | 71% | 34% | direct_lgbm, forecast_chronos, forecast_ets, pre_mean_26w, pre_mean_4w, pre_mean_8w, seasonal_naive |
| Mar 14–May 8, 2011 | 3,361 | 236 | 245 | 0 | 13.0 | 68% | 33% | direct_lgbm, forecast_chronos, forecast_ets, pre_mean_26w, pre_mean_4w, pre_mean_8w, seasonal_naive |
| May 9–Jul 3, 2011 | 3,011 | 247 | 332 | 0 | 22.5 | 62% | 36% | direct_lgbm, forecast_chronos, forecast_ets, pre_mean_26w, pre_mean_4w, pre_mean_8w, seasonal_naive |
| Jul 4–Aug 28, 2011 | 2,736 | 194 | 373 | 0 | 14.1 | 61% | 35% | direct_lgbm, forecast_chronos, forecast_ets, pre_mean_26w, pre_mean_4w, pre_mean_8w, seasonal_naive |
| Aug 29–Oct 23, 2011 | 2,814 | 193 | 491 | 0 | 23.8 | 54% | 39% | direct_lgbm, forecast_chronos, forecast_ets, pre_mean_26w, pre_mean_4w, pre_mean_8w, seasonal_naive |

**Complete randomisation** (9 windows × 5,000 re-randomisations; variance reduction, bias and units are means across the windows an estimator ran in, coverage and FPR are pooled over them)

| Estimator | Windows | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, GBP | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | 9 | — | 0 | -0.137 (9/9 windows within MC error) | 95.59% † | 4.40% | 95.58% | 7,879,946 |
| CUPED, prior-8-week mean | 9 | 0.664 | 45.5% (16.4–56.5) | -0.089 (9/9 windows within MC error) | 95.63% † | 4.40% | 95.61% | 4,215,656 (47% fewer, same windows) |
| CUPED, 4/8/26-week means | 9 | — | 63.5% (53.0–70.9) | -0.227 (9/9 windows within MC error) | 95.23% † | 4.77% | 95.24% | 2,829,396 (64% fewer, same windows) |
| Same 8 weeks last year as covariate | 5 | 0.683 | 48.0% (34.2–66.2) | -0.065 (4/5 windows within MC error) | 95.54% † | 4.50% | 95.52% | 4,182,116 (51% fewer, same windows) |
| CUPAC (LightGBM on pre-window features) | 7 | 0.703 | 50.4% (27.1–74.6) | -0.075 (7/7 windows within MC error) | 95.21% | 4.77% | 95.23% | 3,655,264 (52% fewer, same windows) |
| Forecast as covariate (AutoETS per customer) | 9 | 0.655 | 45.1% (8.9–64.1) | -0.122 (9/9 windows within MC error) | 95.42% † | 4.56% | 95.44% | 4,222,888 (46% fewer, same windows) |
| Forecast as covariate (Chronos, zero-shot) | 9 | 0.556 | 33.1% (6.4–56.4) | -0.223 (9/9 windows within MC error) | 95.50% † | 4.49% | 95.49% | 5,268,185 (33% fewer, same windows) |
| Forecast + prior-8-week mean (Lin) | 9 | — | 45.2% (24.9–62.5) | +0.035 (9/9 windows within MC error) | 93.90% † | 6.10% | 93.90% | 4,246,584 (46% fewer, same windows) |

Gate G8 bands (99% Monte Carlo band for each estimator's pooled runs): 45,000 runs: coverage 94.74–95.26%, FPR 4.74–5.26%; 35,000 runs: coverage 94.70–95.30%, FPR 4.70–5.30%; 25,000 runs: coverage 94.64–95.36%, FPR 4.64–5.36%. † = coverage outside the band at some δ in (0, 0.5%, 1%, 2%, 5%) or FPR outside its band:
  Difference in means: coverage 95.60% at δ = 0%, coverage 95.59% at δ = 0.5%, coverage 95.59% at δ = 1%, coverage 95.56% at δ = 2%, coverage 95.52% at δ = 5%, FPR 4.40%
  CUPED, prior-8-week mean: coverage 95.60% at δ = 0%, coverage 95.62% at δ = 0.5%, coverage 95.63% at δ = 1%, coverage 95.60% at δ = 2%, coverage 95.62% at δ = 5%, FPR 4.40%
  CUPED, 4/8/26-week means: coverage 95.28% at δ = 5%
  Same 8 weeks last year as covariate: coverage 95.50% at δ = 0%, coverage 95.52% at δ = 0.5%, coverage 95.54% at δ = 1%, coverage 95.50% at δ = 2%, coverage 95.47% at δ = 5%, FPR 4.50%
  Forecast as covariate (AutoETS per customer): coverage 95.44% at δ = 0%, coverage 95.43% at δ = 0.5%, coverage 95.42% at δ = 1%, coverage 95.42% at δ = 2%, coverage 95.43% at δ = 5%, FPR 4.56%
  Forecast as covariate (Chronos, zero-shot): coverage 95.51% at δ = 0%, coverage 95.50% at δ = 0.5%, coverage 95.50% at δ = 1%, coverage 95.49% at δ = 2%, coverage 95.47% at δ = 5%, FPR 4.49%
  Forecast + prior-8-week mean (Lin): coverage 93.90% at δ = 0%, coverage 93.89% at δ = 0.5%, coverage 93.90% at δ = 1%, coverage 93.90% at δ = 2%, coverage 93.90% at δ = 5%, FPR 6.10%

**Stratified randomisation** (9 windows × 5,000 re-randomisations; variance reduction, bias and units are means across the windows an estimator ran in, coverage and FPR are pooled over them)

| Estimator | Windows | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, GBP | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | 9 | — | 0 | +0.915 (7/9 windows within MC error) | 97.22% | 2.81% | 97.21% | 7,008,289 |
| CUPED, prior-8-week mean | 9 | 0.664 | 40.2% (9.5–52.8) | +0.193 (9/9 windows within MC error) | 96.04% | 3.97% | 96.04% | 4,078,354 (42% fewer, same windows) |
| CUPED, 4/8/26-week means | 9 | — | 59.1% (44.0–70.8) | +0.055 (9/9 windows within MC error) | 95.57% | 4.42% | 95.57% | 2,775,819 (60% fewer, same windows) |
| Same 8 weeks last year as covariate | 5 | 0.683 | 43.3% (26.1–64.3) | +0.116 (5/5 windows within MC error) | 96.09% | 3.94% | 96.08% | 3,974,883 (47% fewer, same windows) |
| CUPAC (LightGBM on pre-window features) | 7 | 0.703 | 45.3% (19.4–68.9) | +0.183 (7/7 windows within MC error) | 95.64% | 4.37% | 95.64% | 3,549,780 (47% fewer, same windows) |
| Forecast as covariate (AutoETS per customer) | 9 | 0.655 | 39.9% (5.2–60.0) | +0.535 (8/9 windows within MC error) | 95.74% | 4.26% | 95.75% | 4,090,543 (42% fewer, same windows) |
| Forecast as covariate (Chronos, zero-shot) | 9 | 0.556 | 28.0% (3.7–48.7) | +0.573 (8/9 windows within MC error) | 96.11% | 3.90% | 96.12% | 5,029,432 (28% fewer, same windows) |
| Forecast + prior-8-week mean (Lin) | 9 | — | 39.1% (18.4–56.2) | +0.474 (8/9 windows within MC error) | 94.30% † | 5.69% | 94.30% | 4,152,476 (41% fewer, same windows) |

Gate G8 bands (99% Monte Carlo band for each estimator's pooled runs): 45,000 runs: coverage 94.74–95.26%, FPR 4.74–5.26%; 35,000 runs: coverage 94.70–95.30%, FPR 4.70–5.30%; 25,000 runs: coverage 94.64–95.36%, FPR 4.64–5.36%. † = coverage outside the band at some δ in (0, 0.5%, 1%, 2%, 5%) or FPR outside its band:
  Forecast + prior-8-week mean (Lin): coverage 94.31% at δ = 0%, coverage 94.30% at δ = 0.5%, coverage 94.30% at δ = 1%, coverage 94.31% at δ = 2%, coverage 94.32% at δ = 5%, FPR 5.69%

Under stratified assignment the difference in means is analysed without a stratum adjustment, so its interval is conservative by design (coverage above 95%, FPR below 5%); the gate there only fails an estimator that is anti-conservative.
<!-- END p5_table5b -->

Within spend terciles the covariates explain 0.2-6% of the outcome variance for the lower two
thirds and 27-60% for the top third. Among customers whose first purchase fell in the 8 weeks
before the window, CUPAC reaches 23%, the prior-8-week mean 19% and the two forecasts 5-7%:

<!-- BEGIN p5b_segments -->
| Covariate | ρ², low spend | ρ², mid spend | ρ², high spend | ρ², new customers |
|---|---:|---:|---:|---:|
| CUPED, prior-8-week mean | 0.4% | 0.6% | 44.2% | 19.1% |
| Same 8 weeks last year as covariate | 0.9% | 6.4% | 47.1% | — |
| CUPAC (LightGBM on pre-window features) | 0.7% | 1.5% | 49.3% | 22.6% |
| Forecast as covariate (AutoETS per customer) | 0.6% | 0.5% | 45.5% | 5.3% |
| Forecast as covariate (Chronos, zero-shot) | 0.2% | 0.2% | 33.7% | 6.8% |
| Prior 4-week mean | 0.4% | 0.4% | 26.8% | 9.8% |
| Prior 26-week mean | 1.1% | 2.2% | 60.1% | 19.1% |

Units are split into thirds by their revenue in the 26 weeks before each window; "new customers" are units whose first observed purchase falls in the 8 weeks before the window (mean 318 per window; purchases before 2009-12-01 are not in the data, so early windows count some returning customers as new). ρ² is the variance reduction a single covariate can deliver inside that group (mean over the windows in which the covariate exists; — = constant in the group).
<!-- END p5b_segments -->

The ETS forecast's two weakest windows trace to one first-time buyer each; the table's flag
covers the ETS top unit only, and the Chronos forecast's weak window starting 4 July 2011 has
the same shape with a unit whose single order fell four weeks before the window, just outside
the cold-start rule (that unit's history was checked by hand on the panel and is not among the
recorded rows). `scripts/p5_panel_b_coldstart.py` recomputes each covariate's correlation
with the outcome after dropping the single unit with the largest forecast:

<!-- BEGIN p5b_coldstart -->
**Cold-start units.** A cold-start unit is a unit whose first observed purchase falls in the 8 weeks before the window and fewer than 4 weeks before its start (the ETS forecaster fits no model to a series this short: mean of the observed weeks times 8). ρ is the Pearson correlation of the covariate with the window outcome, over all units and after removing the single unit with the largest value of the named forecast; the last column says whether that unit for ETS is a cold-start unit and whether it bought nothing in the window.

| Window | Units | Cold-start units | ρ ETS (all / without its top unit) | ρ Chronos (all / without its top unit) | ρ 8-week mean (all / without the top-ETS unit) | Top ETS unit: cold-start / bought nothing |
|---|---:|---:|---:|---:|---:|---|
| Jun 7–Aug 1, 2010 | 2,662 | 172 | 0.665 / 0.598 | 0.617 / 0.559 | 0.737 / 0.755 | no / no |
| Aug 2–Sep 26, 2010 | 2,839 | 128 | 0.675 / 0.660 | 0.585 / 0.585 | 0.620 / 0.713 | no / no |
| Sep 27–Nov 21, 2010 | 2,871 | 151 | 0.686 / 0.595 | 0.654 / 0.565 | 0.720 / 0.696 | no / no |
| Nov 22, 2010–Jan 16, 2011 | 3,416 | 232 | 0.531 / 0.692 | 0.492 / 0.639 | 0.716 / 0.720 | yes / yes |
| Jan 17–Mar 13, 2011 | 3,388 | 30 | 0.296 / 0.679 | 0.252 / 0.504 | 0.721 / 0.752 | yes / yes |
| Mar 14–May 8, 2011 | 3,361 | 116 | 0.689 / 0.717 | 0.749 / 0.696 | 0.398 / 0.391 | no / no |
| May 9–Jul 3, 2011 | 3,011 | 66 | 0.788 / 0.729 | 0.671 / 0.564 | 0.565 / 0.620 | no / no |
| Jul 4–Aug 28, 2011 | 2,736 | 72 | 0.800 / 0.794 | 0.409 / 0.784 | 0.742 / 0.737 | no / no |
| Aug 29–Oct 23, 2011 | 2,814 | 70 | 0.764 / 0.723 | 0.574 / 0.694 | 0.752 / 0.709 | no / no |
<!-- END p5b_coldstart -->

Gate G8 on this panel: under complete randomisation only CUPAC stays inside the 99% band at
every δ. The difference in means, CUPED and both forecast covariates over-cover (95.4-95.6%,
false-positive rate 4.4-4.6%), and the Lin estimator under-covers under both designs (93.9%
with a 6.1% false-positive rate under complete randomisation, 94.3% and 5.7% under stratified).
The over-coverage is on the conservative side and is reported as a failure of the band,
not of validity. A hypothesis, not a measurement: with skewness 13-31 and about 3,000 units, the
same large draws that move the estimate also move its standard error, and the Lin estimator's
separate slope per arm is the one that does not self-correct. The units needed for 80% power at
a 1% lift (2.8-7.9 million customer-windows) are extrapolations of the measured standard error
far beyond the panel's size.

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
was scored on the evaluation window. In round 1, each of the seven models then in Table 3 was
scored there once; three of them are LightGBM (two components and their blend), so that family
was scored three times, one run per configuration, and the reported number is the blend's, chosen
beforehand. Round 2 came after those scores were known. Every model registered since (the
recursive-feedback variants and their blends, the six reconciled models, Chronos-3 with and
without covariates, and NHITS) was backtested in one configuration; the candidate list, the
rule's pick (`LGBM_blend_sample`) and the evaluation list were committed in
[`results/m5_selection.json`](../results/m5_selection.json) (`7cacec5`); only then were the five
models on that list scored once each: the pick, its recursive component, Chronos-3, NHITS and the
MinT-reconciled blend. Round 1's 0.667 stays the headline and round 2's scores are reported next
to it. Across both rounds the LightGBM family has six evaluation runs and the Chronos family two,
each a different configuration, and the log shows every one.

**Training-data leakage.** Every model fitted here sees only the days before its window's
cutoff; the backtest harness truncates the panel there. The two pretrained models were fitted by
their developers on public corpora, so for them the question is whether M5 was in the corpus.

| Model | Pretraining corpus | What the developers say about M5 | Checked here? |
|---|---|---|---|
| Chronos-Bolt (small) | the Chronos paper's corpus (Ansari et al., 2024) | the model card says the model had no exposure to the 27 datasets of that paper's zero-shot benchmark, and the paper's Table 3 lists M5 among them | No. We rely on the card. |
| Chronos-3 (small) | real and synthetic data with a training cutoff of 2025-01-15; the listed sources include the `autogluon/chronos_datasets` collection, which has an `m5` subset of 30.5k rows (M5 has 30,490 item-stores) | the card never names M5. It says every series used for evaluation in fev-bench and TIME was removed from the training data, train and test portions alike, and that "Series were matched by their values, not only by item IDs." The link to M5 is ours: fev-bench's task list (`autogluon/fev`, `benchmarks/fev_bench/tasks.yaml`, read in part) has M5 tasks at daily, weekly and monthly frequency | No. Whether the `m5` subset was in the pretraining mix, and whether the value matching was exact, is not stated; we rely on the card. |
| LightGBM, AutoETS, NHITS, baselines | none; fitted in this repository | n/a | Yes, by construction. |

**Models added in round 2.** `Chronos3_small` is `amazon/chronos-3-small` (chronos-forecasting
3.0.0) run zero-shot on the last 512 days of each item-store, in batches of 128 in float32, with
cross-learning off and the library's context upsampling and symmetric averaging on; the point
forecast is the mean of its nine deciles, clipped at zero, the same convention as
`Chronos_bolt_small`. `Chronos3_small_cov` passes the same model six covariates with their known
future values: sell price, weekday, month, the SNAP flag, and event name and type as categoricals.
`NHITS` is one neuralforecast 3.4.1 NHITS network for all 30,490 series: 364 days of input, three
identity stacks of one block with 512-unit MLPs, pooling kernels (2, 2, 1) and frequency
downsampling (4, 2, 1), robust per-window scaling, 2,000 steps of batch 256 at learning rate
1e-3, seed 0, trained on the 365 target days before each origin, with price, listing, weekday,
month, event and SNAP as future covariates and store, department, category and state as static
ones; the point forecast is the mean of the fitted distribution, and there is no validation set
or early stopping. Its loss was fixed in advance as Tweedie (power 1.1). That run collapsed to an
all-zero forecast on store CA_1 at the d_1913 origin, and the one change made was the loss, to
Poisson, recorded in the configuration as `chosen_on` with no other comparison. `NHITS_perstore`
(ten networks, 500 steps each) is registered but was not backtested.

**Reconciliation.** Hierarchical reconciliation was tested on BT1-BT4 with the `LGBM_nonrec`
and `LGBM_blend` item-store forecasts as the bottom level and AutoETS forecasts of the 12,350
aggregate series as the upper level (the `ES_bu` settings: weekly season, no trend, 364 days of
history), combined by WLS with structural weights, WLS with residual-variance weights, and
MinT-shrink (Schafer-Strimmer shrinkage of the residual covariance;
[`liftcast/fc/reconcile.py`](../liftcast/fc/reconcile.py), which matches hierarchicalforecast
1.5.3 to 1e-6 on a synthetic hierarchy). Residuals for a window come only from backtest windows
ending at or before its cutoff: none for BT1, which falls back to structural weights, then 28,
56 and 84 days for BT2-BT4, and 112 for the evaluation window. Reconciliation raised the mean
BT1-4 WRMSSE of every model (Table 3): `LGBM_nonrec` 0.641 to 0.728 (WLS-struct), 0.687
(WLS-var) and 1.248 (MinT); `LGBM_blend` 0.607 to 0.718, 0.664 and 0.871. The cause is
measured: the AutoETS aggregate forecasts are less accurate than the bottom-up LightGBM
aggregates at levels 1-9 in all four windows (BT4, level 1: 0.72 against 0.49;
`results/rows/p2_m5_reconcile_diag.csv`), so reconciliation moves accurate aggregates toward
less accurate ones, and it helps only levels 10-12, by at most 0.036. MinT-shrink with 28-56
residual days and 42,840 series is unstable: the shrinkage weight stays at 0.83-0.91, 20-31% of
item-store forecasts turn negative before clipping, and `LGBM_nonrec_MinT` scores 2.09 on BT2.
With a better aggregate-level base the conclusion could change; that was not tested. On the
evaluation window, scored once in round 2 with 112 residual days (shrinkage weight 0.845, 1.7% of
item-store forecasts clipped), `LGBM_blend_MinT` scored 0.620 against the blend's 0.667, better
at levels 1-10 and worse at 11-12. Whether that is the longer residual history, a weaker
bottom-up base in that window (the blend scored 0.498 at the total level against `ES_bu`'s
0.433) or chance is untested, and no further evaluation run is made to find out without a
recorded round.

**Intervals (gate G10).** Split-conformal: residuals of the four backtest forecasts, grouped
into bins of the point forecast because the spread of count demand grows with its level, give
the interval offsets. Coverage is measured on the evaluation window at the item-store level and
reported whatever it is.

<!-- BEGIN m5_table3 -->
**Table 3. M5 accuracy, WRMSSE (lower is better).** Backtests BT1-BT4 are d_1830-1941 in four
28-day blocks (BT4 is the official validation window), and every choice was made on their
mean. Eval is d_1942-1969, scored once per model through `scripts/m5_final.py`
(`results/m5_final_log.csv`). **Bold** is the model chosen on the backtests in each selection round (`results/m5_selection.json`).
Round 2 candidates were built after the round 1 evaluation scores were known; the rule and the candidate list were committed before any of them was scored on eval.

| Model | Round | What it is | Mean BT1-4 | BT4 | Eval | Wall time | Peak RAM |
|---|---|---|---:|---:|---:|---|---:|
| Naive | 1 | last day's sales, repeated | 1.5869 | 1.4639 | 1.7520 | 0 s (4 backtests), 0 s (final fit) | 4.5 GiB |
| SeasonalNaive | 1 | same weekday last week | 0.9256 | 0.8697 | 0.8470 | 0 s (4 backtests), 0 s (final fit) | 4.4 GiB |
| ES_bu | 1 | exponential smoothing (AutoETS) per item-store, summed up the hierarchy | 0.7865 | 0.7741 | 0.6772 | 377 s (4 backtests), 34 s (final fit) | 3.7 GiB |
| Chronos_bolt_small_median | 1 | zero-shot foundation model, median forecast | 2.0465 | 2.0950 | n/a | 84 s (4 backtests) | 2.0 GiB |
| Chronos_bolt_small | 1 | zero-shot foundation model, mean of its deciles | 1.2011 | 1.2338 | 1.0400 | 81 s (4 backtests), 23 s (final fit) | 3.7 GiB |
| LGBM_nonrec | 1 | LightGBM, Tweedie loss, lags of 28-56 days, all 28 days at once | 0.6411 | 0.6330 | 0.6030 | 1235 s (4 backtests), 127 s (final fit) | 9.2 GiB |
| LGBM_rec | 1 | LightGBM, Tweedie loss, lags of 1-28 days, one day at a time | 0.7272 | 0.5223 | 0.8775 | 895 s (4 backtests), 173 s (final fit) | 9.8 GiB |
| **LGBM_blend** | 1, 2 | average of the two LightGBM forecasts | 0.6067 | 0.5342 | 0.6674 | 3 s (4 backtests), 0 s (final fit) | 4.9 GiB |
| Chronos3_small | 2 | zero-shot foundation model (Chronos-3 small), mean of its deciles | 1.0663 | 1.0938 | 0.9043 | 1471 s (4 backtests), 282 s (final fit) | 3.5 GiB |
| Chronos3_small_cov | 2 | zero-shot foundation model (Chronos-3 small), mean of its deciles, with price, calendar and SNAP covariates | 1.0716 | 1.0781 | n/a | 12797 s (4 backtests) | 4.2 GiB |
| LGBM_rec_round | 2 | recursive LightGBM; each day's forecast is rounded to a whole number before it is fed back as a lag | 0.6381 | 0.6092 | n/a | 546 s (4 backtests) | 10.5 GiB |
| LGBM_rec_zero_lt_half | 2 | recursive LightGBM; fed-back forecasts below 0.5 are set to zero, the rest are fed back as they are | 0.6448 | 0.6388 | n/a | 467 s (4 backtests) | 12.7 GiB |
| LGBM_rec_no_nonzero_feat | 2 | recursive LightGBM without the count of non-zero days in the last 28 as a feature | 0.7426 | 0.5289 | n/a | 454 s (4 backtests) | 12.6 GiB |
| LGBM_rec_sample | 2 | recursive LightGBM; the value fed back as a lag is a Poisson draw with the forecast as its mean | 0.6325 | 0.5439 | 0.7722 | 455 s (4 backtests), 119 s (final fit) | 12.8 GiB |
| LGBM_blend_round | 2 | equal average of LGBM_rec_round and LGBM_nonrec | 0.6077 | 0.6104 | n/a | 2 s (4 backtests) | 5.3 GiB |
| LGBM_blend_zero_lt_half | 2 | equal average of LGBM_rec_zero_lt_half and LGBM_nonrec | 0.6136 | 0.6251 | n/a | 2 s (4 backtests) | 5.3 GiB |
| LGBM_blend_no_nonzero_feat | 2 | equal average of LGBM_rec_no_nonzero_feat and LGBM_nonrec | 0.6048 | 0.5186 | n/a | 2 s (4 backtests) | 5.3 GiB |
| **LGBM_blend_sample** | 2 | equal average of LGBM_rec_sample and LGBM_nonrec | 0.5984 | 0.5756 | 0.6321 | 2 s (4 backtests), 0 s (final fit) | 5.3 GiB |
| NHITS | 2 | NHITS global neural model with price, calendar and SNAP covariates | 2.3048 | 1.2568 | 2.5529 | 851 s (4 backtests), 100 s (final fit) | 7.6 GiB |
| LGBM_nonrec_WLSs | 2 | LGBM_nonrec item-store forecasts and AutoETS aggregate forecasts, reconciled by WLS with structural weights | 0.7277 | 0.7433 | n/a | 38 s (4 backtests) | 5.3 GiB |
| LGBM_nonrec_WLSv | 2 | LGBM_nonrec item-store forecasts and AutoETS aggregate forecasts, reconciled by WLS with residual-variance weights from earlier backtest windows (structural on BT1) | 0.6869 | 0.6831 | n/a | 36 s (4 backtests) | 6.2 GiB |
| LGBM_nonrec_MinT | 2 | LGBM_nonrec item-store forecasts and AutoETS aggregate forecasts, reconciled by MinT-shrink with residuals from earlier backtest windows (structural on BT1) | 1.2480 | 0.6647 | n/a | 38 s (4 backtests) | 5.4 GiB |
| LGBM_blend_WLSs | 2 | LGBM_blend item-store forecasts and AutoETS aggregate forecasts, reconciled by WLS with structural weights | 0.7181 | 0.7328 | n/a | 33 s (4 backtests) | 4.9 GiB |
| LGBM_blend_WLSv | 2 | LGBM_blend item-store forecasts and AutoETS aggregate forecasts, reconciled by WLS with residual-variance weights from earlier backtest windows (structural on BT1) | 0.6640 | 0.6428 | n/a | 34 s (4 backtests) | 5.3 GiB |
| LGBM_blend_MinT | 2 | LGBM_blend item-store forecasts and AutoETS aggregate forecasts, reconciled by MinT-shrink with residuals from earlier backtest windows (structural on BT1) | 0.8711 | 0.6257 | 0.6201 | 37 s (4 backtests), 38 s (final fit) | 4.4 GiB |
| M5 winner (YJ_STU) | n/a | published score, reproduced by gate G2; not our model | n/a | n/a | 0.520 | n/a | n/a |

Peak RAM is the peak resident set size of the scoring process (it includes the data and
the WRMSSE scorer; statsforecast worker processes are not counted). Wall time is the
model call only, on a shared machine.
<!-- END m5_table3 -->

<!-- BEGIN m5_per_level -->
**Per-level WRMSSE, evaluation window d_1942-1969.**

| Level | ES_bu | Chronos_bolt_small | LGBM_nonrec | LGBM_rec | LGBM_blend | LGBM_blend_sample | LGBM_blend_MinT | M5 winner (published) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 total | 0.4332 | 1.0590 | 0.3298 | 0.8787 | 0.4983 | 0.4250 | 0.4016 | 0.1989 |
| 2 state | 0.5162 | 1.0314 | 0.4046 | 0.8490 | 0.5298 | 0.4744 | 0.4564 | 0.3097 |
| 3 store | 0.5805 | 1.0365 | 0.4807 | 0.8319 | 0.5544 | 0.5115 | 0.4932 | 0.3997 |
| 4 category | 0.4879 | 1.0856 | 0.3748 | 0.8478 | 0.5095 | 0.4430 | 0.4210 | 0.2766 |
| 5 department | 0.5764 | 1.1357 | 0.4740 | 0.8512 | 0.5584 | 0.5102 | 0.4753 | 0.3651 |
| 6 state x cat | 0.5842 | 1.0513 | 0.4717 | 0.8392 | 0.5715 | 0.5240 | 0.5160 | 0.3896 |
| 7 state x dept | 0.6665 | 1.0877 | 0.5614 | 0.8481 | 0.6251 | 0.5918 | 0.5752 | 0.4741 |
| 8 store x cat | 0.6450 | 1.0247 | 0.5511 | 0.8209 | 0.6039 | 0.5701 | 0.5619 | 0.4799 |
| 9 store x dept | 0.7309 | 1.0445 | 0.6429 | 0.8405 | 0.6741 | 0.6520 | 0.6389 | 0.5728 |
| 10 item | 1.0153 | 1.0463 | 1.0433 | 1.0361 | 1.0163 | 1.0139 | 1.0087 | 0.9656 |
| 11 item x state | 0.9727 | 0.9719 | 0.9823 | 0.9753 | 0.9633 | 0.9633 | 0.9714 | 0.9289 |
| 12 item x store | 0.9175 | 0.9060 | 0.9195 | 0.9117 | 0.9046 | 0.9064 | 0.9213 | 0.8842 |

**Per-level WRMSSE, BT4 d_1914-1941.**

| Level | ES_bu | Chronos_bolt_small | LGBM_nonrec | LGBM_rec | LGBM_blend | LGBM_blend_sample | LGBM_blend_MinT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 total | 0.6987 | 1.4405 | 0.4885 | 0.2831 | 0.3043 | 0.3970 | 0.3746 |
| 2 state | 0.7073 | 1.3548 | 0.5025 | 0.3452 | 0.3537 | 0.4242 | 0.5110 |
| 3 store | 0.7418 | 1.3255 | 0.5737 | 0.4365 | 0.4619 | 0.5125 | 0.5669 |
| 4 category | 0.7207 | 1.4211 | 0.5152 | 0.3281 | 0.3583 | 0.4305 | 0.4165 |
| 5 department | 0.7950 | 1.4466 | 0.5499 | 0.4275 | 0.4254 | 0.4804 | 0.4700 |
| 6 state x cat | 0.7326 | 1.3259 | 0.5463 | 0.4020 | 0.4192 | 0.4741 | 0.5515 |
| 7 state x dept | 0.7897 | 1.3301 | 0.5804 | 0.4951 | 0.4894 | 0.5248 | 0.6113 |
| 8 store x cat | 0.7589 | 1.2559 | 0.6252 | 0.4975 | 0.5281 | 0.5658 | 0.6261 |
| 9 store x dept | 0.8105 | 1.2308 | 0.6764 | 0.5900 | 0.6032 | 0.6286 | 0.6913 |
| 10 item | 0.8405 | 0.9358 | 0.8475 | 0.8124 | 0.8152 | 0.8152 | 0.8699 |
| 11 item x state | 0.8465 | 0.8852 | 0.8471 | 0.8235 | 0.8248 | 0.8257 | 0.9033 |
| 12 item x store | 0.8475 | 0.8539 | 0.8431 | 0.8267 | 0.8266 | 0.8286 | 0.9156 |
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
handling is exercised. Intervals resample the 300 test buckets.

The causal forest's settings and its training size were fixed before it ran: the smallest
prefix of train buckets holding at least one million users, which is buckets 0-71 (1,005,821
users). Policy curves and decile
calibration are computed from the cached test scores, and each computation is also a line in the
test log: the first cut deciles in file order, which puts one treatment arm on each side of a
decile edge when scores tie, and the second ranks ties in a fixed pseudo-random order. Both lines
are kept. Details and results: [UPLIFT.md](UPLIFT.md).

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
| G6 | Every look at the M5 evaluation window is logged | pass | 12 logged runs over 12 models; no model scored twice; families scored more than once: LGBM 6 times, Chronos 2 times (one run per configuration) |
| G7 | Sequential boundaries match published values; valid methods keep FPR ≤ 5.56% | pass | 10 boundaries within 5e-4 of Jennison & Turnbull; FPR 0.0105–0.0485 |
| G8 | Bridge estimators: coverage and FPR inside the Monte Carlo band | FAIL | Panel A: coverage 94.96–95.78%, FPR 4.21–5.04% over 30,000 runs, all inside the band; Panel B: coverage 93.90–97.22%, FPR 2.81–6.10% over 25,000–45,000 runs, outside the band: diff_in_means (complete), cuped_pre_mean_8w (complete), cuped_multi_4_8_26w (complete), cuped_seasonal_naive_forecast (complete), forecast_ets (complete), forecast_chronos_zero_shot (complete), forecast_ets_plus_pre_mean_lin (complete), forecast_ets_plus_pre_mean_lin (stratified) |
| G9 | Qini and AUUC match scikit-uplift | pass | largest relative difference 0.0e+00 on 200,000 Criteo rows with a heavily tied score (tolerance 1e-6) |
| G10 | Forecast interval coverage is measured, not assumed | pass | item-store level, split-conformal calibrated on BT1-4, measured on the evaluation window. LGBM_blend (chosen in round 1): nominal 50% → 49.8%, nominal 80% → 79.8%, nominal 95% → 95.0%; LGBM_blend_sample (chosen in round 2): nominal 50% → 49.8%, nominal 80% → 79.8%, nominal 95% → 95.0% |
| G11 | Preregistration committed before the confirmatory data is read | pass | registered in commit 39cc6f6 (2026-12-15 04:53 UTC); confirmatory results recorded 05:00 UTC; the loader refuses the file until the commit is on origin/main |
| G12 | Every backend returns the same p-values for the same assignments | pass | 6 backends vs NumPy on 11.9M users; largest relative difference 0.0e+00 |
<!-- END gates -->
