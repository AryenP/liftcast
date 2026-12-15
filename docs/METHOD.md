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
| control | 85/15 | 2,096,937 | visit | 0.0477 | 0.0479 | 0.0442 † |  |  | 0.0522 | 10,000 |
| control | 85/15 | 2,096,937 | conversion | 0.0520 | 0.0501 | 0.0507 |  |  |  | 10,000 |
| control | 85/15 | 2,096,937 | conversion / visit |  |  |  | 0.0524 | 0.0524 |  | 10,000 |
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

Nominal rate 0.05. 99% Monte Carlo band (10,000 runs: 0.0444–0.0556). † = outside the band for that run count. Degenerate runs (an arm with no events, possible only at small n) count as non-rejections.
<!-- END p1_table1_aa -->

<!-- BEGIN p1_g4 -->
**G4 (A/A calibration, n ≥ 100k): FAIL.** 32 estimator × metric × cell false-positive rates range from 0.0442 to 0.0534. Outside the band: control_85-15_full cupac:visit = 0.0442. KS tests of p-value uniformity: 32 tests, smallest Holm-adjusted p = 0.792, 0 rejections at 0.01.
<!-- END p1_g4 -->

Real-effect power draws `n` users at the real 85/15 split (stratified by arm, with replacement)
and counts rejections. Variance reduction is measured as the ratio of the estimators' sampling
variances across draws, not read off a formula.

<!-- BEGIN p1_table2_sensitivity -->
_not yet measured_
<!-- END p1_table2_sensitivity -->

<!-- BEGIN p1_g5 -->
_not yet measured_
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
_not yet measured_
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
_not yet measured_
<!-- END gates -->
