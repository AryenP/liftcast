# liftcast

[![CI](https://github.com/AryenP/liftcast/actions/workflows/ci.yml/badge.svg)](https://github.com/AryenP/liftcast/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

An experimentation and forecasting toolkit that checks its own statistics on real data.

`liftcast` analyses A/B tests from a YAML metric spec (one SQL query, then variance reduction,
ratio metrics, multiple-testing control and sequential monitoring) and forecasts hierarchical
demand. Every method ships with a validation gate: a test against a known answer on public
data. Every number below is produced by `make report` from a logged run. Gates that fail are
reported as failed.

## Three results

### 1. The p-values are calibrated, and here is where they stop being

Split users who all received the same treatment into two random groups and a correct test
should reject 5% of the time. This is 10,000 such A/A tests on 2,096,937 real users from the
Criteo uplift experiment.

![A/A p-value histograms and QQ plots](results/plots/p1_aa_pvalues.png)

<!-- BEGIN p1_g4 -->
**G4 (A/A calibration, n ≥ 100k) at 10,000 runs per cell: FAIL.** 64 estimator × metric × cell false-positive rates range from 0.0442 to 0.0554 against a 99% Monte Carlo band of 0.0444–0.0556. Outside: control_85-15_full cupac:visit = 0.0442 (10,000 runs). KS tests of p-value uniformity: 64 tests, smallest Holm-adjusted p = 1.000, 0 rejections at 0.01.

**G4 (A/A calibration, n ≥ 100k) at 100,000 runs per cell: FAIL.** 16 estimator × metric × cell false-positive rates range from 0.0481 to 0.0505 against a 99% Monte Carlo band of 0.0482–0.0518. Outside: control_50-50_full cuped:visit = 0.0481 (100,000 runs). KS tests of p-value uniformity: 16 tests, smallest Holm-adjusted p = 0.097, 0 rejections at 0.01.
<!-- END p1_g4 -->

Below a few hundred events in the smaller arm the same test is off in both directions (1.4%
false positives at n = 1,000; 9.4% at an 85/15 split with n = 10,000), and looking at a running
test daily for four weeks takes it to 27%. The full table, the peeking results and a covariate
imbalance found in the Criteo data are in [docs/WRITEUP-aa.md](docs/WRITEUP-aa.md).

### 2. M5 demand forecasts, with the evaluation window scored once

42,840 Walmart series over 12 aggregation levels, scored by WRMSSE. The model was chosen on four
rolling backtests and committed before the evaluation window was scored. That window was then
scored once per model, and every run is logged in
[`results/m5_final_log.csv`](results/m5_final_log.csv). The chosen blend scored 0.667. Its
recursive half, the best model on the official validation window, collapsed to 0.878 once it fed
on its own forecasts, while the non-recursive half alone scored 0.603. The reported number stays
0.667, because switching now would be choosing on the evaluation window. A second selection
round, recorded in [`results/m5_selection.json`](results/m5_selection.json) before it was
scored, ran after those numbers were known: its pick, a blend whose recursive half feeds back
Poisson draws instead of means, scored 0.632, and the MinT-reconciled blend 0.620, zero-shot
Chronos-3 0.904 and NHITS 2.553. The headline is still the first round's.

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

The M5 leaderboard and the winning methods have been public since 2020. A score here was
obtained with that knowledge and is not comparable to a result in the live competition. See
[docs/WRITEUP-m5.md](docs/WRITEUP-m5.md) and the [model card](docs/MODEL_CARD.md), which also
shows what the split-conformal bands look like on a steady, an intermittent and a newly launched
series, and where they fail.

### 3. A model forecast is a better experiment covariate than last month's sales

Treat 30,490 item-store series as experiment units, inject a known effect into 28-day windows,
and compare covariates for variance reduction. Coverage and false-positive rate are measured for
every estimator, so the reduction is not bought with a broken interval. A zero-shot Chronos
forecast, which loses to seasonal naive in Table 3, makes the best single covariate: CUPED
absorbs its bias, and it cuts the units needed for 80% power by 27% against the prior 28-day
mean. Most of that gain comes from the two windows around Christmas, where last month's sales
are a poor guide. On a second panel of 5,878 online-retail customers, where the median customer
buys nothing in the window, the forecasts lose to a regression on three pre-period means (45%
and 33% of the variance removed against 64%), and the write-up says why.

<!-- BEGIN p5_headline -->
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
<!-- END p5_headline -->

Write-up: [docs/WRITEUP-bridge.md](docs/WRITEUP-bridge.md). Stratified assignment and the full Table 5 are in
[docs/METHOD.md](docs/METHOD.md).

## More results

- **Who the ad changes.** Four LightGBM uplift learners trained on 9.8 million Criteo users all
  beat random targeting by a wide margin on 4.2 million test users, and none beats another: every
  paired Qini difference has a 95% interval that includes zero. An honest causal forest fitted on
  a tenth of the users lands just below. Treating the top 20% keeps about 95% of the incremental
  visits. The X- and DR-learners' predicted uplifts are calibrated by decile (slopes 1.03 and
  1.04); the transformed outcome overstates its top decile by half. [docs/UPLIFT.md](docs/UPLIFT.md)
- **The winner's curse in 17,698 headline tests.** The best of several Upworthy headlines
  measures about twice the lift that an independent half of its traffic shows. A preregistered
  empirical-Bayes posterior mean cuts that prediction error by 38.0% (95% CI 36.9-38.9).
  [docs/UPWORTHY.md](docs/UPWORTHY.md)
- **Peeking.** Checking a test daily for four weeks with a fixed-horizon test takes the A/A
  false-positive rate from 5% to 27%. Group-sequential tests hold it at 4.6-4.9%, and
  always-valid methods at 1.1-1.4%. Replayed over the real checkpoints of 381 ASOS
  comparisons, a five-look O'Brien-Fleming design agrees with the end-of-test result 95.0% of
  the time; mSPRT stops sooner (median 8 days against 23.5) and agrees 83.2% of the time.
  [docs/SEQUENTIAL.md](docs/SEQUENTIAL.md)
- **A/A tests per second.** On 11.9 million users the fastest user-level backend computes 228
  A/A tests per second once the assignments exist, but drawing each assignment takes 32 ms, which
  caps any user-level method at about 31 per second.
  Re-randomising 1,000 hash buckets instead of users runs 157,237 per second, with a
  false-positive rate of 0.0502 over 3,000,000 tests. [docs/BENCHMARKS.md](docs/BENCHMARKS.md)

## Quick start

```bash
uv sync --all-extras          # Linux: uv sync --extra dev
make test                     # synthetic fixtures only, no downloads
```

Analyse an experiment from a spec. The spec states the hypothesis, arms, metrics and
pre-period covariates; `liftcast sql` prints the single query the analysis runs.

```bash
make data                                            # downloads to ~/data/liftcast
uv run liftcast analyze specs/hillstrom.yaml --out reports/
uv run liftcast sql specs/hillstrom.yaml
uv run liftcast power --help
```

`analyze` runs the sample-ratio check first, then prints the metric table and writes an HTML
and a JSON scorecard with a plain-language summary. On the 13,979,592-user Criteo experiment
the whole path (spec, SQL scan, estimators, HTML) is timed in
[`results/rows/p3_criteo.csv`](results/rows/p3_criteo.csv).

## What is in the box

| Area | Modules | Validated by |
|---|---|---|
| Difference in means, CUPED, ANCOVA, Lin, CUPAC, delta-method ratios, SRM, power, Holm and Benjamini-Hochberg | `liftcast.exp` | Parity with statsmodels HC2 and a bootstrap (G3); A/A calibration (G4); power on a real effect (G5) |
| Metric specs compiled to DuckDB SQL; scorecard; CLI | `liftcast.metrics`, `liftcast.exp.scorecard`, `liftcast.cli` | SQL path equals row-level estimators (tests) |
| Group-sequential tests, mSPRT, confidence sequences | `liftcast.exp.sequential` | Boundaries against Jennison & Turnbull; peeking A/A (G7) |
| Batched simulation: every per-arm sum for a batch of assignments from one matrix product | `liftcast.sim` | Backend equality (G12) |
| WRMSSE, rolling-origin backtests, baselines, LightGBM, zero-shot Chronos, conformal intervals | `liftcast.fc` | Reproduces the M5 winner's published score (G2); logged evaluation (G6) |
| Forecasts as experiment covariates | `liftcast.bridge` | Coverage and false-positive rate under injected effects (G8) |
| Uplift learners (T, X, DR, R, S, transformed outcome) on LightGBM; Qini, AUUC and policy value with bucket-bootstrap intervals | `liftcast.hte` | Metrics equal scikit-uplift's (G9) |
| Empirical-Bayes shrinkage of many tests' effects; binomial thinning for an independent replication | `liftcast.exp.eb` | Preregistered before the confirmatory data was read (G11) |

## Validation gates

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

Definitions, evaluation rules and the write-up of each failed gate are in
[docs/METHOD.md](docs/METHOD.md).

## Reproduce

```bash
make setup && make env-check
make data          # public datasets, to ~/data/liftcast (override with LIFTCAST_DATA)
make test
make p1            # Criteo fidelity, A/A calibration, real-effect power, parity
make p2            # M5 scorer parity and backtests (never reads the evaluation window)
make m5-final MODEL=LGBM_blend    # scores the evaluation window once and logs it; one model per call
make p3 p4 p5      # scorecards, sequential testing, forecast-as-covariate
make p6 p8         # uplift learners (test split scored once each), Upworthy (preregistered)
make p9            # backend benchmark, on an otherwise idle machine
make report        # rebuilds results/results.csv, every table and every plot
```

Hardware and package versions for the committed results are in [`results/env/`](results/env).
Wall times were measured on that machine with other processes running and are indicative only.

## Data

No dataset is stored in or redistributed by this repository. `make data` downloads each from its
publisher.

| Dataset | Used for | Licence |
|---|---|---|
| [Criteo Uplift v2.1](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) (Diemert et al., AdKDD 2018) | A/A calibration, power, scorecard at scale | CC BY-NC-SA 4.0 (non-commercial) |
| [M5 Forecasting - Accuracy](https://doi.org/10.1016/j.ijforecast.2021.11.013) (Makridakis et al., 2022) | Forecasting, experiment-unit panel | CC BY 4.0 (Zenodo copy) |
| Hillstrom MineThatData e-mail challenge (2008) | Scorecard, heterogeneous effects | Public release, attribution |
| [ASOS Digital Experiments Dataset](https://osf.io/64jsb/) (Liu et al., NeurIPS 2021) | Sequential-test replay | CC BY 4.0 |
| [Upworthy Research Archive](https://upworthy.natematias.com/) (Matias et al., Scientific Data 2021) | Winner's curse, empirical Bayes | CC BY 4.0 |
| [Online Retail II](https://doi.org/10.24432/C5CG6D) (Chen, UCI dataset 502, 2019) | Second experiment-unit panel (customers) | CC BY 4.0 |

Model and dataset licences are listed in full in [NOTICE](NOTICE).

## Limits

- Units are assumed independent. Experiments with interference between units (marketplaces,
  shared inventory) need cluster or switchback designs, which are not implemented.
- Results come from a handful of public datasets. Criteo's features are anonymised and its arms
  are not perfectly balanced on them; see METHOD.md section 3.
- Four gates fail: G3, G4 and G5 on the A/A calibration, and G8 on the online-retail panel,
  where most estimators over-cover and one under-covers. Each failure is measured, explained
  and left visible in [docs/METHOD.md](docs/METHOD.md) rather than tuned away.
- Not built: a bandit-versus-A/B simulation, the M5 uncertainty metric (WSPL), and any
  foundation model beyond Chronos-Bolt and Chronos-3 (small). Not yet measured: the core-scaling
  and foundation-model throughput benchmarks, which need an idle machine.
  The LightGBM Tweedie power was fixed at 1.1, not searched.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [Apache-2.0](LICENSE).
