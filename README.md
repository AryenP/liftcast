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

42,840 Walmart series over 12 aggregation levels, scored by WRMSSE. Models are chosen on four
rolling backtests; the evaluation window is scored once per model and every run is logged in
[`results/m5_final_log.csv`](results/m5_final_log.csv).

<!-- BEGIN m5_table3 -->
_not yet measured_
<!-- END m5_table3 -->

The M5 leaderboard and the winning methods have been public since 2020. A score here was
obtained with that knowledge and is not comparable to a result in the live competition. See
[docs/WRITEUP-m5.md](docs/WRITEUP-m5.md) and the [model card](docs/MODEL_CARD.md).

### 3. A forecast is a strong experiment covariate

Treat 30,490 item-store series as experiment units, inject a known effect into 28-day windows,
and compare covariates for variance reduction. Coverage and false-positive rate are measured for
every estimator, so the reduction is not bought with a broken interval.

<!-- BEGIN p5_headline -->
**Complete randomisation** (6 windows × 5,000 re-randomisations; variance reduction, bias and units are means across windows, coverage and FPR are pooled)

| Estimator | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, units | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | — | 0 | +0.0073 (6/6 windows within MC error) | 95.12% | 4.89% | 95.13% | 1,554,993 |
| CUPED, prior-28-day mean | 0.911 | 83.1% (69.7–89.0) | +0.0014 (6/6 windows within MC error) | 95.06% | 4.95% | 95.04% | 259,491 (83% fewer) |
| CUPED, 7/28/91-day means | — | 87.5% (83.1–90.2) | -0.0008 (6/6 windows within MC error) | 94.98% | 5.00% | 94.99% | 192,901 (88% fewer) |
| Seasonal-naive forecast as covariate | 0.909 | 82.6% (68.4–86.6) | -0.0000 (6/6 windows within MC error) | 94.99% | 5.00% | 94.99% | 268,889 (83% fewer) |
| CUPAC (LightGBM on pre-window features) | 0.931 | 86.7% (75.0–91.0) | +0.0018 (6/6 windows within MC error) | 95.12% | 4.89% | 95.14% | 204,981 (87% fewer) |

Gate G8 bands for 30,000 pooled runs: coverage 94.68–95.32%, FPR 4.68–5.32%. † = outside the band.
<!-- END p5_headline -->

Full table and limits: [docs/WRITEUP-bridge.md](docs/WRITEUP-bridge.md).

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

## Validation gates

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

Definitions, evaluation rules and the write-up of each failed gate are in
[docs/METHOD.md](docs/METHOD.md).

## Reproduce

```bash
make setup && make env-check
make data          # public datasets, to ~/data/liftcast (override with LIFTCAST_DATA)
make test
make p1            # Criteo fidelity, A/A calibration, real-effect power, parity
make p2            # M5 scorer parity and backtests (never reads the evaluation window)
make m5-final MODEL=LGBM_nonrec   # scores the evaluation window once and logs it
make p3 p4 p5      # scorecards, sequential testing, forecast-as-covariate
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

Model and dataset licences are listed in full in [NOTICE](NOTICE).

## Limits

- Units are assumed independent. Experiments with interference between units (marketplaces,
  shared inventory) need cluster or switchback designs, which are not implemented.
- Results come from a handful of public datasets. Criteo's features are anonymised and its arms
  are not perfectly balanced on them; see METHOD.md section 3.
- Uplift modelling at scale and the Upworthy empirical-Bayes study are not finished; their
  gates are marked "not run" above.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [Apache-2.0](LICENSE).
