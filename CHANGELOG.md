# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Experiment estimators from sufficient statistics: Welch, CUPED (single and multi-covariate),
  ANCOVA and Lin with HC2 errors, CUPAC, delta-method ratio metrics, sample-ratio check, power
  and sample size, Holm and Benjamini-Hochberg.
- Batched A/A and real-effect power simulation on the Criteo uplift dataset.
- YAML metric specs compiled to a single DuckDB query; HTML/JSON scorecard; `liftcast` CLI.
- Group-sequential tests (classic and alpha spending), mSPRT and asymptotic confidence
  sequences, with a peeking simulation and a replay on the ASOS experiments dataset.
- M5 forecasting: WRMSSE scorer, rolling-origin backtests, baselines, exponential smoothing,
  LightGBM, zero-shot Chronos-Bolt, split-conformal intervals, logged final evaluation.
- Forecasts as experiment covariates on M5 item-store units, including a zero-shot
  foundation-model forecast and a breakdown by how intermittent each unit's demand is.
- Uplift learners (T, X, DR, R, S, transformed outcome) on LightGBM with a known propensity,
  Qini, AUUC and IPW policy value with bucket-bootstrap and paired intervals.
- Empirical-Bayes shrinkage across many tests (normal, Student-t, scale-mixture and
  nonparametric priors), binomial thinning, and a preregistered Upworthy analysis.
- M5 forecast diagnostics: volume bias per backtest and the recursive-feedback gap.
- Multi-backend A/A benchmark (pandas, NumPy, Polars, DuckDB, Numba, GEMM, MLX, bucketed).
- Validation gates recorded in `docs/METHOD.md`; CI on Linux and macOS.
