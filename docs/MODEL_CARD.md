# Model card: LightGBM demand forecaster (`LGBM_blend`)

## What it is

The equal-weight average of two gradient-boosted tree models (LightGBM, Tweedie objective with
variance power 1.1) that forecast daily unit sales for each of 30,490 item-store series 1 to 28
days ahead. Forecasts for the 12,350 aggregate series (store, department, category, state,
total and their crossings) are sums of the item-store forecasts. The blend was chosen over each
component, exponential smoothing, a zero-shot foundation model and two naive baselines on the
mean WRMSSE of four backtests.

| | Non-recursive component (`LGBM_nonrec`) | Recursive component (`LGBM_rec`) |
|---|---|---|
| Sales features | Lags of 28, 35, 42, 49 and 56 days; rolling means over 7 to 182 days ending 28 days back | Lags of 1-7, 14, 21 and 28 days; rolling means over 7 to 182 days ending the day before |
| Strategy | Every feature is known at the forecast origin, so one model predicts all 28 days at once | Predicts one day, feeds that forecast back as the next day's lag-1, and repeats 28 times |
| Other features (both) | Price and price changes; calendar (weekday, month, events, SNAP days); item, department, category, store and state identifiers; days since the item's first sale | |
| Training rows (both) | The 365 days before the origin, dropping days before each item's first sale (pre-launch zeros are not demand) | |
| Training (both) | 300 rounds, learning rate 0.1, 127 leaves, at least 200 rows per leaf, fixed in advance with no early stopping | |
| Code | `liftcast/fc/lgbm.py`; configurations in `liftcast/fc/registry.py` | |

## Intended use

Short-horizon (four-week) demand planning at item-store level and above, where history of at
least a few months exists, prices and the event calendar are known in advance, and the forecast
is refreshed at least monthly.

Not intended for: new items with no sales history; horizons beyond 28 days; decisions about a
single item on a single day (see the interval coverage below); any setting where future prices
are not known at forecast time.

## Data

M5 Forecasting - Accuracy (Walmart, 2011-01-29 to 2016-06-19; 3,049 items in 10 stores across
three US states). Demand is intermittent: most item-store days have zero sales.

## How it was evaluated

- Metric: WRMSSE, the M5 competition metric, over all 42,840 series at 12 levels. Our scorer
  reproduces the published score of the winning submission (gate G2).
- Model and feature choices were made on four rolling 28-day backtests (`d_1830` to `d_1941`).
- The evaluation window (`d_1942` to `d_1969`) was scored through `scripts/m5_final.py`, which
  retrains on all history and appends a line to `results/m5_final_log.csv` on every run.
- The choice of the blend was committed (`d1539f3`) before the evaluation window was scored.
  Each model was then scored there once. The blend scored 0.667 and its non-recursive component
  alone 0.603. This card still describes the blend, because switching to the component would be
  a choice made on the evaluation window.
- A second selection round (`results/m5_selection.json`, committed in `7cacec5`) was run after
  those scores were known, over every model registered since. Its pick, the blend whose
  recursive half feeds back Poisson draws (`LGBM_blend_sample`), scored 0.632; the other four
  models on its fixed evaluation list scored 0.772 (that recursive half), 0.620 (the
  MinT-reconciled blend), 0.904 (zero-shot Chronos-3) and 2.553 (NHITS). None of them replaces
  the model this card describes; the second round is reported next to the first in Table 3.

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

Prediction intervals are split-conformal: residual quantiles from the backtests, binned by the
size of the point forecast. Their coverage is measured on the evaluation window, not assumed: at
item-store level, 49.8%, 79.8% and 95.0% of daily sales fell inside the nominal 50%, 80% and 95%
intervals (gate G10 in [METHOD.md](METHOD.md)). Every evaluated model's measured coverage sits
within 0.5 points of nominal, except the two naive baselines, which over-cover by 30 points at
the 50% level because their residual quantiles are calibrated on far wider errors.

![Measured interval coverage against nominal, evaluation window](../results/plots/m5_coverage_vs_nominal.png)

What the bands look like on single series (BT4, bands calibrated on BT1-BT3 only):

![Fan charts for a steady, an intermittent and a newly launched series](../results/plots/m5_fan_charts.png)

The intermittent panel shows a limit of binned conformal intervals on sparse demand. The
point forecast is 0.15 to 0.23 units a day, but more than three quarters of the calibration
actuals in that forecast bin are zero, so the central 50% band collapses onto zero and the point
forecast sits above it on all 28 days. The 95% band still covers (25 of 28 days here); the 50%
band is honest about the median but useless as a range. Coverage is measured over all series,
and these per-series hit counts are illustrations, not calibration evidence.

## Known failure modes

- **Recursive feedback.** The recursive component feeds its own forecasts back as lags. Its total
  differs from the non-recursive component's by 5% or less on the first day and runs 7-14%
  higher on days 2-28, in every backtest and on the evaluation window. On the evaluation window
  that took the component to 0.878 WRMSSE and the blend to 0.667. On the backtests, feeding back
  a Poisson draw instead of the mean (same fitted model) cuts the days-2-28 excess from 11.5% to
  6.9%, and removing the non-zero-day count feature changes nothing, so the gap is not that
  feature; about 60% of it is unexplained. On the evaluation window, scored once in round 2,
  Poisson feedback took the recursive component from 0.878 to 0.772 and its days-2-28 excess
  over the non-recursive component from 11.8% to 9.0%; the blend built on it scored 0.632. The
  model this card describes uses mean feedback. See [WRITEUP-m5.md](WRITEUP-m5.md).
- **New items.** Lag features need up to 56 days of sales history and are missing before that.
  Forecasts for new items were not evaluated separately.
- **Intermittent demand.** For items that sell a few units a month, a point forecast is a
  fraction of a unit per day. It is useful summed over a store or a month and of little use for
  one item on one day.
- **Holidays and events.** Each named event occurs about once a year, so it appears only a
  handful of times in the history, and its effect is learned from very few examples.
- **Distribution shift.** The model has seen 2011 to 2016 only. A change in assortment, pricing
  policy or store traffic that is not in the features will not be anticipated. Backtest scores
  vary by window (see the table), which is the best available indication of how much.
- **Aggregates are bottom-up.** Top-level forecasts inherit any shared bias in the item-level
  forecasts. Reconciling them against AutoETS forecasts of the aggregates was tested on the
  backtests and made levels 1-9 worse in every window, because those aggregate forecasts are
  less accurate than the bottom-up sums ([METHOD.md](METHOD.md) section 7). On the evaluation
  window, scored once in round 2 with 112 days of residuals behind the MinT weights, the
  reconciled blend scored 0.620 against the blend's 0.667, better at levels 1-10 and worse at
  11-12. One window cannot say whether that is the longer residual history, a weaker bottom-up
  base in that window (the blend's total-level score was 0.498 against 0.433 for AutoETS) or
  chance, so the model stays bottom-up, which was the backtest choice.

## Caveat on the score

The M5 results, winning code and leaderboard are public. This model was built with that
knowledge. Its score is a measure of this implementation on a fixed, well-known window, and it
is not comparable to a result in the live competition.
