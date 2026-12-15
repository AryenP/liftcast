# Model card: LightGBM demand forecaster (`LGBM_nonrec`)

## What it is

A single gradient-boosted tree model (LightGBM, Tweedie objective) that forecasts daily unit
sales for each of 30,490 item-store series 1 to 28 days ahead. Forecasts for the 12,350
aggregate series (store, department, category, state, total and their crossings) are sums of
the item-store forecasts.

| | |
|---|---|
| Inputs | Sales lags of 28 to 56 days and rolling means ending 28 days back; price and price changes; calendar (weekday, month, events, SNAP days); item, department, category, store and state identifiers; item age |
| Strategy | Non-recursive: every feature is known at the forecast origin, so one model predicts all 28 days without feeding forecasts back in |
| Training rows | The most recent 365 days before the origin, from each item's first sale |
| Training | 300 rounds, learning rate 0.1, 127 leaves, fixed in advance (no early stopping, so no validation data is consumed) |
| Code | `liftcast/fc/lgbm.py`; configuration `LGBM_NONRECURSIVE` in `liftcast/fc/registry.py` |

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

<!-- BEGIN m5_table3 -->
<!-- END m5_table3 -->

<!-- BEGIN m5_per_level -->
<!-- END m5_per_level -->

Prediction intervals are split-conformal: residual quantiles from the backtests, binned by the
size of the point forecast. Their coverage is measured on the evaluation window, not assumed
(gate G10 in [METHOD.md](METHOD.md)).

## Known failure modes

- **New items.** Lag features are missing until an item has 28 days of history. The model then
  leans on price, category and store, and the forecast is close to a category average.
- **Intermittent demand.** For items that sell a few units a month, a point forecast is a
  fraction of a unit per day. It is useful summed over a store or a month and of little use for
  one item on one day.
- **Holidays and events.** Each named event occurs about once a year, so it appears only a handful of times in the history. Effects
  of rare events are learned from very few examples.
- **Distribution shift.** The model has seen 2011 to 2016 only. A change in assortment, pricing
  policy or store traffic that is not in the features will not be anticipated. Backtest scores
  vary by window (see the table), which is the best available indication of how much.
- **Aggregates are bottom-up.** Top-level forecasts inherit any shared bias in the item-level
  forecasts; no reconciliation is applied.

## Caveat on the score

The M5 results, winning code and leaderboard are public. This model was built with that
knowledge. Its score is a measure of this implementation on a fixed, well-known window, and it
is not comparable to a result in the live competition.
