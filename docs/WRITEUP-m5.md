# M5: the model I picked scored 0.667, and its better half scored 0.603

My selected forecaster scored a WRMSSE of 0.667 on the M5 evaluation window. That beats
exponential smoothing (0.677) by a hair and is nowhere near the competition winner's 0.520. One
of its two halves, scored on its own, got 0.603.

## The setup

M5 is 30,490 Walmart item-store series, summed into 42,840 series over 12 levels and scored by
WRMSSE. Before trusting any score I checked my scorer against the reference one on the winning
submission. Both give 0.520438.

The rule: four 28-day backtests ending at d_1941, lowest mean WRMSSE wins, ties broken by BT4.
Then score the evaluation window once per model, through one script that logs every run. The rule
and the choice went into a commit (`d1539f3`) with the backtest scores before any of my models was
scored on d_1942-1969. The log has seven lines, one per model. Three of them are LightGBM: the two
halves and the blend, one run each.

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
| Chronos3_small | 2 | zero-shot foundation model (Chronos-3 small), mean of its deciles | 1.0663 | 1.0938 | n/a | 1471 s (4 backtests) | 2.8 GiB |
| Chronos3_small_cov | 2 | zero-shot foundation model (Chronos-3 small), mean of its deciles, with price, calendar and SNAP covariates | 1.0716 | 1.0781 | n/a | 12797 s (4 backtests) | 4.2 GiB |
| LGBM_rec_round | 2 | recursive LightGBM; each day's forecast is rounded to a whole number before it is fed back as a lag | 0.6381 | 0.6092 | n/a | 546 s (4 backtests) | 10.5 GiB |
| LGBM_rec_zero_lt_half | 2 | recursive LightGBM; fed-back forecasts below 0.5 are set to zero, the rest are fed back as they are | 0.6448 | 0.6388 | n/a | 467 s (4 backtests) | 12.7 GiB |
| LGBM_rec_no_nonzero_feat | 2 | recursive LightGBM without the count of non-zero days in the last 28 as a feature | 0.7426 | 0.5289 | n/a | 454 s (4 backtests) | 12.6 GiB |
| LGBM_rec_sample | 2 | recursive LightGBM; the value fed back as a lag is a Poisson draw with the forecast as its mean | 0.6325 | 0.5439 | n/a | 455 s (4 backtests) | 12.8 GiB |
| LGBM_blend_round | 2 | equal average of LGBM_rec_round and LGBM_nonrec | 0.6077 | 0.6104 | n/a | 2 s (4 backtests) | 5.3 GiB |
| LGBM_blend_zero_lt_half | 2 | equal average of LGBM_rec_zero_lt_half and LGBM_nonrec | 0.6136 | 0.6251 | n/a | 2 s (4 backtests) | 5.3 GiB |
| LGBM_blend_no_nonzero_feat | 2 | equal average of LGBM_rec_no_nonzero_feat and LGBM_nonrec | 0.6048 | 0.5186 | n/a | 2 s (4 backtests) | 5.3 GiB |
| **LGBM_blend_sample** | 2 | equal average of LGBM_rec_sample and LGBM_nonrec | 0.5984 | 0.5756 | n/a | 2 s (4 backtests) | 5.3 GiB |
| NHITS | 2 | NHITS global neural model with price, calendar and SNAP covariates | 2.3048 | 1.2568 | n/a | 851 s (4 backtests) | 7.6 GiB |
| LGBM_nonrec_WLSs | 2 | LGBM_nonrec item-store forecasts and AutoETS aggregate forecasts, reconciled by WLS with structural weights | 0.7277 | 0.7433 | n/a | 38 s (4 backtests) | 5.3 GiB |
| LGBM_nonrec_WLSv | 2 | LGBM_nonrec item-store forecasts and AutoETS aggregate forecasts, reconciled by WLS with residual-variance weights from earlier backtest windows (structural on BT1) | 0.6869 | 0.6831 | n/a | 36 s (4 backtests) | 6.2 GiB |
| LGBM_nonrec_MinT | 2 | LGBM_nonrec item-store forecasts and AutoETS aggregate forecasts, reconciled by MinT-shrink with residuals from earlier backtest windows (structural on BT1) | 1.2480 | 0.6647 | n/a | 38 s (4 backtests) | 5.4 GiB |
| LGBM_blend_WLSs | 2 | LGBM_blend item-store forecasts and AutoETS aggregate forecasts, reconciled by WLS with structural weights | 0.7181 | 0.7328 | n/a | 33 s (4 backtests) | 4.9 GiB |
| LGBM_blend_WLSv | 2 | LGBM_blend item-store forecasts and AutoETS aggregate forecasts, reconciled by WLS with residual-variance weights from earlier backtest windows (structural on BT1) | 0.6640 | 0.6428 | n/a | 34 s (4 backtests) | 5.3 GiB |
| LGBM_blend_MinT | 2 | LGBM_blend item-store forecasts and AutoETS aggregate forecasts, reconciled by MinT-shrink with residuals from earlier backtest windows (structural on BT1) | 0.8711 | 0.6257 | n/a | 37 s (4 backtests) | 4.4 GiB |
| M5 winner (YJ_STU) | n/a | published score, reproduced by gate G2; not our model | n/a | n/a | 0.520 | n/a | n/a |

Peak RAM is the peak resident set size of the scoring process (it includes the data and
the WRMSSE scorer; statsforecast worker processes are not counted). Wall time is the
model call only, on a shared machine.
<!-- END m5_table3 -->

The blend of the two LightGBM models won the backtests at 0.607. On BT4 alone, which is the
official validation window, the best thing I ran was the recursive model at 0.522. If I'd picked
on that one window, I'd have shipped it.

## What the evaluation window said

The recursive model fell apart. It scored 0.878, worse than "same weekday last week", and it
dragged the blend down to 0.667. The non-recursive model alone scored 0.603.

I'm reporting 0.667 as my number. Picking 0.603 now would mean choosing a model on the
evaluation window, which is the one thing this setup exists to prevent.

## Why the recursive model broke

The per-level scores show where. At the three item levels every model in the table lands
between 0.90 and 1.05, and the winner is only a few hundredths better. Most of the gap is at the
aggregate levels. At the total level the non-recursive model scores 0.330 and the recursive one
0.879. Its errors don't cancel when you add series up, because they point the same way.

![WRMSSE by level](../results/plots/m5_per_level_wrmsse.png)

<!-- BEGIN m5_recursive_gap -->
**Recursive over non-recursive LightGBM, ratio of total forecasts.** Day 1 is forecast from real sales only; from day 2 the recursive model reads its own forecasts.

| Window | Day 1 | Days 2-28 |
|---|---:|---:|
| BT1 | 1.028 | 1.128 |
| BT2 | 0.998 | 1.143 |
| BT3 | 1.016 | 1.117 |
| BT4 | 1.000 | 1.073 |
| eval | 1.050 | 1.118 |
<!-- END m5_recursive_gap -->

On day 1 both models forecast from real sales, and their totals differ by 5% or less in every
window. From day 2 the recursive model reads its own forecasts as if they were sales, and it
runs 7-14% higher for the rest of the horizon. The gap opens the day the feedback starts.

<!-- BEGIN m5_volume -->
**Forecast volume relative to actual sales** (total forecast over all item-stores and 28 days, divided by total actual sales; 1.000 is unbiased in total).

| Model | BT1 | BT2 | BT3 | BT4 |
|---|---:|---:|---:|---:|
| Naive | 1.211 | 1.212 | 1.097 | 1.132 |
| SeasonalNaive | 0.906 | 0.940 | 0.971 | 0.926 |
| ES_bu | 0.937 | 0.972 | 1.012 | 0.954 |
| Chronos_bolt_small_median | 0.634 | 0.649 | 0.673 | 0.653 |
| Chronos_bolt_small | 0.821 | 0.839 | 0.864 | 0.837 |
| LGBM_nonrec | 0.933 | 0.967 | 0.996 | 0.944 |
| LGBM_rec | 1.049 | 1.101 | 1.110 | 1.010 |
| LGBM_blend | 0.991 | 1.034 | 1.053 | 0.977 |
<!-- END m5_volume -->

On the backtests that bias was almost useful. The non-recursive model under-forecasts in all
four windows, by 0.4% to 6.7%, and the recursive one over-forecasts in all four. Average them
and the errors partly cancel. That's my reading of why the blend won the backtests. On the evaluation window the
non-recursive model already scored 0.330 at the total level, and the recursive model's extra 12%
pushed the blend to 0.498 there.

My first guess at the cause was that a fed-back forecast is a mean, so it's never exactly zero,
and for an item that sells on a third of days the "days with a sale in the last 28" feature
starts describing an item that sells every day. I tested that on the backtests only. Removing
the feature changed nothing: days 2-28 still came in 12% above the non-recursive total, and the
WRMSSE went from 0.727 to 0.743. Changing what gets fed back did. With the same fitted model, so
day 1 is bit-identical, rounding the fed-back forecast to a whole number cut the days-2-28 excess
from 11.5% to 4.8%, and feeding back a Poisson draw with the forecast as its mean cut it to 6.9%
and gave the best backtest mean of any single LightGBM model, 0.633 against 0.641 for the
non-recursive one. The dormant items behave as I guessed: items with no sale in the prior 28
days run at 1.52 times actual under mean feedback and 0.64 under Poisson feedback. But those
items carry 2% of sales. Items that sell on 21 or more of the 28 days carry 61%, sit 9% above the
non-recursive total under every feedback except Poisson, and rounding does nothing to them
because their fed-back means are above 0.5. So the zeros are the visible corner of something
larger. Poisson feedback, which puts Poisson-level noise back into the lags, removes about 40%
of the gap and barely moves the everyday sellers (1.090 to 1.075). My guess for the rest is that
sales are noisier than Poisson, so even the sampled path looks smoother than anything the model
saw in training. I haven't tested that, and it's the open question in this write-up. None of the
variants has been scored on the evaluation window. That would be a second look, and the selection record
in `results/m5_selection.json` is where any second look gets written down before it happens.

I also don't have a selection rule I'd have written in advance that avoids this. Taking the worst
backtest instead of the mean still picks the blend: 0.653 against 0.741 for the non-recursive
model.

## The foundation model

Zero-shot Chronos-Bolt (small) scored 1.040, worse than seasonal naive. Its default point
forecast is the median, and the median of an item that sells a few times a month is about zero.
That version's total came in 33-37% below actual sales on every backtest. Taking the mean of its
nine deciles instead brought it to 14-18% below and cut the backtest WRMSSE from 2.05 to 1.20.
Its developers say M5 wasn't in its training data (the Chronos paper lists M5 among its
zero-shot test sets), so this is a fair zero-shot test, and it still loses to last week's sales.

## Intervals

Split-conformal intervals, calibrated on the four backtests, covered 49.8%, 79.8% and 95.0% of
evaluation-window sales at nominal 50%, 80% and 95%. That's at the item-store level, which is
where an interval decides how much to stock.

## The caveat

What I didn't build: hierarchical reconciliation, a neural model, the M5 uncertainty metric
(WSPL), and a run of the newer Chronos-3 in place of Chronos-Bolt. The Tweedie power was never
searched either.

The M5 results and the winning code have been public since 2020, and I built this knowing them.
A score here says how this implementation does on a known window. It says nothing about where it
would have ranked.

> **If you only read this**
> - Chosen on four backtests and scored once: WRMSSE 0.667 on the M5 evaluation window (winner 0.520, exponential smoothing 0.677).
> - The blend's recursive half scored 0.878 and its non-recursive half 0.603. The reported number stays 0.667, because picking 0.603 now would be choosing on the evaluation window.
> - The recursive model agrees with the other on day 1 and runs 7-14% high once it reads its own forecasts.
> - My WRMSSE matches the reference scorer on the winning submission, 0.520438 both.
> - Conformal intervals covered 49.8%, 79.8% and 95.0% at nominal 50/80/95, item-store level.
