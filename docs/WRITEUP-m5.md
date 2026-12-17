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
scored on d_1942-1969. After that first round the log had seven lines, one per model. Three of
them are LightGBM: the two halves and the blend, one run each. A second round, further down,
added five.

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
saw in training. I haven't tested that, and it's the open question in this write-up. The variants
were scored on the evaluation window later, in a second round that was written down before it
happened; that's the section after next.

I also don't have a selection rule I'd have written in advance that avoids this. Taking the worst
backtest instead of the mean still picks the blend: 0.653 against 0.741 for the non-recursive
model.

## The foundation models

Zero-shot Chronos-Bolt (small) scored 1.040, worse than seasonal naive. Its default point
forecast is the median, and the median of an item that sells a few times a month is about zero.
That version's total came in 33-37% below actual sales on every backtest. Taking the mean of its
nine deciles instead brought it to 14-18% below and cut the backtest WRMSSE from 2.05 to 1.20.
Its developers say M5 wasn't in its training data (the Chronos paper lists M5 among its
zero-shot test sets), so this is a fair zero-shot test, and it still loses to last week's sales.

Chronos-3 (small), run the same way in the second round, scored 0.904. It beats Chronos-Bolt at
all 12 levels and still loses to last week's sales overall, because its totals run about 9%
below the non-recursive LightGBM's from day 2 on. At the item levels it's another model. At
item-store it scored 0.888, against 0.905 for my best LightGBM (the blend) and 0.884 for the
competition winner. A zero-shot model within 0.004 of the winner at the level where stock gets ordered, and
at 0.85 against 0.20 at the total. Giving it price, calendar and SNAP covariates made it slightly
worse on the backtests (1.072 against 1.066) and nine times slower, so that version wasn't
scored. Its card says every series used in fev-bench was removed from its training data by
matching values, and fev-bench's task list includes M5; the card never names M5 itself, so that
link is mine, and the leakage table in METHOD.md says exactly what I checked.

## Intervals

Split-conformal intervals, calibrated on the four backtests, covered 49.8%, 79.8% and 95.0% of
evaluation-window sales at nominal 50%, 80% and 95%. That's at the item-store level, which is
where an interval decides how much to stock.

## The second round

Once the variants existed I wanted to know what they'd do on the evaluation window, and the only
honest way to find out was to write the rule down first. Round 2 went into
`results/m5_selection.json` before anything was scored: the same rule, 18 candidates (the round 1
blend plus every model registered since), the pick, and a fixed list of five models to score once
each, with a plain note that the candidates were designed after I'd seen round 1's evaluation
scores. The rule picked the Poisson-feedback blend at 0.598 against 0.607, a margin inside the
window-to-window spread, from one seed, and it loses to the original on BT1 and BT4.

On the evaluation window it scored 0.632. Its recursive half went from 0.878 to 0.772 and the
days-2-28 excess from 11.8% to 9.0%, so the Poisson feedback carried over, though less than on the
backtests, where the same change took the excess from 11.5% to 6.9%. It still lost to the
non-recursive half alone. The MinT-reconciled blend scored 0.620: on the backtests, with 28 to 84
days of residuals behind its weights, reconciliation had made levels 1 to 9 worse; here it had 112
days and beat the plain blend at levels 1 to 10. I can see three explanations and haven't tested
any: more residual history (though the shrinkage weight was 0.84, about what it was on the
backtests), a weaker bottom-up base in this window (the blend's total-level score was 0.498
against 0.433 for exponential smoothing, so the aggregates it was pulled toward were the better
ones this time), or luck. NHITS, fixed in advance apart from one loss change recorded in its
config after the Tweedie fit collapsed to zero on one store, scored 2.553, worse than repeating
yesterday's sales.

Three models now beat 0.667 on the evaluation window. None of them becomes my number; the record
shows what I looked at and when.

## The caveat

What I didn't build: the M5 uncertainty metric (WSPL), a search over the Tweedie power, more
than one seed for the Poisson feedback, and a test of why MinT's evaluation result differs from
its backtests.

The M5 results and the winning code have been public since 2020, and I built this knowing them.
A score here says how this implementation does on a known window. It says nothing about where it
would have ranked.

> **If you only read this**
> - Chosen on four backtests and scored once: WRMSSE 0.667 on the M5 evaluation window (winner 0.520, exponential smoothing 0.677).
> - The blend's recursive half scored 0.878 (it agrees with the other half on day 1, then runs 7-14% high once it reads its own forecasts) and its non-recursive half 0.603. The reported number stays 0.667, because picking 0.603 now would be choosing on the evaluation window.
> - A second round, recorded before it was scored, added five runs: Poisson feedback took the recursive half to 0.772 and its blend to 0.632, the MinT-reconciled blend scored 0.620, zero-shot Chronos-3 0.904 and NHITS 2.553. None replaces 0.667.
> - My WRMSSE matches the reference scorer on the winning submission, 0.520438 both.
> - Conformal intervals covered 49.8%, 79.8% and 95.0% at nominal 50/80/95, item-store level.
