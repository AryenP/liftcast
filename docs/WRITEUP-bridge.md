# A forecaster that loses to last week's sales made the best experiment covariate

On Walmart item-stores, both model forecasts I tried beat last month's sales as a CUPED
covariate, and the better one comes from a model that loses to "same weekday last week" at
actual forecasting. On a panel of online-retail customers, both lost to the plain pre-period
means.

## The idea

CUPED cuts the variance of an A/B estimate by adjusting for something measured before the test.
The usual choice is the unit's own pre-period outcome, but a forecast of the test window should
predict the outcome better, and the better the prediction, the narrower the interval. It can't
bias the estimate: anything fixed before randomisation is independent of the assignment, so a
bad forecast only costs you precision.

## What I did

The units are 30,490 Walmart item-store series from M5, and the outcome is units sold in a
28-day window. I used six windows, all ending before d_1914, so the M5 validation and evaluation
windows are never touched. In each window I re-randomised the units 5,000 times, added a known
lift to the treated arm, and checked every estimator's bias, coverage and false-positive rate
against that known answer.

The covariates, all built from days before the window:

- the prior 28-day mean (standard CUPED), and a regression on 7, 28 and 91-day means;
- seasonal naive, the last 7 days repeated;
- CUPAC, a LightGBM fit to the window total;
- my M5 LightGBM forecast and zero-shot Chronos-Bolt, which sees 512 days of sales and nothing
  else, each summed over the window.

Both forecasts were written more than an hour before anything was scored on the M5 evaluation
window.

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

## What it showed

The prior 28-day mean removes 83.1% of the variance, the LightGBM forecast 86.2% and Chronos
87.7%. Under complete randomisation, pooled coverage stays between 94.96% and 95.24% and the
false-positive rate between 4.76% and 5.03%, inside the Monte Carlo band. The bias's 95% Monte
Carlo interval covers zero in 46 of 48 estimator-window cells, about what chance gives. Under
stratified assignment the plain difference in means is conservative (4.21% false positives)
because it ignores the strata, and every adjusted estimator stays inside the band. To detect a
1% lift with 80% power you'd need 259,491 units with the prior 28-day mean and 189,646 with the
Chronos forecast, 27% fewer.

One check came free. Seasonal naive summed over 28 days is four times last week's sales, so its
correlation with the outcome should match the 7-day mean's. It does, to 14 decimal places in
every window.

## Where the gain comes from

Mostly from two windows around Christmas 2015. When the test or the month before it holds the
holidays (December 7 to January 3, and January 4 to 31), last month's sales are a poor guide:
the 28-day mean removes 75.8% and 69.7%. The forecasts hold at 82-88%, and so does the
7/28/91-day regression (83.5% and 83.1%). Neither it nor Chronos knows the calendar. Both look
back further than a month, and that's my best explanation. CUPAC does too, though, and it drops
to 75.0% in January, so it isn't the whole story. In the other four windows the 28-day mean removes
88-89% and the forecasts land between 83% and 91%, sometimes below it.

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

<!-- BEGIN p5_intermittency -->
| Covariate | ρ², steady sellers | ρ², mixed | ρ², intermittent sellers |
|---|---:|---:|---:|
| CUPED, prior-28-day mean | 82.9% | 63.1% | 39.7% |
| Seasonal-naive forecast as covariate | 82.5% | 54.6% | 46.8% |
| CUPAC (LightGBM on pre-window features) | 86.5% | 66.4% | 56.6% |
| Forecast as covariate (M5 LightGBM forecaster) | 86.5% | 63.3% | 47.7% |
| Forecast as covariate (Chronos, zero-shot) | 88.3% | 61.8% | 49.8% |
| Prior 7-day mean | 82.5% | 54.6% | 46.8% |
| Prior 91-day mean | 82.6% | 43.9% | 24.6% |

Units are split into thirds by the share of zero-sale days in the 91 days before each window; ρ² is the variance reduction a single covariate can deliver inside that third (mean of 6 windows).
<!-- END p5_intermittency -->

The forecast helps least where ρ is lowest. On steady sellers every covariate explains 82-88% of
the variance. On the third of units with no sales on at least 77-79% of the prior 91 days, the
28-day mean explains 40% and the forecasts 48-50%. That third sells only 6-9% of all units.

## Why a bad forecaster can be a good covariate

Chronos scored a WRMSSE of 1.040 on the M5 evaluation window, against 0.847 for seasonal naive,
and its total came in 14-18% below actual sales on every backtest. It still had the highest
correlation with the outcome of any single covariate, 0.936. CUPED regresses the outcome on the
covariate, so a forecast that's 16% low everywhere is exactly as useful as one that's right.
WRMSSE punishes that bias. CUPED absorbs it in θ.

## The second panel, where the forecast loses

I ran the same experiment on 5,878 customers of a UK online retailer (the UCI Online Retail II
invoices), with revenue over 8 weeks as the outcome, in nine windows between June 2010 and
October 2011 of about 3,000 customers each. This panel is nothing like M5. The median customer
buys nothing in the window, the top 1% of customers carry a third of the revenue, and skewness
runs from 13 to 31.

Here the forecasts lose. A per-customer AutoETS forecast removes 45.1% of the variance and
zero-shot Chronos 33.1%, against 45.5% for the plain prior-8-week mean and 63.5% for a
regression on the 4, 8 and 26-week means. CUPAC gets 50.4%. The best covariate on this panel is
the cheapest one.

<!-- BEGIN p5b_headline -->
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
<!-- END p5b_headline -->

The weak windows show why. In the two where the forecasts did worst, the largest single forecast
belonged to a customer whose only history was one large first order in the week before the
window. Both forecasters extrapolate one week into eight weeks of the same, and the customer
bought nothing. Drop that one customer and the ETS forecast's correlation with the outcome goes
from 0.53 to 0.69 in the window starting 22 November 2010 and from 0.30 to 0.68 in the one
starting 17 January 2011, while the 8-week mean's barely moves (0.72 to 0.72, 0.72 to 0.75),
because it divides that order by eight. In the other seven windows ETS's top customer is a
regular, and dropping them changes little or lowers the correlation
(`results/tables/p5b_coldstart.md`). Chronos has two more windows of the same shape that the
table's flag misses: in the one starting 4 July 2011 its largest forecast went to a customer
with one order, four weeks before the window, exactly where my cold-start cutoff of under four
weeks stops, and dropping that one customer takes its correlation from 0.41 to 0.78. Among
customers whose first purchase fell in the 8 weeks before the window, the mean explains 19% of
the outcome variance and the forecasts 5 to 7%.

The intervals behaved differently too. Pooled over 45,000 runs, the difference in means, CUPED
and both forecast covariates covered 95.4 to 95.6% of the time, above the 99% band's 95.26%, and
the Lin estimator covered 93.9% with a 6.1% false-positive rate. On M5 every one of these stayed
inside the band. So gate G8 fails here for seven of eight estimators, six of them on the safe
side. My reading, which the tables don't test, is that with 3,000 units and this much skew a
single large buyer moves the estimate and its standard error together.

## Running it for real

The forecast has to be frozen at the start of the experiment and logged per unit, because a
forecast refreshed mid-test could absorb some of the treatment effect. That makes the
forecasting model a dependency of the experiment platform: if it drifts or breaks, every
experiment's power changes with it, so someone has to monitor ρ, not just forecast accuracy.

## What I'm not sure of

The boring option almost ties. The 7/28/91-day regression removes 87.5% and needs 192,901
units, within 2% of Chronos, with no model at all. If your team already adjusts for a few
pre-period windows, a forecast adds little. I wouldn't build one just for this.

I don't know why the LightGBM forecast falls below the 28-day mean in February and March 2016
(85.1% and 82.7%, against 88.2% and 88.1%). Its forecasts for the last three windows are its M5
backtest forecasts, dates I'd already looked at, but that didn't flatter it: it removes 86.2% on
average in both halves.

The effects are injected multiplicatively into historical windows, which a real treatment
isn't, and nothing models interference, like a promoted item stealing sales from its shelf
neighbours. On the retail panel I switched the ETS specification once after seeing that the
trend-searching version gave negative forecasts to a fifth of the customers, and I looked at the
outcome while deciding; the estimates stay unbiased, but the ETS row's 45.1% is the second
specification I tried. I don't know whether a forecaster that treated first-time buyers
differently would catch the 26-week mean there.

> **If you only read this**
> - On 30,490 Walmart item-stores, a zero-shot Chronos forecast removed 87.7% of the variance as a CUPED covariate against 83.1% for the prior 28-day mean, so a 1% lift needs 189,646 units instead of 259,491.
> - Most of the gain is in the two windows around Christmas, where last month's sales are a poor guide.
> - Chronos loses to seasonal naive as a forecaster (WRMSSE 1.040 against 0.847) and still made the best single covariate, because CUPED absorbs bias and scale.
> - Regressing on three past means does almost as well (87.5%), so use a forecast if you have one; don't build one for this.
> - On 5,878 online-retail customers with heavy-tailed revenue the forecasts lost: 45.1% (ETS) and 33.1% (Chronos) against 63.5% for the three-mean regression, and most intervals over-covered.
