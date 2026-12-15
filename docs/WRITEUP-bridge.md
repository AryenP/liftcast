# A forecaster that loses to last week's sales made the best experiment covariate

Both model forecasts I tried beat last month's sales as a CUPED covariate, and the better one
comes from a model that loses to "same weekday last week" at actual forecasting.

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
neighbours. I also planned a second panel of online-retail customers, where new customers would
have no history at all, and didn't build it.

> **If you only read this**
> - On 30,490 Walmart item-stores, a zero-shot Chronos forecast removed 87.7% of the variance as a CUPED covariate, against 83.1% for the prior 28-day mean.
> - A 1% lift needs 189,646 units with the forecast covariate and 259,491 with the standard one, 27% fewer.
> - Most of the gain is in the two windows around Christmas, where last month's sales are a poor guide.
> - Chronos loses to seasonal naive as a forecaster (WRMSSE 1.040 against 0.847) and still made the best single covariate, because CUPED absorbs bias and scale.
> - Regressing on three past means does almost as well (87.5%), so use a forecast if you have one; don't build one for this.
