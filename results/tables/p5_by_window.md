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
