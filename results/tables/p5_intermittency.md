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
