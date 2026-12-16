| Covariate | ρ², low spend | ρ², mid spend | ρ², high spend | ρ², new customers |
|---|---:|---:|---:|---:|
| CUPED, prior-8-week mean | 0.4% | 0.6% | 44.2% | 19.1% |
| Same 8 weeks last year as covariate | 0.9% | 6.4% | 47.1% | — |
| CUPAC (LightGBM on pre-window features) | 0.7% | 1.5% | 49.3% | 22.6% |
| Forecast as covariate (AutoETS per customer) | 0.6% | 0.5% | 45.5% | 5.3% |
| Forecast as covariate (Chronos, zero-shot) | 0.2% | 0.2% | 33.7% | 6.8% |
| Prior 4-week mean | 0.4% | 0.4% | 26.8% | 9.8% |
| Prior 26-week mean | 1.1% | 2.2% | 60.1% | 19.1% |

Units are split into thirds by their revenue in the 26 weeks before each window; "new customers" are units whose first observed purchase falls in the 8 weeks before the window (mean 318 per window; purchases before 2009-12-01 are not in the data, so early windows count some returning customers as new). ρ² is the variance reduction a single covariate can deliver inside that group (mean over the windows in which the covariate exists; — = constant in the group).
