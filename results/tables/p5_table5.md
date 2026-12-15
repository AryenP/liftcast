**Complete randomisation** (6 windows × 5,000 re-randomisations; variance reduction, bias and units are means across windows, coverage and FPR are pooled)

| Estimator | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, units | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | — | 0 | +0.0073 (6/6 windows within MC error) | 95.12% | 4.89% | 95.13% | 1,554,993 |
| CUPED, prior-28-day mean | 0.911 | 83.1% (69.7–89.0) | +0.0014 (6/6 windows within MC error) | 95.06% | 4.95% | 95.04% | 259,491 (83% fewer) |
| CUPED, 7/28/91-day means | — | 87.5% (83.1–90.2) | -0.0008 (6/6 windows within MC error) | 94.98% | 5.00% | 94.99% | 192,901 (88% fewer) |
| Seasonal-naive forecast as covariate | 0.909 | 82.6% (68.4–86.6) | -0.0000 (6/6 windows within MC error) | 94.99% | 5.00% | 94.99% | 268,889 (83% fewer) |
| CUPAC (LightGBM on pre-window features) | 0.931 | 86.7% (75.0–91.0) | +0.0018 (6/6 windows within MC error) | 95.12% | 4.89% | 95.14% | 204,981 (87% fewer) |

Gate G8 bands for 30,000 pooled runs: coverage 94.68–95.32%, FPR 4.68–5.32%. † = outside the band.

**Stratified randomisation** (6 windows × 5,000 re-randomisations; variance reduction, bias and units are means across windows, coverage and FPR are pooled)

| Estimator | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, units | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | — | 0 | -0.0040 (6/6 windows within MC error) | 95.78% | 4.21% | 95.79% | 1,445,572 |
| CUPED, prior-28-day mean | 0.911 | 82.1% (70.1–87.3) | -0.0062 (5/6 windows within MC error) | 95.03% | 4.97% | 95.02% | 258,283 (82% fewer) |
| CUPED, 7/28/91-day means | — | 86.8% (82.8–89.7) | -0.0056 (5/6 windows within MC error) | 95.08% | 4.92% | 95.08% | 190,350 (87% fewer) |
| Seasonal-naive forecast as covariate | 0.909 | 81.8% (67.9–86.2) | -0.0051 (5/6 windows within MC error) | 95.21% | 4.78% | 95.21% | 263,322 (82% fewer) |
| CUPAC (LightGBM on pre-window features) | 0.931 | 86.0% (74.9–90.6) | -0.0056 (5/6 windows within MC error) | 95.17% | 4.83% | 95.18% | 201,831 (86% fewer) |

Gate G8 bands for 30,000 pooled runs: coverage 94.68–95.32%, FPR 4.68–5.32%. † = outside the band.

