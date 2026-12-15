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

**Stratified randomisation** (6 windows × 5,000 re-randomisations; variance reduction, bias and units are means across windows, coverage and FPR are pooled)

| Estimator | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, units | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | — | 0 | -0.0040 (6/6 windows within MC error) | 95.78% | 4.21% | 95.79% | 1,445,572 |
| CUPED, prior-28-day mean | 0.911 | 82.1% (70.1–87.3) | -0.0062 (5/6 windows within MC error) | 95.03% | 4.97% | 95.02% | 258,283 (82% fewer) |
| CUPED, 7/28/91-day means | — | 86.8% (82.8–89.7) | -0.0056 (5/6 windows within MC error) | 95.08% | 4.92% | 95.06% | 190,350 (87% fewer) |
| Seasonal-naive forecast as covariate | 0.909 | 81.8% (67.9–86.2) | -0.0051 (5/6 windows within MC error) | 95.21% | 4.78% | 95.20% | 263,322 (82% fewer) |
| CUPAC (LightGBM on pre-window features) | 0.931 | 86.0% (75.0–90.5) | -0.0053 (5/6 windows within MC error) | 95.16% | 4.84% | 95.17% | 201,960 (86% fewer) |
| Forecast as covariate (M5 LightGBM forecaster) | 0.929 | 85.2% (81.1–89.6) | -0.0054 (5/6 windows within MC error) | 95.07% | 4.93% | 95.08% | 213,654 (85% fewer) |
| Forecast as covariate (Chronos, zero-shot) | 0.936 | 87.0% (82.8–90.3) | -0.0053 (4/6 windows within MC error) | 95.15% | 4.86% | 95.16% | 187,992 (87% fewer) |
| Forecast + prior-28-day mean (Lin) | — | 86.8% (82.3–90.0) | -0.0052 (5/6 windows within MC error) | 94.97% | 5.04% | 94.97% | 190,085 (87% fewer) |

Gate G8 bands for 30,000 pooled runs: coverage 94.68–95.32%, FPR 4.68–5.32%. † = outside the band.

Under stratified assignment the difference in means is analysed without a stratum adjustment, so its interval is conservative by design (coverage above 95%, FPR below 5%); the gate there only fails an estimator that is anti-conservative.
