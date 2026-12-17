**Stratified randomisation** (9 windows × 5,000 re-randomisations; variance reduction, bias and units are means across the windows an estimator ran in, coverage and FPR are pooled over them)

| Estimator | Windows | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, GBP | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Difference in means | 9 | — | 0 | +0.915 (7/9 windows within MC error) | 97.22% | 2.81% | 97.21% | 7,008,289 |
| CUPED, prior-8-week mean | 9 | 0.664 | 40.2% (9.5–52.8) | +0.193 (9/9 windows within MC error) | 96.04% | 3.97% | 96.04% | 4,078,354 (42% fewer, same windows) |
| CUPED, 4/8/26-week means | 9 | — | 59.1% (44.0–70.8) | +0.055 (9/9 windows within MC error) | 95.57% | 4.42% | 95.57% | 2,775,819 (60% fewer, same windows) |
| Same 8 weeks last year as covariate | 5 | 0.683 | 43.3% (26.1–64.3) | +0.116 (5/5 windows within MC error) | 96.09% | 3.94% | 96.08% | 3,974,883 (47% fewer, same windows) |
| CUPAC (LightGBM on pre-window features) | 7 | 0.703 | 45.3% (19.4–68.9) | +0.183 (7/7 windows within MC error) | 95.64% | 4.37% | 95.64% | 3,549,780 (47% fewer, same windows) |
| Forecast as covariate (AutoETS per customer) | 9 | 0.655 | 39.9% (5.2–60.0) | +0.535 (8/9 windows within MC error) | 95.74% | 4.26% | 95.75% | 4,090,543 (42% fewer, same windows) |
| Forecast as covariate (Chronos, zero-shot) | 9 | 0.556 | 28.0% (3.7–48.7) | +0.573 (8/9 windows within MC error) | 96.11% | 3.90% | 96.12% | 5,029,432 (28% fewer, same windows) |
| Forecast + prior-8-week mean (Lin) | 9 | — | 39.1% (18.4–56.2) | +0.474 (8/9 windows within MC error) | 94.30% † | 5.69% | 94.30% | 4,152,476 (41% fewer, same windows) |

Gate G8 bands (99% Monte Carlo band for each estimator's pooled runs): 45,000 runs: coverage 94.74–95.26%, FPR 4.74–5.26%; 35,000 runs: coverage 94.70–95.30%, FPR 4.70–5.30%; 25,000 runs: coverage 94.64–95.36%, FPR 4.64–5.36%. † = coverage outside the band at some δ in (0, 0.5%, 1%, 2%, 5%) or FPR outside its band:
  Forecast + prior-8-week mean (Lin): coverage 94.31% at δ = 0%, coverage 94.30% at δ = 0.5%, coverage 94.30% at δ = 1%, coverage 94.31% at δ = 2%, coverage 94.32% at δ = 5%, FPR 5.69%

Under stratified assignment the difference in means is analysed without a stratum adjustment, so its interval is conservative by design (coverage above 95%, FPR below 5%); the gate there only fails an estimator that is anti-conservative.
