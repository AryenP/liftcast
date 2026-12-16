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
