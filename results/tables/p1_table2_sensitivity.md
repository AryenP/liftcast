| Metric | Estimator | ρ², control arm | Measured variance reduction (95% CI) | Mean estimate of the real effect | vs Welch | n for 80% power on the real arms (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| visit | Welch | — | — | 1.0345 pp | — | 21,171 (20,752–21,617) |
| visit | CUPED (best single feature, f9) | 22.1% | 21.6% (20.1–23.1) | 0.7861 pp | -24.0% | 29,816 (29,051–30,359) |
| visit | CUPAC (12 features, 5-fold cross-fitted LightGBM) | 30.4% | 30.4% (28.9–32.0) | 0.6344 pp | -38.7% | 37,973 (37,344–38,576) |
| conversion | Welch | — | — | 0.1151 pp | — | 102,720 (101,166–104,445) |
| conversion | CUPED (best single feature, f4) | 8.0% | 7.3% (5.9–8.5) | 0.1023 pp | -11.1% | 114,524 (112,741–116,228) |
| conversion | CUPAC (12 features, 5-fold cross-fitted LightGBM) | 7.1% | 6.8% (5.6–8.0) | 0.1000 pp | -13.1% | 119,836 (117,967–121,725) |

10,000 stratified draws per sample size at the experiment's real 85/15 split; variance reduction and mean estimates are at n = 1,000,000. Variance reduction is 1 − Var(adjusted estimate)/Var(Welch estimate) across draws. At a fixed effect size the required sample scales with the variance, so the variance reduction *is* the sample-size saving.

**The last two columns do not show that saving, and that is the finding.** Covariate adjustment lowers the estimate of the real effect, because the treated and control users differ on pre-treatment features (section 3): part of the raw difference in visit rates is predicted by features alone. A smaller estimated effect needs more users to detect, which outweighs the variance reduction. The adjusted and unadjusted estimators are answering different questions on this dataset, so their sample sizes are not comparable. The variance reduction matches ρ² within the control arm, which carries most of the variance at 85/15.
