Upworthy, confirmatory set: 17,698 tests, 85,089 packages after exclusions (from 22,743 tests). 20 thinning repetitions, bootstrap over tests (1,000 replicates). Lifts are log-odds of click rate against the other packages of the same test.

| Predictor of the winner's true lift | MSE against half B | MSE reduction vs naive | Bias (prediction − half B) | 90% interval coverage | Held-out log-density |
|---|---:|---:|---:|---:|---:|
| Naive (half-A lift) | 0.20130 (0.19801–0.20433) | — | +0.2472 (+0.2445 to +0.2498) | 86.7% | — |
| Empirical Bayes, normal prior | 0.12780 (0.12540–0.13016) | 36.5% (35.4 to 37.5) | +0.0142 (+0.0110 to +0.0173) | 88.8% | -0.2901 |
| Empirical Bayes, student t prior | 0.12507 (0.12276–0.12731) | 37.9% (36.8 to 38.8) | +0.0102 (+0.0072 to +0.0129) | 89.9% | -0.2830 |
| Empirical Bayes, scale mixture prior | 0.12480 (0.12245–0.12707) | 38.0% (36.9 to 38.9) | +0.0029 (-0.0000 to +0.0056) | 90.5% | -0.2832 |
| Empirical Bayes, npmle prior | 0.12475 (0.12241–0.12694) | 38.0% (37.0 to 38.9) | +0.0135 (+0.0106 to +0.0162) | 90.5% | -0.2833 |

Half B is itself noisy: the mean squared standard error of a winner's half-B lift is 0.08495, which is included in every MSE above and is the same for every predictor.

| Decision rule | Share of tests shipped | Mean half-B lift of what was shipped |
|---|---:|---:|
| Ship every test's winner | 100.0% (100.0–100.0) | +0.2195 (+0.2151 to +0.2237) |
| Ship if p < 0.05 | 41.3% (40.8–41.8) | +0.3590 (+0.3531 to +0.3644) |
| Ship if posterior mean > 0 (normal) | 100.0% (100.0–100.0) | +0.2195 (+0.2152 to +0.2237) |
| Ship if posterior mean > 0 (student t) | 100.0% (100.0–100.0) | +0.2195 (+0.2152 to +0.2237) |
| Ship if posterior mean > 0 (scale mixture) | 100.0% (100.0–100.0) | +0.2195 (+0.2151 to +0.2237) |
| Ship if posterior mean > 0 (npmle) | 100.0% (100.0–100.0) | +0.2195 (+0.2152 to +0.2237) |
| Ship if P(lift > 0) > 0.95 (normal) | 32.0% (31.5–32.5) | +0.3758 (+0.3694 to +0.3823) |
| Ship if P(lift > 0) > 0.95 (student t) | 28.0% (27.5–28.5) | +0.3947 (+0.3880 to +0.4019) |
| Ship if P(lift > 0) > 0.95 (scale mixture) | 23.9% (23.5–24.3) | +0.4174 (+0.4102 to +0.4252) |
| Ship if P(lift > 0) > 0.95 (npmle) | 23.2% (22.8–23.6) | +0.4246 (+0.4172 to +0.4324) |
