Upworthy, exploratory set: 3,802 tests, 18,292 packages after exclusions (from 4,873 tests). 20 thinning repetitions, bootstrap over tests (1,000 replicates). Lifts are log-odds of click rate against the other packages of the same test.

| Predictor of the winner's true lift | MSE against half B | MSE reduction vs naive | Bias (prediction − half B) | 90% interval coverage | Held-out log-density |
|---|---:|---:|---:|---:|---:|
| Naive (half-A lift) | 0.20390 (0.19714–0.21069) | — | +0.2515 (+0.2458 to +0.2576) | 86.6% | — |
| Empirical Bayes, normal prior | 0.12688 (0.12227–0.13166) | 37.8% (36.1 to 39.5) | +0.0152 (+0.0084 to +0.0217) | 88.6% | -0.2880 |
| Empirical Bayes, student t prior | 0.12409 (0.11990–0.12859) | 39.1% (37.6 to 40.7) | +0.0104 (+0.0041 to +0.0163) | 89.9% | -0.2813 |
| Empirical Bayes, scale mixture prior | 0.12382 (0.11969–0.12830) | 39.3% (37.7 to 40.8) | +0.0028 (-0.0032 to +0.0086) | 90.5% | -0.2815 |
| Empirical Bayes, npmle prior | 0.12390 (0.11982–0.12838) | 39.2% (37.8 to 40.7) | +0.0148 (+0.0088 to +0.0205) | 90.5% | -0.2820 |

Half B is itself noisy: the mean squared standard error of a winner's half-B lift is 0.08598, which is included in every MSE above and is the same for every predictor.

| Decision rule | Share of tests shipped | Mean half-B lift of what was shipped |
|---|---:|---:|
| Ship every test's winner | 100.0% (100.0–100.0) | +0.2115 (+0.2027 to +0.2206) |
| Ship if p < 0.05 | 40.5% (39.4–41.4) | +0.3512 (+0.3379 to +0.3649) |
| Ship if posterior mean > 0 (normal) | 100.0% (100.0–100.0) | +0.2115 (+0.2027 to +0.2206) |
| Ship if posterior mean > 0 (student t) | 100.0% (100.0–100.0) | +0.2115 (+0.2027 to +0.2206) |
| Ship if posterior mean > 0 (scale mixture) | 100.0% (100.0–100.0) | +0.2115 (+0.2027 to +0.2206) |
| Ship if posterior mean > 0 (npmle) | 100.0% (100.0–100.0) | +0.2115 (+0.2027 to +0.2206) |
| Ship if P(lift > 0) > 0.95 (normal) | 30.7% (29.7–31.8) | +0.3739 (+0.3591 to +0.3888) |
| Ship if P(lift > 0) > 0.95 (student t) | 26.4% (25.4–27.3) | +0.3944 (+0.3781 to +0.4106) |
| Ship if P(lift > 0) > 0.95 (scale mixture) | 21.8% (21.0–22.7) | +0.4219 (+0.4046 to +0.4397) |
| Ship if P(lift > 0) > 0.95 (npmle) | 21.0% (20.2–21.9) | +0.4294 (+0.4115 to +0.4477) |
