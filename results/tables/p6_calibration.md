CATE calibration on Criteo test buckets 700-999 (n = 4,197,283). Users are split into ten equal-count deciles of predicted uplift (decile 1 = highest predicted; tied scores ranked in a fixed pseudo-random order). Observed uplift in a decile is the treated minus the control visit rate. Slope: least-squares fit of observed on predicted across the deciles, weighted by users (1 = calibrated). Intervals are 95% bucket bootstrap (1,000 replicates).
Treat-all's average uplift (treated minus control visit rate over all test users) is 0.0105 (0.0099, 0.0110).

| Learner | Slope (95% CI) | Intercept | Decile 1: predicted / observed (95% CI) | Worst decile gap |observed - predicted| | First decile with observed uplift below treat-all's average |
|---|---|---|---|---|---|
| T-learner | 0.874 (0.817, 0.928) | +0.0014 | 0.0663 / 0.0600 (0.0561, 0.0637) | 0.0097 (decile 10) | decile 2 |
| Transformed outcome | 0.660 (0.616, 0.701) | +0.0009 | 0.0939 / 0.0630 (0.0588, 0.0668) | 0.0309 (decile 1) | decile 2 |
| X-learner | 1.033 (0.969, 1.097) | +0.0001 | 0.0611 / 0.0635 (0.0596, 0.0674) | 0.0029 (decile 10) | decile 2 |
| DR-learner | 1.035 (0.967, 1.103) | -0.0000 | 0.0607 / 0.0631 (0.0590, 0.0672) | 0.0029 (decile 10) | decile 2 |
| Causal forest | 0.932 (0.857, 1.004) | -0.0000 | 0.0591 / 0.0561 (0.0515, 0.0604) | 0.0045 (decile 2) | decile 2 |
| Random targeting | 0.001 (-0.001, 0.003) | +0.0100 | 0.9500 / 0.0108 (0.0090, 0.0125) | 0.9392 (decile 1) | decile 4 |

Random targeting's score is a uniform draw, not an uplift, so its predicted column is the mean of that draw and its slope is near zero by construction; it is kept as the reference and left off the calibration plot.
