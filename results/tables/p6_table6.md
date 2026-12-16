Criteo Uplift v2.1, outcome `visit`, test buckets 700-999 (n = 4,197,283), known propensity 0.85. Intervals are 95% percentile bootstrap over the 300 test buckets (1,000 replicates).
Policy value is the IPW mean visits per user; shown per 1,000 users as top-20% policy minus treat-all (treat-all = 48.58, treat-none = 38.06).

| Learner | Qini (95% CI) | AUUC (95% CI) | Uplift@10% | Policy value top 20% vs treat-all (visits per 1,000 users) | Incremental visits captured by top 20% | Train wall time | Peak RAM | n train |
|---|---|---|---|---|---|---|---|---|
| T-learner | 0.0873 (0.0813, 0.0929) | 0.0342 (0.0319, 0.0363) | 0.0600 | -0.64 (-0.96, -0.33) | 93.9 (91.1, 96.8)% | 14 s | 2714 MiB | 9,782,309 |
| Transformed outcome | 0.0910 (0.0854, 0.0966) | 0.0356 (0.0335, 0.0377) | 0.0630 | -0.49 (-0.80, -0.16) | 95.3 (92.6, 98.4)% | 8 s | 2407 MiB | 9,782,309 |
| X-learner | 0.0907 (0.0851, 0.0959) | 0.0355 (0.0334, 0.0376) | 0.0635 | -0.53 (-0.81, -0.22) | 95.0 (92.5, 97.8)% | 37 s | 3338 MiB | 9,782,309 |
| DR-learner | 0.0897 (0.0841, 0.0959) | 0.0351 (0.0330, 0.0375) | 0.0631 | -0.54 (-0.82, -0.29) | 94.9 (92.5, 97.1)% | 37 s | 2652 MiB | 9,782,309 |
| Causal forest | 0.0858 (0.0801, 0.0912) | 0.0336 (0.0315, 0.0357) | 0.0561 | -0.54 (-0.73, -0.33) | 94.8 (93.1, 96.8)% | 59 s | 3190 MiB | 1,005,821 |
| Random targeting | 0.0019 (-0.0016, 0.0055) | 0.0007 (-0.0007, 0.0022) | 0.0108 | -8.38 (-8.88, -7.86) | 20.4 (18.4, 22.6)% | 0 s | 1173 MiB | 0 |

The causal forest (EconML 0.17.1 `grf.CausalForest`, 200 honest trees, hyperparameters fixed in advance) was fitted on 1,005,821 train users (train buckets 0-71), not the whole train split, so its train wall time and peak RAM are not comparable with the other rows.
