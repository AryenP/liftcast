**Forecast volume relative to actual sales** (total forecast over all item-stores and 28 days, divided by total actual sales; 1.000 is unbiased in total).

| Model | BT1 | BT2 | BT3 | BT4 |
|---|---:|---:|---:|---:|
| Naive | 1.211 | 1.212 | 1.097 | 1.132 |
| SeasonalNaive | 0.906 | 0.940 | 0.971 | 0.926 |
| ES_bu | 0.937 | 0.972 | 1.012 | 0.954 |
| Chronos_bolt_small_median | 0.634 | 0.649 | 0.673 | 0.653 |
| Chronos_bolt_small | 0.821 | 0.839 | 0.864 | 0.837 |
| LGBM_nonrec | 0.933 | 0.967 | 0.996 | 0.944 |
| LGBM_rec | 1.049 | 1.101 | 1.110 | 1.010 |
| LGBM_blend | 0.991 | 1.034 | 1.053 | 0.977 |
