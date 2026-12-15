**Recursive over non-recursive LightGBM, ratio of total forecasts.** Day 1 is forecast from real sales only; from day 2 the recursive model reads its own forecasts.

| Window | Day 1 | Days 2-28 |
|---|---:|---:|
| BT1 | 1.028 | 1.128 |
| BT2 | 0.998 | 1.143 |
| BT3 | 1.016 | 1.117 |
| BT4 | 1.000 | 1.073 |
| eval | 1.050 | 1.118 |
