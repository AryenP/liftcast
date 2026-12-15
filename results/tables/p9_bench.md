**A/A throughput on 11,882,655 treated Criteo users** (Welch on visit and conversion, 50/50 split). Median of 3 runs, each in a fresh process with a warm-up discarded; brackets give the min-max.

| Backend | How the per-arm sums are computed | Tests per second, sums only | Tests per second, including drawing the assignment (computed) | 10,000 tests take (computed) | vs pandas, end to end | Peak RAM |
|---|---|---:|---:|---:|---:|---:|
| pandas | a groupby per experiment | 3.84 [3.49-4.36] | 3.42 | 48.7 min | 1x | 1.6 GiB |
| numpy | boolean-mask sums per experiment | 8.76 [7.93-8.90] | 6.84 | 24.4 min | 2x | 1.6 GiB |
| polars | a filtered aggregation per experiment | 106 [104-107] | 24.10 | 6.9 min | 7x | 1.6 GiB |
| duckdb | a SQL aggregation per experiment | 35.23 [26.95-56.16] | 16.55 | 10.1 min | 5x | 1.6 GiB |
| numba | one parallel pass over users per experiment | 228 [202-232] | 27.44 | 6.1 min | 8x | 2.1 GiB |
| gemm | a batch of assignments times the outcome columns, one BLAS product | 98.86 [98.52-100] | 23.71 | 7.0 min | 7x | 2.6 GiB |
| mlx | the same product on the Apple GPU, float32 | 78.48 [65.25-78.86] | 22.32 | 7.5 min | 7x | 4.1 GiB |
| bucketed | re-randomise 1,000 hash buckets; one small product per batch | 157,237 [156,544-180,160] | 157,237 | 64 ms | 45,975x | 9.3 GiB |
| bucketed-mlx | bucketed, product on the Apple GPU | 143,667 [71,656-145,026] | 143,667 | 70 ms | 42,007x | 10.0 GiB |

Drawing one 50/50 assignment for 11,882,655 users takes 32 ms (31.20 per second); user-level backends pay this on top of the sums. The bucketed path re-randomises 1,000 hash buckets instead of users, so drawing is nearly free and happens inside its timed call (both of its rate columns are measured); its test is a delta-method test with buckets as units.
bucketed: A/A FPR visit=0.0502 conversion=0.0502 over 1,000,000 sims x 3 seeds.
bucketed-mlx: A/A FPR visit=0.0502 conversion=0.0502 over 1,000,000 sims x 3 seeds.
