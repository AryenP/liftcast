**Fit time against threads, store CA_1 of M5** (LightGBM fit: 1,111,000 training rows, median of 3 repeats; AutoETS: 3,049 series, median of 2 repeats). Each run is a fresh process; brackets give the min-max over the repeats. For AutoETS the thread count is the number of statsforecast worker processes (``n_jobs``); 1 runs in-process, and with 2 or more the timed call includes starting the worker processes, so its efficiency column is not a pure core-scaling figure.

| Threads | LightGBM fit, s | Speedup | Efficiency | AutoETS, s | Speedup | Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 62.8 [62.6-62.8] | 1.00x | 100% | 23.3 [23.3-23.3] | 1.00x | 100% |
| 2 | 36.1 [36.1-36.1] | 1.74x | 87% | 13.3 [13.3-13.3] | 1.75x | 87% |
| 4 | 22.6 [22.5-22.6] | 2.78x | 69% | 7.65 [7.64-7.66] | 3.04x | 76% |
| 8 | 19.4 [19.4-19.4] | 3.23x | 40% | 4.73 [4.73-4.73] | 4.92x | 61% |
| 12 | 22.0 [21.9-22.0] | 2.86x | 24% | 4.66 [4.65-4.68] | 4.99x | 42% |

The chip has 8 performance and 4 efficiency cores (Apple M2 Pro); macOS places the threads itself, so a run with 8 threads is not confined to the performance cores.
