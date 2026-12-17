# Benchmarks: A/A tests per second on 11.9 million users

On this Mac, drawing the random assignment limits user-level A/A simulation more than the test
does. The fastest backend computes the per-arm sums 59 times faster than pandas. Add the
separately timed 32 ms it takes to flip 11.9 million coins and the end-to-end gain, computed
from the two timings, falls to 8 times.

## The task

Re-randomise the 11,882,655 treated Criteo users 50/50 and return the Welch p-value for visit
and for conversion. Every user got the same treatment, so each run is an A/A test. Backends
differ only in how they turn an assignment into per-arm sums
([`liftcast/sim/engine_bench.py`](../liftcast/sim/engine_bench.py)).

Each timing runs in a fresh process with a warm-up discarded, three times; the table gives the
median and, in brackets, the min-max. Machine: MacBook Pro, Apple M2 Pro (8 performance and 4
efficiency cores), 32 GB, on mains power, with none of this project's other jobs running.
macOS recorded no thermal or performance warning before or after the runs. The "including
drawing" column is computed, not timed: it adds the measured cost of drawing an assignment to
the measured cost of the sums. Reproduce with `make p9`.

<!-- BEGIN p9_bench -->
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
<!-- END p9_bench -->

![Throughput by backend](../results/plots/p9_throughput.png)

## What the numbers say

**For the sums, one parallel pass wins.** Numba does 228 tests per second, Polars 106, a BLAS
matrix product 99 and the same product on the Apple GPU 78. The GPU doesn't help. The product
itself is small next to the 32 x 11.9 million assignment matrix it has to read, so my reading is
that this is limited by memory traffic, not arithmetic. I didn't profile it to confirm.

**End to end, the random numbers are the bottleneck.** Drawing one assignment for 11.9 million
users with NumPy's generator takes 32 ms, so no user-level method that draws fresh assignments
can exceed about 31 tests per second. Numba's sums plus that draw come to 27 per second, which
puts ten thousand user-level A/A tests at about 6 minutes, against 49 minutes for a pandas loop
(both computed from the timings).

**Re-randomising buckets changes the scale.** Users are hashed into 1,000 buckets of about
11,900 each. Assigning whole buckets makes each test one row of a (tests x 1,000) by (1,000 x 9)
product, and the delta method gives the variance with buckets as units. That runs 157,237 tests
per second, so 1,000,000 A/A tests on 11.9 million users take 6.4 s. It is calibrated: over
three seeds of 1,000,000 tests each, its false-positive rate is 0.0502 for visit and for
conversion, inside the 99% Monte Carlo band for 3,000,000 tests (0.0497-0.0503). The 45,975x in the table is not like for like. It is a
different design, with assignments restricted to unions of buckets, and its power was not
compared with the user-level test here.

**Every backend agrees exactly (gate G12).** Given the same four assignments, all six backends
return p-values identical to NumPy's, a relative difference of 0.0. That includes MLX in float32,
because the sums are integers below 2^24 and float32 holds those exactly.

## Foundation-model throughput

How fast the pretrained Chronos checkpoints forecast the series of a store, on the Apple GPU (MPS)
and on the CPU; `scripts/p7_fm_throughput.py` measures it with none of this project's other jobs
running. Chronos-3 (small) has 3.3 times the parameters of Chronos-Bolt (small) and runs 13 times
slower on the GPU (112 against 1,479 series a second) and 13 times slower on the CPU. The GPU
buys 1.7-1.8x over 8 CPU threads for both. At 112 series a second the 30,490 M5 item-stores take
about four and a half minutes per forecast origin on this machine; Chronos-Bolt takes 21 seconds.
The load averages recorded before and after show the machine was not fully idle (another
application was running), so these are upper bounds on the time, not lower.

<!-- BEGIN p7_fm_throughput -->
**Zero-shot throughput of the Chronos checkpoints on store CA_1 of M5** (3,049 series; batch size 128, 512 days of context, 28 days ahead). Load time and rate are the median of 2 repeats, each in a fresh process with a warm-up on 64 series discarded; brackets give the min-max, and peak RSS is the maximum over the repeats. The timed span includes loading the checkpoint from the local cache, which is also shown on its own.

| Model | Device | Parameters | Checkpoint load (s) | Series per second | Peak RSS |
|---|---|---:|---:|---:|---:|
| Chronos_bolt_small (Chronos-Bolt small) | MPS (Apple GPU) | 47.7M | 0.68 | 1,479 [1,474-1,483] | 1.8 GiB |
| Chronos_bolt_small (Chronos-Bolt small) | CPU (8 threads) | 47.7M | 0.51 | 831 [826-836] | 2.1 GiB |
| Chronos3_small (Chronos-3 small) | MPS (Apple GPU) | 156M | 0.45 | 112 [112-112] | 1.9 GiB |
| Chronos3_small (Chronos-3 small) | CPU (8 threads) | 156M | 0.30 | 65.4 [65.2-65.5] | 3.3 GiB |

Machine state from `uptime` and `pmset -g therm`, before: 19:20 up 26 days, 19:42, 1 user, load averages: 1.47 2.19 3.39; Note: No thermal warning level has been recorded Note: No performance warning level has been recorded Note: No CPU power status has been recorded; after: 19:23 up 26 days, 19:45, 1 user, load averages: 2.82 2.44 3.23; Note: No thermal warning level has been recorded Note: No performance warning level has been recorded Note: No CPU power status has been recorded.
<!-- END p7_fm_throughput -->

## Scaling with cores

Wall time of a LightGBM fit and of AutoETS against the thread count, each run in a fresh process;
`scripts/p9_scaling.py` measures it with none of this project's other jobs running. Neither
scales to the core count. LightGBM on 1.1 million rows reaches 3.2x at 8 threads (40% efficiency)
and gets slower at 12, when the threads spill onto the efficiency cores. AutoETS, which fits
3,049 independent series in worker processes, reaches 4.9x at 8 and nothing more at 12. The
repeats agree to within 0.2 s, so the shape is the machine's, not noise; the same caveat about
another application running applies.

<!-- BEGIN p9_scaling -->
**Fit time against threads, store CA_1 of M5** (LightGBM fit: 1,111,000 training rows, median of 3 repeats; AutoETS: 3,049 series, median of 2 repeats). Each run is a fresh process; brackets give the min-max over the repeats. For AutoETS the thread count is the number of statsforecast worker processes (``n_jobs``); 1 runs in-process, and with 2 or more the timed call includes starting the worker processes, so its efficiency column is not a pure core-scaling figure.

| Threads | LightGBM fit, s | Speedup | Efficiency | AutoETS, s | Speedup | Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 62.8 [62.6-62.8] | 1.00x | 100% | 23.3 [23.3-23.3] | 1.00x | 100% |
| 2 | 36.1 [36.1-36.1] | 1.74x | 87% | 13.3 [13.3-13.3] | 1.75x | 87% |
| 4 | 22.6 [22.5-22.6] | 2.78x | 69% | 7.65 [7.64-7.66] | 3.04x | 76% |
| 8 | 19.4 [19.4-19.4] | 3.23x | 40% | 4.73 [4.73-4.73] | 4.92x | 61% |
| 12 | 22.0 [21.9-22.0] | 2.86x | 24% | 4.66 [4.65-4.68] | 4.99x | 42% |

The chip has 8 performance and 4 efficiency cores (Apple M2 Pro); macOS places the threads itself, so a run with 8 threads is not confined to the performance cores.
<!-- END p9_scaling -->

![Core scaling](../results/plots/p9_scaling.png)

## Limits

- One machine and one population. Other chips, with different memory bandwidth, will give
  different rates and possibly a different order.
- Each user-level run times only 3 to 32 tests (3 for pandas, 32 for the fastest), so those
  rates are rough; the brackets show how much they moved between runs.
- The user-level rates use NumPy's default generator. A faster generator or reusing random bits
  would raise the ceiling; that was not tried.
- The calibration results in [METHOD.md](METHOD.md) come from the user-level engine, not from the
  bucketed path.
