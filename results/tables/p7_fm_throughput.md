**Zero-shot throughput of the Chronos checkpoints on store CA_1 of M5** (3,049 series; batch size 128, 512 days of context, 28 days ahead). Load time and rate are the median of 2 repeats, each in a fresh process with a warm-up on 64 series discarded; brackets give the min-max, and peak RSS is the maximum over the repeats. The timed span includes loading the checkpoint from the local cache, which is also shown on its own.

| Model | Device | Parameters | Checkpoint load (s) | Series per second | Peak RSS |
|---|---|---:|---:|---:|---:|
| Chronos_bolt_small (Chronos-Bolt small) | MPS (Apple GPU) | 47.7M | 0.68 | 1,479 [1,474-1,483] | 1.8 GiB |
| Chronos_bolt_small (Chronos-Bolt small) | CPU (8 threads) | 47.7M | 0.51 | 831 [826-836] | 2.1 GiB |
| Chronos3_small (Chronos-3 small) | MPS (Apple GPU) | 156M | 0.45 | 112 [112-112] | 1.9 GiB |
| Chronos3_small (Chronos-3 small) | CPU (8 threads) | 156M | 0.30 | 65.4 [65.2-65.5] | 3.3 GiB |

Machine state from `uptime` and `pmset -g therm`, before: 19:20 up 26 days, 19:42, 1 user, load averages: 1.47 2.19 3.39; Note: No thermal warning level has been recorded Note: No performance warning level has been recorded Note: No CPU power status has been recorded; after: 19:23 up 26 days, 19:45, 1 user, load averages: 2.82 2.44 3.23; Note: No thermal warning level has been recorded Note: No performance warning level has been recorded Note: No CPU power status has been recorded.
