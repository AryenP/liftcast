"""Paired bucket-bootstrap intervals for the difference between two learners on the test split.

Reads the per-bucket grid statistics that ``scripts/p6_criteo.py`` cached when it scored each
learner. No model is loaded and nothing is scored here, so this adds no line to the test log.
Both learners of a pair are evaluated on the same 1,000 bucket resamples (same seed), so the
interval is for the difference itself, not for two separate estimates.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd

from liftcast.data.paths import DATA_ROOT, RESULTS
from liftcast.hte import metrics
from liftcast.report.record import peak_rss_mb, record

PROPENSITY = 0.85  # design value, as in scripts/p6_criteo.py
N_BOOT, BOOT_SEED = 1000, 0
CACHE = DATA_ROOT / "cache" / "p6"
ORDER = ["T", "TO", "X", "DR", "CF", "S", "R", "random"]
METRICS = ["qini", "auuc", "uplift@10", "policy_top20", "captured_top20"]


def load_stats(learner: str) -> metrics.BucketStats:
    saved = np.load(CACHE / f"stats_{learner}.npz")
    return metrics.BucketStats(buckets=saved["buckets"], counts=saved["counts"])


def main() -> None:
    start = time.perf_counter()
    learners = [name for name in ORDER if (RESULTS / "rows" / f"p6_criteo_{name}.csv").exists()]
    stats = {name: load_stats(name) for name in learners}
    points = {
        name: pd.read_csv(RESULTS / "rows" / f"p6_criteo_{name}.csv").query("metric in @METRICS")
        for name in learners
    }
    rows = []
    for a, b in itertools.combinations(learners, 2):
        reps = metrics.paired_difference(
            stats[a], stats[b], propensity=PROPENSITY, n_boot=N_BOOT, seed=BOOT_SEED
        )
        value = {name: points[name].set_index("metric")["value"] for name in (a, b)}
        for metric in METRICS:
            low, high = metrics.percentile_interval(reps[metric])
            rows.append(
                {
                    "phase": "P6",
                    "dataset": "criteo",
                    "subset": "test_buckets_700-999",
                    "n": int(points[a]["n"].iloc[0]),
                    "estimator_or_model": f"{a}_minus_{b}",
                    "metric": metric,
                    "value": float(value[a][metric] - value[b][metric]),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "sims": N_BOOT,
                    "seed_start": BOOT_SEED,
                    "seed_end": BOOT_SEED,
                    "backend": "numpy",
                    "wall_s": time.perf_counter() - start,
                    "peak_rss_mb": peak_rss_mb(),
                    "notes": "paired bucket bootstrap (same resamples for both learners) from cached "
                    "grid statistics; point = difference of the row-resolution values",
                }
            )
    record("p6_criteo_paired", rows)
    for row in rows:
        if row["metric"] == "qini":
            print(
                f"{row['estimator_or_model']}: qini diff {row['value']:+.5f} "
                f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]",
                flush=True,
            )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
