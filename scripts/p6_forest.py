"""Fit the causal forest on a fixed subset of the Criteo train split and score the test split once.

    uv run python scripts/p6_forest.py --smoke   # train buckets 0-4, evaluate on 660-699, nothing written
    uv run python scripts/p6_forest.py           # train buckets 0-71, score test buckets 700-999 (logged)

Mirrors ``scripts/p6_criteo.py`` for :class:`liftcast.hte.forest.CausalForest` (learner name
``CF``): same propensity (0.85, by design), outcome ``visit``, features ``f0..f11``, metrics,
bucket bootstrap (1,000 replicates, seed 0), score cache and test-log protocol. A ``CF`` line in
``results/p6_test_log.csv`` makes the script refuse to score again unless ``--force``.

What differs from the LightGBM learners:

* The training set is the smallest bucket range from 0 that holds more than 1,000,000 users
  (buckets 0-71, 1,005,821 of the 9,782,309 train users), chosen by bucket, not by seed, and
  fixed in advance as a cost cap for the honest forest (no fit on the whole train split was
  attempted). The train wall time and peak RSS in the result rows are therefore not comparable
  with the learners fitted on all train rows. ``--train-buckets A-B`` overrides the range (the
  fallback when a fit runs past its budget is the first half of the range).
* Hyperparameters are :data:`liftcast.hte.forest.DEFAULT_PARAMS`, fixed in advance; no search.
* The scores are saved to the cache as soon as they exist, before any metric is computed.
* The policy curve and calibration deciles of ``scripts/p6_curves.py`` are computed for CF from
  this same scoring and written to ``results/rows/p6_curves_CF.csv``: no second look at the test
  split is needed to put the forest on those plots.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse
import datetime as dt
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from liftcast.data import criteo
from liftcast.data.paths import DATA_ROOT
from liftcast.hte import metrics
from liftcast.hte.forest import DEFAULT_PARAMS, CausalForest
from liftcast.report.record import git_commit, peak_rss_mb, record

SCRIPTS = Path(__file__).resolve().parent


def load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


p6_criteo = load_script("p6_criteo")
p6_curves = load_script("p6_curves")

LEARNER = "CF"
PROPENSITY, OUTCOME = p6_criteo.PROPENSITY, p6_criteo.OUTCOME
N_BOOT, BOOT_SEED, N_BINS = p6_criteo.N_BOOT, p6_criteo.BOOT_SEED, p6_criteo.N_BINS
WITH_INTERVAL = p6_criteo.WITH_INTERVAL
CACHE = DATA_ROOT / "cache" / "p6"
N_THREADS, SEED = 4, 0
TARGET_ROWS = 1_000_000
SMOKE_TRAIN, SMOKE_EVAL = range(0, 5), range(660, 700)


def bucket_rows(buckets: range) -> np.ndarray:
    """Row count of every bucket in ``buckets`` (zero for an empty bucket), in bucket order."""
    counts = (
        criteo.scan()
        .filter(pl.col("bucket").is_between(buckets.start, buckets.stop - 1))
        .group_by("bucket")
        .len()
        .collect()
    )
    out = np.zeros(len(buckets), dtype=np.int64)
    out[counts["bucket"].to_numpy() - buckets.start] = counts["len"].to_numpy()
    return out


def default_train_range(rows_per_bucket: np.ndarray, target: int = TARGET_ROWS) -> range:
    """Smallest ``range(0, b + 1)`` of train buckets whose users exceed ``target``."""
    cumulative = np.cumsum(rows_per_bucket)
    if cumulative[-1] <= target:
        raise ValueError(f"the train split holds {cumulative[-1]} rows, not more than {target}")
    return range(0, int(np.argmax(cumulative > target)) + 1)


def parse_range(text: str) -> range:
    first, last = (int(part) for part in text.split("-"))
    return range(first, last + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smoke", action="store_true", help="train buckets only; nothing is written")
    parser.add_argument("--force", action="store_true", help="score the test split again (logged)")
    parser.add_argument(
        "--train-buckets", help="A-B, overrides the default range (smallest > 1,000,000 rows)"
    )
    args = parser.parse_args()

    if args.smoke:
        train_buckets, eval_buckets = SMOKE_TRAIN, SMOKE_EVAL
    else:
        repeats = p6_criteo.already_scored(LEARNER)
        if repeats and not args.force:
            print(
                f"{LEARNER} is already in {p6_criteo.TEST_LOG.name} ({repeats}x); skipping. "
                "--force scores it again (logged)."
            )
            return
        per_bucket = bucket_rows(criteo.TRAIN_BUCKETS)
        train_buckets = (
            parse_range(args.train_buckets) if args.train_buckets else default_train_range(per_bucket)
        )
        eval_buckets = criteo.TEST_BUCKETS
        if train_buckets.stop > criteo.TRAIN_BUCKETS.stop:
            raise RuntimeError("training buckets overlap the test split")
    n_train_split = int(bucket_rows(criteo.TRAIN_BUCKETS).sum()) if not args.smoke else 0

    learner = CausalForest({"n_jobs": N_THREADS, "random_state": SEED, "verbose": 1}, propensity=PROPENSITY)
    params = {name: value for name, value in learner.forest_params().items() if name != "verbose"}
    config = {
        "learner": LEARNER,
        "params": params,
        "propensity": PROPENSITY,
        "outcome": OUTCOME,
        "features": criteo.FEATURES,
        "train_buckets": [train_buckets.start, train_buckets.stop - 1],
        "crossfit_folds": None,
    }
    chash = p6_criteo.config_hash(config)
    CACHE.mkdir(parents=True, exist_ok=True)
    print(
        f"learner={LEARNER} config={chash} smoke={args.smoke} train_buckets={train_buckets.start}-"
        f"{train_buckets.stop - 1} fixed={ {k: DEFAULT_PARAMS[k] for k in DEFAULT_PARAMS} }",
        flush=True,
    )

    X, t, y, bucket = p6_criteo.load_buckets(train_buckets)
    n_train = len(y)
    print(f"train rows={n_train} treated share={t.mean():.4f} rss={peak_rss_mb():.0f}MiB", flush=True)
    start = time.perf_counter()
    learner.fit(X, t, y)
    train_wall = time.perf_counter() - start
    print(f"fit done train_wall={train_wall:.1f}s rss={peak_rss_mb():.0f}MiB", flush=True)
    del X, t, y, bucket

    X, t, y, bucket = p6_criteo.load_buckets(eval_buckets)
    n_eval = len(y)
    if not args.smoke:
        p6_criteo.append_test_log(
            {
                "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "learner": LEARNER,
                "config_hash": chash,
                "outcome": OUTCOME,
                "commit": git_commit(),
                "n_train": n_train,
                "n_test": n_eval,
            }
        )
        print("test log line appended", flush=True)
    start = time.perf_counter()
    score = learner.predict_uplift(X)
    score_wall = time.perf_counter() - start
    del X
    if score.shape != (n_eval,) or not np.isfinite(score).all():
        raise RuntimeError("the forest returned a score of the wrong shape or with non-finite values")
    if not args.smoke:
        np.save(CACHE / f"scores_{LEARNER}.npy", score)
    print(f"scored rows={n_eval} in {score_wall:.1f}s rss={peak_rss_mb():.0f}MiB", flush=True)

    stats = metrics.bucket_grid_stats(y, score, t, bucket, n_bins=N_BINS)
    if not args.smoke:
        np.savez(CACHE / f"stats_{LEARNER}.npz", buckets=stats.buckets, counts=stats.counts)

    point = metrics.point_metrics(y, score, t, propensity=PROPENSITY)
    grid = metrics.grid_metrics(stats, propensity=PROPENSITY)
    reps = metrics.bootstrap_replicates(stats, propensity=PROPENSITY, n_boot=N_BOOT, seed=BOOT_SEED)
    rss = peak_rss_mb()
    subset = f"{'train' if args.smoke else 'test'}_buckets_{eval_buckets.start}-{eval_buckets.stop - 1}"
    base = {
        "phase": "P6",
        "dataset": "criteo",
        "subset": subset,
        "n": n_eval,
        "estimator_or_model": LEARNER,
        "backend": "econml",
        "wall_s": train_wall,
        "peak_rss_mb": rss,
    }
    interval = {"sims": N_BOOT, "seed_start": BOOT_SEED, "seed_end": BOOT_SEED}
    subset_note = (
        f"training set = train buckets {train_buckets.start}-{train_buckets.stop - 1} ({n_train:,} of "
        f"{n_train_split:,} train users, about 1.0M of 9.8M), so train time and peak RSS are not comparable "
        "with the LightGBM learners fitted on the whole train split; econml 0.17.1 grf.CausalForest with "
        "hyperparameters fixed in advance (no search)"
    )
    common_note = f"n_train={n_train}; config={chash}; {subset_note}"
    rows = []
    for name, value in point.items():
        row = {**base, "metric": name, "value": value, "notes": common_note}
        if name in WITH_INTERVAL:
            low, high = metrics.percentile_interval(reps[name])
            row |= {"ci_low": float(low), "ci_high": float(high), **interval}
            row["notes"] += (
                f"; point at row resolution, CI = percentile bootstrap over {stats.buckets.size} "
                f"buckets on a {stats.counts.shape[1]}-bin score grid (grid value {grid[name]:.6g})"
            )
        rows.append(row)
    low, high = metrics.percentile_interval(reps["qini_curve"])
    for j, fraction in enumerate(metrics.CURVE_FRACTIONS):
        rows.append(
            {
                **base,
                "metric": "qini_curve",
                "window": f"{fraction:.2f}",
                "value": float(grid["qini_curve"][j]),
                "ci_low": float(low[j]),
                "ci_high": float(high[j]),
                **interval,
                "notes": "incremental visits per test user when the top fraction (window) is treated",
            }
        )
    extras = {
        "n_train": n_train,
        "train_wall_s": train_wall,
        "score_rows_per_s": n_eval / score_wall,
        "n_distinct_scores": int(np.unique(score).size),
    }
    rows += [{**base, "metric": name, "value": value, "notes": common_note} for name, value in extras.items()]

    for row in rows:
        if row["metric"] != "qini_curve":
            ci = f" [{row['ci_low']:.5f}, {row['ci_high']:.5f}]" if "ci_low" in row else ""
            print(f"  {row['metric']}: {row['value']:.6g}{ci}", flush=True)
    if not args.smoke:
        record(f"p6_criteo_{LEARNER}", rows)

    curve_rows = p6_curves.curve_rows(
        y,
        score,
        t,
        bucket,
        learner=LEARNER,
        base={"subset": subset, "wall_s": train_wall, "peak_rss_mb": peak_rss_mb()},
        note=f"config={chash}; scores from the single logged test scoring of scripts/p6_forest.py; {subset_note}",
    )
    by_metric = {row["metric"]: row for row in curve_rows}
    print(
        f"  policy_value_top20 (per 1,000): {by_metric['policy_value_top20']['value']:.3f} "
        f"[{by_metric['policy_value_top20']['ci_low']:.3f}, {by_metric['policy_value_top20']['ci_high']:.3f}]; "
        f"peak at {by_metric['policy_value_peak_fraction']['value']:.2f}; "
        f"calib_slope {by_metric['calib_slope']['value']:.3f} "
        f"[{by_metric['calib_slope']['ci_low']:.3f}, {by_metric['calib_slope']['ci_high']:.3f}]; "
        f"worst gap {by_metric['calib_worst_gap']['value']:.4f} (decile {by_metric['calib_worst_gap']['window']})",
        flush=True,
    )
    if not args.smoke:
        record(f"p6_curves_{LEARNER}", curve_rows)
    print(f"peak_rss={peak_rss_mb():.0f}MiB DONE", flush=True)


if __name__ == "__main__":
    main()
