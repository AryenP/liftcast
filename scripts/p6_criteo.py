"""Fit one uplift learner on the Criteo train split and score the test split once.

    uv run python scripts/p6_criteo.py --learner T        # T, TO, X, DR, S, R or random

One learner per process, outcome ``visit``, features ``f0..f11`` only (``exposure`` is
post-treatment and never loaded). The propensity is the design value 0.85, a constant.

* Base-learner settings come from ``results/tables/p6_cv.json`` (cross-validation inside train).
* X, DR and R share one set of cross-fitted outcome models (two folds, ``bucket % 2``), cached
  outside the repository. Their reported train time includes the time that fit took, whether or
  not this process was the one that paid for it.
* **Every** invocation that scores the test split first appends a line to
  ``results/p6_test_log.csv``. A learner that already has a line is refused unless ``--force``
  is given, and a forced re-score adds a second, visible line.
* Test scores and their per-bucket grid statistics are cached outside the repository so the
  paired comparison (``scripts/p6_paired.py``) never has to score a model again.
* ``--smoke`` runs the same code on train buckets only (fit on 0-39, evaluate on 660-699). It
  reads no test row and writes no log line and no result file.

``random`` assigns a uniform random score: the empirical version of the random-targeting line.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import argparse
import csv
import datetime as dt
import hashlib
import json
import time
from typing import Any

import numpy as np
import polars as pl

from liftcast.data import criteo
from liftcast.data.paths import DATA_ROOT, RESULTS
from liftcast.hte import metrics
from liftcast.hte.learners import LEARNERS, Nuisance, cross_fit_outcomes, make_learner
from liftcast.report.record import git_commit, peak_rss_mb, record

PROPENSITY = 0.85  # set by the experiment's design; never estimated
OUTCOME = "visit"
N_THREADS, SEED, N_FOLDS = 6, 0, 2
N_BOOT, BOOT_SEED, N_BINS = 1000, 0, 1000
CACHE = DATA_ROOT / "cache" / "p6"
TEST_LOG = RESULTS / "p6_test_log.csv"
LOG_COLUMNS = ["timestamp", "learner", "config_hash", "outcome", "commit", "n_train", "n_test"]
CV_FILE = RESULTS / "tables" / "p6_cv.json"
NEEDS_NUISANCE = ("X", "DR", "R")
WITH_INTERVAL = ("qini", "auuc", "uplift@10", "uplift@20", "uplift@30", "policy_top20",
                 "policy_top20_minus_treat_all", "captured_top20")  # fmt: skip


def load_buckets(buckets: range) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Features, assignment, outcome and bucket for a contiguous bucket range, in file order."""
    df = (
        criteo.scan()
        .filter(pl.col("bucket").is_between(buckets.start, buckets.stop - 1))
        .select([*criteo.FEATURES, "treatment", OUTCOME, "bucket"])
        .collect()
    )
    X = df.select(criteo.FEATURES).to_numpy().astype(np.float32, copy=False)
    return X, df["treatment"].to_numpy(), df[OUTCOME].to_numpy(), df["bucket"].to_numpy()


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]


def already_scored(learner: str) -> int:
    if not TEST_LOG.exists():
        return 0
    with TEST_LOG.open() as fh:
        return sum(row["learner"] == learner for row in csv.DictReader(fh))


def append_test_log(entry: dict[str, Any]) -> None:
    new = not TEST_LOG.exists()
    with TEST_LOG.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(entry)


def shared_nuisance(
    X: np.ndarray, t: np.ndarray, y: np.ndarray, bucket: np.ndarray, params: dict[str, Any], key: str
) -> tuple[Nuisance, float, bool]:
    """Cross-fitted ``mu0``/``mu1`` on the train rows; returns (nuisance, fit seconds, from cache)."""
    path = CACHE / f"nuisance_{key}.npz"
    if path.exists():
        saved = np.load(path)
        if saved["mu0"].shape == t.shape:
            return Nuisance(mu0=saved["mu0"], mu1=saved["mu1"]), float(saved["wall_s"]), True
    start = time.perf_counter()
    nuisance = cross_fit_outcomes(X, t, y, bucket % N_FOLDS, params=params)
    wall = time.perf_counter() - start
    np.savez(path, mu0=nuisance.mu0, mu1=nuisance.mu1, wall_s=wall)
    return nuisance, wall, False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--learner", required=True, choices=[*LEARNERS, "random"])
    parser.add_argument("--smoke", action="store_true", help="train buckets only; nothing is written")
    parser.add_argument("--force", action="store_true", help="score the test split again (logged)")
    args = parser.parse_args()
    learner = args.learner

    train_buckets = range(0, 40) if args.smoke else criteo.TRAIN_BUCKETS
    eval_buckets = range(660, 700) if args.smoke else criteo.TEST_BUCKETS
    if eval_buckets.start < criteo.TEST_BUCKETS.start and not args.smoke:
        raise RuntimeError("evaluation buckets overlap the train split")
    repeats = already_scored(learner)
    if repeats and not args.smoke and not args.force:
        print(
            f"{learner} is already in {TEST_LOG.name} ({repeats}x); skipping. --force scores it again (logged)."
        )
        return

    params = {**json.loads(CV_FILE.read_text())["selected"], "n_jobs": N_THREADS, "random_state": SEED}
    config = {
        "learner": learner,
        "params": params if learner != "random" else {"seed": SEED},
        "propensity": PROPENSITY,
        "outcome": OUTCOME,
        "features": criteo.FEATURES,
        "train_buckets": [train_buckets.start, train_buckets.stop - 1],
        "crossfit_folds": N_FOLDS if learner in NEEDS_NUISANCE else None,
    }
    chash = config_hash(config)
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"learner={learner} config={chash} smoke={args.smoke}", flush=True)

    n_train, train_wall, notes = 0, 0.0, []
    model = None
    if learner != "random":
        X, t, y, bucket = load_buckets(train_buckets)
        n_train = len(y)
        print(f"train rows={n_train} treated share={t.mean():.4f} rss={peak_rss_mb():.0f}MiB", flush=True)
        nuisance = None
        if learner in NEEDS_NUISANCE:
            nkey = config_hash({**config, "learner": "nuisance"})
            nuisance, nuisance_wall, cached = shared_nuisance(X, t, y, bucket, params, nkey)
            train_wall += nuisance_wall
            notes.append(
                f"train time includes {nuisance_wall:.0f}s for {N_FOLDS}-fold cross-fitted mu0/mu1"
                + (" (fitted by an earlier process, shared across X/DR/R)" if cached else "")
            )
            print(f"nuisance wall={nuisance_wall:.1f}s cached={cached}", flush=True)
        start = time.perf_counter()
        model = make_learner(learner, params, propensity=PROPENSITY).fit(X, t, y, nuisance=nuisance)
        train_wall += time.perf_counter() - start
        print(f"fit done train_wall={train_wall:.1f}s rss={peak_rss_mb():.0f}MiB", flush=True)
        del X, t, y, bucket, nuisance

    X, t, y, bucket = load_buckets(eval_buckets)
    n_eval = len(y)
    if not args.smoke:
        append_test_log(
            {
                "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "learner": learner,
                "config_hash": chash,
                "outcome": OUTCOME,
                "commit": git_commit(),
                "n_train": n_train,
                "n_test": n_eval,
            }
        )
    start = time.perf_counter()
    if model is None:
        score = np.random.default_rng(SEED).random(n_eval).astype(np.float32)
    else:
        score = model.predict_uplift(X)
    score_wall = time.perf_counter() - start
    del X
    print(f"scored rows={n_eval} in {score_wall:.1f}s", flush=True)

    stats = metrics.bucket_grid_stats(y, score, t, bucket, n_bins=N_BINS)
    if not args.smoke:
        np.save(CACHE / f"scores_{learner}.npy", score)
        np.savez(CACHE / f"stats_{learner}.npz", buckets=stats.buckets, counts=stats.counts)

    point = metrics.point_metrics(y, score, t, propensity=PROPENSITY)
    grid = metrics.grid_metrics(stats, propensity=PROPENSITY)
    reps = metrics.bootstrap_replicates(stats, propensity=PROPENSITY, n_boot=N_BOOT, seed=BOOT_SEED)
    wall, rss = train_wall, peak_rss_mb()
    subset = f"{'train' if args.smoke else 'test'}_buckets_{eval_buckets.start}-{eval_buckets.stop - 1}"
    base = {
        "phase": "P6",
        "dataset": "criteo",
        "subset": subset,
        "n": n_eval,
        "estimator_or_model": learner,
        "backend": "numpy" if model is None else "lightgbm",
        "wall_s": wall,
        "peak_rss_mb": rss,
    }
    interval = {"sims": N_BOOT, "seed_start": BOOT_SEED, "seed_end": BOOT_SEED}
    common_note = f"n_train={n_train}; config={chash}; " + "; ".join(notes)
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
        record(f"p6_criteo_{learner}", rows)
    print(f"peak_rss={rss:.0f}MiB DONE", flush=True)


if __name__ == "__main__":
    main()
