"""Policy-value curves and CATE calibration deciles from the test scores cached by P6.

    uv run python scripts/p6_curves.py                     # T, TO, X, DR and random
    uv run python scripts/p6_curves.py --learners T DR

Reads the test outcomes once (``p6_criteo.load_buckets(criteo.TEST_BUCKETS)``) together with the
scores that ``scripts/p6_criteo.py`` cached for each learner (``scores_<learner>.npy``, same row
order; the row count must match). No model is fitted or chosen here, but the test split is read
again, so one line goes to ``results/p6_test_log.csv`` (learner ``curves(<learners>)``) before
anything is computed from the outcomes, and a second run is refused unless ``--force``. The
alignment of scores and outcomes is checked by recomputing ``policy_top20`` and matching the
value recorded in ``results/rows/p6_criteo_<learner>.csv``.

Ties. Several learners give one score to a large share of users (TO and DR: one value for 38.6%
of the test split), and the Criteo file is laid out in long runs of one treatment arm, so a
rank group cut inside a tie block by row order would hold one arm on one side and the other arm
on the other. Both curves below therefore rank ties in a fixed pseudo-random order
(:func:`tie_safe_order`, seed 0): a split tie block then has both arms mixed on both sides, and
"treat the top k%" means treating a random share of the tied users, which is what a practitioner
with a tied score would do.

(a) Policy-value curve: Horvitz-Thompson value (known propensity 0.85) of "treat the top k% by
    score, nobody else" for k = 5, 10, ..., 100, in visits per 1,000 users; k = 100 is treat-all
    and treat-none is the other reference. Without ties at the cut the point equals
    :func:`liftcast.hte.metrics.policy_value`. Intervals are the 95% percentile bucket bootstrap
    (1,000 replicates, seed 0, the 300 test buckets) with the top sets held fixed, computed from
    per-bucket sums over the 20 rank bands.
(b) CATE calibration: users are split into ten equal-count rank groups of predicted uplift
    (decile 01 = highest predicted). Per decile: the mean predicted uplift and the observed
    uplift, the treated visit rate minus the control visit rate inside the decile. With a
    constant design propensity the inverse-probability weights are constant within each arm, so
    this difference of arm means *is* the IPW estimate. Intervals are the same bucket bootstrap
    from per-bucket, per-decile sums. The calibration slope is the least-squares slope of observed
    on predicted across the ten deciles, weighted by users.

Every number is a row of ``results/rows/p6_curves.csv``.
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
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from liftcast.data import criteo
from liftcast.data.paths import DATA_ROOT, RESULTS
from liftcast.hte import metrics
from liftcast.report.record import git_commit, peak_rss_mb, record

SCRIPTS = Path(__file__).resolve().parent


def load_script(name: str) -> Any:
    """Import ``scripts/<name>.py`` as a module (scripts are not a package)."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


p6_criteo = load_script("p6_criteo")

PROPENSITY = p6_criteo.PROPENSITY
OUTCOME = p6_criteo.OUTCOME
N_BOOT, BOOT_SEED = p6_criteo.N_BOOT, p6_criteo.BOOT_SEED
CACHE = DATA_ROOT / "cache" / "p6"
DEFAULT_LEARNERS = ["T", "TO", "X", "DR", "random"]
FRACTIONS: NDArray[np.float64] = np.round(np.arange(1, 21) * 0.05, 2)
"""Targeting depths of the policy curve: 0.05, 0.10, ..., 1.00."""
N_DECILES = 10
PER_THOUSAND = 1000.0
Array = NDArray[np.float64]


TIE_SEED = 0
"""Seed of the fixed pseudo-random order in which tied scores are ranked."""


def tie_safe_order(score: ArrayLike, *, seed: int = TIE_SEED) -> NDArray[np.intp]:
    """Row order from the highest score down, ties in a fixed pseudo-random order.

    :mod:`liftcast.hte.metrics` ranks ties in reverse row order, which is harmless for Qini
    (its curve points sit at the end of tie blocks) but not for groups cut *inside* a tie block:
    the Criteo file is laid out in long runs of one treatment arm, so a block split by row order
    has one arm on each side. A seeded permutation as the secondary key keeps both arms mixed on
    both sides, which is also what "treat a random share of the tied users" means as a policy.
    """
    s_arr = np.asarray(score, dtype=np.float64)
    perm = np.random.default_rng(seed).permutation(s_arr.size)
    return np.lexsort((perm, -s_arr))


def _ratio(num: Array, den: Array) -> Array:
    return np.divide(num, den, out=np.zeros(np.broadcast_shapes(num.shape, den.shape)), where=den != 0)


def _arrays(y: ArrayLike, score: ArrayLike, t: ArrayLike) -> tuple[Array, Array, NDArray[np.bool_]]:
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(score, dtype=np.float64)
    t_arr = np.asarray(t)
    if y_arr.ndim != 1 or s_arr.shape != y_arr.shape or t_arr.shape != y_arr.shape:
        raise ValueError("y, score and t must be 1-D arrays of the same length")
    if not np.isin(t_arr, (0, 1)).all():
        raise ValueError("t must be coded 0 (control) / 1 (treated)")
    return y_arr, s_arr, t_arr == 1


def rank_edges(n: int, fractions: ArrayLike) -> list[int]:
    """Positions ``int(n * k)`` that close the top fraction ``k`` (the count :mod:`metrics` uses)."""
    return [int(n * float(k)) for k in fractions]


def group_sums(
    y: ArrayLike,
    score: ArrayLike,
    t: ArrayLike,
    bucket: ArrayLike,
    *,
    edges: list[int],
    order: NDArray[np.intp] | None = None,
) -> tuple[NDArray[np.int64], Array]:
    """Per-bucket sums ``[n, sum_score, n_t, y_t, n_c, y_c]`` for consecutive rank groups.

    ``edges`` are increasing positions in ``order`` (highest score first); group ``g`` holds the
    positions from ``edges[g - 1]`` (0 for the first group) up to ``edges[g]``, and anything past
    the last edge forms one more group. Returns the bucket labels and ``(n_buckets, n_groups, 6)``.
    """
    y_arr, s_arr, treated = _arrays(y, score, t)
    bucket_arr = np.asarray(bucket)
    if bucket_arr.shape != y_arr.shape:
        raise ValueError("bucket must have one label per row")
    n = y_arr.size
    if order is None:
        order = tie_safe_order(s_arr)
    position = np.empty(n, dtype=np.int64)
    position[order] = np.arange(n)
    group = np.searchsorted(np.asarray(edges), position, side="right")
    n_groups = len(edges) + 1
    labels, bucket_idx = np.unique(bucket_arr, return_inverse=True)
    cell = bucket_idx * n_groups + group
    size = labels.size * n_groups
    weights = (
        np.ones(n),
        s_arr,
        treated,
        np.where(treated, y_arr, 0.0),
        ~treated,
        np.where(treated, 0.0, y_arr),
    )
    columns = [np.bincount(cell, weights=w, minlength=size) for w in weights]
    return labels.astype(np.int64), np.stack(columns, axis=-1).reshape(labels.size, n_groups, 6)


def policy_from_sums(sums: Array, *, propensity: float) -> dict[str, Array]:
    """Policy curve, treat-all and treat-none per user from ``(..., n_bands, 6)`` rank-band sums.

    Band ``j`` ends where the top fraction ``fractions[j]`` ends, so the value at that depth
    treats bands ``0..j`` and leaves the rest untreated:
    ``V = (sum y_t(treated bands) / e + sum y_c(untreated bands) / (1 - e)) / n``.
    """
    e = metrics._validate_propensity(propensity)
    cum = np.cumsum(sums, axis=-2)
    totals = cum[..., -1, :]
    n = totals[..., 0]
    curve = (cum[..., 3] / e + (totals[..., None, 5] - cum[..., 5]) / (1.0 - e)) / n[..., None]
    return {"curve": curve, "treat_all": totals[..., 3] / e / n, "treat_none": totals[..., 5] / (1.0 - e) / n}


def policy_curve(
    y: ArrayLike, score: ArrayLike, t: ArrayLike, *, propensity: float, fractions: Array = FRACTIONS
) -> Array:
    """Horvitz-Thompson value per user of "treat the top fraction ``k``" for every ``k``, row resolution.

    The top set is the first ``int(n * k)`` rows of :func:`tie_safe_order`; without tied scores
    at the cut this is exactly :func:`liftcast.hte.metrics.policy_value`, and ``k = 1`` is treat-all.
    """
    y_arr, s_arr, treated = _arrays(y, score, t)
    bands = np.zeros(y_arr.size, dtype=np.int64)
    _, sums = group_sums(
        y_arr, s_arr, treated.astype(np.int8), bands, edges=rank_edges(y_arr.size, fractions)
    )
    return policy_from_sums(sums.sum(axis=0)[: len(fractions)], propensity=propensity)["curve"]


def decile_sums(
    y: ArrayLike, score: ArrayLike, t: ArrayLike, bucket: ArrayLike, *, n_deciles: int = N_DECILES
) -> tuple[NDArray[np.int64], Array]:
    """Per-bucket, per-decile sums ``[n, sum_score, n_t, y_t, n_c, y_c]``; decile 0 = highest scores.

    Deciles are equal-count groups of :func:`tie_safe_order` fixed on the whole sample, so in a
    bootstrap replicate a decile keeps its members and its user count varies.
    """
    if n_deciles < 2:
        raise ValueError("need at least two groups")
    n = np.asarray(y).size
    return group_sums(y, score, t, bucket, edges=[int(n * d / n_deciles) for d in range(1, n_deciles)])


def calibration(sums: Array) -> dict[str, Array]:
    """Predicted and observed uplift per decile and the user-weighted slope and intercept.

    ``sums`` is ``(..., n_deciles, 6)`` as :func:`decile_sums` returns per bucket, summed over
    buckets (leading axes index bootstrap replicates). Observed uplift is ``y_t / n_t - y_c / n_c``
    within the decile; the slope regresses observed on predicted across deciles with the user
    count as weight.
    """
    n, s, n_t, y_t, n_c, y_c = (sums[..., j] for j in range(6))
    pred = _ratio(s, n)
    obs = _ratio(y_t, n_t) - _ratio(y_c, n_c)
    w = n / n.sum(axis=-1, keepdims=True)
    pred_bar = (w * pred).sum(axis=-1, keepdims=True)
    obs_bar = (w * obs).sum(axis=-1, keepdims=True)
    slope = (w * (pred - pred_bar) * (obs - obs_bar)).sum(axis=-1) / (w * (pred - pred_bar) ** 2).sum(axis=-1)
    intercept = obs_bar[..., 0] - slope * pred_bar[..., 0]
    overall = _ratio(y_t.sum(axis=-1), n_t.sum(axis=-1)) - _ratio(y_c.sum(axis=-1), n_c.sum(axis=-1))
    return {"pred": pred, "obs": obs, "n": n, "slope": slope, "intercept": intercept, "overall": overall}


def curve_rows(
    y: ArrayLike,
    score: ArrayLike,
    t: ArrayLike,
    bucket: ArrayLike,
    *,
    learner: str,
    propensity: float = PROPENSITY,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    base: dict[str, Any] | None = None,
    note: str = "",
) -> list[dict[str, Any]]:
    """All result rows for one learner: the policy curve (per 1,000 users) and the calibration deciles."""
    y_arr, s_arr, treated = _arrays(y, score, t)
    t_arr = treated.astype(np.int8)
    n = y_arr.size
    base = {
        "phase": "P6",
        "dataset": "criteo",
        "subset": "test_buckets_700-999",
        "n": n,
        "estimator_or_model": learner,
        "backend": "numpy",
        **(base or {}),
    }
    interval = {"sims": n_boot, "seed_start": seed, "seed_end": seed}
    order = tie_safe_order(s_arr)
    rows: list[dict[str, Any]] = []

    # (a) policy curve
    labels, band_sums = group_sums(y_arr, s_arr, t_arr, bucket, edges=rank_edges(n, FRACTIONS), order=order)
    band_sums = band_sums[:, : FRACTIONS.size]  # the last edge is n: nothing lies past it
    weights = metrics.bootstrap_weights(labels.size, n_boot, seed)
    point = policy_from_sums(band_sums.sum(axis=0), propensity=propensity)
    reps = policy_from_sums(np.tensordot(weights, band_sums, axes=1), propensity=propensity)
    low, high = metrics.percentile_interval(reps["curve"])
    policy_note = (
        f"IPW mean visits per 1,000 users when only the top k% by score are treated (window = k, known "
        f"propensity {propensity}; tied scores at the cut ranked in a fixed pseudo-random order, seed "
        f"{TIE_SEED}); CI = percentile bucket bootstrap over {labels.size} buckets with the top sets fixed"
    )
    for j, k in enumerate(FRACTIONS):
        rows.append(
            {
                **base,
                "metric": f"policy_value_top{round(100 * k):02d}",
                "window": f"{k:.2f}",
                "value": PER_THOUSAND * float(point["curve"][j]),
                "ci_low": PER_THOUSAND * float(low[j]),
                "ci_high": PER_THOUSAND * float(high[j]),
                **interval,
                "notes": f"{policy_note}; {note}",
            }
        )
    for name in ("treat_all", "treat_none"):
        lo, hi = metrics.percentile_interval(reps[name])
        rows.append(
            {
                **base,
                "metric": f"policy_value_{name}",
                "value": PER_THOUSAND * float(point[name]),
                "ci_low": PER_THOUSAND * float(lo),
                "ci_high": PER_THOUSAND * float(hi),
                **interval,
                "notes": f"IPW mean visits per 1,000 users under {name.replace('_', '-')}; {note}",
            }
        )
    peak = int(np.argmax(point["curve"]))
    rows.append(
        {
            **base,
            "metric": "policy_value_peak_fraction",
            "value": float(FRACTIONS[peak]),
            "notes": f"targeting depth with the highest policy value ({PER_THOUSAND * point['curve'][peak]:.4f} "
            f"per 1,000 users); {note}",
        }
    )

    # (b) calibration deciles
    _, sums = group_sums(
        y_arr, s_arr, t_arr, bucket, edges=rank_edges(n, np.arange(1, N_DECILES) / N_DECILES), order=order
    )
    cal = calibration(sums.sum(axis=0))
    cal_reps = calibration(np.tensordot(weights, sums, axes=1))
    calib_note = (
        f"decile 01 = highest predicted uplift, equal-count rank groups on the whole test sample (ties in a "
        f"fixed pseudo-random order, seed {TIE_SEED}); observed = treated visit rate minus control visit rate "
        f"inside the decile (IPW with constant weights); CI = percentile bucket bootstrap over {labels.size} "
        f"buckets; {note}"
    )
    for d in range(N_DECILES):
        tag = f"calib_decile_{d + 1:02d}"
        for kind in ("pred", "obs"):
            lo, hi = metrics.percentile_interval(cal_reps[kind][:, d])
            rows.append(
                {
                    **base,
                    "metric": f"{tag}_{kind}",
                    "window": f"{d + 1:02d}",
                    "value": float(cal[kind][d]),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    **interval,
                    "notes": calib_note,
                }
            )
        rows.append(
            {
                **base,
                "metric": f"{tag}_n",
                "window": f"{d + 1:02d}",
                "value": float(cal["n"][d]),
                "notes": calib_note,
            }
        )
    for name, metric_name, text in (
        (
            "slope",
            "calib_slope",
            "least-squares slope of observed on predicted across the 10 deciles, weighted by users",
        ),
        ("intercept", "calib_intercept", "intercept of the same fit"),
        (
            "overall",
            "calib_overall_obs",
            "treated minus control visit rate over all test users (treat-all's average uplift)",
        ),
    ):
        lo, hi = metrics.percentile_interval(cal_reps[name])
        rows.append(
            {
                **base,
                "metric": metric_name,
                "value": float(cal[name]),
                "ci_low": float(lo),
                "ci_high": float(hi),
                **interval,
                "notes": f"{text}; {calib_note}",
            }
        )
    gap = np.abs(cal["obs"] - cal["pred"])
    worst = int(np.argmax(gap))
    rows.append(
        {
            **base,
            "metric": "calib_worst_gap",
            "window": f"{worst + 1:02d}",
            "value": float(gap[worst]),
            "notes": f"largest |observed - predicted| over the deciles (window = that decile); {calib_note}",
        }
    )
    below = np.flatnonzero(cal["obs"] < cal["overall"])
    rows.append(
        {
            **base,
            "metric": "calib_first_decile_below_overall",
            "value": float(below[0] + 1) if below.size else float("nan"),
            "notes": "first decile (from the highest predicted) whose observed uplift is below the overall "
            f"treated-minus-control visit rate; NaN if none; {calib_note}",
        }
    )
    return rows


def check_alignment(learner: str, y: Array, score: Array, t: Array, propensity: float) -> float:
    """Recompute ``policy_top20`` at row resolution and match the value ``p6_criteo.py`` recorded."""
    recorded = pd.read_csv(RESULTS / "rows" / f"p6_criteo_{learner}.csv")
    expected = float(recorded.loc[recorded["metric"] == "policy_top20", "value"].iloc[0])
    got = metrics.policy_value(y, score, t, k=0.2, propensity=propensity).top_k
    if not np.isclose(got, expected, rtol=1e-9, atol=0.0):
        raise RuntimeError(
            f"{learner}: cached scores do not reproduce policy_top20 ({got!r} vs {expected!r})"
        )
    return got


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--learners", nargs="+", default=DEFAULT_LEARNERS)
    parser.add_argument("--force", action="store_true", help="read the test split again (logged)")
    args = parser.parse_args()
    learners = list(args.learners)
    log_name = f"curves({','.join(learners)})"
    repeats = p6_criteo.already_scored(log_name)
    if repeats and not args.force:
        print(
            f"{log_name} is already in {p6_criteo.TEST_LOG.name} ({repeats}x); skipping. --force runs it again."
        )
        return
    for learner in learners:
        path = CACHE / f"scores_{learner}.npy"
        if not path.exists():
            raise SystemExit(f"missing {path}; run scripts/p6_criteo.py --learner {learner} first")
    config = {
        "learners": learners,
        "fractions": FRACTIONS.tolist(),
        "n_deciles": N_DECILES,
        "decile_order": "highest predicted first",
        "tie_order": f"pseudo-random, seed {TIE_SEED}",
        "observed_uplift": "treated mean minus control mean within the decile",
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "propensity": PROPENSITY,
        "outcome": OUTCOME,
    }
    chash = p6_criteo.config_hash(config)
    start = time.perf_counter()
    print(f"{log_name} config={chash}", flush=True)

    _, t, y, bucket = p6_criteo.load_buckets(criteo.TEST_BUCKETS)
    n = y.size
    p6_criteo.append_test_log(
        {
            "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "learner": log_name,
            "config_hash": chash,
            "outcome": OUTCOME,
            "commit": git_commit(),
            "n_train": 0,
            "n_test": n,
        }
    )
    print(f"test rows={n}; log line appended", flush=True)

    rows: list[dict[str, Any]] = []
    for learner in learners:
        score = np.load(CACHE / f"scores_{learner}.npy")
        if score.shape != (n,):
            raise RuntimeError(f"{learner}: {score.shape[0]} cached scores for {n} test rows")
        check_alignment(learner, y, score, t, PROPENSITY)
        new = curve_rows(
            y,
            score,
            t,
            bucket,
            learner=learner,
            base={"wall_s": time.perf_counter() - start, "peak_rss_mb": peak_rss_mb()},
            note=f"config={chash}",
        )
        rows += new
        by_metric = {row["metric"]: row for row in new}
        print(
            f"  {learner}: policy top20 {by_metric['policy_value_top20']['value']:.3f} "
            f"[{by_metric['policy_value_top20']['ci_low']:.3f}, {by_metric['policy_value_top20']['ci_high']:.3f}] "
            f"treat-all {by_metric['policy_value_treat_all']['value']:.3f} "
            f"peak at {by_metric['policy_value_peak_fraction']['value']:.2f}; "
            f"calib slope {by_metric['calib_slope']['value']:.3f} "
            f"[{by_metric['calib_slope']['ci_low']:.3f}, {by_metric['calib_slope']['ci_high']:.3f}] "
            f"worst gap {by_metric['calib_worst_gap']['value']:.4f} (decile {by_metric['calib_worst_gap']['window']})",
            flush=True,
        )
    record("p6_curves", rows)
    print(
        f"{len(rows)} rows; wall={time.perf_counter() - start:.1f}s peak_rss={peak_rss_mb():.0f}MiB DONE",
        flush=True,
    )


if __name__ == "__main__":
    main()
