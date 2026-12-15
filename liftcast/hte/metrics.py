"""Ranking metrics for uplift models, with bootstrap intervals that resample hash buckets.

An uplift model is judged by the *order* it puts users in: target the highest scores first and
count how much of the incremental outcome arrives early. All curves below walk down that order.
With ``n_t(k), y_t(k)`` the number of treated users and their summed outcome among the first
``k`` users, and ``n_c(k), y_c(k)`` the same for control:

``qini(k)   = y_t(k) - y_c(k) * n_t(k) / n_c(k)``
    incremental outcomes among the targeted treated users (Radcliffe 2007);
``uplift(k) = (y_t(k) / n_t(k) - y_c(k) / n_c(k)) * k``
    difference in mean outcome among the first ``k``, scaled to ``k`` users.

A ratio with a zero denominator counts as zero. Curve points sit at the *end of each block of
tied scores* (ties cannot be ordered) and every curve starts at ``(0, 0)``.

The Qini coefficient and AUUC are areas under those curves (trapezoid rule on the user count),
minus the area under the straight line from ``(0, 0)`` to the curve's end point (random
targeting), divided by the same quantity for a "perfect" ordering:

* Qini: treated responders first, control responders last (the ``negative_effect=True``
  convention of scikit-uplift);
* AUUC: treated responders, then control non-responders, then the two remaining groups with the
  larger one first.

These are exactly the conventions of ``sklift.metrics.qini_auc_score`` and ``uplift_auc_score``
(gate G9 checks equality to 1e-6 relative). Neither "perfect" ordering is attainable, because
it sorts on the outcome itself, so on real data both scores are small positive numbers. Compare
them between models on the same data, not to 1.

The policy value uses the *known* assignment probability ``e`` (0.85 in the Criteo experiment,
set by design and never estimated). For the policy "treat the top fraction ``k`` by score,
nobody else", with ``pi_i`` in {0, 1} the policy's choice for user ``i``,

``V(pi) = (1 / n) * sum_i Y_i * (pi_i * T_i / e + (1 - pi_i) * (1 - T_i) / (1 - e))``

is the Horvitz-Thompson estimate of the mean outcome per user had the policy been run:
a user counts only when the experiment happened to assign what the policy would have, and is
weighted up by the inverse probability of that assignment. ``pi = 1`` gives treat-all and
``pi = 0`` treat-none. The share of incremental outcomes captured by the top ``k`` is
``(V(top k) - V(none)) / (V(all) - V(none))``.

Confidence intervals resample the hash *buckets* of the test split with replacement, not the
rows. :func:`bucket_grid_stats` reduces each bucket to counts on a fixed quantile grid of the
score, so one bootstrap replicate is a weighted sum of small arrays, and two models evaluated
on the same replicates give a paired interval for their difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]
Curve = Literal["qini", "uplift"]

TOP_FRACTIONS: tuple[float, ...] = (0.10, 0.20, 0.30)
"""Targeting depths for uplift@k."""
POLICY_FRACTION = 0.20
"""Depth of the "treat the top k" policy."""
CURVE_FRACTIONS: Array = np.round(np.linspace(0.05, 1.0, 20), 2)
"""Population fractions at which the Qini curve is reported."""


def _validate(y: ArrayLike, score: ArrayLike, t: ArrayLike) -> tuple[Array, Array, NDArray[np.bool_]]:
    y_arr, s_arr, t_arr = np.asarray(y, dtype=np.float64), np.asarray(score), np.asarray(t)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("y must be a non-empty 1-D array")
    if s_arr.shape != y_arr.shape or t_arr.shape != y_arr.shape:
        raise ValueError("y, score and t must have the same length")
    if not np.isin(t_arr, (0, 1)).all():
        raise ValueError("t must be coded 0 (control) / 1 (treated)")
    if not np.isfinite(s_arr).all():
        raise ValueError("score contains NaN or infinite values")
    treated = t_arr == 1
    if treated.all() or not treated.any():
        raise ValueError("both arms must be present")
    return y_arr, s_arr.astype(np.float64), treated


def _require_binary(y: Array) -> None:
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("the normalised scores need a 0/1 outcome (the perfect ordering sorts on it)")


def _validate_propensity(propensity: float) -> float:
    if not 0.0 < propensity < 1.0:
        raise ValueError(f"propensity must be strictly between 0 and 1, got {propensity}")
    return float(propensity)


def _descending(score: Array) -> NDArray[np.intp]:
    """Row order from highest to lowest score; ties in reverse row order, as scikit-uplift does."""
    return np.argsort(score, kind="stable")[::-1]


def _cumulative_counts(y: Array, score: Array, treated: NDArray[np.bool_]) -> Array:
    """``(K, 4)`` cumulative ``[n_t, y_t, n_c, y_c]`` at the end of each block of tied scores."""
    order = _descending(score)
    y, score, treated = y[order], score[order], treated[order]
    ends = np.r_[np.flatnonzero(np.diff(score)), score.size - 1]
    n_t = np.cumsum(treated, dtype=np.float64)[ends]
    y_t = np.cumsum(np.where(treated, y, 0.0))[ends]
    y_c = np.cumsum(np.where(treated, 0.0, y))[ends]
    return np.stack([n_t, y_t, ends + 1.0 - n_t, y_c], axis=-1)


def _ratio(num: Array, den: Array) -> Array:
    return np.divide(num, den, out=np.zeros(np.broadcast_shapes(num.shape, den.shape)), where=den != 0)


def _curve_values(cum: Array, kind: Curve) -> tuple[Array, Array]:
    """Targeted-user counts and curve values from ``(..., K, 4)`` cumulative counts."""
    n_t, y_t, n_c, y_c = (cum[..., j] for j in range(4))
    if kind == "qini":
        return n_t + n_c, y_t - y_c * _ratio(n_t, n_c)
    return n_t + n_c, (_ratio(y_t, n_t) - _ratio(y_c, n_c)) * (n_t + n_c)


def _area(x: Array, values: Array) -> Array:
    """Trapezoid area along the last axis of a curve that starts at ``(0, 0)``."""
    zero = np.zeros((*x.shape[:-1], 1))
    x, values = np.concatenate([zero, x], axis=-1), np.concatenate([zero, values], axis=-1)
    return 0.5 * np.sum(np.diff(x, axis=-1) * (values[..., 1:] + values[..., :-1]), axis=-1)


def _perfect_counts(totals: Array, kind: Curve) -> Array:
    """Cumulative counts of the perfect ordering, from the four totals ``[n_t, y_t, n_c, y_c]``.

    The perfect orderings only depend on the 2x2 table of arm by outcome, so their curves have
    three (Qini) or four (uplift) points. Empty groups give repeated points of zero width.
    """
    n_t, y_t, n_c, y_c = (totals[..., j] for j in range(4))
    zero = np.zeros_like(n_t)
    treated_responders = np.stack([y_t, y_t, zero, zero], axis=-1)
    if kind == "qini":
        middle = [np.stack([n_t, y_t, n_c - y_c, zero], axis=-1)]
    else:
        control_first = (y_c > n_t - y_t)[..., None]
        plus_control_non = np.stack([y_t, y_t, n_c - y_c, zero], axis=-1)
        plus_control_resp = np.stack([y_t, y_t, n_c, y_c], axis=-1)
        plus_treated_non = np.stack([n_t, y_t, n_c - y_c, zero], axis=-1)
        middle = [plus_control_non, np.where(control_first, plus_control_resp, plus_treated_non)]
    return np.stack([treated_responders, *middle, totals], axis=-2)


def _normalised_area(cum: Array, kind: Curve) -> Array:
    """(model area - random area) / (perfect area - random area) for ``(..., K, 4)`` counts."""
    x, values = _curve_values(cum, kind)
    random_area = 0.5 * x[..., -1] * values[..., -1]
    perfect = _area(*_curve_values(_perfect_counts(cum[..., -1, :], kind), kind))
    return (_area(x, values) - random_area) / (perfect - random_area)


def uplift_curve(y: ArrayLike, score: ArrayLike, t: ArrayLike) -> tuple[Array, Array]:
    """Uplift curve ``(y_t / n_t - y_c / n_c) * k`` at every distinct score threshold.

    Returns the number of targeted users ``k`` and the curve value, both starting at 0.
    """
    counts, values = _curve_values(_cumulative_counts(*_validate(y, score, t)), "uplift")
    return np.r_[0.0, counts], np.r_[0.0, values]


def qini_curve(y: ArrayLike, score: ArrayLike, t: ArrayLike) -> tuple[Array, Array]:
    """Qini curve ``y_t - y_c * n_t / n_c`` at every distinct score threshold.

    Returns the number of targeted users ``k`` and the curve value, both starting at 0.
    """
    counts, values = _curve_values(_cumulative_counts(*_validate(y, score, t)), "qini")
    return np.r_[0.0, counts], np.r_[0.0, values]


def qini_coefficient(y: ArrayLike, score: ArrayLike, t: ArrayLike) -> float:
    """Normalised area between the Qini curve and random targeting (0/1 outcome).

    Equals ``sklift.metrics.qini_auc_score(y, score, t)``: 0 for random targeting, 1 for the
    ordering "treated responders first, control responders last".
    """
    y_arr, s_arr, treated = _validate(y, score, t)
    _require_binary(y_arr)
    return float(_normalised_area(_cumulative_counts(y_arr, s_arr, treated), "qini"))


def auuc(y: ArrayLike, score: ArrayLike, t: ArrayLike) -> float:
    """Normalised area between the uplift curve and random targeting (0/1 outcome).

    Equals ``sklift.metrics.uplift_auc_score(y, score, t)``.
    """
    y_arr, s_arr, treated = _validate(y, score, t)
    _require_binary(y_arr)
    return float(_normalised_area(_cumulative_counts(y_arr, s_arr, treated), "uplift"))


def _top_mask(score: Array, k: float) -> NDArray[np.bool_]:
    if not 0.0 < k < 1.0:
        raise ValueError(f"k must be a fraction strictly between 0 and 1, got {k}")
    mask = np.zeros(score.size, dtype=bool)
    mask[_descending(score)[: int(score.size * k)]] = True
    return mask


def uplift_at_k(y: ArrayLike, score: ArrayLike, t: ArrayLike, k: float) -> float:
    """Difference in mean outcome, treated minus control, among the top fraction ``k`` by score.

    The top ``int(n * k)`` rows are taken (scikit-uplift's ``strategy="overall"``).
    """
    y_arr, s_arr, treated = _validate(y, score, t)
    top = _top_mask(s_arr, k)
    if not (top & treated).any() or not (top & ~treated).any():
        raise ValueError(f"the top {k:.0%} does not contain both arms")
    return float(y_arr[top & treated].mean() - y_arr[top & ~treated].mean())


@dataclass(frozen=True)
class PolicyValue:
    """Horvitz-Thompson values (mean outcome per user) of three targeting policies."""

    top_k: float
    treat_all: float
    treat_none: float

    @property
    def captured_share(self) -> float:
        """Share of the incremental outcomes of treat-all that the top-k policy keeps."""
        return (self.top_k - self.treat_none) / (self.treat_all - self.treat_none)


def policy_value(
    y: ArrayLike, score: ArrayLike, t: ArrayLike, *, k: float = POLICY_FRACTION, propensity: float
) -> PolicyValue:
    """Inverse-probability-weighted value of "treat the top fraction ``k`` by score, nobody else".

    ``propensity`` is the known design probability of treatment; it is a constant, not a model.
    """
    y_arr, s_arr, treated = _validate(y, score, t)
    e = _validate_propensity(propensity)
    top = _top_mask(s_arr, k)
    n = y_arr.size
    all_value = y_arr[treated].sum() / e / n
    none_value = y_arr[~treated].sum() / (1.0 - e) / n
    top_value = (y_arr[top & treated].sum() / e + y_arr[~top & ~treated].sum() / (1.0 - e)) / n
    return PolicyValue(float(top_value), float(all_value), float(none_value))


def point_metrics(y: ArrayLike, score: ArrayLike, t: ArrayLike, *, propensity: float) -> dict[str, float]:
    """Every scalar metric on the full sample, at row resolution (0/1 outcome)."""
    policy = policy_value(y, score, t, propensity=propensity)
    out = {"qini": qini_coefficient(y, score, t), "auuc": auuc(y, score, t)}
    out |= {f"uplift@{round(100 * k)}": uplift_at_k(y, score, t, k) for k in TOP_FRACTIONS}
    return out | {
        "policy_top20": policy.top_k,
        "policy_treat_all": policy.treat_all,
        "policy_treat_none": policy.treat_none,
        "policy_top20_minus_treat_all": policy.top_k - policy.treat_all,
        "captured_top20": policy.captured_share,
    }


@dataclass(frozen=True)
class BucketStats:
    """Per-bucket sufficient statistics of one score on a fixed quantile grid.

    ``counts[b, g]`` holds ``[n_t, y_t, n_c, y_c]`` for bucket ``b`` and score bin ``g``; bin 0
    has the highest scores. The bin edges are quantiles of the score over the *whole* sample and
    stay fixed across bootstrap replicates, so "the top 20%" in a replicate means "above the
    score threshold that cut off 20% of the original sample".
    """

    buckets: NDArray[np.int64]
    counts: Array

    def __post_init__(self) -> None:
        if self.counts.ndim != 3 or self.counts.shape[0] != self.buckets.size or self.counts.shape[2] != 4:
            raise ValueError("counts must have shape (n_buckets, n_bins, 4)")

    @property
    def fractions(self) -> Array:
        """Cumulative share of the whole sample at the lower edge of each bin."""
        per_bin = self.counts[..., 0].sum(axis=0) + self.counts[..., 2].sum(axis=0)
        return np.cumsum(per_bin) / per_bin.sum()

    def cut(self, fraction: float) -> int:
        """Index of the bin whose cumulative sample share is closest to ``fraction``."""
        return int(np.argmin(np.abs(self.fractions - fraction)))


def bucket_grid_stats(
    y: ArrayLike, score: ArrayLike, t: ArrayLike, bucket: ArrayLike, *, n_bins: int = 1000
) -> BucketStats:
    """Reduce row-level data to :class:`BucketStats`.

    Scores are cut at the ``1 / n_bins`` quantiles of the pooled sample (duplicate edges, which
    heavily tied scores produce, are merged). Within a bin the score is treated as tied, so the
    grid metrics are the exact metrics of the score coarsened to at most ``n_bins`` levels.
    """
    y_arr, s_arr, treated = _validate(y, score, t)
    bucket_arr = np.asarray(bucket)
    if bucket_arr.shape != y_arr.shape:
        raise ValueError("bucket must have one label per row")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    edges = np.unique(np.quantile(s_arr, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
    # searchsorted counts the edges <= score: 0 for the lowest scores. Flip so bin 0 is the top.
    bins = edges.size - np.searchsorted(edges, s_arr, side="right")
    labels, bucket_idx = np.unique(bucket_arr, return_inverse=True)
    n_grid = edges.size + 1
    cell = bucket_idx * n_grid + bins
    size = labels.size * n_grid
    columns = [
        np.bincount(cell, weights=weights, minlength=size)
        for weights in (treated, np.where(treated, y_arr, 0.0), ~treated, np.where(treated, 0.0, y_arr))
    ]
    counts = np.stack(columns, axis=-1).reshape(labels.size, n_grid, 4)
    return BucketStats(buckets=labels.astype(np.int64), counts=counts)


def _grid_metrics(counts: Array, stats: BucketStats, propensity: float) -> dict[str, Array]:
    """All metrics from ``(..., n_bins, 4)`` pooled counts; leading axes index replicates."""
    e = _validate_propensity(propensity)
    cum = np.cumsum(counts, axis=-2)
    totals = cum[..., -1, :]
    n = totals[..., 0] + totals[..., 2]
    out = {"qini": _normalised_area(cum, "qini"), "auuc": _normalised_area(cum, "uplift")}
    for k in TOP_FRACTIONS:
        top = cum[..., stats.cut(k), :]
        out[f"uplift@{round(100 * k)}"] = _ratio(top[..., 1], top[..., 0]) - _ratio(top[..., 3], top[..., 2])
    top = cum[..., stats.cut(POLICY_FRACTION), :]
    treat_all, treat_none = totals[..., 1] / e / n, totals[..., 3] / (1.0 - e) / n
    top_value = (top[..., 1] / e + (totals[..., 3] - top[..., 3]) / (1.0 - e)) / n
    out |= {
        "policy_top20": top_value,
        "policy_treat_all": treat_all,
        "policy_treat_none": treat_none,
        "policy_top20_minus_treat_all": top_value - treat_all,
        "captured_top20": (top_value - treat_none) / (treat_all - treat_none),
    }
    cuts = [stats.cut(f) for f in CURVE_FRACTIONS]
    out["qini_curve"] = _curve_values(cum[..., cuts, :], "qini")[1] / n[..., None]
    return out


def grid_metrics(stats: BucketStats, *, propensity: float) -> dict[str, Any]:
    """Metrics of the pooled sample at grid resolution.

    Scalars are floats; ``"qini_curve"`` is the Qini curve in incremental outcomes *per user*
    at :data:`CURVE_FRACTIONS` of the sample.
    """
    out = _grid_metrics(stats.counts.sum(axis=0), stats, propensity)
    return {name: (value if value.ndim else float(value)) for name, value in out.items()}


def bootstrap_weights(n_buckets: int, n_boot: int, seed: int) -> Array:
    """``(n_boot, n_buckets)`` multiplicities of each bucket in each resample (multinomial)."""
    if n_buckets < 2 or n_boot < 1:
        raise ValueError("need at least two buckets and one replicate")
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_buckets, np.full(n_buckets, 1.0 / n_buckets), size=n_boot).astype(np.float64)


def bootstrap_replicates(
    stats: BucketStats, *, propensity: float, n_boot: int = 1000, seed: int = 0
) -> dict[str, Array]:
    """Bucket-bootstrap replicates of every grid metric.

    Each replicate draws ``n_buckets`` buckets with replacement and recomputes the metrics from
    the summed counts. Buckets are a hash of the user id, so they are independent groups of
    users and resampling them reproduces the sampling variability of the *evaluation* data.
    It does not include the variability of refitting the model on a new training sample.

    The same ``seed`` gives the same bucket draws for any score on the same buckets, which is
    what makes :func:`paired_difference` paired.
    """
    weights = bootstrap_weights(stats.buckets.size, n_boot, seed)
    return _grid_metrics(np.tensordot(weights, stats.counts, axes=1), stats, propensity)


def paired_difference(
    stats_a: BucketStats, stats_b: BucketStats, *, propensity: float, n_boot: int = 1000, seed: int = 0
) -> dict[str, Array]:
    """Replicates of ``metric(a) - metric(b)`` with both scores evaluated on the same resamples.

    Two models scored on the same users share most of their evaluation noise; differencing
    within a replicate removes it, so this interval is much narrower than what two separate
    intervals suggest.
    """
    if not np.array_equal(stats_a.buckets, stats_b.buckets):
        raise ValueError("paired bootstrap needs both scores on the same buckets")
    reps_a = bootstrap_replicates(stats_a, propensity=propensity, n_boot=n_boot, seed=seed)
    reps_b = bootstrap_replicates(stats_b, propensity=propensity, n_boot=n_boot, seed=seed)
    return {name: reps_a[name] - reps_b[name] for name in reps_a}


def percentile_interval(replicates: Array, alpha: float = 0.05) -> tuple[Array, Array]:
    """Percentile ``1 - alpha`` interval along the first (replicate) axis."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    low, high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2], axis=0)
    return low, high
