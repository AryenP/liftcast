"""The estimator x metric grid evaluated by every Criteo simulation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from liftcast.exp import batch
from liftcast.sim import columns as col

Array = NDArray[np.float64]

GRID = [
    ("welch", "visit"), ("welch", "conversion"),
    ("cuped", "visit"), ("cuped", "conversion"),
    ("cupac", "visit"), ("cupac", "conversion"),
    ("delta", "conversion_per_visit"), ("naive_ratio", "conversion_per_visit"),
    ("srm", "arm_counts"),
]  # fmt: skip


def evaluate(treat: Array, total: Array, treat_share: float) -> dict[tuple[str, str], tuple[Array, Array]]:
    """Effects and standard errors for the whole grid from treated-arm and total column sums.

    Parameters
    ----------
    treat
        ``(runs, N_COLS)`` column sums over the treated units of each simulated experiment.
    total
        ``(N_COLS,)`` or ``(runs, N_COLS)`` column sums over all units in the experiment.
    treat_share
        Designed treatment share, used by the SRM test.

    Returns
    -------
    Mapping ``(estimator, metric) -> (effect, se)``. For the SRM test the "effect" slot holds
    the p-value directly and ``se`` is NaN.
    """
    ctrl = total - treat
    t, c = treat.T, ctrl.T
    out: dict[tuple[str, str], tuple[Array, Array]] = {}
    for metric, y, x, x2, xy, g, g2, gy in (
        ("visit", col.V, col.XV, col.XV2, col.XV_V, col.GV, col.GV2, col.GV_V),
        ("conversion", col.C, col.XC, col.XC2, col.XC_C, col.GC, col.GC2, col.GC_C),
    ):
        # y is binary, so sum(y^2) == sum(y).
        out[("welch", metric)] = batch.welch_batch(c[col.ONE], c[y], c[y], t[col.ONE], t[y], t[y])
        e, s, _ = batch.cuped_batch(
            c[col.ONE], c[y], c[y], c[x], c[x2], c[xy], t[col.ONE], t[y], t[y], t[x], t[x2], t[xy]
        )
        out[("cuped", metric)] = (e, s)
        e, s, _ = batch.cuped_batch(
            c[col.ONE], c[y], c[y], c[g], c[g2], c[gy], t[col.ONE], t[y], t[y], t[g], t[g2], t[gy]
        )
        out[("cupac", metric)] = (e, s)
    # Ratio metric conversions / visits. A conversion implies a visit in this dataset, so
    # sum(num^2) = sum(num), sum(den^2) = sum(den) and sum(num * den) = sum(num).
    out[("delta", "conversion_per_visit")] = batch.delta_batch(
        c[col.ONE], c[col.C], c[col.V], c[col.C], c[col.V], c[col.C],
        t[col.ONE], t[col.C], t[col.V], t[col.C], t[col.V], t[col.C],
    )  # fmt: skip
    out[("naive_ratio", "conversion_per_visit")] = batch.naive_ratio_batch(
        c[col.C], c[col.V], t[col.C], t[col.V]
    )
    srm_p = batch.srm_p_batch(c[col.ONE], t[col.ONE], treat_share)
    out[("srm", "arm_counts")] = (srm_p, np.full_like(srm_p, np.nan))
    return out


def p_values(treat: Array, total: Array, treat_share: float) -> dict[tuple[str, str], Array]:
    """Two-sided p-values for the whole grid."""
    res = evaluate(treat, total, treat_share)
    return {key: (eff if key[0] == "srm" else batch.two_sided_p(eff, se)) for key, (eff, se) in res.items()}
