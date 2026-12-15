"""Weighted Root Mean Squared Scaled Error (WRMSSE), the M5 accuracy metric.

For every series ``i`` of every aggregation level::

    RMSSE_i = sqrt( mean_h (y_ih - f_ih)^2  /  mean_t (y_it - y_i,t-1)^2 )

where the denominator is the in-sample one-step naive MSE over the series' history starting at
its first non-zero observation. Within a level each series is weighted by its share of dollar
sales over the last 28 days of history; the levels are weighted equally::

    WRMSSE = (1 / L) * sum_levels sum_i w_i * RMSSE_i

Aggregation happens first: forecasts and history are summed up the hierarchy and the scale is
computed on the *aggregated* history. Nothing here is specific to M5 or to a particular window:
the scorer is built from whatever history precedes the window being scored.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

# The 12 M5 levels as group-by keys over the static frame (an empty tuple is the grand total).
M5_LEVELS: tuple[tuple[str, ...], ...] = (
    (),
    ("state_id",),
    ("store_id",),
    ("cat_id",),
    ("dept_id",),
    ("state_id", "cat_id"),
    ("state_id", "dept_id"),
    ("store_id", "cat_id"),
    ("store_id", "dept_id"),
    ("item_id",),
    ("state_id", "item_id"),
    ("item_id", "store_id"),
)
WEIGHT_DAYS = 28
_CHUNK = 4096


@dataclass(frozen=True)
class Hierarchy:
    """Summing structure of a grouped hierarchy.

    Attributes
    ----------
    agg : scipy.sparse.csr_matrix
        ``(n_all, n_bottom)`` 0/1 matrix; row ``j`` sums the bottom series under node ``j``.
    level : numpy.ndarray
        ``(n_all,)`` level index (0-based) of every node.
    labels : list[tuple[str, ...]]
        Group key values of every node (empty tuple for the total).
    n_levels : int
        Number of levels.
    """

    agg: sparse.csr_matrix
    level: np.ndarray
    labels: list[tuple[str, ...]]
    n_levels: int


def build_hierarchy(static: pd.DataFrame, levels: Sequence[Sequence[str]] = M5_LEVELS) -> Hierarchy:
    """Build the summing matrix for ``levels`` over the rows of ``static``.

    Parameters
    ----------
    static : pandas.DataFrame
        One row per bottom series; must contain every column named in ``levels``.
    levels : sequence of sequence of str
        Group-by keys of each level; an empty sequence is the grand total.

    Returns
    -------
    Hierarchy
    """
    n = len(static)
    blocks, level_ids, labels = [], [], []
    for li, keys in enumerate(levels):
        if keys:
            codes, uniques = pd.factorize(pd.MultiIndex.from_frame(static[list(keys)]), sort=True)
            names = [tuple(map(str, u)) for u in uniques]
        else:
            codes, names = np.zeros(n, dtype=np.int64), [()]
        block = sparse.csr_matrix(
            (np.ones(n), (codes, np.arange(n))), shape=(len(names), n), dtype=np.float64
        )
        blocks.append(block)
        level_ids.append(np.full(len(names), li, dtype=np.int64))
        labels.extend(names)
    return Hierarchy(
        agg=sparse.vstack(blocks, format="csr"),
        level=np.concatenate(level_ids),
        labels=labels,
        n_levels=len(levels),
    )


def dollar_sales(train: np.ndarray, prices: np.ndarray, days: int = WEIGHT_DAYS) -> np.ndarray:
    """Dollar sales of each bottom series over the last ``days`` days of ``train``.

    Parameters
    ----------
    train : numpy.ndarray
        ``(n_bottom, T)`` unit sales ending at the training cutoff.
    prices : numpy.ndarray
        ``(n_bottom, >= T)`` daily prices aligned to the same first day; NaN counts as zero.
    days : int
        Length of the weighting window.

    Returns
    -------
    numpy.ndarray
        ``(n_bottom,)`` dollar sales.
    """
    t = train.shape[1]
    units = train[:, t - days : t].astype(np.float64)
    price = np.nan_to_num(prices[:, t - days : t].astype(np.float64))
    return (units * price).sum(axis=1)


def naive_scale(history: np.ndarray) -> np.ndarray:
    """In-sample one-step naive MSE from each row's first non-zero value.

    Parameters
    ----------
    history : numpy.ndarray
        ``(n, T)`` series.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` scales; NaN for a row with no non-zero value or fewer than two observations
        from its first non-zero value.
    """
    history = np.asarray(history, dtype=np.float64)
    scale = np.full(history.shape[0], np.nan)
    for lo in range(0, history.shape[0], _CHUNK):
        block = history[lo : lo + _CHUNK]
        nonzero = block != 0
        start = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), block.shape[1])
        sq = np.diff(block, axis=1) ** 2
        sq[np.arange(sq.shape[1])[None, :] < start[:, None]] = 0.0
        count = np.maximum(block.shape[1] - 1 - start, 0)
        ok = count > 0
        scale[lo : lo + _CHUNK][ok] = sq.sum(axis=1)[ok] / count[ok]
    return scale


@dataclass(frozen=True)
class WrmsseResult:
    """Score of one forecast.

    Attributes
    ----------
    total : float
        WRMSSE (mean of the level scores).
    per_level : numpy.ndarray
        ``(n_levels,)`` weighted RMSSE of each level.
    """

    total: float
    per_level: np.ndarray


class WrmsseScorer:
    """WRMSSE scorer for one forecast origin.

    Parameters
    ----------
    train : numpy.ndarray
        ``(n_bottom, T)`` bottom-level history ending the day before the scored window.
    dollars : numpy.ndarray
        ``(n_bottom,)`` non-negative weighting quantity (dollar sales, see :func:`dollar_sales`).
    hierarchy : Hierarchy
        Summing structure from :func:`build_hierarchy`.

    Notes
    -----
    A node with zero weight contributes nothing, whatever its scale. A node with positive weight
    and a zero or undefined scale makes the score undefined, so construction raises.
    """

    def __init__(self, train: np.ndarray, dollars: np.ndarray, hierarchy: Hierarchy) -> None:
        self.hierarchy = hierarchy
        agg_dollars = hierarchy.agg @ np.asarray(dollars, dtype=np.float64)
        total = float(np.asarray(dollars, dtype=np.float64).sum())
        if total <= 0:
            raise ValueError("weights are all zero")
        self.weights = agg_dollars / total
        self.scale = naive_scale(hierarchy.agg @ np.asarray(train, dtype=np.float64))
        bad = (self.weights > 0) & ~(self.scale > 0)
        if bad.any():
            raise ValueError(f"{int(bad.sum())} weighted series have a zero or undefined scale")

    def rmsse(self, actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
        """RMSSE of every node, ``(n_all,)``; NaN where the scale is zero or undefined."""
        actual = np.asarray(actual, dtype=np.float64)
        forecast = np.asarray(forecast, dtype=np.float64)
        if actual.shape != forecast.shape:
            raise ValueError(f"shape mismatch: {actual.shape} vs {forecast.shape}")
        mse = ((self.hierarchy.agg @ (actual - forecast)) ** 2).mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.scale > 0, np.sqrt(mse / self.scale), np.nan)

    def score(self, actual: np.ndarray, forecast: np.ndarray) -> WrmsseResult:
        """Score bottom-level forecasts (aggregated bottom-up) against bottom-level truth.

        Parameters
        ----------
        actual, forecast : numpy.ndarray
            ``(n_bottom, horizon)`` arrays.

        Returns
        -------
        WrmsseResult
        """
        return self.score_all_levels(
            self.hierarchy.agg @ np.asarray(actual, dtype=np.float64),
            self.hierarchy.agg @ np.asarray(forecast, dtype=np.float64),
        )

    def score_all_levels(self, actual_all: np.ndarray, forecast_all: np.ndarray) -> WrmsseResult:
        """Score forecasts given for every node (e.g. after reconciliation).

        Parameters
        ----------
        actual_all, forecast_all : numpy.ndarray
            ``(n_all, horizon)`` arrays in hierarchy node order.

        Returns
        -------
        WrmsseResult
        """
        mse = ((np.asarray(actual_all) - np.asarray(forecast_all)) ** 2).mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rmsse = np.sqrt(mse / self.scale)
        contrib = np.where(self.weights > 0, self.weights * rmsse, 0.0)
        per_level = np.bincount(self.hierarchy.level, weights=contrib, minlength=self.hierarchy.n_levels)
        return WrmsseResult(total=float(per_level.mean()), per_level=per_level)
