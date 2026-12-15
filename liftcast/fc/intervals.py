"""Split-conformal prediction intervals for bottom-level point forecasts.

Residuals ``y - f`` from earlier backtest windows (forecasts made strictly before the sales they
are compared with) are grouped into bins of the point forecast, because the spread of count
demand grows with its level. Within each bin the empirical residual quantiles give the interval
offsets, so an interval is ``[max(f + q_lo, 0), f + q_hi]``. Coverage is then *measured* on a
later window; nothing here assumes a distribution.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

LEVELS: tuple[float, ...] = (0.5, 0.8, 0.95)
_EPS = 1e-9  # guards the rank arithmetic against floating-point error


@dataclass(frozen=True)
class BinnedConformal:
    """Residual quantiles per forecast bin.

    Attributes
    ----------
    edges : numpy.ndarray
        Interior bin edges on the point forecast (``n_bins - 1`` values, increasing).
    levels : tuple of float
        Nominal coverage levels.
    lower, upper : numpy.ndarray
        ``(n_levels, n_bins)`` residual offsets.
    """

    edges: np.ndarray
    levels: tuple[float, ...]
    lower: np.ndarray
    upper: np.ndarray

    def interval(self, forecast: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds for ``forecast`` at a fitted nominal ``level``."""
        row = self.levels.index(level)
        bins = np.searchsorted(self.edges, forecast, side="right")
        lower = np.clip(forecast + self.lower[row][bins], 0.0, None)
        return lower, forecast + self.upper[row][bins]


def fit_intervals(
    forecast: np.ndarray,
    actual: np.ndarray,
    levels: Sequence[float] = LEVELS,
    n_bins: int = 20,
) -> BinnedConformal:
    """Calibrate interval offsets on held-out forecast/actual pairs.

    Parameters
    ----------
    forecast, actual : numpy.ndarray
        Arrays of equal shape (any shape) from calibration windows.
    levels : sequence of float
        Nominal central coverage levels in (0, 1).
    n_bins : int
        Target number of equal-count forecast bins (ties may merge bins).

    Returns
    -------
    BinnedConformal
    """
    f = np.asarray(forecast, dtype=np.float64).ravel()
    resid = np.asarray(actual, dtype=np.float64).ravel() - f
    edges = np.unique(np.quantile(f, np.linspace(0, 1, n_bins + 1)[1:-1]))
    bins = np.searchsorted(edges, f, side="right")
    lower = np.zeros((len(levels), len(edges) + 1))
    upper = np.zeros_like(lower)
    for b in range(len(edges) + 1):
        r = np.sort(resid[bins == b])
        if not len(r):
            continue
        for i, level in enumerate(levels):
            alpha = (1.0 - level) / 2.0
            # Finite-sample conformal ranks: conservative on both sides.
            k_hi = min(int(np.ceil((len(r) + 1) * (1.0 - alpha) - _EPS)), len(r)) - 1
            k_lo = max(int(np.floor((len(r) + 1) * alpha + _EPS)), 1) - 1
            lower[i, b], upper[i, b] = r[k_lo], r[k_hi]
    return BinnedConformal(edges, tuple(levels), lower, upper)


def coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Share of ``actual`` values inside the closed interval ``[lower, upper]``."""
    actual = np.asarray(actual)
    return float(((actual >= lower) & (actual <= upper)).mean())


def measured_coverage(
    model: BinnedConformal, forecast: np.ndarray, actual: np.ndarray
) -> dict[float, tuple[float, float]]:
    """Measured coverage and mean interval width at every fitted level.

    Returns
    -------
    dict
        ``level -> (coverage, mean width)``.
    """
    out = {}
    for level in model.levels:
        lower, upper = model.interval(np.asarray(forecast, dtype=np.float64), level)
        out[level] = (coverage(actual, lower, upper), float((upper - lower).mean()))
    return out
