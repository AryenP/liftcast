"""Naive benchmarks: every model is a function ``(panel, horizon) -> (n_series, horizon)``."""

from __future__ import annotations

import numpy as np

from liftcast.data.m5 import Panel


def naive(panel: Panel, horizon: int) -> np.ndarray:
    """Repeat the last observed value of each series over the horizon."""
    return np.repeat(panel.sales[:, -1:].astype(np.float64), horizon, axis=1)


def seasonal_naive(panel: Panel, horizon: int, season: int = 7) -> np.ndarray:
    """Repeat the last ``season`` observed values of each series over the horizon."""
    last = panel.sales[:, -season:].astype(np.float64)
    reps = -(-horizon // season)
    return np.tile(last, (1, reps))[:, :horizon]
