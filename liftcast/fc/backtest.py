"""Rolling-origin backtest harness for bottom-level M5 forecasts.

Four fixed 28-day windows precede the evaluation window. The model for a window only ever
receives a panel truncated the day before the window starts, so a model cannot read the
window's sales. Bottom-level forecasts are summed up the hierarchy and scored with WRMSSE on
all 12 levels. Every modelling choice is made on the mean WRMSSE over BT1-BT4.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from liftcast.data.m5 import Panel
from liftcast.fc.wrmsse import (
    Hierarchy,
    WrmsseResult,
    WrmsseScorer,
    build_hierarchy,
    dollar_sales,
)

ModelFn = Callable[[Panel, int], np.ndarray]


@dataclass(frozen=True)
class Window:
    """A forecast window ``d_start .. d_end`` (1-based, inclusive)."""

    name: str
    start: int
    end: int

    @property
    def cutoff(self) -> int:
        """Last training day."""
        return self.start - 1

    @property
    def horizon(self) -> int:
        """Number of forecast days."""
        return self.end - self.start + 1


BACKTEST_WINDOWS: tuple[Window, ...] = (
    Window("BT1", 1830, 1857),
    Window("BT2", 1858, 1885),
    Window("BT3", 1886, 1913),
    Window("BT4", 1914, 1941),
)
EVAL_WINDOW = Window("eval", 1942, 1969)


@dataclass(frozen=True)
class WindowResult:
    """Forecast and score of one window.

    Attributes
    ----------
    window : Window
        The scored window.
    forecast : numpy.ndarray
        ``(n_series, horizon)`` bottom-level forecasts.
    score : WrmsseResult
        Total and per-level WRMSSE.
    wall_s : float
        Wall time of the model call in seconds.
    """

    window: Window
    forecast: np.ndarray
    score: WrmsseResult
    wall_s: float


def score_forecast(
    train: Panel, actual: np.ndarray, forecast: np.ndarray, hierarchy: Hierarchy
) -> WrmsseResult:
    """Score bottom-level ``forecast`` against ``actual`` for the origin at ``train.cutoff``."""
    scorer = WrmsseScorer(train.sales, dollar_sales(train.sales, train.prices), hierarchy)
    return scorer.score(actual, forecast)


def run_backtest(
    model_fn: ModelFn,
    panel: Panel,
    windows: Sequence[Window] = BACKTEST_WINDOWS,
    hierarchy: Hierarchy | None = None,
) -> list[WindowResult]:
    """Fit and score ``model_fn`` on each window.

    Parameters
    ----------
    model_fn : callable
        ``(panel, horizon) -> (n_series, horizon)`` forecasts for the days after ``panel.cutoff``.
    panel : Panel
        History covering every window.
    windows : sequence of Window
        Windows to score; each must end at or before ``panel.cutoff``.
    hierarchy : Hierarchy, optional
        Summing structure; the 12 M5 levels over ``panel.static`` by default.

    Returns
    -------
    list of WindowResult
    """
    hierarchy = hierarchy or build_hierarchy(panel.static)
    results = []
    for window in windows:
        if window.end > panel.cutoff:
            raise ValueError(f"{window.name} ends after the panel (d_{panel.cutoff})")
        train = panel.truncate(window.cutoff)
        t0 = time.perf_counter()
        forecast = np.asarray(model_fn(train, window.horizon), dtype=np.float64)
        wall = time.perf_counter() - t0
        if forecast.shape != (len(panel.static), window.horizon):
            raise ValueError(f"model returned shape {forecast.shape}")
        actual = panel.sales[:, window.cutoff : window.end]
        score = score_forecast(train, actual, forecast, hierarchy)
        results.append(WindowResult(window, forecast, score, wall))
    return results
