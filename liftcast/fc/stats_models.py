"""Per-series statistical models (statsforecast) fitted on the bottom level.

Each of the 30,490 bottom series is fitted independently and the forecasts are summed up the
hierarchy by the scorer, i.e. the M5 "bottom-up" benchmarks (``ES_bu`` and relatives).

To keep five fits (four backtests and the final one) affordable on a shared laptop, every model
sees only the last ``history_days`` days of each series, and never days before its first sale.
For the same reason ``ES_bu`` searches the no-trend ETS models only (``"ZNZ"``: automatic error
type, no trend, automatic weekly seasonality); the full ``"ZZZ"`` search measured about seven
times the CPU time of a single model on 100 series.
Series with fewer than ``min_obs`` days since their first sale get the mean of those days;
series with no sale get zero.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import (
    ADIDA,
    IMAPA,
    TSB,
    AutoARIMA,
    AutoETS,
    AutoTheta,
    CrostonClassic,
)

from liftcast.data.m5 import Panel

SEASON = 7
N_JOBS = int(os.environ.get("LIFTCAST_THREADS", "8"))

STAT_MODELS: dict[str, Callable[[], object]] = {
    "ES_bu": lambda: AutoETS(season_length=SEASON, model="ZNZ"),
    "Croston_bu": lambda: CrostonClassic(),
    "TSB_bu": lambda: TSB(alpha_d=0.1, alpha_p=0.1),
    "ADIDA_bu": lambda: ADIDA(),
    "IMAPA_bu": lambda: IMAPA(),
    "Theta_bu": lambda: AutoTheta(season_length=SEASON),
    "ARIMA_bu": lambda: AutoARIMA(season_length=SEASON),
}


def long_frame(sales: np.ndarray, history_days: int, min_obs: int) -> tuple[pd.DataFrame, dict]:
    """Stack the modelled part of each series and collect fallbacks for the rest.

    Parameters
    ----------
    sales : numpy.ndarray
        ``(n_series, T)`` history.
    history_days : int
        Number of trailing days used.
    min_obs : int
        Minimum number of days since the first sale for a series to be modelled.

    Returns
    -------
    frame : pandas.DataFrame
        Columns ``unique_id`` (row number), ``ds`` (0-based day index), ``y``.
    fallback : dict
        Row number -> flat forecast value for every series that is not in ``frame``.
    """
    n, t = sales.shape
    nonzero = sales != 0
    first = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), t)
    start = np.maximum(first, t - history_days)
    n_obs = t - start
    fallback = {
        int(i): float(sales[i, start[i] :].mean()) if n_obs[i] > 0 else 0.0
        for i in np.flatnonzero(n_obs < min_obs)
    }
    day = np.arange(t)
    keep = (day[None, :] >= start[:, None]) & (n_obs >= min_obs)[:, None]
    rows, cols = np.nonzero(keep)
    frame = pd.DataFrame({"unique_id": rows, "ds": cols, "y": sales[rows, cols].astype(float)})
    return frame, fallback


def stat_forecast(
    panel: Panel,
    horizon: int,
    model: str = "ES_bu",
    history_days: int = 364,
    min_obs: int = 28,
    n_jobs: int = N_JOBS,
) -> np.ndarray:
    """Forecast every bottom series with one statsforecast model.

    Parameters
    ----------
    panel : Panel
        History ending at the forecast origin.
    horizon : int
        Number of days to forecast.
    model : str
        Key of ``STAT_MODELS``.
    history_days, min_obs : int
        See the module docstring.
    n_jobs : int
        Worker processes.

    Returns
    -------
    numpy.ndarray
        ``(n_series, horizon)`` non-negative forecasts.
    """
    frame, fallback = long_frame(panel.sales, history_days, min_obs)
    out = np.zeros((panel.sales.shape[0], horizon))
    for row, value in fallback.items():
        out[row] = value
    if len(frame):
        engine = StatsForecast(models=[STAT_MODELS[model]()], freq=1, n_jobs=n_jobs)
        pred = engine.forecast(df=frame, h=horizon)
        column = next(c for c in pred.columns if c not in ("unique_id", "ds"))
        pred = pred.sort_values(["unique_id", "ds"])
        ids = pred["unique_id"].to_numpy()[::horizon]
        out[ids] = pred[column].to_numpy().reshape(-1, horizon)
    return np.clip(np.nan_to_num(out), 0.0, None)
