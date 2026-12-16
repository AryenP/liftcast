"""Model specification and the forecast cache shared by the registry and its plugins.

Every M5 model is a :class:`ModelSpec`. The registry (``liftcast.fc.registry``) builds the core
specs and then merges the ``SPECS`` dict of every module under ``liftcast.fc.models``, so a new
model family is one new file that imports from this module (never from the registry, which
would be a circular import).

Bottom-level forecasts are cached per model and window under ``$LIFTCAST_DATA/forecasts`` so
that blends, reconciliation and the bridge can reuse them without refitting.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from liftcast.data.paths import DATA_ROOT
from liftcast.fc.backtest import BACKTEST_WINDOWS, EVAL_WINDOW, ModelFn

FORECAST_DIR = DATA_ROOT / "forecasts"
WINDOW_NAME_BY_CUTOFF: dict[int, str] = {w.cutoff: w.name for w in (*BACKTEST_WINDOWS, EVAL_WINDOW)}


@dataclass(frozen=True)
class ModelSpec:
    """A registered model.

    Attributes
    ----------
    name : str
        Registry key, also used in result rows and cache file names.
    fn : callable or None
        Forecast function ``(panel, horizon) -> (n_series, horizon)``; ``None`` for a blend.
    config : dict
        JSON-serialisable description of everything that determines the forecasts.
    components : tuple of str
        Names of the blended models (empty for a fitted model).
    description : str
        One line for the results tables, e.g. ``"LightGBM, Tweedie loss, lags of 28-56 days"``.
    """

    name: str
    fn: ModelFn | None
    config: dict = field(default_factory=dict)
    components: tuple[str, ...] = ()
    description: str = ""

    @property
    def config_hash(self) -> str:
        """Short stable hash of the name and configuration (the description is not part of it)."""
        payload = json.dumps({"name": self.name, **self.config}, sort_keys=True, default=str)
        return hashlib.sha1(payload.encode()).hexdigest()[:10]


def window_name(cutoff: int) -> str:
    """Name of the backtest or evaluation window whose training data ends at day ``cutoff``."""
    try:
        return WINDOW_NAME_BY_CUTOFF[cutoff]
    except KeyError:
        raise ValueError(f"d_{cutoff} is not the cutoff of a backtest or evaluation window") from None


def forecast_path(model: str, window: str) -> Path:
    """Cache location of a model's bottom-level forecasts for a window."""
    return FORECAST_DIR / f"m5_{model}_{window}.parquet"


def save_forecast(model: str, window: str, forecast: np.ndarray) -> None:
    """Cache ``(n_series, horizon)`` forecasts as Parquet (columns ``h1 .. hH``)."""
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    cols = [f"h{h + 1}" for h in range(forecast.shape[1])]
    pd.DataFrame(forecast.astype(np.float32), columns=cols).to_parquet(
        forecast_path(model, window), index=False
    )


def load_forecast(model: str, window: str) -> np.ndarray:
    """Load cached forecasts written by :func:`save_forecast`."""
    return pd.read_parquet(forecast_path(model, window)).to_numpy(dtype=np.float64)


def blend(components: tuple[str, ...], window: str) -> np.ndarray:
    """Equal-weight average of the cached forecasts of ``components`` for ``window``."""
    return np.mean([load_forecast(name, window) for name in components], axis=0)
