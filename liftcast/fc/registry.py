"""Named model configurations shared by the backtest and final-evaluation scripts.

A model is either a function ``(panel, horizon) -> forecasts`` or an equal-weight blend of
other registered models (``components``), built from their cached forecasts for the same
window. Both scripts go through this registry, so the backtests exercise exactly the code and
configuration that is later scored on the evaluation window.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from liftcast.data.m5 import Panel
from liftcast.data.paths import DATA_ROOT
from liftcast.fc.backtest import ModelFn
from liftcast.fc.baselines import naive, seasonal_naive
from liftcast.fc.lgbm import LgbmConfig, lgbm_forecast
from liftcast.fc.stats_models import STAT_MODELS, stat_forecast

FORECAST_DIR = DATA_ROOT / "forecasts"


@dataclass(frozen=True)
class ModelSpec:
    """A registered model.

    Attributes
    ----------
    name : str
        Registry key, also used in result rows and cache file names.
    fn : callable or None
        Forecast function; ``None`` for a blend.
    config : dict
        JSON-serialisable description of everything that determines the forecasts.
    components : tuple of str
        Names of the blended models (empty for a fitted model).
    """

    name: str
    fn: ModelFn | None
    config: dict = field(default_factory=dict)
    components: tuple[str, ...] = ()

    @property
    def config_hash(self) -> str:
        """Short stable hash of the name and configuration."""
        payload = json.dumps({"name": self.name, **self.config}, sort_keys=True, default=str)
        return hashlib.sha1(payload.encode()).hexdigest()[:10]


def _stat_spec(name: str, history_days: int = 364, min_obs: int = 28) -> ModelSpec:
    config = {"family": "statsforecast", "model": name, "season": 7, "ets_search": "ZNZ",
              "history_days": history_days, "min_obs": min_obs}  # fmt: skip
    fn = partial(stat_forecast, model=name, history_days=history_days, min_obs=min_obs)
    return ModelSpec(name, fn, config)


def _lgbm_spec(name: str, cfg: LgbmConfig) -> ModelSpec:
    return ModelSpec(name, partial(lgbm_forecast, cfg=cfg), cfg.as_dict())


CHRONOS_MODEL_ID = "amazon/chronos-bolt-small"


def _chronos(panel: Panel, horizon: int, point: str) -> np.ndarray:
    """Zero-shot Chronos forecast; imported lazily so torch is loaded only when Chronos runs."""
    from liftcast.fc.chronos_model import chronos_forecast

    return chronos_forecast(panel, horizon, model_id=CHRONOS_MODEL_ID, point=point)


def _blend_spec(name: str, components: tuple[str, ...]) -> ModelSpec:
    config = {"family": "blend", "components": {c: MODELS[c].config_hash for c in components}}
    return ModelSpec(name, None, config, components)


LGBM_NONRECURSIVE = LgbmConfig(strategy="nonrecursive")
LGBM_RECURSIVE = LgbmConfig(
    strategy="recursive", lags=(1, 2, 3, 4, 5, 6, 7, 14, 21, 28), roll_windows=(7, 14, 28, 56, 182)
)

MODELS: dict[str, ModelSpec] = {
    "Naive": ModelSpec("Naive", naive, {"family": "naive"}),
    "SeasonalNaive": ModelSpec("SeasonalNaive", seasonal_naive, {"family": "naive", "season": 7}),
    **{name: _stat_spec(name) for name in STAT_MODELS},
    "LGBM_nonrec": _lgbm_spec("LGBM_nonrec", LGBM_NONRECURSIVE),
    "LGBM_rec": _lgbm_spec("LGBM_rec", LGBM_RECURSIVE),
}
for _name, _point in (("Chronos_bolt_small", "quantile_mean"), ("Chronos_bolt_small_median", "median")):
    MODELS[_name] = ModelSpec(
        _name,
        partial(_chronos, point=_point),
        {
            "family": "chronos",
            "model_id": CHRONOS_MODEL_ID,
            "context_days": 512,
            "zero_shot": True,
            "point": _point,
        },
    )
MODELS["LGBM_blend"] = _blend_spec("LGBM_blend", ("LGBM_nonrec", "LGBM_rec"))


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
