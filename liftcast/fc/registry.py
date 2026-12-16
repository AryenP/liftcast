"""Named model configurations shared by the backtest and final-evaluation scripts.

A model is either a function ``(panel, horizon) -> forecasts`` or an equal-weight blend of
other registered models (``components``), built from their cached forecasts for the same
window. Both scripts go through this registry, so the backtests exercise exactly the code and
configuration that is later scored on the evaluation window.
"""

from __future__ import annotations

import importlib
import pkgutil
from functools import partial

import numpy as np

from liftcast.data.m5 import Panel
from liftcast.fc.baselines import naive, seasonal_naive
from liftcast.fc.lgbm import LgbmConfig, lgbm_forecast
from liftcast.fc.spec import (  # noqa: F401  (re-exported for scripts and tests)
    FORECAST_DIR,
    ModelSpec,
    blend,
    forecast_path,
    load_forecast,
    save_forecast,
    window_name,
)
from liftcast.fc.stats_models import STAT_MODELS, stat_forecast


def _stat_spec(name: str, history_days: int = 364, min_obs: int = 28) -> ModelSpec:
    config = {"family": "statsforecast", "model": name, "season": 7, "ets_search": "ZNZ",
              "history_days": history_days, "min_obs": min_obs}  # fmt: skip
    fn = partial(stat_forecast, model=name, history_days=history_days, min_obs=min_obs)
    description = STAT_DESCRIPTIONS.get(name, f"{name} per item-store, summed up the hierarchy")
    return ModelSpec(name, fn, config, description=description)


def _lgbm_spec(name: str, cfg: LgbmConfig, description: str) -> ModelSpec:
    return ModelSpec(name, partial(lgbm_forecast, cfg=cfg), cfg.as_dict(), description=description)


CHRONOS_MODEL_ID = "amazon/chronos-bolt-small"


def _chronos(panel: Panel, horizon: int, point: str) -> np.ndarray:
    """Zero-shot Chronos forecast; imported lazily so torch is loaded only when Chronos runs."""
    from liftcast.fc.chronos_model import chronos_forecast

    return chronos_forecast(panel, horizon, model_id=CHRONOS_MODEL_ID, point=point)


def _blend_spec(name: str, components: tuple[str, ...], description: str) -> ModelSpec:
    config = {"family": "blend", "components": {c: MODELS[c].config_hash for c in components}}
    return ModelSpec(name, None, config, components, description=description)


LGBM_NONRECURSIVE = LgbmConfig(strategy="nonrecursive")
LGBM_RECURSIVE = LgbmConfig(
    strategy="recursive", lags=(1, 2, 3, 4, 5, 6, 7, 14, 21, 28), roll_windows=(7, 14, 28, 56, 182)
)

STAT_DESCRIPTIONS = {"ES_bu": "exponential smoothing (AutoETS) per item-store, summed up the hierarchy"}

MODELS: dict[str, ModelSpec] = {
    "Naive": ModelSpec("Naive", naive, {"family": "naive"}, description="last day's sales, repeated"),
    "SeasonalNaive": ModelSpec(
        "SeasonalNaive",
        seasonal_naive,
        {"family": "naive", "season": 7},
        description="same weekday last week",
    ),
    **{name: _stat_spec(name) for name in STAT_MODELS},
    "LGBM_nonrec": _lgbm_spec(
        "LGBM_nonrec", LGBM_NONRECURSIVE, "LightGBM, Tweedie loss, lags of 28-56 days, all 28 days at once"
    ),
    "LGBM_rec": _lgbm_spec(
        "LGBM_rec", LGBM_RECURSIVE, "LightGBM, Tweedie loss, lags of 1-28 days, one day at a time"
    ),
}
for _name, _point, _desc in (
    ("Chronos_bolt_small", "quantile_mean", "zero-shot foundation model, mean of its deciles"),
    ("Chronos_bolt_small_median", "median", "zero-shot foundation model, median forecast"),
):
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
        description=_desc,
    )
MODELS["LGBM_blend"] = _blend_spec(
    "LGBM_blend", ("LGBM_nonrec", "LGBM_rec"), "average of the two LightGBM forecasts"
)


def _load_plugins() -> None:
    """Merge ``SPECS`` from every module under ``liftcast.fc.models`` into ``MODELS``."""
    from liftcast.fc import models as plugins

    for info in sorted(pkgutil.iter_modules(plugins.__path__), key=lambda m: m.name):
        module = importlib.import_module(f"{plugins.__name__}.{info.name}")
        for name, spec in getattr(module, "SPECS", {}).items():
            if name in MODELS:
                raise ValueError(f"model {name!r} is registered twice ({info.name})")
            if spec.name != name:
                raise ValueError(f"{info.name}: key {name!r} does not match spec name {spec.name!r}")
            MODELS[name] = spec


_load_plugins()
