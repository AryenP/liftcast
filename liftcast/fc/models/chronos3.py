"""Chronos-3 (small) zero-shot specs: target only, and with price, calendar and SNAP covariates.

See ``liftcast.fc.chronos3_model`` for what the model reads and how the pipeline is configured.
The forecast module imports torch lazily, so importing this plugin loads no heavy runtime.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from liftcast.data.m5 import Panel
from liftcast.fc.chronos3_model import (
    BATCH_SIZE,
    CATEGORICAL,
    CONTEXT_DAYS,
    COVARIATES,
    DECILES,
    MODEL_ID,
    MODEL_MAX_CONTEXT,
    PIPELINE_KWARGS,
    library_version,
)
from liftcast.fc.spec import ModelSpec

POINT = "quantile_mean"


def _forecast(panel: Panel, horizon: int, covariates: bool) -> np.ndarray:
    from liftcast.fc.chronos3_model import chronos3_forecast

    return chronos3_forecast(
        panel,
        horizon,
        model_id=MODEL_ID,
        context_days=CONTEXT_DAYS,
        batch_size=BATCH_SIZE,
        covariates=covariates,
        point=POINT,
    )


def _config(covariates: bool) -> dict:
    return {
        "family": "chronos3",
        "model_id": MODEL_ID,
        "library": f"chronos-forecasting {library_version()}",
        "zero_shot": True,
        "context_days": CONTEXT_DAYS,
        "model_max_context": MODEL_MAX_CONTEXT,
        "point": POINT,
        "quantiles": DECILES,
        "covariates": list(COVARIATES) if covariates else [],
        "categorical_covariates": list(CATEGORICAL) if covariates else [],
        "batch_size": BATCH_SIZE,
        "dtype": "float32",
        **PIPELINE_KWARGS,
    }


SPECS: dict[str, ModelSpec] = {
    "Chronos3_small": ModelSpec(
        "Chronos3_small",
        partial(_forecast, covariates=False),
        _config(False),
        description="zero-shot foundation model (Chronos-3 small), mean of its deciles",
    ),
    "Chronos3_small_cov": ModelSpec(
        "Chronos3_small_cov",
        partial(_forecast, covariates=True),
        _config(True),
        description=(
            "zero-shot foundation model (Chronos-3 small), mean of its deciles, "
            "with price, calendar and SNAP covariates"
        ),
    ),
}
