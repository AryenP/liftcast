"""Registry entries for the NHITS neural models (see ``liftcast.fc.neural``).

``NHITS`` is one network for all 30,490 series; ``NHITS_perstore`` is ten networks, one per
store, each trained for fewer steps. Both use the same covariates and the Poisson likelihood
(the pre-fixed Tweedie loss diverged on store CA_1; the config records where that was decided).
torch is imported only when a forecast function runs.
"""

from __future__ import annotations

from functools import partial

from liftcast.fc.neural import DEFAULT, PER_STORE, neural_forecast
from liftcast.fc.spec import ModelSpec

SPECS: dict[str, ModelSpec] = {
    "NHITS": ModelSpec(
        "NHITS",
        partial(neural_forecast, cfg=DEFAULT),
        DEFAULT.as_dict(),
        description="NHITS global neural model with price, calendar and SNAP covariates",
    ),
    "NHITS_perstore": ModelSpec(
        "NHITS_perstore",
        partial(neural_forecast, cfg=PER_STORE),
        PER_STORE.as_dict(),
        description="NHITS fitted per store (10 networks, 500 steps each), same covariates",
    ),
}
