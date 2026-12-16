"""Recursive LightGBM variants that test why LGBM_rec forecasts more than LGBM_nonrec after day 1.

LGBM_rec feeds each day's forecast back as the next day's lag. Its forecast is a Tweedie mean,
which is never exactly zero, so for an item that sells on few days the fed-back lags and the
count of non-zero days in the last 28 (``rnonzero_28``) describe an item that sells every day.
Each variant is LGBM_rec with one change, so a difference in its backtests is down to that change:

* ``LGBM_rec_round``: fed-back values rounded to the nearest whole number; the returned forecast
  is still the unrounded mean.
* ``LGBM_rec_zero_lt_half``: fed-back values below 0.5 set to zero, the rest kept as means.
* ``LGBM_rec_no_nonzero_feat``: feedback unchanged, ``rnonzero_28`` removed from the features.
  This separates the zero-count channel from the level of the fed-back lags.
* ``LGBM_rec_sample``: the fed-back value is a Poisson draw with the forecast as its rate
  (seed 0), which is zero as often as a Poisson item with that mean and unbiased on average.

``RECURSIVE`` repeats the registry's ``LGBM_RECURSIVE`` rather than importing it, because the
registry imports this package; ``tests/test_fc_lgbm.py`` checks that the two are equal.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from liftcast.fc.lgbm import LgbmConfig, lgbm_forecast
from liftcast.fc.spec import ModelSpec

RECURSIVE = LgbmConfig(
    strategy="recursive", lags=(1, 2, 3, 4, 5, 6, 7, 14, 21, 28), roll_windows=(7, 14, 28, 56, 182)
)


def _spec(name: str, cfg: LgbmConfig, description: str) -> ModelSpec:
    return ModelSpec(name, partial(lgbm_forecast, cfg=cfg), cfg.as_dict(), description=description)


SPECS: dict[str, ModelSpec] = {
    "LGBM_rec_round": _spec(
        "LGBM_rec_round",
        replace(RECURSIVE, feedback="round"),
        "recursive LightGBM; each day's forecast is rounded to a whole number before it is fed back as a lag",
    ),
    "LGBM_rec_zero_lt_half": _spec(
        "LGBM_rec_zero_lt_half",
        replace(RECURSIVE, feedback="zero_lt_half"),
        "recursive LightGBM; fed-back forecasts below 0.5 are set to zero, the rest are fed back as they are",
    ),
    "LGBM_rec_no_nonzero_feat": _spec(
        "LGBM_rec_no_nonzero_feat",
        replace(RECURSIVE, drop_features=("rnonzero_28",)),
        "recursive LightGBM without the count of non-zero days in the last 28 as a feature",
    ),
    "LGBM_rec_sample": _spec(
        "LGBM_rec_sample",
        replace(RECURSIVE, feedback="sample"),
        "recursive LightGBM; the value fed back as a lag is a Poisson draw with the forecast as its mean",
    ),
}
