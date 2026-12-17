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

Each variant's equal average with LGBM_nonrec is registered as well (``LGBM_blend_round``,
``LGBM_blend_zero_lt_half``, ``LGBM_blend_no_nonzero_feat``, ``LGBM_blend_sample``), built the
way the registry builds ``LGBM_blend`` from LGBM_rec and LGBM_nonrec: no forecast function, the
mean of the two cached component forecasts, and a configuration holding the components' hashes.

``RECURSIVE`` and ``NONRECURSIVE`` repeat the registry's ``LGBM_RECURSIVE`` and
``LGBM_NONRECURSIVE`` rather than importing them, because the registry imports this package;
``tests/test_fc_lgbm.py`` checks that each pair is equal.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from liftcast.fc.lgbm import LgbmConfig, lgbm_forecast
from liftcast.fc.spec import ModelSpec

RECURSIVE = LgbmConfig(
    strategy="recursive", lags=(1, 2, 3, 4, 5, 6, 7, 14, 21, 28), roll_windows=(7, 14, 28, 56, 182)
)
NONRECURSIVE = LgbmConfig(strategy="nonrecursive")
REFERENCE = "LGBM_nonrec"
# The hash covers the name and the configuration only, so a spec built here from LGBM_nonrec's
# configuration carries the registered model's hash.
REFERENCE_HASH = ModelSpec(REFERENCE, None, NONRECURSIVE.as_dict()).config_hash


def _spec(name: str, cfg: LgbmConfig, description: str) -> ModelSpec:
    return ModelSpec(name, partial(lgbm_forecast, cfg=cfg), cfg.as_dict(), description=description)


def _blend_spec(name: str, components: tuple[str, ...], description: str) -> ModelSpec:
    """Equal average of cached component forecasts, as ``_blend_spec`` in the registry builds it."""
    hashes = {REFERENCE: REFERENCE_HASH, **{n: s.config_hash for n, s in SPECS.items()}}
    config = {"family": "blend", "components": {c: hashes[c] for c in components}}
    return ModelSpec(name, None, config, components, description=description)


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
SPECS.update(
    {
        "LGBM_blend_round": _blend_spec(
            "LGBM_blend_round",
            ("LGBM_rec_round", REFERENCE),
            "equal average of LGBM_rec_round and LGBM_nonrec",
        ),
        "LGBM_blend_zero_lt_half": _blend_spec(
            "LGBM_blend_zero_lt_half",
            ("LGBM_rec_zero_lt_half", REFERENCE),
            "equal average of LGBM_rec_zero_lt_half and LGBM_nonrec",
        ),
        "LGBM_blend_no_nonzero_feat": _blend_spec(
            "LGBM_blend_no_nonzero_feat",
            ("LGBM_rec_no_nonzero_feat", REFERENCE),
            "equal average of LGBM_rec_no_nonzero_feat and LGBM_nonrec",
        ),
        "LGBM_blend_sample": _blend_spec(
            "LGBM_blend_sample",
            ("LGBM_rec_sample", REFERENCE),
            "equal average of LGBM_rec_sample and LGBM_nonrec",
        ),
    }
)
