"""CUPAC: control using predictions as covariates.

The covariate is a machine-learning prediction of the outcome from pre-treatment features.
Predictions are *cross-fitted*: the model that scores a unit never saw that unit's outcome,
so the covariate cannot absorb the unit's own noise. Folds are assigned by hash bucket, the
treatment indicator is never a feature, and the prediction is then used as an ordinary CUPED
covariate, which keeps the estimator unbiased however good or bad the model is.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 150,
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "verbose": -1,
}


def cross_fit_predictions(
    features: NDArray[np.float32],
    outcome: NDArray[np.floating[Any]],
    fold: NDArray[np.integer[Any]],
    *,
    binary: bool,
    n_jobs: int = 6,
    seed: int = 0,
    params: dict[str, Any] | None = None,
) -> NDArray[np.float32]:
    """Out-of-fold LightGBM predictions of ``outcome`` from ``features``.

    Parameters
    ----------
    features
        ``(n, p)`` pre-treatment features. Must not contain the treatment indicator or anything
        measured after assignment.
    outcome
        ``(n,)`` outcome to predict.
    fold
        ``(n,)`` integer fold label per unit; each fold is scored by a model trained on the
        other folds.
    binary
        Use a classifier and return probabilities (for 0/1 outcomes).
    """
    if features.shape[0] != outcome.shape[0] or fold.shape[0] != outcome.shape[0]:
        raise ValueError("features, outcome and fold must have the same number of rows")
    labels = np.unique(fold)
    if labels.size < 2:
        raise ValueError("cross-fitting needs at least two folds")
    kwargs = {**DEFAULT_PARAMS, **(params or {}), "n_jobs": n_jobs, "random_state": seed}
    out = np.empty(outcome.shape[0], dtype=np.float32)
    for label in labels:
        held_out = fold == label
        model = lgb.LGBMClassifier(**kwargs) if binary else lgb.LGBMRegressor(**kwargs)
        model.fit(features[~held_out], outcome[~held_out])
        pred = model.predict_proba(features[held_out])[:, 1] if binary else model.predict(features[held_out])
        out[held_out] = pred.astype(np.float32)
    return out
