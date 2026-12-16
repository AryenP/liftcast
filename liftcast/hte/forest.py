"""Causal forest (generalised random forest) behind the uplift-learner interface.

:class:`CausalForest` wraps ``econml.grf.CausalForest`` (EconML 0.17.1): an honest forest that
estimates ``tau(x) = E[Y(1) - Y(0) | X = x]`` directly from ``(X, T, y)``. Every tree draws a
subsample without replacement, grows its splits on one half of it to maximise the heterogeneity
of the local effect and takes its leaf estimates from the other half (Athey, Tibshirani and
Wager 2019; Wager and Athey 2018). It exposes the same ``fit(X, t, y)`` / ``predict_uplift(X)``
methods as the meta-learners in :mod:`liftcast.hte.learners`.

No centring and no nuisance models. The local model solved in every leaf is
``y = beta(x) + theta(x) * T`` with its own intercept ``beta`` (``fit_intercept=True``), so the
raw 0/1 treatment and the raw outcome go in. Subtracting the design propensity 0.85 from ``T``
only moves ``beta``: on a synthetic check the predictions agree with the raw fit to 1e-14.
Subtracting the mean from ``y`` is invariant in exact arithmetic too; in floating point it can
flip a split whose criterion ties to rounding (one threshold in one of 40 trees on the same
check, no systematic change), which is why the raw outcome is kept. The cross-fitted
residualisation of ``CausalForestDML`` is not used either: the experiment is randomised with a
constant assignment probability, so the treatment residual would be the constant shift above,
and an outcome model would cost a second pass over the data. The propensity is accepted for
interface parity and validated, nothing else.

EconML is imported inside the methods, never at module level (shared rule for heavy libraries).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from liftcast.hte.learners import FloatArray, IntArray, Nuisance, UpliftLearner, _validate_propensity

if TYPE_CHECKING:
    from econml.grf import CausalForest as EconCausalForest

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "min_samples_leaf": 200,
    "max_features": 0.5,
    "max_samples": 0.45,
    "honest": True,
    "inference": False,
    "n_jobs": 4,
    "random_state": 0,
}
"""Forest settings fixed before any data was seen; no search was run.

``inference=False`` only changes how subsamples are drawn (each tree draws its own 45% of the
rows instead of four trees sharing one half-sample) and skips the variance machinery that
``predict_uplift`` never calls. Everything not listed keeps the EconML default; the full
``get_params()`` of the fitted forest is what the scripts hash.
"""

PREDICT_CHUNK = 500_000
"""Rows scored per call to the forest: bounds the per-row 2x2 solves and thread buffers in RAM."""


class CausalForest(UpliftLearner):
    """Honest causal forest with the ``fit(X, t, y)`` / ``predict_uplift(X)`` interface.

    Parameters
    ----------
    params
        Keyword arguments for ``econml.grf.CausalForest`` merged over :data:`DEFAULT_PARAMS`
        (``n_jobs`` and ``random_state`` included).
    propensity
        Known design probability of treatment, validated and otherwise unused (see the module
        docstring).
    """

    name = "CF"

    def __init__(self, params: dict[str, Any] | None = None, *, propensity: float) -> None:
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.propensity = _validate_propensity(propensity)
        self.binary = True
        self._fitted = False

    def _fit(
        self, X: FloatArray, t: IntArray, y: FloatArray, *, fold: IntArray | None, nuisance: Nuisance | None
    ) -> None:
        from econml.grf import CausalForest as EconCausalForest  # lazy: see the module docstring

        self._forest: EconCausalForest = EconCausalForest(**self.params)
        self._forest.fit(
            np.ascontiguousarray(X, dtype=np.float32),
            np.asarray(t, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
        )

    def _predict_uplift(self, X: FloatArray) -> NDArray[np.float32]:
        if X.ndim != 2 or X.shape[1] != self._forest.n_features_:
            raise ValueError(f"X must have shape (n, {self._forest.n_features_}), got {X.shape}")
        out = np.empty(X.shape[0], dtype=np.float32)
        for start in range(0, X.shape[0], PREDICT_CHUNK):
            chunk = np.ascontiguousarray(X[start : start + PREDICT_CHUNK], dtype=np.float32)
            out[start : start + PREDICT_CHUNK] = self._forest.predict(chunk).reshape(-1)
        return out

    def forest_params(self) -> dict[str, Any]:
        """Every constructor parameter of the EconML forest, defaults included (for config hashes)."""
        from econml.grf import CausalForest as EconCausalForest  # lazy: see the module docstring

        return dict(EconCausalForest(**self.params).get_params())
