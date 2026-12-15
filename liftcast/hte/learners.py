"""Meta-learners for the conditional average treatment effect (CATE, "uplift").

Every learner estimates ``tau(x) = E[Y(1) - Y(0) | X = x]`` from a *randomised* experiment and
exposes the same two methods, ``fit(X, t, y)`` and ``predict_uplift(X)``. They are thin wrappers
around LightGBM (``lightgbm.LGBMClassifier`` / ``LGBMRegressor``), which is what stays practical
at ten million rows; nothing here calls EconML. LightGBM is imported lazily, when a model is
fitted: importing it next to torch loads two OpenMP runtimes and crashes on macOS, so merely
importing this module must not pull it in.

The propensity ``e = P(T = 1)`` is **known by design and fixed**: it is a constructor argument,
never a fitted model. Estimating a quantity the experimenter set can only add noise, and a
flexible propensity model would start "explaining" chance imbalances between the arms.

==================  ==========================================================================
learner             what is fitted
==================  ==========================================================================
:class:`SLearner`   one outcome model ``mu(x, t)``; ``tau = mu(x, 1) - mu(x, 0)``
:class:`TLearner`   one outcome model per arm; ``tau = mu1(x) - mu0(x)``
:class:`TransformedOutcome`  one regression of ``Z = Y (T - e) / (e (1 - e))``; ``E[Z | x] = tau(x)``
:class:`XLearner`   imputed effects ``Y - mu0(x)`` (treated) and ``mu1(x) - Y`` (control), one
                    regression each, combined as ``e tau0 + (1 - e) tau1`` (Kunzel et al. 2019)
:class:`DRLearner`  regression of the doubly-robust (AIPW) score (Kennedy 2023)
:class:`RLearner`   residual-on-residual loss of Nie & Wager (2021) with ``T - e`` as the
                    treatment residual
==================  ==========================================================================

X, DR and R need the outcome models ``mu0``/``mu1`` as *nuisances*. They are **cross-fitted**:
the value used for a unit comes from models trained on other folds, so the second stage never
regresses a unit's pseudo-outcome on a prediction that already memorised that unit's outcome.
Folds are supplied by the caller (hash buckets in this project) so a unit's fold is stable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import lightgbm as lgb

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_child_samples": 500,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "max_bin": 63,
    "verbose": -1,
}
"""Base-learner settings. Pass ``n_jobs`` explicitly: LightGBM otherwise takes every core."""

FloatArray = NDArray[np.floating[Any]]
IntArray = NDArray[np.integer[Any]]


@dataclass(frozen=True)
class Nuisance:
    """Out-of-fold outcome predictions ``mu0(x) = E[Y | x, T=0]`` and ``mu1(x) = E[Y | x, T=1]``."""

    mu0: NDArray[np.float32]
    mu1: NDArray[np.float32]


def _validate(X: FloatArray, t: IntArray, y: FloatArray) -> None:
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (n, p), got shape {X.shape}")
    if t.shape != (X.shape[0],) or y.shape != (X.shape[0],):
        raise ValueError("X, t and y must have the same number of rows")
    arms = np.unique(t)
    if not np.array_equal(arms, [0, 1]):
        raise ValueError(f"t must contain both arms coded 0/1, got values {arms.tolist()}")


def _validate_propensity(propensity: float) -> float:
    if not 0.0 < propensity < 1.0:
        raise ValueError(f"propensity must be strictly between 0 and 1, got {propensity}")
    return float(propensity)


def _fit_model(
    X: FloatArray,
    target: FloatArray,
    *,
    classify: bool,
    params: dict[str, Any],
    sample_weight: FloatArray | None = None,
) -> lgb.LGBMModel:
    import lightgbm as lgb  # lazy: see the module docstring

    model = lgb.LGBMClassifier(**params) if classify else lgb.LGBMRegressor(**params)
    model.fit(X, target, sample_weight=sample_weight)
    return model


def _predict(model: lgb.LGBMModel, X: FloatArray) -> NDArray[np.float32]:
    """Probability of the positive class for classifiers, the regression mean otherwise."""
    pred = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)
    return np.asarray(pred, dtype=np.float32)


def cross_fit_outcomes(
    X: FloatArray,
    t: IntArray,
    y: FloatArray,
    fold: IntArray,
    *,
    binary: bool = True,
    params: dict[str, Any] | None = None,
) -> Nuisance:
    """Out-of-fold per-arm outcome predictions for every unit.

    For each fold label, ``mu0`` is fitted on the control units and ``mu1`` on the treated units
    of the *other* folds, and both score the held-out fold. A unit's own outcome therefore never
    influences its ``mu0``/``mu1``.

    Parameters
    ----------
    X, t, y
        ``(n, p)`` pre-treatment features, ``(n,)`` 0/1 assignment, ``(n,)`` outcome.
    fold
        ``(n,)`` integer fold label per unit (at least two distinct labels).
    binary
        Fit classifiers and return probabilities (0/1 outcome) rather than regressors.
    params
        LightGBM parameters; defaults to :data:`DEFAULT_PARAMS`.
    """
    _validate(X, t, y)
    if fold.shape != t.shape:
        raise ValueError("fold must have one label per row")
    labels = np.unique(fold)
    if labels.size < 2:
        raise ValueError("cross-fitting needs at least two folds")
    kwargs = {**DEFAULT_PARAMS, **(params or {})}
    mu = [np.empty(t.shape[0], dtype=np.float32) for _ in range(2)]
    for label in labels:
        held_out = fold == label
        for arm in (0, 1):
            rows = ~held_out & (t == arm)
            model = _fit_model(X[rows], y[rows], classify=binary, params=kwargs)
            mu[arm][held_out] = _predict(model, X[held_out])
    return Nuisance(mu0=mu[0], mu1=mu[1])


def transformed_outcome(y: FloatArray, t: IntArray, propensity: float) -> NDArray[np.float64]:
    """``Z = Y (T - e) / (e (1 - e))``: ``Y / e`` for treated, ``-Y / (1 - e)`` for control units.

    With ``e`` the true assignment probability, ``E[Z | x] = mu1(x) - mu0(x)``, so ``Z`` is an
    unbiased (and very noisy) stand-in for the individual effect.
    """
    e = _validate_propensity(propensity)
    return np.asarray(y, dtype=np.float64) * (np.asarray(t, dtype=np.float64) - e) / (e * (1.0 - e))


def doubly_robust_outcome(
    y: FloatArray, t: IntArray, nuisance: Nuisance, propensity: float
) -> NDArray[np.float64]:
    """AIPW score ``mu1 - mu0 + T (Y - mu1) / e - (1 - T) (Y - mu0) / (1 - e)``.

    It is the model's own effect estimate plus the transformed outcome of the *residuals*.
    With the true ``e`` its conditional mean is ``tau(x)`` for any ``mu0``/``mu1``; the better
    the outcome models, the smaller the residuals and the variance.
    """
    e = _validate_propensity(propensity)
    y64, t64 = np.asarray(y, dtype=np.float64), np.asarray(t, dtype=np.float64)
    mu0, mu1 = nuisance.mu0.astype(np.float64), nuisance.mu1.astype(np.float64)
    return mu1 - mu0 + t64 * (y64 - mu1) / e - (1.0 - t64) * (y64 - mu0) / (1.0 - e)


class UpliftLearner(ABC):
    """Common interface: ``fit(X, t, y)`` then ``predict_uplift(X)``.

    Parameters
    ----------
    params
        LightGBM parameters merged over :data:`DEFAULT_PARAMS` (pass ``n_jobs`` and
        ``random_state`` here).
    binary
        The outcome is 0/1: outcome models are classifiers and predict probabilities. Models of
        pseudo-outcomes (which are real-valued) are always regressors.
    """

    name: str

    def __init__(self, params: dict[str, Any] | None = None, *, binary: bool = True) -> None:
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.binary = binary
        self._fitted = False

    def fit(
        self,
        X: FloatArray,
        t: IntArray,
        y: FloatArray,
        *,
        fold: IntArray | None = None,
        nuisance: Nuisance | None = None,
    ) -> UpliftLearner:
        """Fit on ``(n, p)`` features, ``(n,)`` 0/1 assignment and ``(n,)`` outcome.

        ``fold`` (integer labels) defines the cross-fitting folds for learners that need
        nuisances; ``nuisance`` supplies already cross-fitted ``mu0``/``mu1`` instead, so several
        learners can share one nuisance fit. Learners without nuisances ignore both.
        """
        _validate(X, t, y)
        self._fit(X, t, y, fold=fold, nuisance=nuisance)
        self._fitted = True
        return self

    def predict_uplift(self, X: FloatArray) -> NDArray[np.float32]:
        """Predicted ``tau(x)`` for each row of ``X``."""
        if not self._fitted:
            raise RuntimeError(f"{type(self).__name__} must be fitted before predict_uplift")
        return self._predict_uplift(X)

    @abstractmethod
    def _fit(
        self, X: FloatArray, t: IntArray, y: FloatArray, *, fold: IntArray | None, nuisance: Nuisance | None
    ) -> None: ...

    @abstractmethod
    def _predict_uplift(self, X: FloatArray) -> NDArray[np.float32]: ...

    def _nuisance(
        self, X: FloatArray, t: IntArray, y: FloatArray, fold: IntArray | None, nuisance: Nuisance | None
    ) -> Nuisance:
        if nuisance is not None:
            if nuisance.mu0.shape != t.shape or nuisance.mu1.shape != t.shape:
                raise ValueError("nuisance predictions must have one value per row")
            return nuisance
        if fold is None:
            raise ValueError(f"{type(self).__name__} needs `fold` labels (or a precomputed `nuisance`)")
        return cross_fit_outcomes(X, t, y, fold, binary=self.binary, params=self.params)


class SLearner(UpliftLearner):
    """Single model with the treatment as one more feature: ``tau = mu(x, 1) - mu(x, 0)``.

    The treatment column competes with every other feature for splits, so when the effect is
    small relative to the baseline signal the trees may barely use it and the predicted uplift
    is shrunk towards zero (and tied at exactly zero wherever no tree on the path splits on it).
    """

    name = "S"

    def _fit(
        self, X: FloatArray, t: IntArray, y: FloatArray, *, fold: IntArray | None, nuisance: Nuisance | None
    ) -> None:
        self._model = _fit_model(np.column_stack([X, t]), y, classify=self.binary, params=self.params)

    def _predict_uplift(self, X: FloatArray) -> NDArray[np.float32]:
        arm = np.empty((X.shape[0], 1), dtype=X.dtype)
        arm[:] = 1
        treated = _predict(self._model, np.hstack([X, arm]))
        arm[:] = 0
        return treated - _predict(self._model, np.hstack([X, arm]))


class TLearner(UpliftLearner):
    """Two models, one per arm: ``tau = mu1(x) - mu0(x)``.

    Each model is tuned to predict the *level* of the outcome; the uplift is the difference of
    two separately regularised fits, so their errors do not cancel and can dominate a small
    effect. With an 85/15 split the control model also sees far less data than the treated one.
    """

    name = "T"

    def _fit(
        self, X: FloatArray, t: IntArray, y: FloatArray, *, fold: IntArray | None, nuisance: Nuisance | None
    ) -> None:
        self._models = [
            _fit_model(X[t == arm], y[t == arm], classify=self.binary, params=self.params) for arm in (0, 1)
        ]

    def _predict_uplift(self, X: FloatArray) -> NDArray[np.float32]:
        return _predict(self._models[1], X) - _predict(self._models[0], X)


class TransformedOutcome(UpliftLearner):
    """Regression on the transformed outcome ``Z = Y (T - e) / (e (1 - e))``.

    With a known propensity ``e``, ``E[Z | x] = mu1(x) - mu0(x) = tau(x)``, so a single
    regression of ``Z`` on ``x`` targets the uplift directly. This is the known-propensity form
    of the class-transformation approach: the classic binary version (``Z = Y T + (1 - Y)(1 - T)``,
    ``tau = 2 P(Z = 1 | x) - 1``) is only valid at ``e = 0.5``. The price is variance: ``Z`` is
    ``Y / e`` for treated and ``-Y / (1 - e)`` for control units, so at ``e = 0.85`` each control
    responder carries a target of -6.7.
    """

    name = "TO"

    def __init__(
        self, params: dict[str, Any] | None = None, *, propensity: float, binary: bool = True
    ) -> None:
        super().__init__(params, binary=binary)
        self.propensity = _validate_propensity(propensity)

    def _fit(
        self, X: FloatArray, t: IntArray, y: FloatArray, *, fold: IntArray | None, nuisance: Nuisance | None
    ) -> None:
        z = transformed_outcome(y, t, self.propensity).astype(np.float32)
        self._model = _fit_model(X, z, classify=False, params=self.params)

    def _predict_uplift(self, X: FloatArray) -> NDArray[np.float32]:
        return _predict(self._model, X)


class XLearner(UpliftLearner):
    """X-learner: regress imputed individual effects, then combine with the propensity.

    Treated units get ``D1 = Y - mu0(x)`` and control units ``D0 = mu1(x) - Y`` (cross-fitted
    ``mu``). ``tau1`` is a regression of ``D1`` on the treated, ``tau0`` of ``D0`` on the
    controls, and the prediction is ``e tau0(x) + (1 - e) tau1(x)``: each imputation is weighted
    by the size of the arm whose outcome model it relies on. With 85% treated, most weight goes
    to ``tau0``, whose imputation uses the well-estimated treated-arm model ``mu1``; ``tau1``
    relies on ``mu0``, fitted on the small control arm, and gets 15%.
    """

    name = "X"

    def __init__(
        self, params: dict[str, Any] | None = None, *, propensity: float, binary: bool = True
    ) -> None:
        super().__init__(params, binary=binary)
        self.propensity = _validate_propensity(propensity)

    def _fit(
        self, X: FloatArray, t: IntArray, y: FloatArray, *, fold: IntArray | None, nuisance: Nuisance | None
    ) -> None:
        nu = self._nuisance(X, t, y, fold, nuisance)
        treated = t == 1
        d1 = (y[treated] - nu.mu0[treated]).astype(np.float32)
        d0 = (nu.mu1[~treated] - y[~treated]).astype(np.float32)
        self._tau1 = _fit_model(X[treated], d1, classify=False, params=self.params)
        self._tau0 = _fit_model(X[~treated], d0, classify=False, params=self.params)

    def _predict_uplift(self, X: FloatArray) -> NDArray[np.float32]:
        e = self.propensity
        return e * _predict(self._tau0, X) + (1.0 - e) * _predict(self._tau1, X)


class DRLearner(UpliftLearner):
    """DR-learner: regress the doubly-robust score on the features.

    The pseudo-outcome is the AIPW score with the known propensity,

    ``phi = mu1(x) - mu0(x) + T (Y - mu1(x)) / e - (1 - T) (Y - mu0(x)) / (1 - e)``.

    Because ``e`` is the true assignment probability, ``E[phi | x] = tau(x)`` whatever the
    quality of ``mu0``/``mu1``; good outcome models only shrink the variance of ``phi``
    relative to the raw transformed outcome.
    """

    name = "DR"

    def __init__(
        self, params: dict[str, Any] | None = None, *, propensity: float, binary: bool = True
    ) -> None:
        super().__init__(params, binary=binary)
        self.propensity = _validate_propensity(propensity)

    def _fit(
        self, X: FloatArray, t: IntArray, y: FloatArray, *, fold: IntArray | None, nuisance: Nuisance | None
    ) -> None:
        nu = self._nuisance(X, t, y, fold, nuisance)
        phi = doubly_robust_outcome(y, t, nu, self.propensity).astype(np.float32)
        self._model = _fit_model(X, phi, classify=False, params=self.params)

    def _predict_uplift(self, X: FloatArray) -> NDArray[np.float32]:
        return _predict(self._model, X)


class RLearner(UpliftLearner):
    """R-learner: minimise the residual-on-residual loss of Nie & Wager.

    With ``m(x) = E[Y | x]`` and treatment residual ``T - e``, the loss
    ``sum_i ((Y_i - m(x_i)) - (T_i - e) tau(x_i))^2`` equals a weighted least-squares problem
    with target ``(Y - m) / (T - e)`` and weight ``(T - e)^2``. Under a known constant
    propensity ``m(x) = e mu1(x) + (1 - e) mu0(x)``, so the same cross-fitted per-arm outcome
    models serve as the nuisance.
    """

    name = "R"

    def __init__(
        self, params: dict[str, Any] | None = None, *, propensity: float, binary: bool = True
    ) -> None:
        super().__init__(params, binary=binary)
        self.propensity = _validate_propensity(propensity)

    def _fit(
        self, X: FloatArray, t: IntArray, y: FloatArray, *, fold: IntArray | None, nuisance: Nuisance | None
    ) -> None:
        nu = self._nuisance(X, t, y, fold, nuisance)
        e = self.propensity
        t_res = t - e
        y_res = y - (e * nu.mu1 + (1.0 - e) * nu.mu0)
        self._model = _fit_model(
            X,
            (y_res / t_res).astype(np.float32),
            classify=False,
            params=self.params,
            sample_weight=(t_res**2).astype(np.float32),
        )

    def _predict_uplift(self, X: FloatArray) -> NDArray[np.float32]:
        return _predict(self._model, X)


LEARNERS: dict[str, type[UpliftLearner]] = {
    cls.name: cls for cls in (TLearner, TransformedOutcome, XLearner, DRLearner, SLearner, RLearner)
}


def make_learner(
    name: str, params: dict[str, Any] | None = None, *, propensity: float, binary: bool = True
) -> UpliftLearner:
    """Build a learner by short name (``T``, ``TO``, ``X``, ``DR``, ``S``, ``R``).

    ``propensity`` is the known design probability of treatment. It is validated for every
    learner and ignored by S and T, which do not use it.
    """
    if name not in LEARNERS:
        raise ValueError(f"unknown learner {name!r}; choose from {sorted(LEARNERS)}")
    _validate_propensity(propensity)
    cls = LEARNERS[name]
    if cls in (SLearner, TLearner):
        return cls(params, binary=binary)
    return cls(params, propensity=propensity, binary=binary)
