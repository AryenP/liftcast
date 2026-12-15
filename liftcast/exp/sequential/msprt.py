"""Mixture sequential probability ratio test (mSPRT) with a normal mixing distribution.

The mSPRT (Robbins 1970; Johari, Koomen, Pekelis & Walsh 2017/2022, "Always valid inference") tests
``H0: theta = 0`` for a difference in means that may be inspected after every observation. With
``theta_hat_n ~ N(theta, V_n)`` approximately, average the likelihood ratio of ``theta`` against 0
over a prior ``theta ~ N(0, tau^2)``:

    Lambda_n = sqrt(V_n / (V_n + tau^2)) * exp(tau^2 theta_hat_n^2 / (2 V_n (V_n + tau^2)))

Under the null ``Lambda_n`` is a non-negative martingale with mean 1, so by Ville's inequality
``P(exists n: Lambda_n >= 1/alpha) <= alpha``: rejecting the first time ``Lambda_n >= 1/alpha``
controls the type I error no matter how often or when one looks. Equivalent statements:

* the always-valid p-value ``p_n = min(p_{n-1}, 1 / Lambda_n)`` (with ``p_0 = 1``) satisfies
  ``P(exists n: p_n <= alpha) <= alpha``;
* the always-valid confidence interval is the set of ``theta_0`` whose mixture likelihood ratio
  has not reached ``1/alpha``:
  ``theta_hat_n +/- sqrt(2 V_n (V_n + tau^2) / tau^2 * ln(sqrt((V_n + tau^2) / V_n) / alpha))``.

``tau^2`` does not affect validity, only efficiency: the interval is tightest (relative to the
fixed-horizon one) around the sample size at which ``V_n`` is of the order of ``tau^2``. The rule
used throughout this project is ``tau`` = the effect the experiment is designed to detect (its
minimum detectable effect), fixed before any outcome data are seen; see
:func:`tau2_from_design`.

The normal approximation makes the guarantee asymptotic; ``liftcast.sim.peeking`` measures the
realised false-positive rate on real data.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special

from liftcast.exp.sequential.gst import SequentialResult, critical_value_test, standard_error
from liftcast.exp.welch import check_alpha

Array = NDArray[np.float64]


def _check_tau2(tau2: ArrayLike) -> Array:
    t2 = np.asarray(tau2, dtype=np.float64)
    if not np.all(np.isfinite(t2) & (t2 > 0)):
        raise ValueError("tau2 must be positive and finite")
    return t2


def tau2_from_design(planned_variance: ArrayLike, alpha: float = 0.05, power: float = 0.8) -> Array:
    """Mixing variance ``tau^2 = MDE^2`` of the fixed-horizon design the experiment was sized for.

    ``planned_variance`` is the variance the effect estimate is expected to have at the planned
    end of the experiment (``sigma^2 / (n p (1 - p))`` for a difference in means). The minimum
    detectable effect of a two-sided level-``alpha`` test with that variance is
    ``(z_{alpha/2} + z_power) sqrt(planned_variance)``; ``tau`` is set to it, so the prior puts
    its mass on effects of the size the experiment cares about.
    """
    check_alpha(alpha)
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power}")
    v = np.asarray(planned_variance, dtype=np.float64)
    if not np.all(np.isfinite(v) & (v > 0)):
        raise ValueError("planned_variance must be positive and finite")
    return (special.ndtri(1.0 - alpha / 2.0) + special.ndtri(power)) ** 2 * v


def log_likelihood_ratio(estimate: ArrayLike, variance: ArrayLike, tau2: ArrayLike) -> Array:
    """``ln Lambda_n`` at each look; 0 (no evidence) where the variance is degenerate.

    Computed on the log scale: with tens of millions of users and a real effect the ratio itself
    overflows double precision.
    """
    est = np.asarray(estimate, dtype=np.float64)
    v = standard_error(variance) ** 2
    t2 = _check_tau2(tau2)
    log_lr = 0.5 * np.log(v / (v + t2)) + t2 * est**2 / (2.0 * v * (v + t2))
    return np.where(np.isfinite(log_lr), log_lr, 0.0)


def mixture_critical_value(variance: ArrayLike, tau2: ArrayLike, alpha: float = 0.05) -> Array:
    """Critical value on the z scale: ``Lambda_n >= 1/alpha`` exactly when ``|z_n|`` reaches it.

    ``sqrt(2 (V + tau^2) / tau^2 * ln(sqrt((V + tau^2) / V) / alpha))``. It is always larger than
    the fixed-horizon ``z_{alpha/2}`` and grows without bound both as ``V -> infinity`` (no data)
    and, like ``sqrt(ln n)``, as ``V -> 0``.
    """
    check_alpha(alpha)
    v = standard_error(variance) ** 2
    t2 = _check_tau2(tau2)
    crit = np.sqrt(2.0 * (v + t2) / t2 * (0.5 * np.log((v + t2) / v) - math.log(alpha)))
    return np.where(np.isfinite(crit), crit, np.inf)


def always_valid_p(estimate: ArrayLike, variance: ArrayLike, tau2: ArrayLike) -> Array:
    """Always-valid p-values ``p_n = min(p_{n-1}, 1 / Lambda_n)`` along the last axis."""
    log_lr = log_likelihood_ratio(estimate, variance, tau2)
    return np.minimum.accumulate(np.exp(-np.maximum(log_lr, 0.0)), axis=-1)


def msprt_test(
    estimate: ArrayLike, variance: ArrayLike, *, tau2: ArrayLike, alpha: float = 0.05
) -> SequentialResult:
    """mSPRT over a sequence of looks.

    Parameters
    ----------
    estimate, variance
        ``(..., K)`` effect estimate and its estimated variance at each look.
    tau2
        Mixing variance, a scalar or an array broadcastable to ``estimate`` (e.g. ``(..., 1)`` for
        one value per experiment). Must be fixed before the data are seen.
    alpha
        Type I error bound over the whole sequence.

    Returns
    -------
    SequentialResult
        ``reject[..., k]`` is ``Lambda_k >= 1/alpha``; ``p_value`` is the always-valid p-value, so
        ``p_value[..., k] <= alpha`` exactly when some look up to ``k`` rejected; ``lower`` and
        ``upper`` are the always-valid interval at each look.
    """
    critical = mixture_critical_value(variance, tau2, alpha)
    return critical_value_test(estimate, variance, critical, always_valid_p(estimate, variance, tau2))
