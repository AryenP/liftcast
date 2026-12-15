"""Asymptotic confidence sequences for a difference in means.

A ``(1 - alpha)`` confidence sequence (CS) is a sequence of intervals ``C_1, C_2, ...`` that
contains the true effect at *every* sample size simultaneously with probability ``1 - alpha``, so
it can be read after each observation and the experiment stopped at any data-dependent time.

Waudby-Smith, Arbour, Sinha, Kennedy & Ramdas ("Time-uniform central limit theory and asymptotic
confidence sequences", Annals of Statistics 2024, Theorem 2.2) show that for observations with
running mean ``mu_hat_t`` and running standard deviation ``sigma_hat_t``,

    mu_hat_t +/- sigma_hat_t * sqrt(2 (t rho^2 + 1) / (t^2 rho^2) * ln(sqrt(t rho^2 + 1) / alpha))

is an asymptotic CS for any ``rho > 0``: a time-uniform analogue of the CLT interval that needs
only finite variance. For a two-arm experiment the same result applies to the influence-function
representation of the effect estimate: with ``n`` units in total and ``V_n`` the estimated variance
of the estimate, the per-unit variance is ``sigma_hat^2 = n V_n`` and ``t = n``.

``rho`` decides at which sample size the sequence is tightest. The authors' recommendation
(their Appendix B.2) for making the width smallest at a chosen time ``t*`` is

    rho(t*) = sqrt((-2 ln(alpha) + ln(-2 ln(alpha) + 1)) / t*)

an explicit approximation to the exact minimiser. ``t*`` must be declared in advance; here it is
always the planned total sample size.

This boundary is the same normal-mixture boundary as the mSPRT interval of
:mod:`liftcast.exp.sequential.msprt` under ``tau^2 = rho^2 sigma^2``. The two methods differ in
how the tuning parameter is chosen and in that the CS re-estimates ``sigma`` at every look,
whereas the mSPRT keeps ``tau^2`` fixed on the effect scale.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from liftcast.exp.sequential.gst import SequentialResult, critical_value_test
from liftcast.exp.welch import check_alpha

Array = NDArray[np.float64]


def rho_for(t_star: ArrayLike, alpha: float = 0.05) -> Array:
    """Tuning parameter that (approximately) minimises the CS width at sample size ``t_star``."""
    check_alpha(alpha)
    t = np.asarray(t_star, dtype=np.float64)
    if not np.all(np.isfinite(t) & (t > 0)):
        raise ValueError("t_star must be positive and finite")
    a = -2.0 * math.log(alpha)
    return np.sqrt((a + math.log(a + 1.0)) / t)


def cs_critical_value(n: ArrayLike, rho: ArrayLike, alpha: float = 0.05) -> Array:
    """CS half-width in units of the standard error ``sigma_hat / sqrt(n)``.

    ``sqrt(2 (n rho^2 + 1) / (n rho^2) * ln(sqrt(n rho^2 + 1) / alpha))``: the radius of the
    confidence sequence divided by the fixed-sample standard error, i.e. the critical value the
    z statistic has to reach at sample size ``n``.
    """
    check_alpha(alpha)
    size = np.asarray(n, dtype=np.float64)
    r = np.asarray(rho, dtype=np.float64)
    if not np.all(np.isfinite(size) & (size > 0)):
        raise ValueError("n must be positive and finite")
    if not np.all(np.isfinite(r) & (r > 0)):
        raise ValueError("rho must be positive and finite")
    scaled = size * r**2
    return np.sqrt(2.0 * (scaled + 1.0) / scaled * (0.5 * np.log1p(scaled) - math.log(alpha)))


def cs_test(
    estimate: ArrayLike, variance: ArrayLike, n: ArrayLike, *, t_star: ArrayLike, alpha: float = 0.05
) -> SequentialResult:
    """Asymptotic confidence sequence over a sequence of looks; reject when it excludes zero.

    Parameters
    ----------
    estimate, variance
        ``(..., K)`` effect estimate and its estimated variance at each look.
    n
        Total number of units (both arms) at each look, broadcastable to ``estimate``.
    t_star
        Pre-declared total sample size at which the sequence should be tightest; a scalar or an
        array broadcastable to ``estimate``.
    alpha
        Miscoverage bound over the whole sequence.

    Returns
    -------
    SequentialResult
        ``lower`` and ``upper`` are the confidence sequence at each look, ``estimate -/+
        critical * se``; ``reject`` marks looks whose interval excludes zero. Looks with a
        degenerate variance have an unbounded interval.
    """
    return critical_value_test(estimate, variance, cs_critical_value(n, rho_for(t_star, alpha), alpha))
