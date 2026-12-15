"""Analytic power, sample size and minimum detectable effect for a two-arm test.

All formulas are for a two-sided z-test on a difference in means. Variance reduction enters
through ``rho2``: with a covariate whose squared correlation with the outcome is ``rho2``,
the outcome variance is multiplied by ``1 - rho2``, and so is the required sample size.
"""

from __future__ import annotations

import math

from scipy import stats


def _check(alpha: float, rho2: float, treat_share: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not 0 <= rho2 < 1:
        raise ValueError(f"rho2 must be in [0, 1), got {rho2}")
    if not 0 < treat_share < 1:
        raise ValueError(f"treat_share must be in (0, 1), got {treat_share}")


def se_of_difference(n_total: float, variance: float, treat_share: float = 0.5, rho2: float = 0.0) -> float:
    """Standard error of the difference in means for ``n_total`` units split by ``treat_share``."""
    return math.sqrt(variance * (1 - rho2) / (n_total * treat_share * (1 - treat_share)))


def power(
    effect: float, n_total: float, variance: float, *, alpha: float = 0.05,
    treat_share: float = 0.5, rho2: float = 0.0,
) -> float:  # fmt: skip
    """Probability of rejecting the null when the true difference is ``effect``."""
    _check(alpha, rho2, treat_share)
    z = stats.norm.ppf(1 - alpha / 2)
    shift = abs(effect) / se_of_difference(n_total, variance, treat_share, rho2)
    return float(stats.norm.sf(z - shift) + stats.norm.cdf(-z - shift))


def sample_size(
    effect: float, variance: float, *, alpha: float = 0.05, power: float = 0.8,
    treat_share: float = 0.5, rho2: float = 0.0,
) -> float:  # fmt: skip
    """Total units needed to detect ``effect`` with the requested power."""
    _check(alpha, rho2, treat_share)
    if effect == 0:
        raise ValueError("effect must be non-zero")
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return z**2 * variance * (1 - rho2) / (effect**2 * treat_share * (1 - treat_share))


def mde(
    n_total: float, variance: float, *, alpha: float = 0.05, power: float = 0.8,
    treat_share: float = 0.5, rho2: float = 0.0,
) -> float:  # fmt: skip
    """Smallest absolute effect detectable with the requested power."""
    _check(alpha, rho2, treat_share)
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * se_of_difference(n_total, variance, treat_share, rho2))
