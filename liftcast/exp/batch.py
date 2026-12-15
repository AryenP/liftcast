"""Vectorised estimators over many experiments at once.

The simulation harness evaluates thousands of random assignments per second by turning each
batch of assignments into one matrix product that yields every arm's sufficient statistics.
These functions take those statistics as arrays (one entry per simulated experiment) and return
arrays of effects and standard errors. They implement exactly the formulas of
:mod:`liftcast.exp.welch`, :mod:`liftcast.exp.cuped` and :mod:`liftcast.exp.delta`; the test
suite checks the two paths agree to floating-point precision.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import special

Array = NDArray[np.float64]


def two_sided_p(effect: Array, se: Array) -> Array:
    """Two-sided normal p-values; NaN where the standard error is zero (degenerate sample)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.abs(effect) / se
    p = special.erfc(z / np.sqrt(2.0))
    return np.where(se > 0, p, np.nan)


def _var(n: Array, s: Array, ss: Array) -> Array:
    return np.maximum((ss - s**2 / n) / (n - 1), 0.0)


def welch_batch(
    n_c: Array, s_c: Array, ss_c: Array, n_t: Array, s_t: Array, ss_t: Array
) -> tuple[Array, Array]:
    """Difference in means and Welch standard error for each experiment."""
    effect = s_t / n_t - s_c / n_c
    se = np.sqrt(_var(n_c, s_c, ss_c) / n_c + _var(n_t, s_t, ss_t) / n_t)
    return effect, se


def cuped_batch(
    n_c: Array, sy_c: Array, syy_c: Array, sx_c: Array, sxx_c: Array, sxy_c: Array,
    n_t: Array, sy_t: Array, syy_t: Array, sx_t: Array, sxx_t: Array, sxy_t: Array,
) -> tuple[Array, Array, Array]:  # fmt: skip
    """Single-covariate CUPED: effect, standard error and pooled ``theta`` per experiment."""
    cxx_c, cxx_t = sxx_c - sx_c**2 / n_c, sxx_t - sx_t**2 / n_t
    cxy_c, cxy_t = sxy_c - sx_c * sy_c / n_c, sxy_t - sx_t * sy_t / n_t
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = np.where(cxx_c + cxx_t > 0, (cxy_c + cxy_t) / (cxx_c + cxx_t), 0.0)
    effect = (sy_t / n_t - sy_c / n_c) - theta * (sx_t / n_t - sx_c / n_c)
    var_c = _var(n_c, sy_c, syy_c) - 2 * theta * cxy_c / (n_c - 1) + theta**2 * cxx_c / (n_c - 1)
    var_t = _var(n_t, sy_t, syy_t) - 2 * theta * cxy_t / (n_t - 1) + theta**2 * cxx_t / (n_t - 1)
    se = np.sqrt(np.maximum(var_c, 0.0) / n_c + np.maximum(var_t, 0.0) / n_t)
    return effect, se, theta


def _ratio(
    n: Array, s_num: Array, s_den: Array, s_num2: Array, s_den2: Array, s_nd: Array
) -> tuple[Array, Array]:
    mu_n, mu_d = s_num / n, s_den / n
    var_n = (s_num2 - n * mu_n**2) / (n - 1)
    var_d = (s_den2 - n * mu_d**2) / (n - 1)
    cov = (s_nd - n * mu_n * mu_d) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = mu_n / mu_d
        var = (var_n - 2 * ratio * cov + ratio**2 * var_d) / (mu_d**2 * n)
    return ratio, np.maximum(var, 0.0)


def delta_batch(
    n_c: Array, num_c: Array, den_c: Array, num2_c: Array, den2_c: Array, nd_c: Array,
    n_t: Array, num_t: Array, den_t: Array, num2_t: Array, den2_t: Array, nd_t: Array,
) -> tuple[Array, Array]:  # fmt: skip
    """Ratio-metric difference and delta-method standard error per experiment."""
    r_c, v_c = _ratio(n_c, num_c, den_c, num2_c, den2_c, nd_c)
    r_t, v_t = _ratio(n_t, num_t, den_t, num2_t, den2_t, nd_t)
    return r_t - r_c, np.sqrt(v_c + v_t)


def naive_ratio_batch(num_c: Array, den_c: Array, num_t: Array, den_t: Array) -> tuple[Array, Array]:
    """Ratio difference with the (wrong) per-event binomial standard error."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p_c, p_t = num_c / den_c, num_t / den_t
        se = np.sqrt(p_c * (1 - p_c) / den_c + p_t * (1 - p_t) / den_t)
    return p_t - p_c, se


def srm_p_batch(n_c: Array, n_t: Array, treat_share: float) -> Array:
    """Chi-square SRM p-value (1 degree of freedom) per experiment."""
    total = n_c + n_t
    e_t, e_c = total * treat_share, total * (1 - treat_share)
    chi2 = (n_t - e_t) ** 2 / e_t + (n_c - e_c) ** 2 / e_c
    return special.erfc(np.sqrt(chi2 / 2.0))
