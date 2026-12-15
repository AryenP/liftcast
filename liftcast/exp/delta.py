"""Delta-method inference for ratio metrics (Deng, Knoblich & Lu 2018).

A metric such as conversions per visit is a ratio of two sums over users. When users are the
randomisation unit, visits within a user are not independent, so treating each visit as an
observation understates the variance. The delta method linearises the ratio around the
per-user means of numerator and denominator.
"""

from __future__ import annotations

import math

from liftcast.exp.suffstats import Moments, RatioMoments
from liftcast.exp.welch import Estimate, normal_estimate


def ratio_and_variance(arm: RatioMoments) -> tuple[float, float]:
    """Return the ratio ``sum(num)/sum(den)`` and the delta-method variance of that ratio."""
    n = arm.n
    mu_n, mu_d = arm.s_num / n, arm.s_den / n
    if mu_d == 0:
        raise ValueError("denominator mean is zero; the ratio metric is undefined")
    var_n = (arm.s_num2 - n * mu_n**2) / (n - 1)
    var_d = (arm.s_den2 - n * mu_d**2) / (n - 1)
    cov = (arm.s_numden - n * mu_n * mu_d) / (n - 1)
    ratio = mu_n / mu_d
    var = (var_n - 2 * ratio * cov + ratio**2 * var_d) / (mu_d**2 * n)
    return ratio, max(var, 0.0)


def ratio_test(control: RatioMoments, treatment: RatioMoments, alpha: float = 0.05) -> Estimate:
    """Difference in a ratio metric between arms with a delta-method standard error."""
    r_c, v_c = ratio_and_variance(control)
    r_t, v_t = ratio_and_variance(treatment)
    se = math.sqrt(v_c + v_t)
    # Present each arm as pseudo-moments whose mean and variance-of-mean match the ratio, so the
    # relative-lift interval can reuse the same code path as plain means.
    pseudo_c = Moments(control.n, r_c * control.n, (v_c * control.n * (control.n - 1)) + r_c**2 * control.n)
    pseudo_t = Moments(
        treatment.n,
        r_t * treatment.n,
        (v_t * treatment.n * (treatment.n - 1)) + r_t**2 * treatment.n,
    )
    return normal_estimate(r_t - r_c, se, pseudo_c, pseudo_t, alpha, "delta")


def naive_ratio_se(control: RatioMoments, treatment: RatioMoments) -> float:
    """The *wrong* standard error that treats each denominator event as independent.

    Only valid for a binary numerator per denominator event. Kept so the A/A simulations can
    show what skipping the delta method costs.
    """
    out = 0.0
    for arm in (control, treatment):
        p = arm.s_num / arm.s_den
        out += p * (1 - p) / arm.s_den
    return math.sqrt(out)
