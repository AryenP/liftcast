"""Conjugate Bayesian updates with empirical-Bayes priors, and the expected loss of a choice.

Two conjugate pairs cover A/B tests on a rate:

* normal-normal, for an effect estimate with a known standard error (a lift on the log-odds
  scale, a difference in means). Prior ``theta ~ N(m, t^2)``, data ``y | theta ~ N(theta, s^2)``,
  posterior ``N((t^2 y + s^2 m) / (t^2 + s^2), t^2 s^2 / (t^2 + s^2))``.
* beta-binomial, for an arm's click rate. Prior ``p ~ Beta(a, b)``, data ``c | p ~ Bin(n, p)``,
  posterior ``Beta(a + c, b + n - c)``.

"Empirical Bayes" means the prior is estimated from many past experiments by maximising the
marginal likelihood, instead of being asserted (:func:`fit_normal_prior`, :func:`fit_beta_prior`).

A posterior probability of being best says how likely a choice is right, not how costly it is
when wrong. The *expected loss* of choosing an arm is ``E[max(other - chosen, 0)]``: the lift
given up, averaged over the posterior, counting only the cases where the chosen arm is in fact
worse. It is the quantity practitioners report next to the posterior probability, because a
60%-likely winner with a negligible downside is a safer ship than a 90%-likely winner with a
fat left tail.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize, special, stats

Array = NDArray[np.float64]


@dataclass(frozen=True)
class NormalPosterior:
    """Posterior ``N(mean, sd^2)`` of an effect (arrays broadcast elementwise)."""

    mean: Array
    sd: Array

    def prob_positive(self) -> Array:
        """Posterior probability that the effect exceeds zero."""
        return prob_positive_normal(self.mean, self.sd)

    def interval(self, level: float = 0.90) -> tuple[Array, Array]:
        """Central (equal-tailed) credible interval."""
        check_level(level)
        z = stats.norm.ppf(0.5 + level / 2)
        return self.mean - z * self.sd, self.mean + z * self.sd


@dataclass(frozen=True)
class BetaPosterior:
    """Posterior ``Beta(a, b)`` of a rate (arrays broadcast elementwise)."""

    a: Array
    b: Array

    @property
    def mean(self) -> Array:
        """Posterior mean ``a / (a + b)``."""
        return self.a / (self.a + self.b)

    def interval(self, level: float = 0.90) -> tuple[Array, Array]:
        """Central (equal-tailed) credible interval."""
        check_level(level)
        tail = (1 - level) / 2
        return stats.beta.ppf(tail, self.a, self.b), stats.beta.ppf(1 - tail, self.a, self.b)


def check_level(level: float) -> None:
    """Raise ``ValueError`` unless ``level`` lies strictly inside (0, 1)."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")


def _positive(x: ArrayLike, name: str, *, allow_zero: bool = False) -> Array:
    arr = np.asarray(x, dtype=np.float64)
    bad = (arr < 0) if allow_zero else (arr <= 0)
    if not np.isfinite(arr).all() or bad.any():
        raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}")
    return arr


def prob_positive_normal(mean: ArrayLike, sd: ArrayLike) -> Array:
    """``P(X > 0)`` for ``X ~ N(mean, sd^2)``; a point mass (``sd = 0``) gives 0 or 1."""
    mean, sd = np.asarray(mean, dtype=np.float64), _positive(sd, "sd", allow_zero=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, special.ndtr(mean / sd), (mean > 0).astype(np.float64))


def normal_normal_update(
    estimate: ArrayLike, se: ArrayLike, prior_mean: ArrayLike, prior_sd: ArrayLike
) -> NormalPosterior:
    """Posterior of ``theta`` given ``estimate ~ N(theta, se^2)`` and ``theta ~ N(prior_mean, prior_sd^2)``.

    The posterior mean is ``prior_mean + B (estimate - prior_mean)`` with shrinkage factor
    ``B = prior_sd^2 / (prior_sd^2 + se^2)``: a noisy estimate (large ``se``) is pulled most of the
    way to the prior mean, a precise one hardly moves. ``prior_sd = 0`` returns the prior mean.
    """
    y, s = np.asarray(estimate, dtype=np.float64), _positive(se, "se")
    m, t = np.asarray(prior_mean, dtype=np.float64), _positive(prior_sd, "prior_sd", allow_zero=True)
    shrink = t**2 / (t**2 + s**2)
    return NormalPosterior(m + shrink * (y - m), np.sqrt(shrink) * s)


def fit_normal_prior(estimate: ArrayLike, se: ArrayLike) -> tuple[float, float]:
    """Empirical-Bayes normal prior ``(mean, sd)`` by maximum marginal likelihood.

    Marginally ``estimate_i ~ N(mean, sd^2 + se_i^2)``. The mean has a closed form given the sd
    (a precision-weighted average), so the sd is found by a one-dimensional search over the
    profile likelihood. Returns ``sd = 0`` when the estimates vary no more than their noise.
    """
    y, s = np.asarray(estimate, dtype=np.float64), _positive(se, "se")
    if y.ndim != 1 or y.shape != s.shape or y.size < 2:
        raise ValueError("estimate and se must be one-dimensional, equal in length, with at least 2 entries")

    def profile(tau: float) -> tuple[float, float]:
        var = s**2 + tau**2
        mean = float(np.sum(y / var) / np.sum(1 / var))
        return float(0.5 * np.sum(np.log(var) + (y - mean) ** 2 / var)), mean

    upper = float(np.std(y)) + 1e-12
    best = optimize.minimize_scalar(lambda t: profile(t)[0], bounds=(0.0, upper), method="bounded")
    tau = float(best.x) if best.fun < profile(0.0)[0] else 0.0
    return profile(tau)[1], tau


def beta_binomial_update(
    clicks: ArrayLike, impressions: ArrayLike, prior_a: ArrayLike, prior_b: ArrayLike
) -> BetaPosterior:
    """Posterior ``Beta(a + clicks, b + impressions - clicks)`` of a click rate."""
    c, n = np.asarray(clicks, dtype=np.float64), np.asarray(impressions, dtype=np.float64)
    if (c < 0).any() or (c > n).any():
        raise ValueError("clicks must satisfy 0 <= clicks <= impressions")
    return BetaPosterior(_positive(prior_a, "prior_a") + c, _positive(prior_b, "prior_b") + n - c)


def beta_binomial_loglik(clicks: ArrayLike, impressions: ArrayLike, a: float, b: float) -> float:
    """Marginal log-likelihood of binomial counts under a ``Beta(a, b)`` prior (binomial coefficient omitted)."""
    c, n = np.asarray(clicks, dtype=np.float64), np.asarray(impressions, dtype=np.float64)
    return float(np.sum(special.betaln(a + c, b + n - c) - special.betaln(a, b)))


def fit_beta_prior(clicks: ArrayLike, impressions: ArrayLike) -> tuple[float, float]:
    """Empirical-Bayes ``Beta(a, b)`` prior for click rates by maximum marginal likelihood.

    Each arm's clicks are beta-binomial once its rate is integrated out. The search runs over
    ``(logit of the prior mean, log of the prior sample size a + b)``, which is far better
    conditioned than ``(a, b)``, starting from the method-of-moments fit.
    """
    c, n = np.asarray(clicks, dtype=np.float64), np.asarray(impressions, dtype=np.float64)
    if c.ndim != 1 or c.shape != n.shape or c.size < 2:
        raise ValueError(
            "clicks and impressions must be one-dimensional, equal in length, with at least 2 entries"
        )
    if (n < 1).any() or (c < 0).any() or (c > n).any():
        raise ValueError("need impressions >= 1 and 0 <= clicks <= impressions")
    rate = c / n
    mean = float(np.clip(c.sum() / n.sum(), 1e-6, 1 - 1e-6))
    excess = float(np.var(rate) - np.mean(mean * (1 - mean) / n))
    size0 = mean * (1 - mean) / excess - 1 if excess > 0 else 1e4

    def negloglik(x: Array) -> float:
        m, size = special.expit(x[0]), np.exp(x[1])
        return -beta_binomial_loglik(c, n, m * size, (1 - m) * size)

    start = np.array([special.logit(mean), np.log(np.clip(size0, 1.0, 1e6))])
    best = optimize.minimize(negloglik, start, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
    m, size = special.expit(best.x[0]), np.exp(best.x[1])
    return float(m * size), float((1 - m) * size)


def expected_loss_normal(
    chosen_mean: ArrayLike, chosen_sd: ArrayLike, other_mean: ArrayLike = 0.0, other_sd: ArrayLike = 0.0
) -> Array:
    """Expected loss ``E[max(other - chosen, 0)]`` for independent normal posteriors.

    With ``d = other - chosen ~ N(m, v)``, ``m = other_mean - chosen_mean`` and
    ``v = chosen_sd^2 + other_sd^2``, the loss is ``m Phi(m / sqrt(v)) + sqrt(v) phi(m / sqrt(v))``.
    The defaults compare a lift against a baseline fixed at zero: the expected size of a
    negative effect. A point mass (``v = 0``) gives ``max(m, 0)``.
    """
    m = np.asarray(other_mean, dtype=np.float64) - np.asarray(chosen_mean, dtype=np.float64)
    sd = np.hypot(
        _positive(chosen_sd, "chosen_sd", allow_zero=True), _positive(other_sd, "other_sd", allow_zero=True)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        z = m / sd
        loss = m * special.ndtr(z) + sd * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.where(sd > 0, loss, np.maximum(m, 0.0))


def prob_beta_greater(a1: float, b1: float, a2: float, b2: float) -> float:
    """``P(p1 > p2)`` for independent ``p1 ~ Beta(a1, b1)`` and ``p2 ~ Beta(a2, b2)``.

    Computed as ``integral of pdf1(x) cdf2(x) dx`` by adaptive quadrature, with the two means
    passed as break points because click-rate posteriors are narrow spikes near zero.
    """
    for value, name in ((a1, "a1"), (b1, "b1"), (a2, "a2"), (b2, "b2")):
        if not value > 0:
            raise ValueError(f"{name} must be positive, got {value}")
    first, second = stats.beta(a1, b1), stats.beta(a2, b2)
    lo = min(first.ppf(1e-13), second.ppf(1e-13))
    hi = max(first.ppf(1 - 1e-13), second.ppf(1 - 1e-13))
    points = sorted({float(np.clip(d.mean(), lo, hi)) for d in (first, second)})
    value, _ = integrate.quad(lambda x: first.pdf(x) * second.cdf(x), lo, hi, points=points, limit=200)
    return float(np.clip(value, 0.0, 1.0))


def expected_loss_beta(chosen_a: float, chosen_b: float, other_a: float, other_b: float) -> float:
    """Expected loss ``E[max(p_other - p_chosen, 0)]`` for independent beta posteriors, in rate units.

    Uses the identity ``x Beta(x; a, b) = a / (a + b) Beta(x; a + 1, b)``, which turns each
    partial expectation into a tail probability::

        E[(p_o - p_c)+] = E[p_o] P(p_o' > p_c) - E[p_c] P(p_o > p_c')

    where ``p_o' ~ Beta(a_o + 1, b_o)`` and ``p_c' ~ Beta(a_c + 1, b_c)``.
    """
    mean_other = other_a / (other_a + other_b)
    mean_chosen = chosen_a / (chosen_a + chosen_b)
    gain = mean_other * prob_beta_greater(other_a + 1, other_b, chosen_a, chosen_b)
    cost = mean_chosen * prob_beta_greater(other_a, other_b, chosen_a + 1, chosen_b)
    return max(gain - cost, 0.0)
