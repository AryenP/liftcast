"""Empirical-Bayes shrinkage for a population of A/B tests.

The problem. An experimentation programme runs thousands of tests and ships the arm that looks
best. The arm that looks best is partly best and partly lucky, so its measured lift overstates
its true lift (the winner's curse). If we knew how true effects are distributed across tests
(the prior ``g``), Bayes' rule would undo the luck: ``E[theta | estimate]`` is, on average,
right even for arms selected because their estimate was large.

The model. Package ``i`` has a true effect ``theta_i ~ g`` and an estimate
``y_i | theta_i ~ N(theta_i, s_i^2)`` with known standard error. The marginal density of ``y_i``
is the convolution of ``g`` with the noise, so ``g`` can be *deconvolved* from the estimates of
many packages by maximising the marginal likelihood ``sum_i log int N(y_i; theta, s_i^2) dg(theta)``.
Four families for ``g`` are fitted here: a normal, a location-scale Student-t (heavy tails, df
estimated), a zero-centred two-component scale mixture of normals (most effects tiny, a few
large), and a nonparametric distribution on a fixed grid (Kiefer & Wolfowitz 1956; Koenker &
Mizera 2014), fitted by EM.

Every fitted prior is represented as a finite mixture of normals (:class:`NormalMixture`): one
component for the normal, two for the scale mixture, point masses for the grid, and a
Gauss-Laguerre discretisation of the scale-mixture representation for the Student-t. Posterior
means, intervals, tail probabilities and predictive densities then share one closed-form
implementation.

The effect. :func:`package_effects` measures each package against the pooled *other* packages of
its test (leave-one-out) on the log-odds scale. Comparing with the test's pooled rate including
the package itself would put the package's own noise on both sides of the contrast, which
correlates estimate and comparator and shrinks every lift by the package's traffic share (a
quarter in a four-arm test, half in a two-arm one). Leave-one-out keeps the two sides
independent, so the standard error is a plain sum of two binomial variances.

Lifts of packages in the same test share data and so are dependent; the likelihood above treats
them as independent (a composite likelihood). Point estimates remain consistent, and all
uncertainty in this project is obtained by resampling whole tests, which respects the dependence.

Validation by thinning. :func:`thin` splits each package's traffic into two halves that are
independent given the true click rate. Estimates, winners and priors come from half A; half B is
an independent measurement of the same true effects, against which shrinkage is scored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, special

from liftcast.exp.bayes import check_level, expected_loss_normal, normal_normal_update, prob_positive_normal

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]

LOG_2PI = math.log(2 * math.pi)
NPMLE_GRID = np.linspace(-2.0, 2.0, 201)
"""Default support for the nonparametric prior: log-odds lifts from -2 to 2 in steps of 0.02."""
T_NODES = 96
T_DF_BOUNDS = (1.0, 200.0)


# --------------------------------------------------------------------------------------------
# Effects
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Effects:
    """Per-package lift against the other packages of the same test.

    ``lift`` and ``se`` are on the log-odds scale (the primary scale); ``abs_lift`` and
    ``abs_se`` are the difference in click rates (a secondary view). ``test`` holds integer test
    codes ``0..n_tests-1`` aligned with the rows.
    """

    test: IntArray
    lift: Array
    se: Array
    abs_lift: Array
    abs_se: Array

    @property
    def n_tests(self) -> int:
        """Number of distinct tests."""
        return int(self.test.max()) + 1


def _counts(
    test: ArrayLike, impressions: ArrayLike, clicks: ArrayLike
) -> tuple[IntArray, IntArray, IntArray]:
    t = np.asarray(test)
    n, c = np.asarray(impressions), np.asarray(clicks)
    if not (t.ndim == 1 and t.shape == n.shape == c.shape):
        raise ValueError("test, impressions and clicks must be one-dimensional and equal in length")
    for arr, name in ((t, "test"), (n, "impressions"), (c, "clicks")):
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name} must be an integer array")
    if t.size == 0 or t.min() < 0:
        raise ValueError("test codes must be non-negative integers and the input non-empty")
    if (n < 0).any() or (c < 0).any() or (c > n).any():
        raise ValueError("need impressions >= 0 and 0 <= clicks <= impressions")
    return t.astype(np.int64), n.astype(np.int64), c.astype(np.int64)


def package_effects(test: ArrayLike, impressions: ArrayLike, clicks: ArrayLike) -> Effects:
    """Leave-one-out lift of every package versus the pooled other packages of its test.

    For package ``i`` with ``c`` clicks in ``n`` impressions, and the other packages of the test
    pooled to ``c_o`` clicks in ``n_o`` impressions::

        lift = log((c + 1/2) / (n - c + 1/2)) - log((c_o + 1/2) / (n_o - c_o + 1/2))
        se^2 = 1/(c + 1/2) + 1/(n - c + 1/2) + 1/(c_o + 1/2) + 1/(n_o - c_o + 1/2)

    This is the empirical logit with the Haldane-Anscombe half-count added to every cell, always,
    so a cell with zero clicks needs no special case (thinned halves produce such cells). The
    variance is the delta-method variance of a log-odds; the two terms add because the package
    and the pool of the others are separate groups of viewers.

    The absolute view is ``c/n - c_o/n_o`` with binomial variances evaluated at the smoothed
    rates ``(c + 1/2) / (n + 1)``.

    Parameters
    ----------
    test
        Integer code of each package's test (``0..n_tests-1``); every test needs >= 2 packages.
    impressions, clicks
        Integer counts per package.
    """
    t, n, c = _counts(test, impressions, clicks)
    size = np.bincount(t)
    if (size[t] < 2).any():
        raise ValueError("every test needs at least 2 packages to define a lift against the others")
    n_o = np.bincount(t, weights=n)[t] - n
    c_o = np.bincount(t, weights=c)[t] - c
    if (n < 1).any() or (n_o < 1).any():
        raise ValueError("every package and its comparison pool need at least one impression")
    lift = np.log((c + 0.5) / (n - c + 0.5)) - np.log((c_o + 0.5) / (n_o - c_o + 0.5))
    var = 1 / (c + 0.5) + 1 / (n - c + 0.5) + 1 / (c_o + 0.5) + 1 / (n_o - c_o + 0.5)
    p, p_o = (c + 0.5) / (n + 1), (c_o + 0.5) / (n_o + 1)
    abs_var = p * (1 - p) / n + p_o * (1 - p_o) / n_o
    return Effects(t, lift, np.sqrt(var), c / n - c_o / n_o, np.sqrt(abs_var))


# --------------------------------------------------------------------------------------------
# Thinning
# --------------------------------------------------------------------------------------------


def thin(
    impressions: ArrayLike, clicks: ArrayLike, rng: np.random.Generator
) -> tuple[IntArray, IntArray, IntArray, IntArray]:
    """Split aggregate binomial counts into two independent halves.

    With only totals ``(n, c)`` per package, the split a per-viewer coin flip would have produced
    can still be simulated exactly: the size of half A is ``n_A ~ Binomial(n, 1/2)``, and the
    clicks falling in it are ``c_A ~ Hypergeometric(c clickers, n - c others, n_A draws)``.
    Half B is the remainder. Given the true click rate ``p``, ``c_A ~ Bin(n_A, p)`` and
    ``c_B ~ Bin(n_B, p)`` independently, so half B is a fresh experiment on the same arms.

    Returns ``(n_A, c_A, n_B, c_B)``.
    """
    n, c = np.asarray(impressions), np.asarray(clicks)
    if not (np.issubdtype(n.dtype, np.integer) and np.issubdtype(c.dtype, np.integer)):
        raise ValueError("impressions and clicks must be integer arrays")
    if n.shape != c.shape or (c < 0).any() or (c > n).any():
        raise ValueError("need equal shapes and 0 <= clicks <= impressions")
    n, c = n.astype(np.int64), c.astype(np.int64)
    n_a = rng.binomial(n, 0.5)
    c_a = rng.hypergeometric(c, n - c, n_a)
    return n_a, c_a, n - n_a, c - c_a


def thinned_effects(
    test: ArrayLike, impressions: ArrayLike, clicks: ArrayLike, seed: int
) -> tuple[Effects, Effects]:
    """Thin with ``numpy.random.default_rng(seed)`` and return the effects of half A and half B.

    The draw is row by row, so the caller must fix the row order (the Upworthy loader sorts by
    test and package id) for a seed to name one split.
    """
    n_a, c_a, n_b, c_b = thin(impressions, clicks, np.random.default_rng(seed))
    return package_effects(test, n_a, c_a), package_effects(test, n_b, c_b)


# --------------------------------------------------------------------------------------------
# Finite normal mixtures: the common representation of priors and posteriors
# --------------------------------------------------------------------------------------------


def _log_normal_pdf(x: Array, mean: Array, var: Array) -> Array:
    return -0.5 * (LOG_2PI + np.log(var) + (x - mean) ** 2 / var)


@dataclass(frozen=True)
class MixturePosterior:
    """Row-wise mixtures of normals: one distribution per observation.

    ``weights``, ``means`` and ``sds`` have shape ``(n_observations, n_components)``; a component
    with ``sd = 0`` is a point mass.
    """

    weights: Array
    means: Array
    sds: Array

    def mean(self) -> Array:
        """Mean of each mixture (the empirical-Bayes point estimate)."""
        return np.sum(self.weights * self.means, axis=1)

    def sd(self) -> Array:
        """Standard deviation of each mixture."""
        second = np.sum(self.weights * (self.means**2 + self.sds**2), axis=1)
        return np.sqrt(np.maximum(second - self.mean() ** 2, 0.0))

    def cdf(self, x: ArrayLike) -> Array:
        """``P(theta <= x)``, one ``x`` per observation (or a scalar)."""
        gap = np.asarray(x, dtype=np.float64).reshape(-1, 1) - self.means
        return np.sum(self.weights * (1.0 - prob_positive_normal(-gap, self.sds)), axis=1)

    def prob_positive(self) -> Array:
        """``P(theta > 0)``."""
        return np.sum(self.weights * prob_positive_normal(self.means, self.sds), axis=1)

    def expected_loss(self) -> Array:
        """``E[max(-theta, 0)]``: the expected shortfall against zero if this arm is chosen."""
        return np.sum(self.weights * expected_loss_normal(self.means, self.sds), axis=1)

    def quantile(self, q: float) -> Array:
        """Quantile of each mixture by bisection on its CDF (60 halvings of the bracket)."""
        check_level(q)
        reach = 10.0 * self.sds + 1e-9
        lo, hi = np.min(self.means - reach, axis=1), np.max(self.means + reach, axis=1)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = self.cdf(mid) < q
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def interval(self, level: float = 0.90) -> tuple[Array, Array]:
        """Central (equal-tailed) interval containing ``level`` of each mixture."""
        check_level(level)
        tail = (1 - level) / 2
        return self.quantile(tail), self.quantile(1 - tail)

    def predictive(self, se_new: ArrayLike) -> MixturePosterior:
        """Distribution of a *new* estimate ``y_new ~ N(theta, se_new^2)`` of the same effect.

        A posterior interval for ``theta`` is not meant to cover a noisy re-measurement of
        ``theta``; the predictive distribution adds the new measurement's variance to each component.
        """
        s = np.asarray(se_new, dtype=np.float64).reshape(-1, 1)
        if not (np.isfinite(s).all() and (s > 0).all()):
            raise ValueError("se_new must be finite and positive")
        return MixturePosterior(self.weights, self.means, np.sqrt(self.sds**2 + s**2))

    def logpdf(self, x: ArrayLike) -> Array:
        """Log density at one ``x`` per observation (components must have positive sd)."""
        if (self.sds <= 0).any():
            raise ValueError("logpdf needs positive component sds; call predictive() first for point masses")
        xx = np.asarray(x, dtype=np.float64).reshape(-1, 1)
        with np.errstate(divide="ignore"):
            terms = np.log(self.weights) + _log_normal_pdf(xx, self.means, self.sds**2)
        return special.logsumexp(terms, axis=1)


@dataclass(frozen=True)
class NormalMixture:
    """A prior ``g = sum_k weights[k] N(means[k], sds[k]^2)``; ``sds[k] = 0`` is a point mass."""

    weights: Array
    means: Array
    sds: Array

    def __post_init__(self) -> None:
        w, m, s = self.weights, self.means, self.sds
        if not (w.ndim == 1 and w.shape == m.shape == s.shape and w.size >= 1):
            raise ValueError("weights, means and sds must be one-dimensional and equal in length")
        if (w < 0).any() or not math.isclose(float(w.sum()), 1.0, abs_tol=1e-8):
            raise ValueError("weights must be non-negative and sum to 1")
        if (s < 0).any() or not (np.isfinite(m).all() and np.isfinite(s).all()):
            raise ValueError("means must be finite and sds finite and non-negative")

    def _log_joint(self, estimate: ArrayLike, se: ArrayLike) -> Array:
        """``log(weights[k] N(y_i; means[k], se_i^2 + sds[k]^2))``, shape ``(n, k)``."""
        y, s = _estimates(estimate, se)
        with np.errstate(divide="ignore"):
            log_w = np.log(self.weights)
        return log_w + _log_normal_pdf(y[:, None], self.means, s[:, None] ** 2 + self.sds**2)

    def marginal_logpdf(self, estimate: ArrayLike, se: ArrayLike) -> Array:
        """Log marginal density of each estimate: the prior convolved with its noise."""
        return special.logsumexp(self._log_joint(estimate, se), axis=1)

    def posterior(self, estimate: ArrayLike, se: ArrayLike) -> MixturePosterior:
        """Posterior of each true effect given its estimate and standard error.

        Each prior component updates by the normal-normal rule; its weight is multiplied by how
        well the component predicts the estimate (its marginal density) and renormalised.
        """
        y, s = _estimates(estimate, se)
        log_joint = self._log_joint(y, s)
        weights = np.exp(log_joint - special.logsumexp(log_joint, axis=1, keepdims=True))
        post = normal_normal_update(y[:, None], s[:, None], self.means, self.sds)
        return MixturePosterior(weights, post.mean, post.sd)

    def sd(self) -> float:
        """Standard deviation of the prior."""
        mean = float(np.sum(self.weights * self.means))
        return math.sqrt(float(np.sum(self.weights * (self.means**2 + self.sds**2))) - mean**2)

    def pdf(self, x: ArrayLike, bandwidth: float = 0.0) -> Array:
        """Prior density at ``x``; point masses need a ``bandwidth`` (a normal kernel sd) to be drawn."""
        var = self.sds**2 + bandwidth**2
        if (var <= 0).any():
            raise ValueError("a prior with point masses has no density; pass bandwidth > 0")
        xx = np.asarray(x, dtype=np.float64).reshape(-1, 1)
        return np.sum(self.weights * np.exp(_log_normal_pdf(xx, self.means, var)), axis=1)


def _estimates(estimate: ArrayLike, se: ArrayLike) -> tuple[Array, Array]:
    y, s = (
        np.atleast_1d(np.asarray(estimate, dtype=np.float64)),
        np.atleast_1d(np.asarray(se, dtype=np.float64)),
    )
    if y.ndim != 1 or y.shape != s.shape:
        raise ValueError("estimate and se must be one-dimensional and equal in length")
    if not (np.isfinite(y).all() and np.isfinite(s).all() and (s > 0).all()):
        raise ValueError("estimates must be finite and standard errors finite and positive")
    return y, s


def student_t_mixture(loc: float, scale: float, df: float, nodes: int = T_NODES) -> NormalMixture:
    """A location-scale Student-t as a finite scale mixture of normals.

    ``theta ~ t_df(loc, scale)`` is ``theta | lam ~ N(loc, scale^2 df / (2 lam))`` with
    ``lam ~ Gamma(df / 2, 1)``. The integral over ``lam`` is replaced by generalised
    Gauss-Laguerre quadrature. The normal density carries a factor ``sqrt(lam)``, which is not
    smooth at zero, so that factor is moved into the quadrature weight function
    (``lam^((df - 1) / 2) exp(-lam)``); what remains is analytic and the rule converges fast.
    The resulting weights are renormalised to sum to one.
    """
    if not (scale > 0 and df > 0 and math.isfinite(loc)):
        raise ValueError(f"need finite loc, scale > 0 and df > 0; got loc={loc}, scale={scale}, df={df}")
    lam, w = special.roots_genlaguerre(nodes, (df - 1) / 2)
    with np.errstate(divide="ignore"):  # far-right nodes can underflow to zero weight
        log_w = np.log(w) - 0.5 * np.log(lam)
    weights = np.exp(log_w - special.logsumexp(log_w))
    return NormalMixture(weights, np.full(nodes, float(loc)), scale * np.sqrt(df / (2 * lam)))


# --------------------------------------------------------------------------------------------
# Fitting priors by maximum marginal likelihood
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PriorFit:
    """A prior fitted by maximum marginal likelihood.

    ``params`` are the family's free parameters; ``loglik`` is the maximised (weighted) marginal
    log-likelihood; ``n_params`` counts free parameters (for the grid prior, the number of grid
    weights minus one, an upper bound on its effective complexity).
    """

    family: str
    params: dict[str, float]
    prior: NormalMixture
    loglik: float
    n_params: int
    converged: bool
    extra: dict[str, float] = field(default_factory=dict)

    def posterior(self, estimate: ArrayLike, se: ArrayLike) -> MixturePosterior:
        """Posterior of the true effect behind each new ``(estimate, se)``."""
        return self.prior.posterior(estimate, se)

    def posterior_mean(self, estimate: ArrayLike, se: ArrayLike) -> Array:
        """Shrunk estimate ``E[theta | estimate]``."""
        return self.posterior(estimate, se).mean()

    def posterior_interval(
        self, estimate: ArrayLike, se: ArrayLike, level: float = 0.90
    ) -> tuple[Array, Array]:
        """Central credible interval for the true effect."""
        return self.posterior(estimate, se).interval(level)

    def prob_positive(self, estimate: ArrayLike, se: ArrayLike) -> Array:
        """``P(theta > 0 | estimate)``."""
        return self.posterior(estimate, se).prob_positive()


def _weights(weights: ArrayLike | None, n: int) -> Array:
    if weights is None:
        return np.ones(n)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (n,) or (w < 0).any() or not w.sum() > 0:
        raise ValueError("weights must be non-negative, match the estimates in length and not all be zero")
    return w


def _maximise(negloglik, start: Array, bounds: list[tuple[float, float]]) -> optimize.OptimizeResult:
    return optimize.minimize(
        negloglik, start, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-12, "gtol": 1e-8}
    )


def _moment_start(y: Array, s: Array, w: Array) -> tuple[float, float]:
    """Weighted mean and method-of-moments prior sd (floored at a tenth of the typical se)."""
    mean = float(np.average(y, weights=w))
    excess = float(np.average((y - mean) ** 2 - s**2, weights=w))
    return mean, math.sqrt(max(excess, 0.01 * float(np.average(s**2, weights=w))))


def fit_normal(estimate: ArrayLike, se: ArrayLike, weights: ArrayLike | None = None) -> PriorFit:
    """Normal prior ``N(mean, sd^2)``: marginally ``y_i ~ N(mean, sd^2 + s_i^2)``.

    ``weights`` multiply each observation's log-likelihood; a bootstrap over tests passes the
    number of times each row's test was drawn.
    """
    y, s = _estimates(estimate, se)
    w = _weights(weights, y.size)
    mean0, sd0 = _moment_start(y, s, w)

    def build(x: Array) -> NormalMixture:
        return NormalMixture(np.ones(1), np.array([x[0]]), np.array([math.exp(x[1])]))

    def negloglik(x: Array) -> float:
        return -float(w @ build(x).marginal_logpdf(y, s))

    best = _maximise(negloglik, np.array([mean0, math.log(sd0)]), [(None, None), (-12.0, 5.0)])
    params = {"mean": float(best.x[0]), "sd": math.exp(best.x[1])}
    return PriorFit("normal", params, build(best.x), -float(best.fun), 2, bool(best.success))


def fit_student_t(
    estimate: ArrayLike, se: ArrayLike, weights: ArrayLike | None = None, start: PriorFit | None = None
) -> PriorFit:
    """Location-scale Student-t prior with estimated degrees of freedom.

    The search is over ``(loc, log scale, 1 / df)`` with ``1 / df`` bounded to ``[1/200, 1]``.
    Working in ``1 / df`` makes the normal limit a finite boundary point instead of infinity, so
    a population without heavy tails shows up as ``df`` at its upper bound of 200 rather than
    as an optimiser wandering off. Small ``df`` means heavy tails: a few packages with effects
    far larger than the typical one. ``start`` warm-starts from an earlier Student-t fit.
    """
    y, s = _estimates(estimate, se)
    w = _weights(weights, y.size)
    if start is None:
        mean0, sd0 = _moment_start(y, s, w)
        x0 = np.array([mean0, math.log(0.7 * sd0), 0.2])
    else:
        x0 = np.array([start.params["loc"], math.log(start.params["scale"]), 1 / start.params["df"]])

    def build(x: Array) -> NormalMixture:
        return student_t_mixture(x[0], math.exp(x[1]), 1 / x[2])

    def negloglik(x: Array) -> float:
        return -float(w @ build(x).marginal_logpdf(y, s))

    bounds = [(None, None), (-12.0, 5.0), (1 / T_DF_BOUNDS[1], 1 / T_DF_BOUNDS[0])]
    best = _maximise(negloglik, x0, bounds)
    params = {"loc": float(best.x[0]), "scale": math.exp(best.x[1]), "df": 1 / float(best.x[2])}
    return PriorFit("student_t", params, build(best.x), -float(best.fun), 3, bool(best.success))


def fit_scale_mixture(estimate: ArrayLike, se: ArrayLike, weights: ArrayLike | None = None) -> PriorFit:
    """Zero-centred two-component scale mixture ``w N(0, sd_narrow^2) + (1 - w) N(0, sd_wide^2)``.

    The "most changes do little, a few do a lot" prior. The search is over
    ``(logit w, log sd_narrow, log(sd_wide / sd_narrow))`` with the last coordinate non-negative,
    which fixes the labelling of the two components.
    """
    y, s = _estimates(estimate, se)
    w = _weights(weights, y.size)
    _, sd0 = _moment_start(y, s, w)

    def unpack(x: Array) -> tuple[float, float, float]:
        return float(special.expit(x[0])), math.exp(x[1]), math.exp(x[1] + x[2])

    def build(x: Array) -> NormalMixture:
        share, narrow, wide = unpack(x)
        return NormalMixture(np.array([share, 1 - share]), np.zeros(2), np.array([narrow, wide]))

    def negloglik(x: Array) -> float:
        return -float(w @ build(x).marginal_logpdf(y, s))

    start = np.array([1.0, math.log(0.5 * sd0), math.log(4.0)])
    best = _maximise(negloglik, start, [(-12.0, 12.0), (-12.0, 5.0), (0.0, 8.0)])
    share, narrow, wide = unpack(best.x)
    params = {"weight_narrow": share, "sd_narrow": narrow, "sd_wide": wide}
    return PriorFit("scale_mixture", params, build(best.x), -float(best.fun), 3, bool(best.success))


def fit_npmle(
    estimate: ArrayLike, se: ArrayLike, weights: ArrayLike | None = None, *,
    grid: ArrayLike = NPMLE_GRID, max_iter: int = 2000, tol: float = 1e-7,
) -> PriorFit:  # fmt: skip
    """Nonparametric prior: point masses on a fixed grid, weights fitted by EM.

    The nonparametric maximum-likelihood estimate of a mixing distribution (Kiefer & Wolfowitz
    1956) is discrete; restricting its support to a fine fixed grid makes the problem convex in
    the weights (Koenker & Mizera 2014). EM solves it with one multiplicative update per step:
    ``w_j <- w_j * mean_i(L_ij / (L w)_i)`` where ``L_ij = N(y_i; grid_j, s_i^2)``. Each step
    increases the likelihood; iteration stops when the mean log-likelihood gain per observation
    falls below ``tol`` or after ``max_iter`` steps (``converged`` reports which).

    No shape is assumed, so this prior can express skewness, a spike at zero and heavy tails at
    once; the price is that it fits noise more readily than a two- or three-parameter family,
    which is why it is compared out of sample.
    """
    y, s = _estimates(estimate, se)
    w = _weights(weights, y.size)
    support = np.asarray(grid, dtype=np.float64)
    if support.ndim != 1 or support.size < 2 or (np.diff(support) <= 0).any():
        raise ValueError("grid must be a strictly increasing one-dimensional array with at least 2 points")
    log_lik = _log_normal_pdf(y[:, None], support, s[:, None] ** 2)
    row_max = log_lik.max(axis=1)
    lik = np.exp(log_lik - row_max[:, None])
    share = w / w.sum()
    mass = np.full(support.size, 1.0 / support.size)
    previous, converged, steps = -math.inf, False, 0
    for steps in range(1, max_iter + 1):  # noqa: B007 (the step count is reported)
        mixture = lik @ mass
        current = float(share @ np.log(mixture))
        if current - previous < tol:
            converged = True
            break
        previous = current
        mass = mass * ((share / mixture) @ lik)
        mass /= mass.sum()
    prior = NormalMixture(mass, support, np.zeros(support.size))
    loglik = float(w @ (np.log(lik @ mass) + row_max))
    extra = {"iterations": float(steps), "grid_points": float(support.size), "sd": prior.sd()}
    return PriorFit("npmle", {}, prior, loglik, support.size - 1, converged, extra)


FITTERS = {
    "normal": fit_normal,
    "student_t": fit_student_t,
    "scale_mixture": fit_scale_mixture,
    "npmle": fit_npmle,
}


def fit_prior(family: str, estimate: ArrayLike, se: ArrayLike, weights: ArrayLike | None = None) -> PriorFit:
    """Fit one of ``"normal"``, ``"student_t"``, ``"scale_mixture"`` or ``"npmle"`` by name."""
    if family not in FITTERS:
        raise ValueError(f"unknown prior family {family!r}; choose from {sorted(FITTERS)}")
    return FITTERS[family](estimate, se, weights)


# --------------------------------------------------------------------------------------------
# Winners: selection on half A, scoring on half B
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WinnerScores:
    """Each test's half-A winner, its predicted lift and its independent half-B lift.

    All arrays have one entry per test, ordered by test code. ``prediction`` is the estimate of
    the winner's true lift made from half A (naive: the half-A lift itself; empirical Bayes: the
    posterior mean); ``target`` and ``target_se`` are the same package's half-B lift and standard
    error; ``low``/``high`` bound the predictive interval for ``target``; ``prob_positive`` is
    ``P(lift > 0)`` (naive: the one-sided normal confidence level ``Phi(estimate / se)``);
    ``naive`` and ``naive_se`` repeat the half-A estimate for the decision rules.
    """

    row: IntArray
    prediction: Array
    target: Array
    target_se: Array
    low: Array
    high: Array
    prob_positive: Array
    naive: Array
    naive_se: Array

    @property
    def squared_error(self) -> Array:
        """``(prediction - target)^2`` per test."""
        return (self.prediction - self.target) ** 2

    @property
    def covered(self) -> Array:
        """Whether the predictive interval contains the half-B lift."""
        return (self.low <= self.target) & (self.target <= self.high)

    @property
    def p_value(self) -> Array:
        """Two-sided normal p-value of the winner's naive half-A lift against zero."""
        return 2 * special.ndtr(-np.abs(self.naive / self.naive_se))


def winner_rows(effects: Effects) -> IntArray:
    """Row index of each test's winner: the package with the largest lift.

    Ties go to the earliest row. Selection always uses the naive estimate, so naive and shrunk
    predictions are scored on the same packages.
    """
    order = np.lexsort((np.arange(effects.lift.size), -effects.lift, effects.test))
    first = np.concatenate(([True], np.diff(effects.test[order]) != 0))
    return order[first]


def score_winners(
    half_a: Effects, half_b: Effects, fit: PriorFit | None, level: float = 0.90
) -> WinnerScores:
    """Pick winners on half A and score a prediction of their half-B lift.

    With ``fit=None`` the prediction is the naive half-A lift and the interval is the normal
    interval for the difference of two independent estimates,
    ``y_A +- z sqrt(se_A^2 + se_B^2)``. With a fitted prior the prediction is the posterior
    mean and the interval is the central posterior-predictive interval (posterior of the true
    lift convolved with half B's noise).
    """
    check_level(level)
    rows = winner_rows(half_a)
    y, s = half_a.lift[rows], half_a.se[rows]
    target, target_se = half_b.lift[rows], half_b.se[rows]
    if fit is None:
        z = special.ndtri(0.5 + level / 2)
        half_width = z * np.hypot(s, target_se)
        return WinnerScores(
            rows, y, target, target_se, y - half_width, y + half_width, special.ndtr(y / s), y, s
        )
    posterior = fit.posterior(y, s)
    low, high = posterior.predictive(target_se).interval(level)
    return WinnerScores(rows, posterior.mean(), target, target_se, low, high, posterior.prob_positive(), y, s)


def bootstrap_sums(per_test: ArrayLike, reps: int, seed: int, chunk: int = 250) -> Array:
    """Column sums of ``per_test`` over ``reps`` bootstrap resamples of its rows (the tests).

    Every metric in the winner analysis is a ratio of sums over tests, so resampling tests with
    replacement only needs the resampled sums: each replicate draws multinomial counts for the
    tests and multiplies. Rows are whole tests (already averaged over thinning repetitions), so
    the dependence between a test's packages and between its repetitions stays inside a row.

    Returns an array of shape ``(reps, n_columns)``.
    """
    values = np.asarray(per_test, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("per_test must be two-dimensional with at least 2 rows (tests)")
    if reps < 1:
        raise ValueError(f"reps must be positive, got {reps}")
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    out = np.empty((reps, values.shape[1]))
    for start in range(0, reps, chunk):
        size = min(chunk, reps - start)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=size)
        out[start : start + size] = counts @ values
    return out
