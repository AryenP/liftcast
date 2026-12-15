"""Group-sequential tests: boundaries on the z scale that keep the overall type I error at alpha.

A fixed-horizon z-test rejects when ``|Z| >= z_{alpha/2}`` once. Looking ``K`` times with the same
threshold rejects far more often than ``alpha`` under the null, because the test gets ``K``
correlated chances. A group-sequential test (GST) replaces the single threshold by one critical
value per look, ``b_1, ..., b_K``, chosen so that the probability of *ever* crossing is ``alpha``.

Under the null the score statistic ``S_k = Z_k sqrt(I_k)`` (``I_k`` = statistical information at
look ``k``, proportional to sample size for a difference in means) behaves like a Brownian motion
observed at times ``I_k``: independent normal increments with variance ``I_k - I_{k-1}``. The
probability of first crossing at look ``k`` therefore follows from the recursion of Armitage,
McPherson & Rowe (1969): with ``g_k`` the sub-density of ``S_k`` on paths that have not stopped,

    g_1(s) = phi(s / sqrt(I_1)) / sqrt(I_1)
    g_k(s) = integral over |u| < b_{k-1} sqrt(I_{k-1}) of
             g_{k-1}(u) phi((s - u) / sqrt(dI_k)) / sqrt(dI_k) du
    P(first crossing at k) = integral over |u| < b_{k-1} sqrt(I_{k-1}) of
             g_{k-1}(u) [Phi((-c_k - u) / sqrt(dI_k)) + 1 - Phi((c_k - u) / sqrt(dI_k))] du

with ``c_k = b_k sqrt(I_k)``. This module evaluates the integrals by Gauss-Legendre quadrature on
the continuation region of each look (the integrand is smooth there and zero outside, so the
quadrature converges geometrically) and solves for the boundaries by root finding.

Two families are provided:

* classic constant-shape boundaries for equally spaced looks: Pocock (``b_k = c``) and
  O'Brien-Fleming (``b_k = c sqrt(K / k)``);
* Lan-DeMets alpha spending, which fixes the *cumulative* type I error spent by information
  fraction ``t`` and so allows any number of unequally spaced looks without committing to them
  in advance: O'Brien-Fleming type ``2 - 2 Phi(z_{alpha/2} / sqrt(t))`` and Pocock type
  ``alpha ln(1 + (e - 1) t)``.

Only ratios of information levels matter under the null, so ``info`` can be on any scale (sample
size, 1 / variance, or a fraction).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, special

from liftcast.exp.welch import check_alpha

Array = NDArray[np.float64]

# Continuation regions wider than this many standard deviations are truncated for integration;
# the neglected mass is below 2e-17.
_Z_CAP = 8.5
# Quadrature nodes per standard deviation of the narrowest normal kernel involved in a step.
_NODES_PER_SD = 4.0
_MIN_NODES, _MAX_NODES = 64, 2048
# A look whose information exceeds the previous analysed look by less than this relative amount
# carries no usable new data and is not analysed.
_MIN_RELATIVE_INCREMENT = 1e-4
# Alpha increments below this are not spent at that look (the boundary would be beyond |z| = 7
# and the root is dominated by rounding); the unspent alpha carries over to the next look.
_MIN_SPEND = 1e-12
_SQRT_2PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class SequentialResult:
    """Outcome of a sequential test applied over the last axis (looks) of its inputs.

    Attributes
    ----------
    reject
        ``(..., K)`` boolean; whether the stopping boundary is crossed *at* look ``k``.
    first_rejection
        ``(...)`` integer index of the first look that rejects, ``-1`` if none does. A sequential
        experiment stops there; later entries of ``reject`` are what would have been seen had it
        continued.
    lower, upper
        ``(..., K)`` per-look interval for the effect, ``estimate -/+ critical * se``. For a GST
        these are repeated confidence intervals; for the mSPRT and confidence sequences they are
        the always-valid interval at that look (not a running intersection, so the interval
        always contains the estimate).
    critical
        ``(..., K)`` critical value on the z scale: the test rejects at a look exactly when
        ``|estimate / se| >= critical``. Infinite where no test is performed.
    p_value
        ``(..., K)`` always-valid p-value (non-increasing along looks) for the methods that
        define one, otherwise ``None``.
    """

    reject: NDArray[np.bool_]
    first_rejection: NDArray[np.int64]
    lower: Array
    upper: Array
    critical: Array
    p_value: Array | None = None

    @property
    def rejected(self) -> NDArray[np.bool_]:
        """``(...)`` boolean; whether any look rejects."""
        return self.first_rejection >= 0


def first_crossing(reject: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Index of the first ``True`` along the last axis, ``-1`` where there is none."""
    reject = np.asarray(reject, dtype=bool)
    first = np.argmax(reject, axis=-1).astype(np.int64)
    return np.where(reject.any(axis=-1), first, -1)


def standard_error(variance: ArrayLike) -> Array:
    """Square root of a variance array; NaN where the variance is not a positive finite number.

    Early looks of a rare-event metric can have no events in an arm, giving a zero variance. Such
    looks carry no evidence, and every test in this package treats a NaN standard error as "do
    not reject".
    """
    v = np.asarray(variance, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(v) & (v > 0), np.sqrt(np.where(v > 0, v, np.nan)), np.nan)


def critical_value_test(
    estimate: ArrayLike, variance: ArrayLike, critical: ArrayLike, p_value: Array | None = None
) -> SequentialResult:
    """Reject at each look where ``|estimate| / se >= critical``; build the per-look intervals.

    Parameters
    ----------
    estimate, variance
        ``(..., K)`` effect estimate and the estimated variance of that estimate at each look.
    critical
        Critical values on the z scale, broadcastable to ``estimate``.
    p_value
        Optional always-valid p-values to attach to the result.
    """
    est = np.asarray(estimate, dtype=np.float64)
    se = standard_error(variance)
    if est.shape != se.shape:
        raise ValueError(f"estimate has shape {est.shape} but variance has shape {se.shape}")
    crit = np.broadcast_to(np.asarray(critical, dtype=np.float64), est.shape)
    with np.errstate(invalid="ignore"):
        reject = np.abs(est) / se >= crit  # NaN comparisons are False: degenerate looks never reject
        half = np.where(np.isfinite(crit) & np.isfinite(se), crit * se, np.inf)
    return SequentialResult(reject, first_crossing(reject), est - half, est + half, crit.copy(), p_value)


def obf_spending(t: ArrayLike, alpha: float = 0.05) -> Array:
    """O'Brien-Fleming-type spending function ``2 - 2 Phi(z_{alpha/2} / sqrt(t))`` (Lan-DeMets).

    Spends almost nothing early (so early stopping needs overwhelming evidence) and leaves the
    final critical value close to the fixed-horizon one.
    """
    check_alpha(alpha)
    frac = _fractions(t)
    return 2.0 * special.ndtr(-special.ndtri(1.0 - alpha / 2.0) / np.sqrt(frac))


def pocock_spending(t: ArrayLike, alpha: float = 0.05) -> Array:
    """Pocock-type spending function ``alpha ln(1 + (e - 1) t)`` (Lan-DeMets).

    Spends alpha roughly evenly, which makes early stopping easier at the price of a clearly
    larger final critical value.
    """
    check_alpha(alpha)
    return alpha * np.log1p((math.e - 1.0) * _fractions(t))


SPENDING: dict[str, Callable[[ArrayLike, float], Array]] = {"obf": obf_spending, "pocock": pocock_spending}


def _fractions(t: ArrayLike) -> Array:
    frac = np.asarray(t, dtype=np.float64)
    if not np.all((frac > 0) & (frac <= 1)):
        raise ValueError("information fractions must lie in (0, 1]")
    return frac


@lru_cache(maxsize=256)
def _legendre(n: int) -> tuple[Array, Array]:
    return np.polynomial.legendre.leggauss(n)


class _NullRecursion:
    """Armitage-McPherson-Rowe recursion under the null, one look at a time.

    The sub-density of the score statistic on not-yet-stopped paths is stored as quadrature mass
    (weight times density) on Gauss-Legendre nodes spanning the continuation region of the last
    analysed look. The grid for a look is laid out only once the time of the next look is known,
    because its resolution must match the narrower of the kernel that produced the density and
    the kernel that will be integrated against it.
    """

    def __init__(self) -> None:
        self._grid: tuple[float, Array, Array] | None = None  # (time, nodes, mass) of the last look
        self._pending: tuple[float, float] | None = None  # (time, critical value) awaiting a grid

    def _lay_out(self, t_next: float) -> None:
        if self._pending is None:
            return
        t, bound = self._pending
        sd_in = math.sqrt(t - self._grid[0]) if self._grid is not None else math.sqrt(t)
        half = min(bound, _Z_CAP) * math.sqrt(t)
        resolution = min(sd_in, math.sqrt(t_next - t))
        n = int(np.clip(math.ceil(_NODES_PER_SD * 2.0 * half / resolution), _MIN_NODES, _MAX_NODES))
        x, w = _legendre(n)
        nodes = half * x
        if self._grid is None:
            density = np.exp(-0.5 * nodes**2 / t) / (_SQRT_2PI * math.sqrt(t))
        else:
            _, prev_nodes, prev_mass = self._grid
            kernel = np.exp(-0.5 * ((nodes[:, None] - prev_nodes[None, :]) / sd_in) ** 2)
            density = kernel @ prev_mass / (_SQRT_2PI * sd_in)
        self._grid = (t, nodes, half * w * density)
        self._pending = None

    def exit_probability(self, t: float, bound: float) -> float:
        """Null probability of reaching time ``t`` without stopping and then having ``|Z| >= bound``."""
        self._lay_out(t)
        if self._grid is None:
            return float(2.0 * special.ndtr(-bound))
        t_prev, nodes, mass = self._grid
        sd = math.sqrt(t - t_prev)
        edge = bound * math.sqrt(t)
        return float(mass @ (special.ndtr((-edge - nodes) / sd) + special.ndtr((nodes - edge) / sd)))

    def continue_within(self, t: float, bound: float) -> None:
        """Record that paths with ``|Z| < bound`` at time ``t`` continue to the next look."""
        self._lay_out(t)
        self._pending = (t, bound)


def _information(info: ArrayLike) -> Array:
    levels = np.asarray(info, dtype=np.float64)
    if levels.ndim != 1 or levels.size == 0:
        raise ValueError("info must be a non-empty one-dimensional array (one entry per look)")
    if not np.all(np.isfinite(levels)) or np.any(levels <= 0):
        raise ValueError("information levels must be positive and finite")
    if np.any(np.diff(levels) < 0):
        raise ValueError("information levels must be non-decreasing across looks")
    return levels


def exit_probabilities(bounds: ArrayLike, info: ArrayLike) -> Array:
    """Null probability of first crossing ``|Z_k| >= bounds[k]`` at each look.

    Parameters
    ----------
    bounds
        Critical values on the z scale, one per look; ``inf`` marks a look with no analysis.
    info
        Information level of each look on any common scale (only ratios matter). Looks with a
        finite bound must have strictly increasing information.

    Returns
    -------
    Array
        Per-look first-crossing probabilities. Their sum is the type I error of the design.
    """
    levels = _information(info)
    crit = np.asarray(bounds, dtype=np.float64)
    if crit.shape != levels.shape:
        raise ValueError(f"bounds has shape {crit.shape} but info has shape {levels.shape}")
    if np.any(np.isnan(crit)) or np.any(crit < 0):
        raise ValueError("bounds must be non-negative (use inf for looks without a test)")
    times = levels / levels[-1]
    analysed = np.flatnonzero(np.isfinite(crit))
    if np.any(np.diff(times[analysed]) <= 0):
        raise ValueError("looks with a finite bound must have strictly increasing information")
    out = np.zeros_like(times)
    recursion = _NullRecursion()
    for k in analysed:
        out[k] = recursion.exit_probability(float(times[k]), float(crit[k]))
        recursion.continue_within(float(times[k]), float(crit[k]))
    return out


def spending_boundaries(
    info: ArrayLike, alpha: float = 0.05, spending: str = "obf", spend_frac: ArrayLike | None = None
) -> Array:
    """Two-sided symmetric critical values from Lan-DeMets alpha spending.

    At look ``k`` the boundary is the value ``b_k`` for which the null probability of first
    crossing at that look equals ``alpha*(t_k) - alpha*(t_{k-1})``, given the boundaries already
    used. Because each ``b_k`` depends only on the past, the number and timing of future looks do
    not have to be fixed in advance.

    Parameters
    ----------
    info
        Information level of each look on any common scale (for a difference in means, the
        cumulative sample size). Must be non-decreasing.
    alpha
        Two-sided overall type I error.
    spending
        ``"obf"`` or ``"pocock"``; see :func:`obf_spending` and :func:`pocock_spending`.
    spend_frac
        Fraction of the planned maximum information reached at each look, in (0, 1] and
        non-decreasing. Defaults to ``info / info[-1]``, i.e. the last look is the planned end and
        the full alpha is spent there.

    Returns
    -------
    Array
        Critical values on the z scale. Looks that are not analysed get ``inf``: those whose
        information exceeds the last analysed look by less than 0.01% (no new data), and those
        whose alpha increment is below 1e-12 (the alpha is carried to the next look instead).
    """
    check_alpha(alpha)
    if spending not in SPENDING:
        raise ValueError(f"spending must be one of {sorted(SPENDING)}, got {spending!r}")
    levels = _information(info)
    times = levels / levels[-1]
    frac = times if spend_frac is None else _fractions(spend_frac)
    if frac.shape != times.shape:
        raise ValueError(f"spend_frac has shape {frac.shape} but info has shape {times.shape}")
    if np.any(np.diff(frac) < 0):
        raise ValueError("spend_frac must be non-decreasing across looks")
    cumulative = SPENDING[spending](frac, alpha)
    bounds = np.full(times.shape, np.inf)
    recursion = _NullRecursion()
    spent, t_last = 0.0, 0.0
    for k, t in enumerate(times):
        increment = float(cumulative[k]) - spent
        if t <= t_last * (1.0 + _MIN_RELATIVE_INCREMENT) or increment < _MIN_SPEND:
            continue
        t = float(t)
        bounds[k] = optimize.brentq(
            lambda b, t=t, increment=increment: recursion.exit_probability(t, b) - increment,
            0.0,
            _Z_CAP,
            xtol=1e-12,
            rtol=1e-12,
        )
        recursion.continue_within(t, float(bounds[k]))
        spent, t_last = float(cumulative[k]), t
    return bounds


def classic_boundaries(looks: int, alpha: float = 0.05, shape: str = "obf") -> Array:
    """Classic critical values for ``looks`` equally spaced analyses.

    Pocock (1977) uses the same critical value at every look, ``b_k = c``; O'Brien & Fleming
    (1979) use ``b_k = c sqrt(K / k)``, a constant threshold on the score scale. The constant
    ``c`` is the root of "total first-crossing probability = alpha" under the recursion. For
    ``K = 5``, ``alpha = 0.05`` it reproduces the tabulated 2.413 (Pocock) and 2.040
    (O'Brien-Fleming) of Jennison & Turnbull (2000, Tables 2.1 and 2.3).
    """
    check_alpha(alpha)
    if looks < 1 or int(looks) != looks:
        raise ValueError(f"looks must be a positive integer, got {looks}")
    k = np.arange(1, looks + 1, dtype=np.float64)
    if shape == "pocock":
        profile = np.ones_like(k)
    elif shape == "obf":
        profile = np.sqrt(looks / k)
    else:
        raise ValueError(f"shape must be 'obf' or 'pocock', got {shape!r}")
    z_fixed = float(special.ndtri(1.0 - alpha / 2.0))
    if looks == 1:
        return np.array([z_fixed])
    constant = optimize.brentq(
        lambda c: exit_probabilities(c * profile, k).sum() - alpha, z_fixed, _Z_CAP, xtol=1e-10, rtol=1e-12
    )
    return constant * profile


def naive_boundaries(looks: int, alpha: float = 0.05) -> Array:
    """The fixed-horizon critical value repeated at every look: uncorrected peeking."""
    check_alpha(alpha)
    return np.full(looks, float(special.ndtri(1.0 - alpha / 2.0)))


def fixed_horizon_boundaries(looks: int, alpha: float = 0.05) -> Array:
    """No test until the last look, then the fixed-horizon critical value."""
    check_alpha(alpha)
    bounds = np.full(looks, np.inf)
    bounds[-1] = float(special.ndtri(1.0 - alpha / 2.0))
    return bounds


def gst_test(
    estimate: ArrayLike, variance: ArrayLike, info: ArrayLike, *,
    alpha: float = 0.05, spending: str = "obf", spend_frac: ArrayLike | None = None,
) -> SequentialResult:  # fmt: skip
    """Alpha-spending group-sequential test over a sequence of looks.

    Parameters
    ----------
    estimate, variance
        ``(..., K)`` effect estimate and its estimated variance at each look.
    info
        ``(K,)`` information levels shared by all leading dimensions (cumulative sample size).
    alpha, spending, spend_frac
        Passed to :func:`spending_boundaries`.
    """
    return critical_value_test(estimate, variance, spending_boundaries(info, alpha, spending, spend_frac))
