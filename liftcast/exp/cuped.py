"""Regression adjustment with pre-treatment covariates: CUPED, ANCOVA and Lin (2013).

CUPED (Deng, Xu, Kohavi & Walker 2013) subtracts ``theta * (x - mean(x))`` from each outcome,
with ``theta = cov(x, y) / var(x)``. Because ``x`` is measured before assignment, its mean is
the same in both arms in expectation, so the adjustment leaves the estimand unchanged and
multiplies the variance by ``1 - rho^2``.

``theta`` is pooled across arms from *within-arm* centred moments. Estimating it per arm, or
from the uncentred pooled data, lets the treatment effect leak into the slope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from liftcast.exp.suffstats import Moments
from liftcast.exp.welch import Estimate, normal_estimate, welch

Array = NDArray[np.float64]


@dataclass(frozen=True)
class CupedResult:
    """CUPED estimate alongside the unadjusted one."""

    adjusted: Estimate
    unadjusted: Estimate
    theta: Array
    rho2: float
    """Squared (multiple) correlation between covariates and outcome, pooled within arms."""

    @property
    def variance_reduction(self) -> float:
        """Fraction of the estimator's variance removed, ``1 - se_adj^2 / se_raw^2``."""
        return 1.0 - (self.adjusted.se / self.unadjusted.se) ** 2


def pooled_theta(control: Moments, treatment: Moments) -> Array:
    """Pooled within-arm OLS slope of ``y`` on ``x``."""
    sxx = control.scatter_xx + treatment.scatter_xx
    sxy = control.scatter_xy + treatment.scatter_xy
    return np.asarray(np.linalg.lstsq(sxx, sxy, rcond=None)[0], dtype=np.float64)


def _adjusted_var(arm: Moments, theta: Array) -> float:
    """Sample variance of ``y - x @ theta`` within one arm."""
    dof = arm.n - 1
    var = arm.var - 2 * theta @ arm.scatter_xy / dof + theta @ arm.scatter_xx @ theta / dof
    return max(float(var), 0.0)


def cuped(control: Moments, treatment: Moments, alpha: float = 0.05) -> CupedResult:
    """CUPED-adjusted difference in means from sufficient statistics.

    Works with one covariate or several (``Moments.k >= 1``). The point estimate equals the
    treatment coefficient of the OLS regression ``y ~ 1 + t + x`` exactly.
    """
    if control.k == 0 or control.k != treatment.k:
        raise ValueError("both arms need the same, non-zero number of covariates")
    theta = pooled_theta(control, treatment)
    effect = (treatment.mean - control.mean) - (treatment.x_mean - control.x_mean) @ theta
    var_c, var_t = _adjusted_var(control, theta), _adjusted_var(treatment, theta)
    se = math.sqrt(var_c / control.n + var_t / treatment.n)
    grand_x = (control.sx + treatment.sx) / (control.n + treatment.n)
    raw = welch(control, treatment, alpha)
    adjusted = normal_estimate(
        float(effect), se, control, treatment, alpha, "cuped",
        control_mean=control.mean - float((control.x_mean - grand_x) @ theta),
        treatment_mean=treatment.mean - float((treatment.x_mean - grand_x) @ theta),
    )  # fmt: skip
    syy = (control.syy - control.sy**2 / control.n) + (treatment.syy - treatment.sy**2 / treatment.n)
    sxy = control.scatter_xy + treatment.scatter_xy
    rho2 = float(theta @ sxy / syy) if syy > 0 else 0.0
    return CupedResult(adjusted, raw, theta, rho2)


def cuped_from_arrays(
    y_control: ArrayLike, y_treatment: ArrayLike, x_control: ArrayLike, x_treatment: ArrayLike,
    alpha: float = 0.05,
) -> CupedResult:  # fmt: skip
    """Convenience wrapper: :func:`cuped` on row-level arrays."""
    return cuped(
        Moments.from_arrays(y_control, x_control),
        Moments.from_arrays(y_treatment, x_treatment),
        alpha,
    )


def ols_hc2(design: Array, y: Array) -> tuple[Array, Array]:
    """OLS coefficients and their HC2 heteroskedasticity-robust covariance matrix.

    HC2 divides each squared residual by ``1 - h_ii`` (the leverage), which makes the
    treatment-coefficient variance exactly unbiased under randomisation for a two-arm design.
    """
    xtx_inv = np.linalg.inv(design.T @ design)
    beta = xtx_inv @ (design.T @ y)
    resid = y - design @ beta
    leverage = np.einsum("ij,jk,ik->i", design, xtx_inv, design)
    weights = resid**2 / (1.0 - leverage)
    meat = (design * weights[:, None]).T @ design
    return beta, xtx_inv @ meat @ xtx_inv


def _design(y: ArrayLike, t: ArrayLike, x: ArrayLike) -> tuple[Array, Array, Array]:
    yv = np.asarray(y, dtype=np.float64)
    tv = np.asarray(t, dtype=np.float64)
    xm = np.asarray(x, dtype=np.float64)
    if xm.ndim == 1:
        xm = xm[:, None]
    if not (yv.shape[0] == tv.shape[0] == xm.shape[0]):
        raise ValueError("y, t and x must have the same number of rows")
    if not np.isin(tv, (0.0, 1.0)).all():
        raise ValueError("t must be a 0/1 treatment indicator")
    return yv, tv, xm - xm.mean(0)


def _regression_estimate(y: Array, t: Array, design: Array, alpha: float, method: str) -> Estimate:
    beta, cov = ols_hc2(design, y)
    control, treatment = Moments.from_arrays(y[t == 0]), Moments.from_arrays(y[t == 1])
    return normal_estimate(float(beta[1]), math.sqrt(cov[1, 1]), control, treatment, alpha, method)


def ancova(y: ArrayLike, t: ArrayLike, x: ArrayLike, alpha: float = 0.05) -> Estimate:
    """OLS-adjusted effect: coefficient on ``t`` in ``y ~ 1 + t + x`` with HC2 errors."""
    yv, tv, xc = _design(y, t, x)
    design = np.column_stack([np.ones_like(tv), tv, xc])
    return _regression_estimate(yv, tv, design, alpha, "ancova")


def lin(y: ArrayLike, t: ArrayLike, x: ArrayLike, alpha: float = 0.05) -> Estimate:
    """Lin's (2013) interacted estimator: ``y ~ 1 + t + x + t:x`` with centred ``x``, HC2 errors.

    With covariates centred at their overall mean, the coefficient on ``t`` is the average
    treatment effect. Asymptotically it is never less precise than the difference in means,
    whatever the true relationship between ``x`` and ``y`` and however unbalanced the arms.
    """
    yv, tv, xc = _design(y, t, x)
    design = np.column_stack([np.ones_like(tv), tv, xc, xc * tv[:, None]])
    return _regression_estimate(yv, tv, design, alpha, "lin")
