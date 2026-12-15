"""Vectorised multi-covariate CUPED and Lin estimators from sufficient statistics.

Both take per-arm sums for a batch of simulated experiments (leading axis = run) and return an
effect and standard error per run. They generalise :func:`liftcast.exp.batch.cuped_batch` to
``k`` covariates; the test suite checks them against the scalar reference implementations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class ArmSums:
    """Batched sums for one arm: shapes ``(R,)``, ``(R,)``, ``(R,)``, ``(R, k)``, ``(R, k)``, ``(R, k, k)``."""

    n: Array
    sy: Array
    syy: Array
    sx: Array
    sxy: Array
    sxx: Array

    def centred(self) -> tuple[Array, Array, Array]:
        """Centred ``Syy`` (R,), ``Sxy`` (R, k) and ``Sxx`` (R, k, k)."""
        n = self.n[:, None]
        syy = self.syy - self.sy**2 / self.n
        sxy = self.sxy - self.sx * self.sy[:, None] / n
        sxx = self.sxx - self.sx[:, :, None] * self.sx[:, None, :] / n[:, :, None]
        return syy, sxy, sxx


def _quad(theta: Array, mat: Array) -> Array:
    return np.einsum("ri,rij,rj->r", theta, mat, theta)


def difference_in_means(control: ArmSums, treatment: ArmSums) -> tuple[Array, Array]:
    """Unadjusted effect and Welch standard error per run."""
    syy_c, _, _ = control.centred()
    syy_t, _, _ = treatment.centred()
    effect = treatment.sy / treatment.n - control.sy / control.n
    se = np.sqrt(syy_c / (control.n - 1) / control.n + syy_t / (treatment.n - 1) / treatment.n)
    return effect, se


def cuped_multi(control: ArmSums, treatment: ArmSums) -> tuple[Array, Array]:
    """CUPED with a pooled within-arm coefficient vector, per run."""
    syy_c, sxy_c, sxx_c = control.centred()
    syy_t, sxy_t, sxx_t = treatment.centred()
    theta = np.linalg.solve(sxx_c + sxx_t, (sxy_c + sxy_t)[:, :, None])[:, :, 0]
    dx = treatment.sx / treatment.n[:, None] - control.sx / control.n[:, None]
    effect = treatment.sy / treatment.n - control.sy / control.n - np.einsum("rk,rk->r", dx, theta)
    var_c = (syy_c - 2 * np.einsum("rk,rk->r", theta, sxy_c) + _quad(theta, sxx_c)) / (control.n - 1)
    var_t = (syy_t - 2 * np.einsum("rk,rk->r", theta, sxy_t) + _quad(theta, sxx_t)) / (treatment.n - 1)
    return effect, np.sqrt(np.maximum(var_c, 0) / control.n + np.maximum(var_t, 0) / treatment.n)


def lin_interacted(control: ArmSums, treatment: ArmSums) -> tuple[Array, Array]:
    """Lin's interacted estimator: a separate slope per arm, evaluated at the overall covariate mean.

    The point estimate equals the treatment coefficient of ``y ~ 1 + t + x + t:x`` with ``x``
    centred at its overall mean. The standard error is the superpopulation form: each arm's
    residual variance over its size, plus ``(b_t - b_c)' Var(x) (b_t - b_c) / N`` for the
    uncertainty in the covariate mean at which the two regression lines are compared.
    """
    k = control.sx.shape[1]
    syy_c, sxy_c, sxx_c = control.centred()
    syy_t, sxy_t, sxx_t = treatment.centred()
    b_c = np.linalg.solve(sxx_c, sxy_c[:, :, None])[:, :, 0]
    b_t = np.linalg.solve(sxx_t, sxy_t[:, :, None])[:, :, 0]
    n = control.n + treatment.n
    x_bar = (control.sx + treatment.sx) / n[:, None]
    adj_c = control.sy / control.n - np.einsum("rk,rk->r", control.sx / control.n[:, None] - x_bar, b_c)
    adj_t = treatment.sy / treatment.n - np.einsum(
        "rk,rk->r", treatment.sx / treatment.n[:, None] - x_bar, b_t
    )
    rss_c = syy_c - np.einsum("rk,rk->r", b_c, sxy_c)
    rss_t = syy_t - np.einsum("rk,rk->r", b_t, sxy_t)
    sx_all = control.sx + treatment.sx
    sxx_all = control.sxx + treatment.sxx - sx_all[:, :, None] * sx_all[:, None, :] / n[:, None, None]
    var = (
        np.maximum(rss_c, 0) / (control.n - 1 - k) / control.n
        + np.maximum(rss_t, 0) / (treatment.n - 1 - k) / treatment.n
        + _quad(b_t - b_c, sxx_all / (n - 1)[:, None, None]) / n
    )
    return adj_t - adj_c, np.sqrt(var)
