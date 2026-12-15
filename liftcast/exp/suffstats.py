"""Per-arm sufficient statistics.

Every estimator in :mod:`liftcast.exp` that does not need row-level residuals works from
:class:`Moments`: counts, sums, and sums of squares and cross-products of an outcome ``y`` and
``k`` covariates ``x``. One scan of the data (in DuckDB, Polars or NumPy) produces them, after
which an analysis costs O(arms x metrics) regardless of how many users were in the experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def _empty(shape: tuple[int, ...]) -> Array:
    return np.zeros(shape, dtype=np.float64)


@dataclass(frozen=True)
class Moments:
    """Sums for one arm: ``n``, ``sum y``, ``sum y^2``, ``sum x``, ``sum x x'``, ``sum x y``."""

    n: float
    sy: float
    syy: float
    sx: Array = field(default_factory=lambda: _empty((0,)))
    sxx: Array = field(default_factory=lambda: _empty((0, 0)))
    sxy: Array = field(default_factory=lambda: _empty((0,)))

    @classmethod
    def from_arrays(cls, y: ArrayLike, x: ArrayLike | None = None) -> Moments:
        """Compute moments from row-level arrays (``x`` is ``(n,)`` or ``(n, k)``)."""
        yv = np.asarray(y, dtype=np.float64)
        if yv.ndim != 1:
            raise ValueError(f"y must be one-dimensional, got shape {yv.shape}")
        if not np.all(np.isfinite(yv)):
            raise ValueError("y contains NaN or infinite values")
        if x is None:
            return cls(float(yv.size), float(yv.sum()), float(yv @ yv))
        xm = np.asarray(x, dtype=np.float64)
        if xm.ndim == 1:
            xm = xm[:, None]
        if xm.shape[0] != yv.size:
            raise ValueError(f"x has {xm.shape[0]} rows but y has {yv.size}")
        if not np.all(np.isfinite(xm)):
            raise ValueError("x contains NaN or infinite values")
        return cls(float(yv.size), float(yv.sum()), float(yv @ yv), xm.sum(0), xm.T @ xm, xm.T @ yv)

    @property
    def k(self) -> int:
        """Number of covariates."""
        return int(self.sx.shape[0])

    @property
    def mean(self) -> float:
        """Sample mean of ``y``."""
        return self.sy / self.n

    @property
    def var(self) -> float:
        """Unbiased sample variance of ``y``."""
        return max((self.syy - self.sy**2 / self.n) / (self.n - 1), 0.0)

    @property
    def x_mean(self) -> Array:
        """Sample mean of each covariate."""
        return self.sx / self.n

    @property
    def scatter_xx(self) -> Array:
        """Centred sum of squares and cross-products of the covariates."""
        return self.sxx - np.outer(self.sx, self.sx) / self.n

    @property
    def scatter_xy(self) -> Array:
        """Centred sum of cross-products between covariates and outcome."""
        return self.sxy - self.sx * self.sy / self.n

    def __add__(self, other: Moments) -> Moments:
        if self.k != other.k:
            raise ValueError("cannot add moments with different numbers of covariates")
        return Moments(
            self.n + other.n, self.sy + other.sy, self.syy + other.syy,
            self.sx + other.sx, self.sxx + other.sxx, self.sxy + other.sxy,
        )  # fmt: skip

    def __sub__(self, other: Moments) -> Moments:
        return Moments(
            self.n - other.n, self.sy - other.sy, self.syy - other.syy,
            self.sx - other.sx, self.sxx - other.sxx, self.sxy - other.sxy,
        )  # fmt: skip


@dataclass(frozen=True)
class RatioMoments:
    """Sums for a ratio metric ``sum(numerator) / sum(denominator)`` over randomisation units."""

    n: float
    s_num: float
    s_den: float
    s_num2: float
    s_den2: float
    s_numden: float

    @classmethod
    def from_arrays(cls, num: ArrayLike, den: ArrayLike) -> RatioMoments:
        """Compute moments from per-unit numerator and denominator arrays."""
        a = np.asarray(num, dtype=np.float64)
        b = np.asarray(den, dtype=np.float64)
        if a.shape != b.shape or a.ndim != 1:
            raise ValueError("numerator and denominator must be one-dimensional and equal length")
        return cls(float(a.size), float(a.sum()), float(b.sum()), float(a @ a), float(b @ b), float(a @ b))
