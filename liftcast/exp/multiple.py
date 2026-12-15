"""Multiple-testing corrections.

Holm controls the family-wise error rate (the chance of *any* false positive) and is used for
the arms x primary-metric family, where one false win triggers a launch. Benjamini-Hochberg
controls the false discovery rate and is used across secondary metrics, where the reader
wants to know which of many movements are probably real.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def _validated(p_values: ArrayLike) -> Array:
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("p_values must be one-dimensional")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("p-values must lie in [0, 1]")
    return p


def holm(p_values: ArrayLike) -> Array:
    """Holm step-down adjusted p-values (family-wise error rate)."""
    p = _validated(p_values)
    m = p.size
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def benjamini_hochberg(p_values: ArrayLike) -> Array:
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = _validated(p_values)
    m = p.size
    order = np.argsort(p)
    scaled = p[order] * m / (np.arange(m) + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out
