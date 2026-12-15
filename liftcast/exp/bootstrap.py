"""Poisson bootstrap.

Each replicate gives every unit an independent Poisson(1) weight, which approximates
resampling with replacement but needs no index shuffling, so a batch of replicates is one
matrix product against the stacked statistic columns. Used here as an independent check on
analytic standard errors, never as the primary method.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def poisson_bootstrap_sums(columns: Array, replicates: int, seed: int, batch: int = 64) -> Array:
    """Weighted column sums for ``replicates`` Poisson bootstrap draws.

    Parameters
    ----------
    columns
        ``(n, c)`` matrix; each replicate returns ``weights @ columns``.
    replicates, seed, batch
        Number of draws, RNG seed and how many draws to materialise at once.

    Returns
    -------
    ``(replicates, c)`` array of weighted sums.
    """
    rng = np.random.default_rng(seed)
    n = columns.shape[0]
    out = np.empty((replicates, columns.shape[1]))
    for start in range(0, replicates, batch):
        size = min(batch, replicates - start)
        weights = rng.poisson(1.0, size=(size, n)).astype(np.float64)
        out[start : start + size] = weights @ columns
    return out


def bootstrap_se(
    columns: Array, statistic: Callable[[Array], Array], replicates: int = 5000, seed: int = 0
) -> float:
    """Standard deviation of ``statistic(sums)`` across Poisson bootstrap replicates."""
    sums = poisson_bootstrap_sums(columns, replicates, seed)
    return float(np.std(statistic(sums), ddof=1))
