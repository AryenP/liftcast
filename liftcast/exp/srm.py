"""Sample ratio mismatch (SRM) check.

An experiment whose arm sizes differ from the designed split beyond chance has a broken
assignment or logging path, and its metric results should not be trusted. The conventional
alarm threshold is p < 0.001 (Fabijan et al., KDD 2019), far stricter than 0.05 because the
check runs on every experiment and a false alarm blocks a launch decision.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

SRM_THRESHOLD = 0.001


@dataclass(frozen=True)
class SrmResult:
    """Outcome of the chi-square goodness-of-fit test against the designed split."""

    chi2: float
    p_value: float
    observed: tuple[float, ...]
    expected: tuple[float, ...]
    threshold: float

    @property
    def mismatch(self) -> bool:
        """True when the observed split is incompatible with the design."""
        return self.p_value < self.threshold


def srm_test(
    counts: Sequence[float], design: Sequence[float] | None = None, threshold: float = SRM_THRESHOLD
) -> SrmResult:
    """Chi-square test of observed arm counts against designed allocation weights.

    Parameters
    ----------
    counts
        Units observed in each arm.
    design
        Designed allocation, in any positive units (``[1, 1]``, ``[0.85, 0.15]``). Defaults to
        an equal split.
    threshold
        p-value below which the split is flagged.
    """
    obs = np.asarray(counts, dtype=np.float64)
    if obs.ndim != 1 or obs.size < 2:
        raise ValueError("need counts for at least two arms")
    if (obs < 0).any() or obs.sum() == 0:
        raise ValueError("counts must be non-negative and not all zero")
    weights = np.ones_like(obs) if design is None else np.asarray(design, dtype=np.float64)
    if weights.shape != obs.shape or (weights <= 0).any():
        raise ValueError("design must give one positive weight per arm")
    expected = obs.sum() * weights / weights.sum()
    chi2 = float(((obs - expected) ** 2 / expected).sum())
    p = float(stats.chi2.sf(chi2, obs.size - 1))
    return SrmResult(chi2, p, tuple(obs.tolist()), tuple(expected.tolist()), threshold)
