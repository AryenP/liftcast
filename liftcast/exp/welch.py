"""Difference in means with Welch's unequal-variance standard error."""

from __future__ import annotations

import math
from dataclasses import dataclass

from numpy.typing import ArrayLike
from scipy import stats

from liftcast.exp.suffstats import Moments


@dataclass(frozen=True)
class Estimate:
    """A treatment-minus-control effect with its uncertainty.

    ``rel_*`` fields describe the relative lift ``effect / control_mean`` with a delta-method
    interval; they are NaN when the control mean is zero.
    """

    effect: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    control_mean: float
    treatment_mean: float
    n_control: float
    n_treatment: float
    alpha: float
    method: str = "welch"
    rel_effect: float = math.nan
    rel_ci_low: float = math.nan
    rel_ci_high: float = math.nan

    @property
    def significant(self) -> bool:
        """Whether the two-sided p-value is below ``alpha``."""
        return self.p_value < self.alpha


def check_alpha(alpha: float) -> None:
    """Raise ``ValueError`` unless ``alpha`` lies strictly inside (0, 1)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def normal_estimate(
    effect: float, se: float, control: Moments, treatment: Moments, alpha: float, method: str,
    *, control_mean: float | None = None, treatment_mean: float | None = None,
) -> Estimate:  # fmt: skip
    """Wrap an effect and standard error in an :class:`Estimate` using a normal reference.

    The relative lift interval uses the delta method for a ratio of independent means:
    ``Var(mt/mc) ~= Var(mt)/mc^2 + mt^2 Var(mc)/mc^4``. It is computed from the unadjusted arm
    variances, so for variance-reduced methods it is conservative.
    """
    check_alpha(alpha)
    z = stats.norm.ppf(1 - alpha / 2)
    p = 2 * stats.norm.sf(abs(effect) / se) if se > 0 else (0.0 if effect != 0 else 1.0)
    mc = control.mean if control_mean is None else control_mean
    mt = treatment.mean if treatment_mean is None else treatment_mean
    rel = rel_lo = rel_hi = math.nan
    if mc != 0:
        rel = effect / mc
        var_c, var_t = control.var / control.n, treatment.var / treatment.n
        ratio = (mc + effect) / mc
        rel_se = math.sqrt(var_t / mc**2 + ratio**2 * var_c / mc**2)
        if method != "welch":  # scale by the achieved variance reduction on the absolute scale
            base = math.sqrt(var_c + var_t)
            rel_se *= se / base if base > 0 else 1.0
        rel_lo, rel_hi = rel - z * rel_se, rel + z * rel_se
    return Estimate(
        effect, se, effect - z * se, effect + z * se, float(p), mc, mt,
        control.n, treatment.n, alpha, method, rel, rel_lo, rel_hi,
    )  # fmt: skip


def welch(control: Moments, treatment: Moments, alpha: float = 0.05) -> Estimate:
    """Difference in means, ``treatment - control``, from sufficient statistics.

    The standard error is ``sqrt(s_c^2/n_c + s_t^2/n_t)`` (identical to the HC2 standard error
    of the treatment coefficient in ``y ~ 1 + t``). Inference uses the normal distribution:
    the engine targets experiments with at least thousands of units per arm, and the A/A
    simulations in ``liftcast.sim.aa`` measure where that approximation stops holding.
    """
    for arm, name in ((control, "control"), (treatment, "treatment")):
        if arm.n < 2:
            raise ValueError(f"{name} arm needs at least 2 units, got {arm.n}")
    effect = treatment.mean - control.mean
    se = math.sqrt(control.var / control.n + treatment.var / treatment.n)
    return normal_estimate(effect, se, control, treatment, alpha, "welch")


def welch_from_arrays(control: ArrayLike, treatment: ArrayLike, alpha: float = 0.05) -> Estimate:
    """Convenience wrapper: :func:`welch` on row-level arrays."""
    return welch(Moments.from_arrays(control), Moments.from_arrays(treatment), alpha)
