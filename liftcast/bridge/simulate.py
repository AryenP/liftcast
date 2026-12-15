"""Re-randomisation experiments with a known injected effect.

For one window the outcomes and covariates are fixed; only the assignment is random. Each run
draws a new assignment, multiplies treated units' realised outcome by ``1 + delta`` and runs
every estimator. Because the truth (``delta * mean(y)``) is known, bias, coverage, false-positive
rate and power are measured directly, and the spread of estimates across runs is each
estimator's true sampling variance on this panel.

One matrix product per batch of assignments yields every arm's sufficient statistics, and the
multiplicative effect rescales the treated sums analytically, so all effect sizes share the same
assignments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from liftcast.bridge.estimators import ArmSums, cuped_multi, difference_in_means, lin_interacted

Array = NDArray[np.float64]

# name -> (kind, covariates)
ESTIMATORS: dict[str, tuple[str, tuple[str, ...]]] = {
    "diff_in_means": ("dim", ()),
    "cuped_pre_mean_28": ("cuped", ("pre_mean_28",)),
    "cuped_multi_7_28_91": ("cuped", ("pre_mean_7", "pre_mean_28", "pre_mean_91")),
    "cuped_seasonal_naive_forecast": ("cuped", ("seasonal_naive",)),
    "cupac_direct_lgbm": ("cuped", ("direct_lgbm",)),
    "forecast_p2_lgbm": ("cuped", ("forecast_p2",)),
    "forecast_p2_plus_pre_mean_lin": ("lin", ("forecast_p2", "pre_mean_28")),
    "forecast_chronos_zero_shot": ("cuped", ("forecast_chronos",)),
}


@dataclass(frozen=True)
class RunOutput:
    """Per-run effects and standard errors: ``{(estimator, delta): (effect, se)}`` plus truths."""

    estimates: dict[tuple[str, float], tuple[Array, Array]]
    truth: dict[float, float]


def complete_assignment(rng: np.random.Generator, n: int, runs: int) -> Array:
    """``runs`` assignments with exactly ``n // 2`` treated units each."""
    order = np.argsort(rng.random((runs, n)), axis=1)
    out = np.zeros((runs, n))
    np.put_along_axis(out, order[:, : n // 2], 1.0, axis=1)
    return out


def stratified_assignment(rng: np.random.Generator, strata: NDArray[np.int64], runs: int) -> Array:
    """Within each stratum, treat every other unit of a random ordering (random tie for odd sizes)."""
    n = strata.size
    out = np.zeros((runs, n))
    for r in range(runs):
        order = np.lexsort((rng.random(n), strata))
        sorted_strata = strata[order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_strata)) + 1]
        pos = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
        offset = np.repeat(rng.integers(0, 2, starts.size), np.diff(np.r_[starts, n]))
        out[r, order] = (pos + offset) % 2
    return out


def simulate(
    outcome: Array, covariates: dict[str, Array], deltas: tuple[float, ...], assign: Array,
    multiplier: Array | None = None,
) -> RunOutput:  # fmt: skip
    """Run every applicable estimator on a batch of assignments.

    Parameters
    ----------
    outcome
        ``(N,)`` realised window outcome per unit.
    covariates
        Pre-window covariates by name; estimators whose covariates are missing are skipped.
    deltas
        Multiplicative effects injected into treated units.
    assign
        ``(R, N)`` 0/1 assignment matrix.
    multiplier
        Optional ``(N,)`` per-unit effect multiplier with mean 1 (heterogeneous effects): unit
        ``i`` receives ``delta * multiplier[i]``.
    """
    names = sorted(covariates)
    idx = {name: j for j, name in enumerate(names)}
    k = len(names)
    x = np.column_stack([covariates[name] for name in names]) if k else np.empty((outcome.size, 0))
    m = np.ones_like(outcome) if multiplier is None else multiplier
    y = outcome
    # Treated outcome is y * (1 + d * m): its sums are polynomials in d with these coefficients.
    pieces = [np.ones_like(y), y, y * m, y * y, y * y * m, y * y * m * m]
    base = np.column_stack([*pieces, x, x * y[:, None], x * (y * m)[:, None]])
    pairs = [(a, b) for a in range(k) for b in range(a, k)]
    cross = np.column_stack([x[:, a] * x[:, b] for a, b in pairs]) if pairs else np.empty((y.size, 0))
    cols = np.column_stack([base, cross])
    t_sums = assign @ cols
    c_sums = cols.sum(0) - t_sums

    def unpack(s: Array) -> dict[str, Array]:
        sxx = np.empty((s.shape[0], k, k))
        for j, (a, b) in enumerate(pairs):
            sxx[:, a, b] = sxx[:, b, a] = s[:, 6 + 3 * k + j]
        return {"n": s[:, 0], "y": s[:, 1], "ym": s[:, 2], "yy": s[:, 3], "yym": s[:, 4], "yymm": s[:, 5],
                "x": s[:, 6 : 6 + k], "xy": s[:, 6 + k : 6 + 2 * k], "xym": s[:, 6 + 2 * k : 6 + 3 * k],
                "xx": sxx}  # fmt: skip

    t, c = unpack(t_sums), unpack(c_sums)
    estimates: dict[tuple[str, float], tuple[Array, Array]] = {}
    truth = {d: float(d * np.mean(y * m)) for d in deltas}
    for name, (kind, covs) in ESTIMATORS.items():
        if any(cov not in idx for cov in covs):
            continue
        sel = [idx[cov] for cov in covs]
        ctrl = ArmSums(c["n"], c["y"], c["yy"], c["x"][:, sel], c["xy"][:, sel], c["xx"][:, sel][:, :, sel])
        for d in deltas:
            treat = ArmSums(
                t["n"], t["y"] + d * t["ym"], t["yy"] + 2 * d * t["yym"] + d * d * t["yymm"],
                t["x"][:, sel], t["xy"][:, sel] + d * t["xym"][:, sel], t["xx"][:, sel][:, :, sel],
            )  # fmt: skip
            fn = {"dim": difference_in_means, "cuped": cuped_multi, "lin": lin_interacted}[kind]
            estimates[(name, d)] = fn(ctrl, treat)
    return RunOutput(estimates, truth)


def summarise(effect: Array, se: Array, truth: float, alpha: float = 0.05) -> dict[str, float]:
    """Bias, empirical SE, mean analytic SE, CI coverage and rejection rate across runs."""
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "bias": float(effect.mean() - truth),
        "bias_mc_se": float(effect.std(ddof=1) / np.sqrt(effect.size)),
        "empirical_se": float(effect.std(ddof=1)),
        "mean_analytic_se": float(se.mean()),
        "coverage": float(np.mean(np.abs(effect - truth) <= z * se)),
        "rejection_rate": float(np.mean(np.abs(effect) > z * se)),
    }
