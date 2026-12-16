"""Two figures from the confirmatory Upworthy analysis: the fitted priors and the winner's curse.

Usage: ``uv run python scripts/p8_plots.py``

The analysis code is reused unchanged. The confirmatory packages are loaded through the
preregistration guard (``liftcast.data.upworthy.load_confirmatory``), the registered exclusions
are applied, and one binomial-thinning repetition (seed 0, the first of the 20 that
``scripts/p8_upworthy.py`` averages over) splits every package into halves A and B. The counts
after exclusions are checked against the ``data`` rows of
``results/rows/p8_upworthy_confirmatory.csv`` before anything is drawn.

* ``results/plots/p8_effect_distribution.png``: histogram of the half-A per-package lifts
  (log-odds against the other packages of the same test) with the priors fitted on them by
  maximum marginal likelihood: normal, Student-t and scale-mixture densities, and the NPMLE's
  grid masses as stems. The priors describe true lifts, so they are narrower than the histogram
  of noisy estimates; the Student-t prior convolved with each package's noise is drawn as the
  curve the histogram should follow.
* ``results/plots/p8_winners_curse.png``: each test's half-A winner, its half-A lift against
  its independent half-B lift, with this repetition's two means marked and the 20-repetition
  gap read from the results rows.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from liftcast.data import upworthy
from liftcast.data.paths import RESULTS
from liftcast.exp import eb
from liftcast.report.p1 import ACCENT, GRID, INK, style
from liftcast.report.record import peak_rss_mb

FAMILIES = ("normal", "student_t", "scale_mixture", "npmle")
SEED = 0  # the first of the REPS = 20 repetitions in scripts/p8_upworthy.py
LEVEL = 0.90
ROWS = RESULTS / "rows" / "p8_upworthy_confirmatory.csv"
HIST_RANGE = (-2.0, 2.0)
HIST_BINS = 80
SE_QUANTILES = 200
GAP_TOLERANCE = 0.02  # this repetition's winner gap must sit this close to the 20-repetition row
COLORS = {"normal": "#52606d", "student_t": "#2f6f8f", "scale_mixture": ACCENT, "npmle": "#6b7f3a"}


def row_value(rows: pd.DataFrame, estimator: str, metric: str) -> float:
    """The single ``value`` of one (estimator_or_model, metric) row."""
    cur = rows[(rows["estimator_or_model"] == estimator) & (rows["metric"] == metric)]
    if len(cur) != 1:
        raise KeyError(f"expected one row for ({estimator}, {metric}), found {len(cur)}")
    return float(cur["value"].iloc[0])


def marginal_density(
    prior: eb.NormalMixture, se: np.ndarray, x: np.ndarray, n_quantiles: int = SE_QUANTILES
) -> np.ndarray:
    """Density of the estimates implied by ``prior``: the prior convolved with the noise.

    Each package has its own standard error, so the marginal is averaged over ``n_quantiles``
    equally spaced quantiles of ``se`` (a deterministic stand-in for the full se distribution).
    """
    q = np.quantile(se, (np.arange(n_quantiles) + 0.5) / n_quantiles)
    out = np.zeros_like(x, dtype=np.float64)
    for s in q:
        out += prior.pdf(x, bandwidth=float(s))
    return out / q.size


def prior_label(fit: eb.PriorFit) -> str:
    """Legend text with the fitted parameters."""
    p = fit.params
    if fit.family == "normal":
        return f"normal prior: mean {p['mean']:+.3f}, sd {p['sd']:.3f}"
    if fit.family == "student_t":
        return f"Student-t prior: loc {p['loc']:+.3f}, scale {p['scale']:.3f}, df {p['df']:.1f}"
    if fit.family == "scale_mixture":
        return (
            f"scale-mixture prior: {p['weight_narrow']:.2f} N(0, {p['sd_narrow']:.3f}²) + "
            f"{1 - p['weight_narrow']:.2f} N(0, {p['sd_wide']:.3f}²)"
        )
    step = float(np.diff(fit.prior.means).mean())
    atoms = int((fit.prior.weights > 1e-4).sum())
    return (
        f"NPMLE prior: masses on a {fit.prior.means.size}-point grid (step {step:.2f}), "
        f"{atoms} points above 1e-4, sd {fit.extra['sd']:.3f}"
    )


def effect_distribution(half_a: eb.Effects, fits: dict[str, eb.PriorFit], out) -> dict[str, float]:
    """Histogram of the half-A lifts with the fitted priors; returns a few numbers for the console."""
    lo, hi = HIST_RANGE
    edges = np.linspace(lo, hi, HIST_BINS + 1)
    x = np.linspace(lo, hi, 801)
    inside = (half_a.lift >= lo) & (half_a.lift <= hi)
    weights = np.full(int(inside.sum()), 1.0 / (half_a.lift.size * (edges[1] - edges[0])))
    fig, ax = plt.subplots(figsize=(11, 5.6))
    beyond = int((~inside).sum())
    counts, _, _ = ax.hist(
        half_a.lift[inside], bins=edges, weights=weights, color=GRID, edgecolor="white", linewidth=0.4,
        label=f"half-A lift estimates of {half_a.lift.size:,} packages "
        f"(density; {beyond} beyond ±2 not drawn)",
    )  # fmt: skip
    peak = float(counts.max())
    for family in ("normal", "student_t", "scale_mixture"):
        density = fits[family].prior.pdf(x)
        peak = max(peak, float(density.max()))
        ax.plot(x, density, color=COLORS[family], linewidth=1.7, label=prior_label(fits[family]))
    npmle = fits["npmle"].prior
    step = float(np.diff(npmle.means).mean())
    height = npmle.weights / step  # mass per grid point in density units
    top = 1.5 * peak  # room above the tallest curve for the legend
    clipped = "; stems clipped at the axis top" if (height > top).any() else ""
    ax.vlines(npmle.means, 0, np.minimum(height, top), color=COLORS["npmle"], linewidth=1.1, alpha=0.9,
              label=prior_label(fits["npmle"]) + clipped)  # fmt: skip
    for m, h in zip(npmle.means[height > top], height[height > top], strict=True):
        ax.annotate(f"mass {h * step:.2f}", (m, top), xytext=(3, -2), textcoords="offset points",
                    fontsize=7.5, color=COLORS["npmle"], va="top")  # fmt: skip
    implied = marginal_density(fits["student_t"].prior, half_a.se, x)
    ax.plot(
        x, implied, color=INK, linewidth=1.1, linestyle="--",
        label="Student-t prior convolved with each package's noise (implied density of the estimates)",
    )  # fmt: skip
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, top)
    ax.set_xlabel(
        "lift of the package against the other packages of its test, log-odds (half A)", fontsize=9, color=INK
    )
    ax.set_ylabel("density", fontsize=9, color=INK)
    ax.set_title(
        f"Upworthy confirmatory set, thinning repetition {SEED}: half-A lift estimates and the priors "
        f"fitted on them ({half_a.n_tests:,} tests)",
        fontsize=11, color=INK, loc="left",
    )  # fmt: skip
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return {
        "histogram_peak": float(counts.max()),
        "implied_peak": float(implied.max()),
        "npmle_max_mass": float(npmle.weights.max()),
        "npmle_points_above_1e-4": int((npmle.weights > 1e-4).sum()),
        "lifts_beyond_range": int((~inside).sum()),
    }


def winners_curse(half_a: eb.Effects, half_b: eb.Effects, rows: pd.DataFrame, out) -> dict[str, float]:
    """Scatter of each test's half-A winner: half-A lift against half-B lift."""
    naive = eb.score_winners(half_a, half_b, None, LEVEL)
    x, y = naive.naive, naive.target
    mean_a, mean_b = float(x.mean()), float(y.mean())
    gap = mean_a - mean_b
    gap_rows = row_value(rows, "naive", "winner_bias")
    halfb_rows = row_value(rows, "naive", "rule_mean_halfb_lift_shipped")
    share_rows = row_value(rows, "naive", "rule_share_shipped")
    if abs(gap - gap_rows) > GAP_TOLERANCE:
        raise RuntimeError(
            f"this repetition's winner gap {gap:+.4f} is more than {GAP_TOLERANCE} from the recorded "
            f"20-repetition value {gap_rows:+.4f}; the reconstruction differs from the analysis"
        )

    fig, ax = plt.subplots(figsize=(7.4, 8.0))
    # Half-A winner lifts are non-negative by construction, so the two axes get their own ranges,
    # cut at the 0.05% and 99.95% quantiles so a few extreme tests do not compress the cloud; the
    # aspect stays equal so the 45-degree line is drawn at 45 degrees.
    x_lim = (float(x.min()) - 0.1, float(np.quantile(x, 0.9995)) + 0.1)
    y_lim = (float(np.quantile(y, 0.0005)) - 0.1, float(np.quantile(y, 0.9995)) + 0.1)
    low, high = min(x_lim[0], y_lim[0]), max(x_lim[1], y_lim[1])
    outside = int(((x < x_lim[0]) | (x > x_lim[1]) | (y < y_lim[0]) | (y > y_lim[1])).sum())
    ax.scatter(x, y, s=5, color=INK, alpha=0.16, linewidths=0,
               label=f"half-A winner of each of {x.size:,} tests, thinning repetition {SEED}"
               + (f" ({outside} beyond the axes)" if outside else ""))  # fmt: skip
    ax.plot(
        [low, high], [low, high], color=INK, linewidth=0.9, linestyle=":", label="half-B lift = half-A lift"
    )
    ax.axvline(mean_a, color=ACCENT, linewidth=1.4,
               label=f"mean half-A lift of the winners, this repetition: {mean_a:+.4f}")  # fmt: skip
    ax.axhline(mean_b, color=ACCENT, linewidth=1.4, linestyle="--",
               label=f"mean half-B lift of the winners, this repetition: {mean_b:+.4f}")  # fmt: skip
    ax.plot(
        [mean_a], [mean_b], marker="o", markersize=7, color=ACCENT, markeredgecolor="white", linestyle="none"
    )
    ax.text(
        0.98, 0.03,
        f"gap, this repetition: {gap:+.4f}\n"
        f"gap over 20 repetitions: {gap_rows:+.4f}\n"
        "  (row naive / winner_bias)\n"
        f"mean half-B lift, 20 repetitions: {halfb_rows:+.4f}\n"
        "  (row naive / rule_mean_halfb_lift_shipped,\n"
        f"  {100 * share_rows:.3f}% of tests shipped)",
        transform=ax.transAxes, fontsize=8.5, color=INK, ha="right", va="bottom",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": GRID},
    )  # fmt: skip
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_aspect("equal")
    ax.set_xlabel("winner's lift on half A, log-odds (the half it was chosen on)", fontsize=9, color=INK)
    ax.set_ylabel("the same package's lift on half B, log-odds (independent)", fontsize=9, color=INK)
    ax.set_title("Upworthy confirmatory set: the winner's curse", fontsize=11, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return {
        "mean_half_a": mean_a, "mean_half_b": mean_b, "gap": gap, "gap_rows": gap_rows,
        "mean_half_b_rows": halfb_rows, "share_shipped_rows": share_rows, "n_tests": int(x.size),
    }  # fmt: skip


def main() -> None:
    start = time.perf_counter()
    rows = pd.read_csv(ROWS)
    raw = upworthy.load_confirmatory()
    packages, counts = upworthy.apply_exclusions(raw)
    for key, value in counts.items():
        recorded = row_value(rows, "data", key)
        if value != recorded:
            raise RuntimeError(f"{key}: {value} after exclusions, the results row says {recorded:.0f}")
    print(f"confirmatory packages loaded and checked against {ROWS.name}: {counts}")
    test = packages["test_id"].cat.codes.to_numpy()
    n, c = packages["impressions"].to_numpy(), packages["clicks"].to_numpy()
    half_a, half_b = eb.thinned_effects(test, n, c, seed=SEED)
    fits = {}
    for family in FAMILIES:
        fits[family] = eb.fit_prior(family, half_a.lift, half_a.se)
        print(f"{family}: {fits[family].params or fits[family].extra}, loglik {fits[family].loglik:.1f}, "
              f"converged {fits[family].converged} ({time.perf_counter() - start:.0f}s)")  # fmt: skip
    out_dir = RESULTS / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("effect distribution:", effect_distribution(half_a, fits, out_dir / "p8_effect_distribution.png"))
    print("winners curse:", winners_curse(half_a, half_b, rows, out_dir / "p8_winners_curse.png"))
    print(f"wall {time.perf_counter() - start:.0f}s, peak RSS {peak_rss_mb():.0f} MiB")


if __name__ == "__main__":
    main()
