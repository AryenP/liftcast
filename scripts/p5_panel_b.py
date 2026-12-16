"""Phase P5, Panel B: forecast-as-covariate on Online Retail II customers.

For each of nine 8-week windows across 2010-2011 and two designs (complete and spend-decile
stratified randomisation), re-randomise the customers who bought in the 26 weeks before the
window, inject a known multiplicative effect on their window revenue, and compare estimators on
bias, variance, coverage and power. Rows mirror ``scripts/p5_bridge.py`` (Panel A) with subset
``panel_B_customers`` so ``liftcast.report.p5b`` can build the same tables.

Forecast covariates are read from ``$LIFTCAST_DATA/cache/bridge_b/<name>_<start>.npy`` (written
by scripts/p5_panel_b_forecasts.py); estimators whose covariate is missing are skipped, as are
the seasonal-naive covariate before 52 weeks of history exist and the CUPAC model before two
earlier windows exist.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy import stats

from liftcast.bridge.retail_panel import (
    SEGMENTS,
    RetailWindow,
    build_window,
    heterogeneous_multiplier,
    load_forecasts,
    segment_members,
    simulate,
    usable_windows,
)
from liftcast.bridge.simulate import complete_assignment, stratified_assignment, summarise
from liftcast.data.retail import convert, fidelity_rows, load_panel
from liftcast.report.record import peak_rss_mb, record

DELTAS = (0.0, 0.005, 0.01, 0.02, 0.05)
Z80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
DATASET = "online_retail_ii"
SUBSET = "panel_B_customers"
SEGMENT_NOTES = {
    "low": "bottom third of units by revenue in the prior 26 weeks",
    "mid": "middle third of units by revenue in the prior 26 weeks",
    "high": "top third of units by revenue in the prior 26 weeks",
    "new": "first observed purchase within the 8 weeks before the window (left-censored: purchases before "
    "2009-12-01 are not in the data)",
}


def _merge(parts):
    keys = parts[0].estimates
    return {k: tuple(np.concatenate([p.estimates[k][i] for p in parts]) for i in (0, 1)) for k in keys}


def run_design(window: RetailWindow, design: str, runs: int, seed: int, batch: int = 500):
    """Simulate ``runs`` assignments under one design, for constant and heterogeneous effects."""
    rng = np.random.default_rng(seed)
    mult = heterogeneous_multiplier(window)
    n = window.outcome.size
    parts, het_parts = [], []
    for _ in range(0, runs, batch):
        if design == "complete":
            assign = complete_assignment(rng, n, batch)
        else:
            assign = stratified_assignment(rng, window.strata, batch)
        parts.append(simulate(window.outcome, window.covariates, DELTAS, assign))
        het_parts.append(simulate(window.outcome, window.covariates, (0.01,), assign, mult))
    return _merge(parts), parts[0].truth, _merge(het_parts), het_parts[0].truth


def window_rows(window: RetailWindow, base: dict[str, object]) -> list[dict[str, object]]:
    """Outcome summary, covariate correlations and segment rho^2 for one window."""
    y = window.outcome
    rows: list[dict[str, object]] = []
    top = np.sort(y)[-max(1, y.size // 100) :].sum() / y.sum()
    summary = {
        "n_units": (float(y.size), "customers with a purchase in the 26 weeks before the window"),
        "n_new_customers": (float(window.is_new.sum()), SEGMENT_NOTES["new"]),
        "outcome_mean": (float(y.mean()), "mean revenue per unit in the 8-week window, GBP"),
        "outcome_median": (float(np.median(y)), "median revenue per unit in the window, GBP"),
        "outcome_skew": (float(stats.skew(y)), "sample skewness of the window revenue"),
        "outcome_zero_share": (float(np.mean(y == 0)), "share of units with no purchase in the window"),
        "outcome_top1pct_share": (float(top), "share of window revenue from the top 1% of units"),
        "outcome_max": (float(y.max()), "largest window revenue of one unit, GBP"),
        "cupac_train_windows": (float(window.train_windows), "earlier 8-week windows the CUPAC model was trained on "
                                "(0 = fewer than two exist, estimator skipped)"),
    }  # fmt: skip
    for metric, (value, note) in summary.items():
        rows.append(
            {**base, "estimator_or_model": "outcome", "metric": metric, "value": value, "notes": note}
        )
    for name, cov in window.covariates.items():
        rho = float(np.corrcoef(cov, y)[0, 1])
        note = "correlation of the pre-window covariate with the window outcome"
        if name == "direct_lgbm":
            note += f"; trained on {window.train_windows} earlier windows"
        rows.append({**base, "estimator_or_model": name, "metric": "rho", "value": rho, "notes": note})
    # Where does a covariate help least? Split units by their spend in the 26 weeks before the window
    # (thirds) and by whether they are new, and measure rho^2 (the achievable variance reduction) in each.
    for label in SEGMENTS:
        members = segment_members(window, label)
        share = f"units {int(members.sum())}; outcome share {y[members].sum() / y.sum():.3f}"
        for name, cov in window.covariates.items():
            if members.sum() < 3 or np.ptp(cov[members]) == 0 or np.ptp(y[members]) == 0:
                value, note = (
                    float("nan"),
                    f"{SEGMENT_NOTES[label]}; {share}; covariate or outcome constant in the segment, rho undefined",
                )
            else:
                value, note = (
                    float(np.corrcoef(cov[members], y[members])[0, 1] ** 2),
                    f"{SEGMENT_NOTES[label]}; {share}",
                )
            rows.append({**base, "estimator_or_model": name, "metric": f"rho2|segment={label}", "value": value,
                         "n": int(members.sum()), "notes": note})  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=5000)
    args = parser.parse_args()
    counts = convert()
    record("p5_retail_fidelity", fidelity_rows(counts))
    panel = load_panel()
    starts = usable_windows(panel)
    rows: list[dict[str, object]] = []
    pooled: dict[tuple[str, str, float], list[tuple[np.ndarray, np.ndarray, float, int]]] = {}
    for w, start in enumerate(starts):
        t0 = time.perf_counter()
        window = build_window(panel, start, load_forecasts(start, panel.revenue.shape[0]))
        n = window.outcome.size
        base = {"phase": "P5", "dataset": DATASET, "subset": SUBSET, "n": n, "window": window.label}
        rows += window_rows(window, base)
        for design in ("complete", "stratified"):
            seed = 1000 * w + (0 if design == "complete" else 1)
            est, truth, het, het_truth = run_design(window, design, args.runs, seed)
            wall = time.perf_counter() - t0
            common = {**base, "sims": args.runs, "seed_start": seed, "seed_end": seed, "backend": "numpy-gemm",
                      "wall_s": wall, "peak_rss_mb": peak_rss_mb()}  # fmt: skip
            dim_eff = est[("diff_in_means", 0.01)][0]
            boot = np.random.default_rng(seed + 7).integers(0, args.runs, (500, args.runs))
            for (name, delta), (eff, se) in est.items():
                s = summarise(eff, se, truth[delta])
                pooled.setdefault((design, name, delta), []).append((eff, se, truth[delta], n))
                tag = f"{design}|delta={delta}"
                rows.append({**common, "estimator_or_model": name, "metric": f"bias|{tag}", "value": s["bias"],
                             "ci_low": s["bias"] - 1.96 * s["bias_mc_se"], "ci_high": s["bias"] + 1.96 * s["bias_mc_se"]})  # fmt: skip
                metric = "fpr" if delta == 0 else "power"
                rows.append({**common, "estimator_or_model": name, "metric": f"{metric}|{tag}", "value": s["rejection_rate"]})  # fmt: skip
                rows.append({**common, "estimator_or_model": name, "metric": f"coverage|{tag}", "value": s["coverage"]})  # fmt: skip
                if delta == 0.01:
                    vr = 1 - eff.var(ddof=1) / dim_eff.var(ddof=1)
                    vr_b = 1 - eff[boot].var(axis=1, ddof=1) / dim_eff[boot].var(axis=1, ddof=1)
                    rows.append({**common, "estimator_or_model": name, "metric": f"variance_reduction|{design}",
                                 "value": float(vr), "ci_low": float(np.percentile(vr_b, 2.5)),
                                 "ci_high": float(np.percentile(vr_b, 97.5))})  # fmt: skip
                    units = n * (Z80 * s["empirical_se"] / truth[delta]) ** 2
                    rows.append({**common, "estimator_or_model": name, "metric": f"units_for_80pct_power|{tag}",
                                 "value": float(units), "notes": "N * ((z_.975 + z_.80) * empirical SE / effect)^2"})  # fmt: skip
            for (name, delta), (eff, se) in het.items():
                s = summarise(eff, se, het_truth[delta])
                rows.append({**common, "estimator_or_model": name, "metric": f"coverage_heterogeneous|{design}|delta={delta}",
                             "value": s["coverage"], "notes": "effect varies threefold across spend-decile groups, mean fixed"})  # fmt: skip
                rows.append({**common, "estimator_or_model": name, "metric": f"bias_heterogeneous|{design}|delta={delta}",
                             "value": s["bias"], "ci_low": s["bias"] - 1.96 * s["bias_mc_se"],
                             "ci_high": s["bias"] + 1.96 * s["bias_mc_se"]})  # fmt: skip
        print(start, f"n={n}", f"{time.perf_counter() - t0:.0f}s", sorted(window.covariates), flush=True)

    # Pooled over the windows in which an estimator ran (each window contributes the same number of runs).
    for (design, name, delta), parts in pooled.items():
        total = sum(p[0].size for p in parts)
        cover = sum(float(np.sum(np.abs(e - t) <= 1.959964 * s)) for e, s, t, _ in parts) / total
        reject = sum(float(np.sum(np.abs(e) > 1.959964 * s)) for e, s, _, _ in parts) / total
        base = {"phase": "P5", "dataset": DATASET, "subset": SUBSET, "n": round(np.mean([p[3] for p in parts])),
                "window": "pooled", "estimator_or_model": name, "sims": total,
                "notes": f"pooled over {len(parts)} windows; n is the mean number of units per window"}  # fmt: skip
        lo, hi = stats.binomtest(round(cover * total), total).proportion_ci(0.95)
        rows.append(
            {
                **base,
                "metric": f"coverage|{design}|delta={delta}",
                "value": cover,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
        lo, hi = stats.binomtest(round(reject * total), total).proportion_ci(0.95)
        metric = "fpr" if delta == 0 else "power"
        rows.append(
            {
                **base,
                "metric": f"{metric}|{design}|delta={delta}",
                "value": reject,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    record("p5_bridge_panel_b", rows)


if __name__ == "__main__":
    main()
