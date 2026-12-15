"""Phase P5, Panel A: forecast-as-covariate on M5 item-store units.

For each of six historical 28-day windows (all before d_1914) and two designs (complete and
store x department stratified randomisation), re-randomise the 30,490 units, inject a known
multiplicative effect, and compare estimators on bias, variance, coverage and power.

Optional forecast covariates are read from ``$LIFTCAST_DATA/cache/bridge/<name>_<start>.npy``
(written by scripts/p5_forecasts.py); estimators whose covariate is missing are skipped.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy import stats

from liftcast.bridge.panel import WINDOW_STARTS, build_window
from liftcast.bridge.simulate import (
    complete_assignment,
    simulate,
    stratified_assignment,
    summarise,
)
from liftcast.data.m5 import load_history
from liftcast.data.paths import DATA_ROOT
from liftcast.report.record import peak_rss_mb, record

DELTAS = (0.0, 0.005, 0.01, 0.02, 0.05)
CACHE = DATA_ROOT / "cache" / "bridge"
Z80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)


def load_extra(start: int) -> dict[str, np.ndarray]:
    out = {}
    for name in ("forecast_p2", "forecast_chronos"):
        path = CACHE / f"{name}_{start}.npy"
        if path.exists():
            out[name] = np.load(path)
    return out


def heterogeneous_multiplier(window) -> np.ndarray:
    """Per-unit effect multiplier of 0.5, 1.0 or 1.5 by stratum, scaled so the average effect is unchanged.

    After scaling, ``mean(multiplier * outcome) == mean(outcome)``, so the true average effect is
    still ``delta * mean(outcome)`` while individual effects differ threefold across strata.
    """
    raw = 0.5 + 0.5 * (window.strata % 3)
    return raw * window.outcome.mean() / np.mean(raw * window.outcome)


def _merge(parts):
    keys = parts[0].estimates
    return {k: tuple(np.concatenate([p.estimates[k][i] for p in parts]) for i in (0, 1)) for k in keys}


def run_design(window, design: str, runs: int, seed: int, batch: int = 500):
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=5000)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = load_history()
    rows: list[dict[str, object]] = []
    pooled: dict[tuple[str, str, float], list[tuple[np.ndarray, np.ndarray, float]]] = {}
    for w, start in enumerate(WINDOW_STARTS):
        t0 = time.perf_counter()
        window = build_window(panel, start, load_extra(start))
        n = window.outcome.size
        base = {"phase": "P5", "dataset": "m5", "subset": "panel_A_item_store", "n": n,
                "window": f"d_{start}-{start + 27}"}  # fmt: skip
        for name, cov in window.covariates.items():
            rho = float(np.corrcoef(cov, window.outcome)[0, 1])
            rows.append({**base, "estimator_or_model": name, "metric": "rho", "value": rho,
                         "notes": "correlation of the pre-window covariate with the window outcome"})  # fmt: skip
        # Where does a covariate help least? Split units by how intermittent their demand was in
        # the 91 days before the window and measure rho^2 (the achievable variance reduction) in each third.
        zero_share = (panel.sales[:, start - 92 : start - 1] == 0).mean(axis=1)
        edges = np.quantile(zero_share, [1 / 3, 2 / 3])
        group = np.digitize(zero_share, edges)
        for g, label in enumerate(("steady", "mixed", "intermittent")):
            members = group == g
            for name, cov in window.covariates.items():
                rho2 = float(np.corrcoef(cov[members], window.outcome[members])[0, 1] ** 2)
                rows.append({**base, "estimator_or_model": name, "metric": f"rho2|demand={label}", "value": rho2,
                             "n": int(members.sum()),
                             "notes": f"share of zero-sale days in the prior 91: {zero_share[members].min():.2f} to "
                                      f"{zero_share[members].max():.2f}; outcome share of units "
                                      f"{window.outcome[members].sum() / window.outcome.sum():.3f}"})  # fmt: skip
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
                pooled.setdefault((design, name, delta), []).append((eff, se, truth[delta]))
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
                             "value": s["coverage"], "notes": "effect varies across store x department groups, mean fixed"})  # fmt: skip
                rows.append({**common, "estimator_or_model": name, "metric": f"bias_heterogeneous|{design}|delta={delta}",
                             "value": s["bias"], "ci_low": s["bias"] - 1.96 * s["bias_mc_se"],
                             "ci_high": s["bias"] + 1.96 * s["bias_mc_se"]})  # fmt: skip
        print(start, f"{time.perf_counter() - t0:.0f}s", sorted(window.covariates), flush=True)

    # Pooled over the six windows (each window contributes the same number of runs).
    for (design, name, delta), parts in pooled.items():
        total = sum(p[0].size for p in parts)
        cover = sum(float(np.sum(np.abs(e - t) <= 1.959964 * s)) for e, s, t in parts) / total
        reject = sum(float(np.sum(np.abs(e) > 1.959964 * s)) for e, s, _ in parts) / total
        base = {"phase": "P5", "dataset": "m5", "subset": "panel_A_item_store", "n": 30490, "window": "pooled_6_windows",
                "estimator_or_model": name, "sims": total}  # fmt: skip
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
    record("p5_bridge_panel_a", rows)


if __name__ == "__main__":
    main()
