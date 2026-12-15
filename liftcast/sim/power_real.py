"""Power on a real treatment effect.

Criteo's experiment has a genuine effect on visits and conversions, so power can be measured
rather than derived: draw ``n`` users at the experiment's real 85/15 split (stratified, with
replacement from each arm), run every estimator, and count rejections. The spread of the
estimates across draws gives each estimator's sampling variance directly, which is the honest
way to state a variance reduction.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from liftcast.data.paths import DATA_ROOT
from liftcast.exp import batch
from liftcast.exp.power import power as analytic_power
from liftcast.report.record import peak_rss_mb, record
from liftcast.sim import columns as col
from liftcast.sim.estimators import evaluate

Array = NDArray[np.float64]
SIZES = (10_000, 30_000, 100_000, 300_000, 1_000_000)
TREAT_SHARE = 0.85
KEYS = [(e, m) for e in ("welch", "cuped", "cupac") for m in ("visit", "conversion")]
ALPHA = 0.05


def _chunk(args: tuple[int, int, int]) -> dict[str, Array]:
    n, seed_start, seed_end = args
    treated = np.load(col.population_path("treated"), mmap_mode="r")
    control = np.load(col.population_path("control"), mmap_mode="r")
    n_t = round(n * TREAT_SHARE)
    n_c = n - n_t
    t_sums = np.empty((seed_end - seed_start, col.N_COLS))
    c_sums = np.empty_like(t_sums)
    for i, seed in enumerate(range(seed_start, seed_end)):
        rng = np.random.default_rng(seed)
        t_sums[i] = treated[np.sort(rng.integers(0, treated.shape[0], n_t))].sum(0)
        c_sums[i] = control[np.sort(rng.integers(0, control.shape[0], n_c))].sum(0)
    res = evaluate(t_sums, t_sums + c_sums, TREAT_SHARE)
    out = {}
    for key in KEYS:
        eff, se = res[key]
        out[f"{key[0]}|{key[1]}|effect"] = eff
        out[f"{key[0]}|{key[1]}|p"] = batch.two_sided_p(eff, se)
    return out


def run_size(n: int, draws: int, workers: int) -> dict[str, Array]:
    """Simulate ``draws`` experiments of total size ``n``; seeds are ``0 .. draws - 1``."""
    edges = np.linspace(0, draws, workers + 1).astype(int)
    jobs = [(n, int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_chunk, jobs))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def population_truth() -> dict[str, tuple[float, float, float]]:
    """Full-data effect and per-arm outcome variances for each metric (for analytic power)."""
    treated = np.load(col.population_path("treated"), mmap_mode="r")
    control = np.load(col.population_path("control"), mmap_mode="r")
    out = {}
    for metric, idx in (("visit", col.V), ("conversion", col.C)):
        p_t, p_c = float(treated[:, idx].mean()), float(control[:, idx].mean())
        out[metric] = (p_t - p_c, p_t * (1 - p_t), p_c * (1 - p_c))
    return out


def analytic_welch_power(effect: float, var_t: float, var_c: float, n: int) -> float:
    """Two-sided z-test power with unequal arm variances at the 85/15 split."""
    se = np.sqrt(var_t / (n * TREAT_SHARE) + var_c / (n * (1 - TREAT_SHARE)))
    # liftcast.exp.power.power takes a pooled variance; express the unequal-variance SE through it.
    pooled = se**2 * n * TREAT_SHARE * (1 - TREAT_SHARE)
    return analytic_power(effect, n, pooled, alpha=ALPHA, treat_share=TREAT_SHARE)


def n_for_power(sizes: Array, powers: Array, target: float = 0.8) -> float:
    """Sample size at which power crosses ``target``, interpolated on log n with a probit link."""
    z = stats.norm.ppf(np.clip(powers, 1e-6, 1 - 1e-6))
    zt = stats.norm.ppf(target)
    if zt < z.min() or zt > z.max():
        return float("nan")
    order = np.argsort(z)
    return float(np.exp(np.interp(zt, z[order], np.log(sizes)[order])))


def main() -> None:
    """Run all sizes, then write power, variance-reduction and n-for-80%-power rows."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cache = DATA_ROOT / "cache" / "power_real"
    cache.mkdir(parents=True, exist_ok=True)
    truth = population_truth()
    results: dict[int, dict[str, Array]] = {}
    rows: list[dict[str, object]] = []
    for n in SIZES:
        path = cache / f"n{n}_{args.draws}.npz"
        start = time.perf_counter()
        if path.exists():
            loaded = np.load(path)
            results[n] = {k: loaded[k] for k in loaded.files if k != "wall_s"}
            wall = float(loaded["wall_s"])
        else:
            results[n] = run_size(n, args.draws, args.workers)
            wall = time.perf_counter() - start
            np.savez_compressed(path, wall_s=wall, **results[n])
        print(n, f"{wall:.0f}s", flush=True)
        base = {"phase": "P1", "dataset": "criteo", "subset": "real_effect_85-15", "n": n, "sims": args.draws,
                "seed_start": 0, "seed_end": args.draws - 1, "backend": "numpy", "wall_s": wall,
                "peak_rss_mb": peak_rss_mb()}  # fmt: skip
        rng = np.random.default_rng(12345)
        for metric in ("visit", "conversion"):
            effect, var_t, var_c = truth[metric]
            rows.append({**base, "estimator_or_model": "welch_analytic", "metric": f"power:{metric}",
                         "value": analytic_welch_power(effect, var_t, var_c, n),
                         "notes": "z-test power from full-data effect and variances (gate G5 reference)"})  # fmt: skip
            welch_eff = results[n][f"welch|{metric}|effect"]
            for est in ("welch", "cuped", "cupac"):
                p = results[n][f"{est}|{metric}|p"]
                eff = results[n][f"{est}|{metric}|effect"]
                rej = int((p < ALPHA).sum())
                lo, hi = stats.binomtest(rej, args.draws).proportion_ci(0.95)
                rows.append({**base, "estimator_or_model": est, "metric": f"power:{metric}",
                             "value": rej / args.draws, "ci_low": lo, "ci_high": hi})  # fmt: skip
                rows.append({**base, "estimator_or_model": est, "metric": f"mean_estimate:{metric}",
                             "value": float(eff.mean()), "notes": f"full-data effect {effect:.6f}"})  # fmt: skip
                if est != "welch":
                    # Paired bootstrap over draws for the ratio of sampling variances.
                    idx = rng.integers(0, args.draws, (1000, args.draws))
                    ratio = 1 - eff[idx].var(axis=1, ddof=1) / welch_eff[idx].var(axis=1, ddof=1)
                    rows.append({**base, "estimator_or_model": est, "metric": f"variance_reduction:{metric}",
                                 "value": float(1 - eff.var(ddof=1) / welch_eff.var(ddof=1)),
                                 "ci_low": float(np.percentile(ratio, 2.5)),
                                 "ci_high": float(np.percentile(ratio, 97.5)),
                                 "notes": "1 - Var(adjusted estimate)/Var(Welch estimate) across draws; "
                                          "bootstrap 95% CI over draws"})  # fmt: skip
    sizes = np.array(SIZES, dtype=float)
    rng = np.random.default_rng(999)
    for metric in ("visit", "conversion"):
        for est in ("welch", "cuped", "cupac"):
            rejections = [results[n][f"{est}|{metric}|p"] < ALPHA for n in SIZES]
            point = n_for_power(sizes, np.array([r.mean() for r in rejections]))
            boots = [n_for_power(sizes, np.array([rng.choice(r, r.size).mean() for r in rejections]))
                     for _ in range(500)]  # fmt: skip
            rows.append({"phase": "P1", "dataset": "criteo", "subset": "real_effect_85-15",
                         "estimator_or_model": est, "metric": f"n_for_80pct_power:{metric}", "value": point,
                         "ci_low": float(np.nanpercentile(boots, 2.5)) if np.isfinite(point) else float("nan"),
                         "ci_high": float(np.nanpercentile(boots, 97.5)) if np.isfinite(point) else float("nan"),
                         "sims": args.draws, "seed_start": 0, "seed_end": args.draws - 1,
                         "notes": "interpolated on log n (probit link) across the simulated sizes; "
                                  "NaN if 80% is outside the simulated range"})  # fmt: skip
    record("p1_power_real", rows)


if __name__ == "__main__":
    main()
