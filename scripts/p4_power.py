"""Power and expected sample size of the sequential tests with a known injected effect.

Each run draws ``n`` Criteo control users, assigns them 50/50 and raises the treated visit rate by
the real Criteo visit effect (+0.010342 absolute), by half of it, or by zero. ``n`` is the
sample size at which the fixed-horizon z-test has 80% power for the *half* effect, so the designs
differ visibly. For every method the script records power (false-positive rate for the zero
effect) and the mean and median stopping time as a fraction of ``n``; a run that never rejects
uses the whole sample. Writes ``results/rows/p4_power_ess.csv``.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from liftcast.exp.power import power, sample_size
from liftcast.report.record import peak_rss_mb, record
from liftcast.sim import peeking
from liftcast.sim.aa import ALPHA

REAL_EFFECT = 0.048543 - 0.038201  # Criteo visit rate, treated minus control
EFFECTS = {"null": 0.0, "half": REAL_EFFECT / 2, "full": REAL_EFFECT}


def main() -> None:
    """Simulate (or load the cached simulation), apply every method and record the rows."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    visit_path, _, _ = peeking.control_population()
    rate = float(np.load(visit_path, mmap_mode="r").mean())
    variance = rate * (1 - rate)
    n = math.ceil(sample_size(EFFECTS["half"], variance, alpha=ALPHA, power=0.8))
    path = peeking.CACHE / f"power_{n}_{args.runs}.npz"
    if path.exists():
        sims, meta = peeking.load(path)
        wall = meta["wall_s"]
    else:
        start = time.perf_counter()
        sims = peeking.simulate_power(n, tuple(EFFECTS.values()), args.runs, args.workers)
        wall = time.perf_counter() - start
        peeking.save(path, sims, wall_s=wall)
    common = {
        "phase": "P4", "dataset": "criteo", "n": n, "sims": args.runs, "seed_start": 0,
        "seed_end": args.runs - 1, "backend": "numpy", "wall_s": wall, "peak_rss_mb": peak_rss_mb(),
    }  # fmt: skip
    rows = []
    for (label, effect), sim in zip(EFFECTS.items(), sims, strict=True):
        analytic = power(effect, n, variance, alpha=ALPHA) if effect else ALPHA
        for looks in peeking.GRIDS:
            subset = f"effect={label}_looks={looks}"
            for method, decision in peeking.decide(sim, looks, ALPHA, cuped=True).items():
                low, high = decision.rate_ci()
                stop = decision.stop_fraction
                half = 1.96 * stop.std(ddof=1) / math.sqrt(stop.size)
                base = {**common, "subset": subset, "estimator_or_model": method}
                note = f"injected absolute effect {effect:.6f}; fixed-horizon analytic rejection rate {analytic:.4f}"
                rows.append({**base, "metric": "rejection_rate:visit", "value": decision.rate,
                             "ci_low": low, "ci_high": high, "notes": note})  # fmt: skip
                rows.append({**base, "metric": "ess_mean_frac:visit", "value": stop.mean(),
                             "ci_low": stop.mean() - half, "ci_high": stop.mean() + half,
                             "notes": "mean stopping time / fixed-horizon n; runs that never reject use n"})  # fmt: skip
                rows.append({**base, "metric": "ess_median_frac:visit", "value": float(np.median(stop)),
                             "notes": "median stopping time / fixed-horizon n"})  # fmt: skip
                print(subset, method, f"reject={decision.rate:.4f} ess={stop.mean():.3f} "
                      f"median={np.median(stop):.3f}", flush=True)  # fmt: skip
    record("p4_power_ess", rows)


if __name__ == "__main__":
    main()
