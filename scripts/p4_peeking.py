"""Gate G7b: false-positive rate of peeking and of the sequential tests on real A/A data.

All Criteo control users arrive in a random order with 50/50 assignment (true effect zero) and the
visit-rate difference is monitored at 100 equally spaced looks and at 28 "daily" looks. Naive
peeking is expected to reject far more often than 5%; every valid method must stay at or below
the upper edge of the 99% Monte Carlo band around 5%. Also records the naive false-positive rate
as a function of the number of looks. Writes ``results/rows/p4_peeking_fpr.csv``.
"""

from __future__ import annotations

import argparse
import time

from liftcast.report.record import peak_rss_mb, record
from liftcast.sim import peeking
from liftcast.sim.aa import ALPHA, band

NAIVE_LOOKS = (1, 2, 5, 10, 28, 100)
UNGATED = {"naive_peeking", "fixed_horizon"}


def main() -> None:
    """Simulate (or load the cached simulation), apply every method and record the rows."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    path = peeking.CACHE / f"aa_{args.runs}.npz"
    if path.exists():
        (sim,), meta = peeking.load(path)
        wall = meta["wall_s"]
    else:
        start = time.perf_counter()
        sim = peeking.simulate_aa(args.runs, args.workers)
        wall = time.perf_counter() - start
        peeking.save(path, [sim], wall_s=wall)
    limit = band(ALPHA, args.runs)[1]
    common = {
        "phase": "P4", "dataset": "criteo", "n": sim.n, "sims": args.runs, "seed_start": 0,
        "seed_end": args.runs - 1, "backend": "numpy", "wall_s": wall, "peak_rss_mb": peak_rss_mb(),
    }  # fmt: skip
    rows = []
    for looks in peeking.GRIDS:
        for method, decision in peeking.decide(sim, looks, ALPHA).items():
            low, high = decision.rate_ci()
            if method in UNGATED:
                note = "not gated"
            else:
                verdict = "PASS" if decision.rate <= limit else "FAIL"
                note = f"G7b {verdict}: FPR <= {limit:.4f} (99% Monte Carlo band upper edge)"
            if method.endswith("_k5"):
                note += "; 5 analyses at 20/40/60/80/100% of n, independent of the monitoring schedule"
            rows.append({**common, "subset": f"control_50-50_looks={looks}", "estimator_or_model": method,
                         "metric": "aa_fpr:visit", "value": decision.rate, "ci_low": low, "ci_high": high,
                         "notes": note})  # fmt: skip
            print(looks, method, f"{decision.rate:.4f} [{low:.4f}, {high:.4f}]", note, flush=True)
    for looks in NAIVE_LOOKS:
        decision = peeking.naive_decision(sim, looks, ALPHA)
        low, high = decision.rate_ci()
        rows.append({**common, "subset": f"control_50-50_looks={looks}", "estimator_or_model": "naive_peeking",
                     "metric": "aa_fpr_vs_looks:visit", "value": decision.rate, "ci_low": low,
                     "ci_high": high, "notes": "reject at the first look with fixed-horizon p < 0.05"})  # fmt: skip
        print("naive", looks, f"{decision.rate:.4f}", flush=True)
    record("p4_peeking_fpr", rows)


if __name__ == "__main__":
    main()
