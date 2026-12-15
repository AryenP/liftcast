"""Phase P9: A/A throughput per backend on 11.9M real users, plus gate G12.

Each timing runs in a fresh process (warm-up discarded inside it); the median of the repeats
is reported with the min-max spread. Run this with nothing else heavy on the machine.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np

from liftcast.report.record import record
from liftcast.sim import engine_bench as eb

SIMS = {"pandas": 3, "numpy": 8, "polars": 8, "duckdb": 8, "numba": 32, "gemm": 32, "mlx": 32,
        "draw-masks": 8, "bucketed": 1_000_000, "bucketed-mlx": 1_000_000}  # fmt: skip


def thermal() -> str:
    out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    return " ".join(out.split())[:200]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=5.0)
    args = parser.parse_args()
    before = thermal()
    rows, medians = [], {}
    for backend, sims in SIMS.items():
        runs = []
        for rep in range(args.repeats):
            cmd = [sys.executable, "-m", "liftcast.sim.engine_bench", "--backend", backend, "--sims", str(sims),
                   "--seed", str(rep)]  # fmt: skip
            out = (
                subprocess.run(cmd, capture_output=True, text=True, check=True)
                .stdout.strip()
                .splitlines()[-1]
            )
            runs.append(json.loads(out))
            time.sleep(args.cooldown)
        rate = np.array([r["sims_per_s"] for r in runs])
        medians[backend] = float(np.median(rate))
        note = f"repeats={args.repeats}, fresh process each, warm-up discarded"
        if runs[0]["fpr"]:
            fpr = np.mean([r["fpr"] for r in runs], axis=0)
            note += f"; A/A FPR visit={fpr[0]:.4f} conversion={fpr[1]:.4f} over {sims:,} sims x {args.repeats} seeds"
        rows.append({"phase": "P9", "dataset": "criteo", "subset": "treated_users", "n": runs[0]["n"],
                     "estimator_or_model": "aa_welch_visit+conversion", "metric": "sims_per_second",
                     "value": medians[backend], "ci_low": float(rate.min()), "ci_high": float(rate.max()),
                     "sims": sims, "seed_start": 0, "seed_end": args.repeats - 1, "backend": backend,
                     "wall_s": float(np.median([r["wall_s"] for r in runs])),
                     "peak_rss_mb": float(max(r["peak_rss_mb"] for r in runs)), "notes": note})  # fmt: skip
        print(backend, f"{medians[backend]:.3f} sims/s", flush=True)

    # Gate G12: identical assignments -> identical p-values across user-level backends.
    visit, conv = eb._population()
    masks = eb.draw_masks(visit.size, 4, seed=123)
    ref = eb.run_numpy(visit, conv, masks)
    for backend, fn in eb.BACKENDS.items():
        if backend == "numpy":
            continue
        diff = float(np.max(np.abs(fn(visit, conv, masks) - ref) / ref))
        tol = 1e-4 if backend == "mlx" else 1e-9
        rows.append({"phase": "P9", "dataset": "criteo", "subset": "treated_users", "n": int(visit.size),
                     "estimator_or_model": "g12_backend_equality", "metric": "max_rel_diff_p_vs_numpy",
                     "value": diff, "backend": backend, "sims": 4, "seed_start": 123, "seed_end": 123,
                     "notes": f"tolerance {tol:g}: {'pass' if diff <= tol else 'FAIL'}"})  # fmt: skip
        print("G12", backend, diff, flush=True)
    rows.append({"phase": "P9", "dataset": "criteo", "subset": "treated_users", "estimator_or_model": "thermal_state",
                 "metric": "pmset_therm", "value": float("nan"), "notes": f"before: {before} | after: {thermal()}"})  # fmt: skip
    record("p9_engine_bench", rows)


if __name__ == "__main__":
    main()
