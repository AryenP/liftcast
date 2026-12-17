"""Record the squared covariate-outcome correlation inside the Criteo control arm.

Table 2's "ρ², control arm" column used to be computed at report time from the cached statistic
columns under the data directory, so a clone without the data showed a dash there. This script
records the four values (CUPED and CUPAC, visit and conversion) as rows, and the report reads
the rows like every other number.

Usage: ``uv run python scripts/p1_control_rho2.py``

Writes ``results/rows/p1_control_rho2.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from liftcast.report.record import record
from liftcast.sim import columns as col


def control_rho2(sums: np.ndarray) -> dict[tuple[str, str], float]:
    """ρ² of each covariate with its outcome from the column sums of one arm's statistic matrix."""
    n = sums[col.ONE]
    spec = {
        ("visit", "cuped"): (col.V, col.XV, col.XV2, col.XV_V),
        ("conversion", "cuped"): (col.C, col.XC, col.XC2, col.XC_C),
        ("visit", "cupac"): (col.V, col.GV, col.GV2, col.GV_V),
        ("conversion", "cupac"): (col.C, col.GC, col.GC2, col.GC_C),
    }
    out = {}
    for key, (y, x, x2, xy) in spec.items():
        my, mx = sums[y] / n, sums[x] / n
        out[key] = float((sums[xy] / n - mx * my) ** 2 / ((sums[x2] / n - mx**2) * my * (1 - my)))
    return out


def main() -> None:
    path = Path(col.population_path("control"))
    if not path.exists():
        raise SystemExit(f"{path} is missing; run the P1 pipeline first (make p1)")
    sums = np.asarray(np.load(path, mmap_mode="r")).sum(axis=0)
    n = int(sums[col.ONE])
    rows = [
        {
            "phase": "P1",
            "dataset": "criteo",
            "subset": "control",
            "n": n,
            "estimator_or_model": est,
            "metric": f"control_rho2:{metric}",
            "value": value,
            "notes": "squared Pearson correlation of the covariate with the outcome, control arm only",
        }  # fmt: skip
        for (metric, est), value in control_rho2(sums).items()
    ]
    record("p1_control_rho2", rows)
    for row in rows:
        print(row["metric"], row["estimator_or_model"], f"{row['value']:.4f}")


if __name__ == "__main__":
    main()
