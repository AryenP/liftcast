"""Gate G7a: the boundary solver must reproduce the published group-sequential constants.

For five equally spaced looks at two-sided alpha = 0.05, Jennison & Turnbull (2000, Tables 2.1 and
2.3) give the Pocock constant 2.413 and the O'Brien-Fleming constant 2.040, i.e. critical values
(4.562, 3.226, 2.634, 2.281, 2.040). The solver must match to three decimals. The script also
records the alpha-spending boundaries used in the simulations together with the total type I
error they spend, recomputed from the boundaries. Writes ``results/rows/p4_g7_boundaries.csv``.
"""

from __future__ import annotations

import time

import numpy as np

from liftcast.exp import sequential as seq
from liftcast.report.record import record

ALPHA, LOOKS, TOLERANCE = 0.05, 5, 5e-4
PUBLISHED = {
    "pocock": np.full(LOOKS, 2.413),
    "obf": np.array([4.562, 3.226, 2.634, 2.281, 2.040]),
}


def main() -> None:
    """Solve the boundaries, compare with the published values and record the rows."""
    start = time.perf_counter()
    common = {"phase": "P4", "dataset": "none", "backend": "numpy"}
    rows, passed = [], True
    for shape, published in PUBLISHED.items():
        bounds = seq.classic_boundaries(LOOKS, ALPHA, shape)
        for k, (ours, ref) in enumerate(zip(bounds, published, strict=True), start=1):
            ok = abs(ours - ref) <= TOLERANCE
            passed &= ok
            rows.append({**common, "subset": f"classic_K={LOOKS}_look={k}", "estimator_or_model": f"gst_{shape}",
                         "metric": "critical_value", "value": ours,
                         "notes": f"G7a {'PASS' if ok else 'FAIL'}: Jennison & Turnbull {ref:.3f}, "
                                  f"|diff| = {abs(ours - ref):.1e} (tolerance {TOLERANCE:.0e})"})  # fmt: skip
        print(shape, np.round(bounds, 4), "published", published, flush=True)
    for spending in ("obf", "pocock"):
        for looks in (5, 28, 100):
            info = np.arange(1, looks + 1)
            bounds = seq.spending_boundaries(info, ALPHA, spending)
            spent = float(seq.exit_probabilities(bounds, info).sum())
            base = {
                **common,
                "subset": f"spending_K={looks}",
                "estimator_or_model": f"gst_{spending}_spending",
            }
            rows.append({**base, "metric": "type1_error_spent", "value": spent,
                         "notes": f"sum of null first-crossing probabilities; target {ALPHA}"})  # fmt: skip
            rows.append({**base, "metric": "critical_value_final_look", "value": float(bounds[-1]),
                         "notes": f"{int(np.isinf(bounds).sum())} early looks not analysed "
                                  "(alpha increment below 1e-12)"})  # fmt: skip
            print(spending, looks, f"final={bounds[-1]:.4f} spent={spent:.6f}", flush=True)
    wall = time.perf_counter() - start
    record("p4_g7_boundaries", [{**row, "wall_s": wall} for row in rows])
    print("G7a", "PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
