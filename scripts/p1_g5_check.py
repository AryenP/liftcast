"""Why gate G5 fails: an independent check of the power formula on exact binomial data.

The engine's simulated Welch power on Criteo disagrees with the textbook z-test formula in
several cells. This script takes the engine and the data out of the picture. It draws arm
success counts straight from binomial distributions with Criteo's arm rates at the 85/15 split,
applies the Welch test in a few lines of NumPy, and records the rejection rate next to the
formula. If these rates match the engine's and not the formula's, the gap belongs to the
formula (which treats the standard error as known), not to the engine.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from liftcast.report.record import record
from liftcast.sim.power_real import ALPHA, SIZES, TREAT_SHARE, analytic_welch_power, population_truth

DRAWS = 400_000


def main() -> None:
    rng = np.random.default_rng(1)
    z_crit = stats.norm.ppf(1 - ALPHA / 2)
    rows = []
    for metric, (effect, var_t, var_c) in population_truth().items():
        # Recover the arm rates from the effect and the binomial variances p(1 - p).
        p_c = (1 - np.sqrt(1 - 4 * var_c)) / 2
        p_t = p_c + effect
        for n in SIZES:
            n_t, n_c = round(TREAT_SHARE * n), n - round(TREAT_SHARE * n)
            x_t, x_c = rng.binomial(n_t, p_t, DRAWS) / n_t, rng.binomial(n_c, p_c, DRAWS) / n_c
            se = np.sqrt(x_t * (1 - x_t) / (n_t - 1) + x_c * (1 - x_c) / (n_c - 1))
            with np.errstate(divide="ignore", invalid="ignore"):
                reject = np.abs((x_t - x_c) / se) > z_crit
            rate = float(np.mean(reject))
            lo, hi = stats.binomtest(int(reject.sum()), DRAWS).proportion_ci(0.99)
            rows.append({"phase": "P1", "dataset": "synthetic_binomial", "subset": "g5_formula_check", "n": n,
                         "estimator_or_model": "welch_on_exact_binomials", "metric": f"power:{metric}", "value": rate,
                         "ci_low": lo, "ci_high": hi, "sims": DRAWS, "seed_start": 1, "seed_end": 1,
                         "notes": f"formula {analytic_welch_power(effect, var_t, var_c, n):.4f}"})  # fmt: skip
            print(metric, n, f"{rate:.4f}", rows[-1]["notes"], flush=True)
    record("p1_g5_formula_check", rows)


if __name__ == "__main__":
    main()
