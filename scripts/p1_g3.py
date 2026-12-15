"""Gate G3 on real data: parity with statsmodels, and the delta method against a bootstrap.

Two datasets: Hillstrom (men's e-mail vs no e-mail, 42,613 customers) and a 1,000,000-user
random sample of Criteo. For each, the engine's estimates and standard errors are compared with
``statsmodels`` OLS using HC2 errors, and the delta-method standard error of a ratio metric is
compared with a 5,000-replicate Poisson bootstrap.

Tolerances: 1e-10 relative for point estimates, 1e-8 for standard errors, 2% for delta vs
bootstrap. CUPED's own standard error treats theta as fixed, so it is expected to agree with the
regression's HC2 error only to first order; it is recorded against the 1e-8 tolerance anyway.
"""

from __future__ import annotations

import time

import numpy as np
import polars as pl
import statsmodels.api as sm

from liftcast.data import criteo, hillstrom
from liftcast.exp.bootstrap import poisson_bootstrap_sums
from liftcast.exp.cuped import ancova, cuped_from_arrays, lin
from liftcast.exp.delta import ratio_test
from liftcast.exp.suffstats import RatioMoments
from liftcast.exp.welch import welch_from_arrays
from liftcast.report.record import record

REPLICATES = 5000


def rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


def parity_rows(
    name: str, y: np.ndarray, t: np.ndarray, x: np.ndarray, outcome: str
) -> list[dict[str, object]]:
    """Relative differences between the engine and statsmodels HC2 for one outcome."""
    xc = x - x.mean()
    ones = np.ones_like(y)
    ref_w = sm.OLS(y, np.column_stack([ones, t])).fit(cov_type="HC2")
    ref_a = sm.OLS(y, np.column_stack([ones, t, xc])).fit(cov_type="HC2")
    ref_l = sm.OLS(y, np.column_stack([ones, t, xc, xc * t])).fit(cov_type="HC2")
    w = welch_from_arrays(y[t == 0], y[t == 1])
    c = cuped_from_arrays(y[t == 0], y[t == 1], x[t == 0], x[t == 1]).adjusted
    a, li = ancova(y, t, x), lin(y, t, x)
    checks = [
        ("welch", "estimate", w.effect, ref_w.params[1], 1e-10), ("welch", "se", w.se, ref_w.bse[1], 1e-8),
        ("cuped", "estimate", c.effect, ref_a.params[1], 1e-10), ("cuped", "se", c.se, ref_a.bse[1], 1e-8),
        ("ancova", "estimate", a.effect, ref_a.params[1], 1e-10), ("ancova", "se", a.se, ref_a.bse[1], 1e-8),
        ("lin", "estimate", li.effect, ref_l.params[1], 1e-10), ("lin", "se", li.se, ref_l.bse[1], 1e-8),
    ]  # fmt: skip
    rows = []
    for est, what, ours, ref, tol in checks:
        diff = rel(float(ours), float(ref))
        rows.append({"phase": "P1", "dataset": name, "subset": f"g3_parity:{outcome}", "n": int(y.size),
                     "estimator_or_model": est, "metric": f"rel_diff_vs_statsmodels_hc2:{what}", "value": diff,
                     "notes": f"tolerance {tol:g}: {'pass' if diff <= tol else 'FAIL'}; ours {float(ours):.12g}, "
                              f"statsmodels {float(ref):.12g}"})  # fmt: skip
        print(name, outcome, est, what, f"{diff:.2e}", flush=True)
    return rows


def delta_row(name: str, num: np.ndarray, den: np.ndarray, t: np.ndarray, label: str) -> dict[str, object]:
    """Delta-method SE of a difference in ratio metrics against a Poisson bootstrap of each arm."""
    start = time.perf_counter()
    est = ratio_test(
        RatioMoments.from_arrays(num[t == 0], den[t == 0]), RatioMoments.from_arrays(num[t == 1], den[t == 1])
    )
    var = 0.0
    for arm in (0, 1):
        sums = poisson_bootstrap_sums(np.column_stack([num[t == arm], den[t == arm]]), REPLICATES, seed=arm)
        var += float(np.var(sums[:, 0] / sums[:, 1], ddof=1))
    boot = float(np.sqrt(var))
    diff = rel(est.se, boot)
    print(name, label, "delta", est.se, "bootstrap", boot, f"{diff:.4f}", flush=True)
    return {"phase": "P1", "dataset": name, "subset": f"g3_delta:{label}", "n": int(num.size),
            "estimator_or_model": "delta", "metric": "rel_diff_se_vs_poisson_bootstrap", "value": diff,
            "sims": REPLICATES, "seed_start": 0, "seed_end": 1, "wall_s": time.perf_counter() - start,
            "notes": f"tolerance 0.02: {'pass' if diff <= 0.02 else 'FAIL'}; delta SE {est.se:.8g}, bootstrap SE "
                     f"{boot:.8g}; a {REPLICATES}-replicate bootstrap SE has ~1% Monte Carlo error itself"}  # fmt: skip


def main() -> None:
    rows: list[dict[str, object]] = []
    h = hillstrom.load().filter(pl.col("segment").is_in(["Mens E-Mail", hillstrom.CONTROL]))
    t = (h["segment"] == "Mens E-Mail").to_numpy().astype(np.float64)
    x = h["history"].to_numpy().astype(np.float64)
    for outcome in ("visit", "conversion", "spend"):
        rows += parity_rows("hillstrom", h[outcome].to_numpy().astype(np.float64), t, x, outcome)
    rows.append(
        delta_row(
            "hillstrom", h["spend"].to_numpy(), h["visit"].to_numpy().astype(np.float64), t, "spend_per_visit"
        )
    )

    c = criteo.load(["treatment", "visit", "conversion", "f9"]).sample(1_000_000, seed=0)
    t = c["treatment"].to_numpy().astype(np.float64)
    x = c["f9"].to_numpy().astype(np.float64)
    for outcome in ("visit", "conversion"):
        rows += parity_rows("criteo", c[outcome].to_numpy().astype(np.float64), t, x, outcome)
    rows.append(delta_row("criteo", c["conversion"].to_numpy().astype(np.float64),
                          c["visit"].to_numpy().astype(np.float64), t, "conversion_per_visit"))  # fmt: skip
    record("p1_g3", rows)


if __name__ == "__main__":
    main()
