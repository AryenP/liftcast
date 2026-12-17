"""Phase P5, Panel B: how much one cold-start unit moves the forecast covariates' correlation.

For each of the nine 8-week windows, with the same units and covariates as ``scripts/p5_panel_b.py``
(``liftcast.bridge.retail_panel.build_window`` with the cached forecasts), record for
``forecast_ets``, ``forecast_chronos``, ``pre_mean_8w`` and ``pre_mean_26w`` the Pearson correlation
with the window outcome over all units, after removing the one unit with the largest ``forecast_ets``
and after removing the one with the largest ``forecast_chronos``; count the cold-start units (first
observed purchase within the 8 weeks before the window and fewer than 4 weeks from that purchase to
the window start, the length below which the ETS forecaster fits no model); and flag, for each
forecast, whether its largest-value unit is a cold-start unit and whether it bought nothing in the
window.

Rows go to ``results/rows/p5_bridge_panel_b_coldstart.csv`` with every metric prefixed
``coldstart|``; :mod:`liftcast.report.p5b` renders them as ``results/tables/p5b_coldstart.md``. No
row carries a customer id, a revenue or a forecast value: only correlations, counts and 0/1 flags.
"""

from __future__ import annotations

import time

import numpy as np
from numpy.typing import NDArray

from liftcast.bridge.retail_panel import (
    FORECAST_NAMES,
    HISTORY_WEEKS,
    NEW_CUSTOMER_WEEKS,
    RetailWindow,
    build_window,
    load_forecasts,
    usable_windows,
)
from liftcast.data.retail import convert, first_purchase_week, load_panel
from liftcast.report.record import record

DATASET = "online_retail_ii"
SUBSET = "panel_B_customers"
PREFIX = "coldstart|"  # every metric of this script; liftcast.report.p5b separates the rows by it
COVARIATES = ("forecast_ets", "forecast_chronos", "pre_mean_8w", "pre_mean_26w")
MAX_HISTORY_WEEKS = 4  # ets_window_forecast(min_obs=4) fits no model to a series shorter than this
COLDSTART_NOTE = (
    f"first observed purchase within the {NEW_CUSTOMER_WEEKS} weeks before the window and fewer than "
    f"{MAX_HISTORY_WEEKS} weeks from that purchase to the window start (series this short get no ETS "
    "model: mean of the observed weeks times 8)"
)


def coldstart_units(revenue: NDArray[np.float64], index: int, units: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Units whose first observed purchase is within ``NEW_CUSTOMER_WEEKS`` weeks before column
    ``index`` and whose history (weeks from that purchase up to the week before ``index``) is shorter
    than ``MAX_HISTORY_WEEKS``; the second condition implies the first."""
    first = first_purchase_week(revenue, index)[units]
    is_new = first >= index - NEW_CUSTOMER_WEEKS
    history_weeks = index - first
    return is_new & (history_weeks < MAX_HISTORY_WEEKS)


def rho(cov: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Pearson correlation; NaN when either array is constant."""
    if cov.size < 2 or np.ptp(cov) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(cov, y)[0, 1])


def rho_without(cov: NDArray[np.float64], y: NDArray[np.float64], drop: int) -> float:
    """Pearson correlation after removing the unit at position ``drop`` from both arrays."""
    keep = np.ones(y.size, dtype=bool)
    keep[drop] = False
    return rho(cov[keep], y[keep])


def top_unit(values: NDArray[np.float64]) -> int:
    """Position of the largest value (the first one when tied)."""
    return int(np.argmax(values))


def coldstart_rows(
    window: RetailWindow, is_coldstart: NDArray[np.bool_], base: dict[str, object]
) -> list[dict[str, object]]:
    """Correlations with and without each forecast's top unit, the cold-start count and the flags."""
    y = window.outcome
    tops = {name: top_unit(window.covariates[name]) for name in FORECAST_NAMES}
    rows: list[dict[str, object]] = [
        {**base, "estimator_or_model": "units", "metric": PREFIX + "n_units", "value": float(y.size),
         "notes": f"customers with a purchase in the {HISTORY_WEEKS} weeks before the window"},
        {**base, "estimator_or_model": "units", "metric": PREFIX + "n_coldstart",
         "value": float(is_coldstart.sum()), "notes": "units with a " + COLDSTART_NOTE},
    ]  # fmt: skip
    for name in COVARIATES:
        cov = window.covariates[name]
        rows.append({**base, "estimator_or_model": name, "metric": PREFIX + "rho|drop=none", "value": rho(cov, y),
                     "notes": "Pearson correlation of the covariate with the window outcome over all units"})  # fmt: skip
        for by, pos in tops.items():
            rows.append({**base, "estimator_or_model": name, "metric": PREFIX + f"rho|drop=top_{by}",
                         "value": rho_without(cov, y, pos), "n": y.size - 1,
                         "notes": f"the same correlation after removing the one unit with the largest {by} "
                         "(the first such unit when tied)"})  # fmt: skip
    for by, pos in tops.items():
        rows.append({**base, "estimator_or_model": by, "metric": PREFIX + "top_unit_is_coldstart",
                     "value": float(is_coldstart[pos]),
                     "notes": f"1 if the unit with the largest {by} has a " + COLDSTART_NOTE})  # fmt: skip
        rows.append({**base, "estimator_or_model": by, "metric": PREFIX + "top_unit_zero_outcome",
                     "value": float(y[pos] == 0),
                     "notes": f"1 if the unit with the largest {by} has no purchase in the window"})  # fmt: skip
    return rows


def main() -> None:
    convert()
    panel = load_panel()
    n_customers = panel.revenue.shape[0]
    rows: list[dict[str, object]] = []
    for start in usable_windows(panel):
        t0 = time.perf_counter()
        forecasts = load_forecasts(start, n_customers)
        missing = [name for name in FORECAST_NAMES if name not in forecasts]
        if missing:
            raise FileNotFoundError(
                f"cached forecasts {missing} for the window starting {start} are missing; "
                "run scripts/p5_panel_b_forecasts.py first"
            )
        window = build_window(panel, start, forecasts)
        is_coldstart = coldstart_units(panel.revenue, window.index, window.units)
        base = {"phase": "P5", "dataset": DATASET, "subset": SUBSET, "n": window.outcome.size,
                "window": window.label}  # fmt: skip
        new_rows = coldstart_rows(window, is_coldstart, base)
        rows += new_rows
        by_metric = {(r["estimator_or_model"], r["metric"]): r["value"] for r in new_rows}
        print(
            start, f"n={window.outcome.size}", f"coldstart={int(is_coldstart.sum())}",
            "rho_ets all/without top " + "/".join(
                f"{by_metric[('forecast_ets', PREFIX + m)]:.3f}" for m in ("rho|drop=none", "rho|drop=top_forecast_ets")
            ),
            "top_ets coldstart/zero "
            f"{int(by_metric[('forecast_ets', PREFIX + 'top_unit_is_coldstart')])}"
            f"/{int(by_metric[('forecast_ets', PREFIX + 'top_unit_zero_outcome')])}",
            f"{time.perf_counter() - t0:.1f}s", flush=True,
        )  # fmt: skip
    record("p5_bridge_panel_b_coldstart", rows)


if __name__ == "__main__":
    main()
