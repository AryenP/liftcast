"""Forecast covariates for Panel B of the bridge experiment (phase P5, Online Retail II customers).

For each 8-week experiment window, forecast every customer's weekly revenue from the week before
the window starts and save the forecast *total over the window* as a per-customer covariate,
one value per customer in the panel (``scripts/p5_panel_b.py`` subsets it to the window's units).

``forecast_ets``      statsforecast AutoETS without trend or seasonality (error type chosen by AICc),
                      fitted per customer on the prior 52 weeks (fewer in the early windows)
``forecast_chronos``  Chronos-Bolt small, zero-shot, mean of its nine deciles summed over 8 weeks

Both see revenue strictly before the window, so both are valid pre-treatment covariates whatever
their accuracy. Run the two models in separate processes (torch and the numba-based
statsforecast each keep their own runtime):

    uv run python scripts/p5_panel_b_forecasts.py --model ets
    uv run python scripts/p5_panel_b_forecasts.py --model chronos
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from liftcast.bridge.retail_panel import (
    CACHE,
    chronos_window_forecast,
    ets_window_forecast,
    usable_windows,
    week_index,
)
from liftcast.data.retail import convert, load_panel

MODELS = {
    "ets": ("forecast_ets", ets_window_forecast),
    "chronos": ("forecast_chronos", chronos_window_forecast),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--force", action="store_true", help="recompute cached forecasts")
    args = parser.parse_args()
    convert()
    panel = load_panel()
    CACHE.mkdir(parents=True, exist_ok=True)
    name, forecast = MODELS[args.model]
    for start in usable_windows(panel):
        path = CACHE / f"{name}_{start.isoformat()}.npy"
        if path.exists() and not args.force:
            continue
        t0 = time.perf_counter()
        index = week_index(panel, start)
        values = forecast(panel.revenue, index)
        if values.shape != (panel.revenue.shape[0],):
            raise ValueError(f"forecast has shape {values.shape}, expected one value per customer")
        np.save(path, values)
        nonzero = int((values > 0).sum())
        print(f"{name} window {start}: {time.perf_counter() - t0:.0f}s, {nonzero} customers with a positive forecast",
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
