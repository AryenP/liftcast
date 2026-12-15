"""Forecast covariates for the bridge experiment (phase P5).

For each 28-day experiment window, forecast every item-store series from an origin one day
before the window starts and save the forecast *total over the window* as a per-unit covariate.

``forecast_p2``       the M5 LightGBM forecaster (``LGBM_nonrec``), retrained at each origin
``forecast_chronos``  Chronos-Bolt, zero-shot (not trained or fine-tuned on M5 here; see METHOD.md
                      section 7 for what its developers say about M5 in its pretraining data)

Both see sales strictly before the window, so both are valid pre-treatment covariates whatever
their accuracy. The forecaster's configuration was fixed before the M5 backtests and run there
in one configuration. Its BT1-BT3 forecasts are reused for the last three bridge windows, whose
dates also served to choose the shipped M5 model; that cannot bias the experiment estimate (any
pre-period covariate leaves it unbiased), but the variance reduction on those windows should be
read with that in mind. The first three windows are untouched by any model selection.

Usage: ``uv run python scripts/p5_forecasts.py --model lgbm`` (or ``chronos``)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from liftcast.bridge.panel import WINDOW_STARTS
from liftcast.data.m5 import HORIZON, load_history
from liftcast.data.paths import DATA_ROOT

CACHE = DATA_ROOT / "cache" / "bridge"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=["lgbm", "chronos"])
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    panel = load_history()
    if args.model == "lgbm":
        from liftcast.fc.lgbm import lgbm_forecast
        from liftcast.fc.registry import LGBM_NONRECURSIVE

        name = "forecast_p2"

        from liftcast.fc.backtest import BACKTEST_WINDOWS
        from liftcast.fc.registry import forecast_path, load_forecast

        cached = {w.cutoff: w.name for w in BACKTEST_WINDOWS if forecast_path("LGBM_nonrec", w.name).exists()}

        def forecast(history):
            # A bridge window that starts where a backtest window starts needs the identical
            # forecast (same origin, same configuration), so reuse it instead of refitting.
            if history.cutoff in cached:
                return load_forecast("LGBM_nonrec", cached[history.cutoff])
            return lgbm_forecast(history, HORIZON, LGBM_NONRECURSIVE)
    else:
        from liftcast.fc.chronos_model import chronos_forecast

        name = "forecast_chronos"

        def forecast(history):
            return chronos_forecast(history, HORIZON)

    for start in WINDOW_STARTS:
        path = CACHE / f"{name}_{start}.npy"
        if path.exists():
            continue
        t0 = time.perf_counter()
        history = panel.truncate(start - 1)
        assert history.cutoff == start - 1, "the forecast origin must be the day before the window"
        np.save(path, forecast(history).sum(axis=1))
        print(f"{name} window d_{start}: {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
