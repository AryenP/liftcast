"""Measured coverage of split-conformal intervals on BT4 for one backtested model.

Usage: ``uv run python scripts/m5_intervals.py --model LGBM_nonrec``

Intervals are calibrated on the cached BT1-BT3 forecasts (residual quantiles per forecast bin)
and their 50/80/95% coverage is measured on BT4. The evaluation-window coverage is measured
inside ``scripts/m5_final.py`` (calibrated on BT1-BT4) and is not touched here.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from liftcast.data import m5
from liftcast.fc.backtest import BACKTEST_WINDOWS
from liftcast.fc.intervals import fit_intervals, measured_coverage
from liftcast.fc.registry import MODELS, load_forecast
from liftcast.report.record import peak_rss_mb, record


def main() -> None:
    """Calibrate on BT1-BT3, measure on BT4, write ``results/rows/p2_m5_intervals_<model>.csv``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    name = parser.parse_args().model

    t0 = time.perf_counter()
    panel = m5.load_history()
    *calib, test = BACKTEST_WINDOWS
    calib_f = np.hstack([load_forecast(name, w.name) for w in calib])
    calib_y = np.hstack([panel.sales[:, w.cutoff : w.end] for w in calib])
    model = fit_intervals(calib_f, calib_y)
    measured = measured_coverage(
        model, load_forecast(name, test.name), panel.sales[:, test.cutoff : test.end]
    )
    base = {"phase": "P2", "dataset": "m5", "n": len(panel.static), "estimator_or_model": name,
            "window": test.name, "wall_s": time.perf_counter() - t0,
            "peak_rss_mb": peak_rss_mb(),
            "notes": "split-conformal, calibrated on BT1-3; bottom level"}  # fmt: skip
    rows = []
    for level, (cover, width) in measured.items():
        pct = round(level * 100)
        rows.append({**base, "metric": f"coverage_{pct}", "value": cover})
        rows.append({**base, "metric": f"interval_width_{pct}", "value": width})
        print(f"{name} BT4 {pct}% interval: measured coverage {cover:.4f}, mean width {width:.3f}")
    record(f"p2_m5_intervals_{name}", rows)


if __name__ == "__main__":
    main()
