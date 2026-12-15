"""Backtest one registered model on BT1-BT4 and record WRMSSE, wall time and peak RSS.

Usage: ``uv run python scripts/m5_backtest.py --model ES_bu``

Writes ``results/rows/p2_m5_<model>.csv`` and caches the bottom-level forecasts of every window
under ``~/data/liftcast/forecasts``. The evaluation window is never touched here.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from liftcast.data import m5
from liftcast.fc.backtest import BACKTEST_WINDOWS, WindowResult, run_backtest, score_forecast
from liftcast.fc.registry import MODELS, ModelSpec, blend, save_forecast
from liftcast.fc.wrmsse import Hierarchy, build_hierarchy
from liftcast.report.record import peak_rss_mb, record


def _blend_results(spec: ModelSpec, panel: m5.Panel, hierarchy: Hierarchy) -> list[WindowResult]:
    results = []
    for window in BACKTEST_WINDOWS:
        t0 = time.perf_counter()
        forecast = blend(spec.components, window.name)
        train = panel.truncate(window.cutoff)
        actual = panel.sales[:, window.cutoff : window.end]
        score = score_forecast(train, actual, forecast, hierarchy)
        results.append(WindowResult(window, forecast, score, time.perf_counter() - t0))
    return results


def main() -> None:
    """Run the backtest for ``--model``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    args = parser.parse_args()
    spec = MODELS[args.model]

    panel = m5.load_history()
    hierarchy = build_hierarchy(panel.static)
    if spec.components:
        results = _blend_results(spec, panel, hierarchy)
    else:
        results = run_backtest(spec.fn, panel, BACKTEST_WINDOWS, hierarchy)

    rss = peak_rss_mb()
    base = {"phase": "P2", "dataset": "m5", "n": len(panel.static),
            "estimator_or_model": spec.name, "peak_rss_mb": rss,
            "notes": f"config={spec.config_hash}"}  # fmt: skip
    rows = []
    for res in results:
        save_forecast(spec.name, res.window.name, res.forecast)
        row = {**base, "window": res.window.name, "wall_s": res.wall_s}
        rows.append({**row, "metric": "wrmsse", "value": res.score.total})
        rows.extend(
            {**row, "metric": f"wrmsse_level_{k + 1}", "value": v} for k, v in enumerate(res.score.per_level)
        )
        print(f"{spec.name} {res.window.name}: {res.score.total:.5f} ({res.wall_s:.1f}s)",
              flush=True)  # fmt: skip
    mean = float(np.mean([r.score.total for r in results]))
    wall = float(np.sum([r.wall_s for r in results]))
    rows.append({**base, "window": "mean_BT1-4", "metric": "wrmsse", "value": mean,
                 "wall_s": wall})  # fmt: skip
    record(f"p2_m5_{spec.name}", rows)
    print(f"{spec.name} mean BT1-4: {mean:.5f}; wall {wall:.1f}s; peak RSS {rss:.0f} MiB")


if __name__ == "__main__":
    main()
