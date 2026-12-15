"""Score ONE registered model on the M5 evaluation window (d_1942-1969).

Usage: ``uv run python scripts/m5_final.py --model LGBM_nonrec``

The model is retrained on the full history d_1..d_1941, its forecasts are scored against the
held-out truth, and a line (timestamp, model, config hash, WRMSSE, git commit) is appended to
``results/m5_final_log.csv`` on EVERY invocation, so repeated looks at the evaluation window
are visible. This is the only place the evaluation truth of our models is read. Run it once
per final configuration, after all choices have been made on the backtests.

If the model's backtest forecasts are cached, the same invocation also calibrates
split-conformal intervals on BT1-BT4 and records their measured coverage on the evaluation
window, so interval coverage needs no second look at the truth.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import time
from pathlib import Path

import numpy as np

from liftcast.data import m5
from liftcast.data.paths import RESULTS
from liftcast.fc.backtest import BACKTEST_WINDOWS, EVAL_WINDOW, score_forecast
from liftcast.fc.intervals import fit_intervals, measured_coverage
from liftcast.fc.registry import MODELS, blend, forecast_path, load_forecast, save_forecast
from liftcast.fc.wrmsse import build_hierarchy
from liftcast.report.record import git_commit, peak_rss_mb, record

LOG = RESULTS / "m5_final_log.csv"
LOG_COLUMNS = ["timestamp", "model", "config_hash", "wrmsse", "commit"]


def append_log(path: Path, model: str, config_hash: str, wrmsse: float) -> int:
    """Append one line to the final-evaluation log and return how often ``model`` now appears."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(LOG_COLUMNS)
        now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        writer.writerow([now, model, config_hash, f"{wrmsse:.6f}", git_commit()])
    with path.open() as handle:
        return sum(row["model"] == model for row in csv.DictReader(handle))


def main() -> None:
    """Retrain ``--model`` on the full history, score the evaluation window once, log it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    args = parser.parse_args()
    spec = MODELS[args.model]

    panel = m5.load_history()
    if panel.cutoff != EVAL_WINDOW.cutoff:
        raise RuntimeError(f"history must end at d_{EVAL_WINDOW.cutoff}")
    t0 = time.perf_counter()
    if spec.components:
        forecast = blend(spec.components, EVAL_WINDOW.name)
    else:
        forecast = np.asarray(spec.fn(panel, EVAL_WINDOW.horizon), dtype=np.float64)
    wall = time.perf_counter() - t0
    save_forecast(spec.name, EVAL_WINDOW.name, forecast)

    truth = m5.load_eval_truth(panel.static)
    score = score_forecast(panel, truth, forecast, build_hierarchy(panel.static))
    runs = append_log(LOG, spec.name, spec.config_hash, score.total)

    base = {"phase": "P2", "dataset": "m5", "n": len(panel.static),
            "estimator_or_model": spec.name, "window": "eval", "wall_s": wall,
            "peak_rss_mb": peak_rss_mb(),
            "notes": f"config={spec.config_hash}; final-log invocation {runs} of this model"}  # fmt: skip
    rows = [{**base, "metric": "wrmsse", "value": score.total}]
    rows += [{**base, "metric": f"wrmsse_level_{k + 1}", "value": v} for k, v in enumerate(score.per_level)]
    if all(forecast_path(spec.name, w.name).exists() for w in BACKTEST_WINDOWS):
        # Conformal intervals calibrated on the four backtests, coverage measured on eval.
        calib_f = np.hstack([load_forecast(spec.name, w.name) for w in BACKTEST_WINDOWS])
        calib_y = np.hstack([panel.sales[:, w.cutoff : w.end] for w in BACKTEST_WINDOWS])
        measured = measured_coverage(fit_intervals(calib_f, calib_y), forecast, truth)
        for level, (cover, width) in measured.items():
            pct = round(level * 100)
            note = {**base, "notes": "split-conformal, calibrated on BT1-4; bottom level"}
            rows.append({**note, "metric": f"coverage_{pct}", "value": cover})
            rows.append({**note, "metric": f"interval_width_{pct}", "value": width})
            print(f"  {pct}% interval: measured coverage {cover:.4f}, mean width {width:.3f}")
    record(f"p2_m5_final_{spec.name}", rows)
    print(f"{spec.name} eval WRMSSE {score.total:.5f} ({wall:.1f}s); log invocation {runs}")


if __name__ == "__main__":
    main()
