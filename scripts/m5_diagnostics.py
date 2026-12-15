"""Forecast-level diagnostics for M5 from cached forecasts: volume bias and the recursive gap.

Two questions the WRMSSE table cannot answer:

1. Does a model forecast the right *amount*? For each backtest window, the total forecast over
   all item-stores and days divided by the total actual sales (the actuals of BT1-BT4 are history).
2. Where does the recursive LightGBM part company with the non-recursive one? The ratio of their
   total forecasts on day 1 (before the recursive model has fed back any forecast of its own) and
   on days 2-28. This uses forecasts only, so it is also computed for the evaluation window
   without reading its sales.

Writes ``results/rows/p2_m5_diagnostics.csv``. Run after the backtests and final evaluations.
"""

from __future__ import annotations

from liftcast.data import m5
from liftcast.fc.backtest import BACKTEST_WINDOWS, EVAL_WINDOW
from liftcast.fc.registry import forecast_path, load_forecast
from liftcast.report.record import record

MODELS = ["Naive", "SeasonalNaive", "ES_bu", "Chronos_bolt_small_median", "Chronos_bolt_small", "LGBM_nonrec",
          "LGBM_rec", "LGBM_blend"]  # fmt: skip


def main() -> None:
    panel = m5.load_history()
    base = {"phase": "P2", "dataset": "m5", "n": len(panel.static)}
    rows: list[dict[str, object]] = []
    for window in BACKTEST_WINDOWS:
        actual = float(panel.sales[:, window.cutoff : window.end].sum())
        for model in MODELS:
            if not forecast_path(model, window.name).exists():
                continue
            ratio = float(load_forecast(model, window.name).sum()) / actual
            rows.append({**base, "estimator_or_model": model, "metric": "volume_ratio", "value": ratio,
                         "window": window.name, "notes": "total forecast / total actual sales in the window"})  # fmt: skip
    for window in (*BACKTEST_WINDOWS, EVAL_WINDOW):
        paths = [forecast_path(m, window.name) for m in ("LGBM_rec", "LGBM_nonrec")]
        if not all(p.exists() for p in paths):
            continue
        rec = load_forecast("LGBM_rec", window.name).sum(axis=0)
        nonrec = load_forecast("LGBM_nonrec", window.name).sum(axis=0)
        for metric, days in (
            ("rec_over_nonrec_day1", slice(0, 1)),
            ("rec_over_nonrec_days2_28", slice(1, None)),
        ):
            rows.append({**base, "estimator_or_model": "LGBM_rec / LGBM_nonrec", "metric": metric,
                         "value": float(rec[days].sum() / nonrec[days].sum()), "window": window.name,
                         "notes": "ratio of total forecasts; forecasts only, no actual sales read"})  # fmt: skip
    record("p2_m5_diagnostics", rows)
    for row in rows:
        print(row["estimator_or_model"], row["window"], row["metric"], f"{row['value']:.3f}")


if __name__ == "__main__":
    main()
