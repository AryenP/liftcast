"""Forecast-level diagnostics for M5 from cached forecasts: volume bias and the recursive gap.

Two questions the WRMSSE table cannot answer:

1. Does a model forecast the right *amount*? For each backtest window, the total forecast over
   all item-stores and days divided by the total actual sales (the actuals of BT1-BT4 are history).
2. Where does a model part company with the non-recursive LightGBM? The ratio of their total
   forecasts on day 1 (before a recursive model has fed back any forecast of its own) and on
   days 2-28. This uses forecasts only, so it is also computed for the evaluation window
   without reading its sales.

Both are computed for every registered model whose cached forecasts exist (the models of the
original tables first, every other model after them in name order), so a model backtested later,
such as the recursive feedback variants in ``liftcast/fc/models/lgbm_variants.py``, gets its rows
without an edit here.

A third view, backtests only, splits the item-stores by how many of the 28 days before the
cutoff had a sale (0, 1-7, 8-20, 21-28; the class is in ``subset``) and repeats the two ratios
over days 2-28 within each class. The recursive gap was attributed to intermittent items; this
shows where it sits.

Writes ``results/rows/p2_m5_diagnostics.csv``. Run after the backtests and final evaluations.
"""

from __future__ import annotations

from liftcast.data import m5
from liftcast.fc.backtest import BACKTEST_WINDOWS, EVAL_WINDOW
from liftcast.fc.registry import MODELS as REGISTRY
from liftcast.fc.registry import forecast_path, load_forecast
from liftcast.report.record import record

MODELS = ["Naive", "SeasonalNaive", "ES_bu", "Chronos_bolt_small_median", "Chronos_bolt_small", "LGBM_nonrec",
          "LGBM_rec", "LGBM_blend"]  # fmt: skip
REFERENCE = "LGBM_nonrec"
CLASSES = ((0, 0, "0"), (1, 7, "1-7"), (8, 20, "8-20"), (21, 28, "21-28"))  # non-zero days in the last 28


def models_with_forecasts() -> list[str]:
    """Registered models with a cached forecast for at least one window: ``MODELS`` first, then the rest."""
    ordered = [*MODELS, *sorted(set(REGISTRY) - set(MODELS))]
    windows = (*BACKTEST_WINDOWS, EVAL_WINDOW)
    return [m for m in ordered if any(forecast_path(m, w.name).exists() for w in windows)]


def gap_metric(model: str) -> str:
    """Metric prefix of ``model``'s day-1 and days-2-28 ratios against the non-recursive model.

    ``scripts/m5_report.py`` builds ``m5_recursive_gap.md`` from every row whose metric starts
    with ``rec_over_nonrec`` and pivots those rows by window alone, so that prefix is kept for
    LGBM_rec only; every other model's ratios are ``over_nonrec_*`` with the model named in
    ``estimator_or_model``.
    """
    return "rec_over_nonrec" if model == "LGBM_rec" else "over_nonrec"


def class_rows(panel: m5.Panel, models: list[str], base: dict[str, object]) -> list[dict[str, object]]:
    """Days-2-28 ratios within each intermittency class, backtest windows only.

    Per class and window: the class's share of actual sales (``estimator_or_model`` = ``actual``),
    each model's total forecast over its actual sales and over the non-recursive model's total.
    ``n`` is the number of item-stores in the class.
    """
    rows: list[dict[str, object]] = []
    for window in BACKTEST_WINDOWS:
        present = [m for m in models if forecast_path(m, window.name).exists()]
        if REFERENCE not in present:
            continue
        nonzero_days = (panel.sales[:, window.cutoff - 28 : window.cutoff] > 0).sum(axis=1)
        actual = panel.sales[:, window.cutoff + 1 : window.end]  # days 2-28 of the window
        forecasts = {m: load_forecast(m, window.name)[:, 1:] for m in present}
        for lo, hi, label in CLASSES:
            sel = (nonzero_days >= lo) & (nonzero_days <= hi)
            common = {
                **base,
                "n": int(sel.sum()),
                "subset": f"nonzero_days_last28={label}",
                "window": window.name,
            }
            act, nonrec = float(actual[sel].sum()), float(forecasts[REFERENCE][sel].sum())
            rows.append({**common, "estimator_or_model": "actual", "metric": "class_share_of_actual_days2_28",
                         "value": act / float(actual.sum()),
                         "notes": "share of the window's actual sales on days 2-28 in this class"})  # fmt: skip
            for model in present:
                total = float(forecasts[model][sel].sum())
                rows.append({**common, "estimator_or_model": model, "metric": "class_volume_ratio_days2_28",
                             "value": total / act,
                             "notes": "total forecast / total actual sales on days 2-28, item-stores with this many "
                                      "non-zero days in the 28 days before the cutoff"})  # fmt: skip
                if model != REFERENCE:
                    rows.append({**common, "estimator_or_model": f"{model} / {REFERENCE}",
                                 "metric": "class_over_nonrec_days2_28", "value": total / nonrec,
                                 "notes": "ratio of total forecasts on days 2-28 within the class"})  # fmt: skip
    return rows


def main() -> None:
    panel = m5.load_history()
    base = {"phase": "P2", "dataset": "m5", "n": len(panel.static)}
    models = models_with_forecasts()
    rows: list[dict[str, object]] = []
    for window in BACKTEST_WINDOWS:
        actual = float(panel.sales[:, window.cutoff : window.end].sum())
        for model in models:
            if not forecast_path(model, window.name).exists():
                continue
            ratio = float(load_forecast(model, window.name).sum()) / actual
            rows.append({**base, "estimator_or_model": model, "metric": "volume_ratio", "value": ratio,
                         "window": window.name, "notes": "total forecast / total actual sales in the window"})  # fmt: skip
    for window in (*BACKTEST_WINDOWS, EVAL_WINDOW):
        if not forecast_path(REFERENCE, window.name).exists():
            continue
        nonrec = load_forecast(REFERENCE, window.name).sum(axis=0)
        for model in models:
            if model == REFERENCE or not forecast_path(model, window.name).exists():
                continue
            total = load_forecast(model, window.name).sum(axis=0)
            for suffix, days in (("day1", slice(0, 1)), ("days2_28", slice(1, None))):
                rows.append({**base, "estimator_or_model": f"{model} / {REFERENCE}",
                             "metric": f"{gap_metric(model)}_{suffix}",
                             "value": float(total[days].sum() / nonrec[days].sum()), "window": window.name,
                             "notes": "ratio of total forecasts; forecasts only, no actual sales read"})  # fmt: skip
    rows += class_rows(panel, models, base)
    record("p2_m5_diagnostics", rows)
    for row in rows:
        print(row["estimator_or_model"], row["window"], row["metric"], f"{row['value']:.3f}")


if __name__ == "__main__":
    main()
