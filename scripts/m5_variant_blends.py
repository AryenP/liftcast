"""Score an equal average of each recursive LightGBM model with LGBM_nonrec from cached forecasts.

The recursive variants in ``liftcast/fc/models/lgbm_variants.py`` ask why LGBM_rec forecasts more
than LGBM_nonrec from day 2 on. This script asks what each would be worth in the blend that the
registry scores as ``LGBM_blend`` (LGBM_rec averaged with LGBM_nonrec): for every registered
LightGBM model with the recursive strategy whose BT1-BT4 forecasts are cached, the equal average
with LGBM_nonrec is scored with the backtests' WRMSSE. The same blends are registered as models
(``LGBM_blend_<variant>`` in ``lgbm_variants.py``) and scored by the backtest script; this script
is the quick cross-check from cached forecasts, and nothing here reads the evaluation window.

Usage: ``uv run python scripts/m5_variant_blends.py``

Writes ``results/rows/p2_m5_variant_blends.csv``.
"""

from __future__ import annotations

import time

import numpy as np

from liftcast.data import m5
from liftcast.fc.backtest import BACKTEST_WINDOWS, score_forecast
from liftcast.fc.registry import MODELS, blend, forecast_path
from liftcast.fc.wrmsse import build_hierarchy
from liftcast.report.record import peak_rss_mb, record

REFERENCE = "LGBM_nonrec"


def recursive_lgbm_models() -> list[str]:
    """Registered LightGBM models with the recursive strategy, LGBM_rec first, then by name."""
    names = [
        name
        for name, spec in MODELS.items()
        if spec.config.get("family") == "lightgbm" and spec.config.get("strategy") == "recursive"
    ]
    return sorted(names, key=lambda name: (name != "LGBM_rec", name))


def main() -> None:
    panel = m5.load_history()
    hierarchy = build_hierarchy(panel.static)
    base = {"phase": "P2", "dataset": "m5", "n": len(panel.static)}
    rows: list[dict[str, object]] = []
    for model in recursive_lgbm_models():
        members = (model, REFERENCE)
        if not all(forecast_path(m, w.name).exists() for m in members for w in BACKTEST_WINDOWS):
            print(f"{model}: cached backtest forecasts missing, skipped")
            continue
        name = f"blend({model},{REFERENCE})"
        notes = "equal average of cached forecasts, cross-check of the registered blend; " + " ".join(
            f"{m}={MODELS[m].config_hash}" for m in members
        )
        totals, walls = [], []
        for window in BACKTEST_WINDOWS:
            t0 = time.perf_counter()
            forecast = blend(members, window.name)
            actual = panel.sales[:, window.cutoff : window.end]
            score = score_forecast(panel.truncate(window.cutoff), actual, forecast, hierarchy)
            walls.append(time.perf_counter() - t0)
            totals.append(score.total)
            row = {**base, "estimator_or_model": name, "window": window.name, "wall_s": walls[-1],
                   "notes": notes}  # fmt: skip
            rows.append({**row, "metric": "wrmsse", "value": score.total})
            rows.extend(
                {**row, "metric": f"wrmsse_level_{k + 1}", "value": v} for k, v in enumerate(score.per_level)
            )
            print(f"{name} {window.name}: {score.total:.5f}", flush=True)
        rows.append({**base, "estimator_or_model": name, "window": "mean_BT1-4", "metric": "wrmsse",
                     "value": float(np.mean(totals)), "wall_s": float(np.sum(walls)), "notes": notes})  # fmt: skip
        print(f"{name} mean BT1-4: {np.mean(totals):.5f}")
    for row in rows:
        row["peak_rss_mb"] = peak_rss_mb()
    record("p2_m5_variant_blends", rows)


if __name__ == "__main__":
    main()
