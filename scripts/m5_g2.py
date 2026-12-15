"""Gate G2: our WRMSSE must reproduce the published score of the M5 winning submission.

The winning submission (YJ_STU, published WRMSSE 0.520) is downloaded through
``M5Evaluation.load_benchmark`` and scored twice on the evaluation window: by the reference
implementation ``M5Evaluation.evaluate`` and by ``liftcast.fc.wrmsse``. Both must give
0.520 +/- 0.001. As a second check of the "any window" claim, a seasonal-naive forecast of the
official validation window (d_1914-1941, our BT4) is scored by both implementations.

The winner's forecasts are published data, not a model of ours, so scoring them on the
evaluation window is not a model selection step and is not logged in ``m5_final_log.csv``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from datasetsforecast.m5 import M5Evaluation

from liftcast.data import m5
from liftcast.data.paths import RAW, RESULTS
from liftcast.fc.baselines import seasonal_naive
from liftcast.fc.wrmsse import WrmsseScorer, build_hierarchy, dollar_sales
from liftcast.report.record import peak_rss_mb, record

PUBLISHED, TOLERANCE = 0.520, 0.001
M5_DIR = str(RAW / "m5")


def _reference_frame(static: pd.DataFrame, forecast: np.ndarray) -> pd.DataFrame:
    """Wide frame in the layout ``M5Evaluation.evaluate`` expects."""
    cols = [f"F{h + 1}" for h in range(forecast.shape[1])]
    frame = pd.DataFrame(forecast, columns=cols)
    frame.insert(0, "unique_id", static["item_id"] + "_" + static["store_id"])
    return pd.concat([frame, static], axis=1)


def main() -> None:
    """Run both checks, write ``results/rows/p2_g2.csv`` and ``results/tables/m5_g2.md``."""
    t0 = time.perf_counter()
    panel = m5.load_history()
    hierarchy = build_hierarchy(panel.static)

    # Check 1: the winning submission on the evaluation window.
    bench = M5Evaluation.load_benchmark(M5_DIR)
    ref_eval = M5Evaluation.evaluate(M5_DIR, bench)["wrmsse"]
    keyed = bench.set_index(["item_id", "store_id"])
    order = pd.MultiIndex.from_frame(panel.static[["item_id", "store_id"]])
    winner = keyed.loc[order, [f"F{h}" for h in range(1, 29)]].to_numpy(dtype=np.float64)
    scorer = WrmsseScorer(panel.sales, dollar_sales(panel.sales, panel.prices), hierarchy)
    ours_eval = scorer.score(m5.load_eval_truth(panel.static), winner)
    diff_eval = np.abs(ours_eval.per_level - ref_eval.iloc[1:].to_numpy())

    # Check 2: seasonal naive on the official validation window (BT4, d_1914-1941).
    train = panel.truncate(1913)
    snaive = seasonal_naive(train, m5.HORIZON)
    ref_val = M5Evaluation.evaluate(M5_DIR, _reference_frame(panel.static, snaive), True)["wrmsse"]
    scorer_val = WrmsseScorer(train.sales, dollar_sales(train.sales, panel.prices), hierarchy)
    ours_val = scorer_val.score(panel.sales[:, 1913:1941], snaive)
    diff_val = np.abs(ours_val.per_level - ref_val.iloc[1:].to_numpy())

    ref_total = float(ref_eval.iloc[0])
    passed = abs(ours_eval.total - PUBLISHED) <= TOLERANCE and abs(ref_total - PUBLISHED) <= TOLERANCE
    wall, rss = time.perf_counter() - t0, peak_rss_mb()
    base = {"phase": "P2", "dataset": "m5", "n": len(panel.static), "wall_s": wall,
            "peak_rss_mb": rss}  # fmt: skip
    rows = [
        {**base, "estimator_or_model": "M5 winner (YJ_STU), ours", "metric": "wrmsse",
         "value": ours_eval.total, "window": "eval", "notes": "gate G2; published 0.520"},
        {**base, "estimator_or_model": "M5 winner (YJ_STU), M5Evaluation", "metric": "wrmsse",
         "value": ref_total, "window": "eval", "notes": "gate G2; published 0.520"},
        {**base, "estimator_or_model": "M5 winner (YJ_STU), ours - M5Evaluation",
         "metric": "wrmsse_max_abs_level_diff", "value": float(diff_eval.max()), "window": "eval",
         "notes": f"gate G2 {'PASS' if passed else 'FAIL'}"},
        {**base, "estimator_or_model": "SeasonalNaive, ours", "metric": "wrmsse",
         "value": ours_val.total, "window": "BT4", "notes": "parity check on validation window"},
        {**base, "estimator_or_model": "SeasonalNaive, M5Evaluation", "metric": "wrmsse",
         "value": float(ref_val.iloc[0]), "window": "BT4",
         "notes": "parity check on validation window"},
        {**base, "estimator_or_model": "SeasonalNaive, ours - M5Evaluation",
         "metric": "wrmsse_max_abs_level_diff", "value": float(diff_val.max()), "window": "BT4",
         "notes": "parity check on validation window"},
    ]  # fmt: skip
    rows += [
        {**base, "estimator_or_model": "M5 winner (YJ_STU), ours",
         "metric": f"wrmsse_level_{k + 1}", "value": v, "window": "eval",
         "notes": "gate G2; published forecasts"}
        for k, v in enumerate(ours_eval.per_level)
    ]  # fmt: skip
    record("p2_g2", rows)

    lines = [
        "**Gate G2: WRMSSE parity with the published M5 result.**",
        "",
        f"Result: **{'PASS' if passed else 'FAIL'}** (both scores must be {PUBLISHED:.3f} +/- {TOLERANCE}).",
        "",
        "| Forecast | Window | liftcast.fc.wrmsse | M5Evaluation.evaluate | max abs level diff |",
        "|---|---|---|---|---|",
        f"| M5 winner (YJ_STU) | eval d_1942-1969 | {ours_eval.total:.6f} | {ref_total:.6f} "
        f"| {diff_eval.max():.2e} |",
        f"| SeasonalNaive(7) | BT4 d_1914-1941 | {ours_val.total:.6f} "
        f"| {float(ref_val.iloc[0]):.6f} | {diff_val.max():.2e} |",
        "",
        "Per-level WRMSSE of the winning submission (evaluation window):",
        "",
        "| Level | liftcast | M5Evaluation |",
        "|---|---|---|",
    ]
    for k in range(hierarchy.n_levels):
        lines.append(f"| {k + 1} | {ours_eval.per_level[k]:.6f} | {ref_eval.iloc[k + 1]:.6f} |")
    out = RESULTS / "tables" / "m5_g2.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
