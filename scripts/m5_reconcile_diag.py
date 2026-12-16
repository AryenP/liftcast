"""Score the cached AutoETS aggregate forecasts at their own levels on BT1-BT4.

Usage: ``uv run python scripts/m5_reconcile_diag.py``

The reconciled models (``liftcast/fc/models/reconciled.py``) combine a base model's bottom
forecasts with AutoETS forecasts of the 12,350 aggregate series. This script measures how good
those aggregate forecasts are on their own: the weighted RMSSE of each level 1-11 with the WRMSSE
weights and scales of the window, which is what bottom-up aggregates of a base model are scored
with in ``results/rows/p2_m5_<base>.csv``. Rows go into ``results/rows/p2_m5_reconcile_diag.csv``
under the estimator ``upper_AutoETS``, next to the per-window diagnostics the reconciled models
write; the other rows of that file are kept. Only days at or before ``d_1941`` are read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from liftcast.data import m5
from liftcast.data.paths import RESULTS
from liftcast.fc.backtest import BACKTEST_WINDOWS
from liftcast.fc.models.reconciled import DIAG_NAME, UPPER_CONFIG, UPPER_MODEL
from liftcast.fc.spec import forecast_path, load_forecast
from liftcast.fc.wrmsse import WrmsseScorer, build_hierarchy, dollar_sales
from liftcast.report.record import record

ESTIMATOR = "upper_AutoETS"


def main() -> None:
    """Write the ``upper_AutoETS`` rows of the reconciliation diagnostics file."""
    panel = m5.load_history()
    hierarchy = build_hierarchy(panel.static)
    n = len(panel.static)
    bottom_block = hierarchy.agg[-n:]
    rows = []
    for w in BACKTEST_WINDOWS:
        if not forecast_path(UPPER_MODEL, w.name).exists():
            raise FileNotFoundError(
                f"no cached aggregate forecasts for {w.name}; run a reconciled backtest first"
            )
        train = panel.truncate(w.cutoff)
        scorer = WrmsseScorer(train.sales, dollar_sales(train.sales, train.prices), hierarchy)
        actual = panel.sales[:, w.cutoff : w.end].astype(np.float64)
        upper = load_forecast(UPPER_MODEL, w.name)
        # the bottom rows only feed level 12, which is not reported here
        forecast_all = np.vstack([upper, bottom_block @ actual])
        per_level = scorer.score_all_levels(hierarchy.agg @ actual, forecast_all).per_level
        base = {
            "phase": "P2",
            "dataset": "m5",
            "n": n,
            "estimator_or_model": ESTIMATOR,
            "window": w.name,
            "backend": f"statsforecast {UPPER_CONFIG['model']} {UPPER_CONFIG['ets_search']}, {UPPER_CONFIG['history_days']} days",
            "notes": "AutoETS forecasts of the aggregate series scored at their own level with the WRMSSE weights and scales",
        }
        rows.extend(
            {**base, "metric": f"wrmsse_level_{k + 1}", "value": float(v)}
            for k, v in enumerate(per_level[:11])
        )
        rows.append({**base, "metric": "wrmsse_levels_1-11_mean", "value": float(per_level[:11].mean())})
        print(
            f"{ESTIMATOR} {w.name}: levels 1-11 " + " ".join(f"{v:.3f}" for v in per_level[:11]), flush=True
        )
    path = RESULTS / "rows" / f"{DIAG_NAME}.csv"
    kept: list[dict] = []
    if path.exists():
        existing = pd.read_csv(path)
        kept = existing.loc[existing["estimator_or_model"] != ESTIMATOR].to_dict("records")
    record(DIAG_NAME, [*kept, *rows])


if __name__ == "__main__":
    main()
