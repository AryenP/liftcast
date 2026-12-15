"""Panel A: M5 item-store units with pre-window covariates and a window outcome.

An "experiment" on this panel treats each of the 30,490 item-store series as a unit, runs for a
28-day window, and measures total units sold in the window. Every covariate is computed from
days strictly before the window start, which is what makes it a valid control variate: it
cannot depend on which arm a unit is later assigned to.

All six windows end before day ``d_1914``, so the M5 validation and evaluation windows are never
read here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from liftcast.data.m5 import Panel

Array = NDArray[np.float64]
WINDOW_LENGTH = 28
WINDOW_STARTS = (1746, 1774, 1802, 1830, 1858, 1886)  # last window covers d_1886..d_1913
LAST_ALLOWED_DAY = 1913
TRAIN_ORIGINS = 8  # earlier 28-day windows used to train the direct window-total model


@dataclass(frozen=True)
class WindowData:
    """Outcome, covariates and strata for one experiment window."""

    start: int
    outcome: Array
    covariates: dict[str, Array]
    strata: NDArray[np.int64]


def _mean_last(sales: NDArray[np.integer], origin: int, days: int) -> Array:
    """Mean daily sales over the ``days`` days ending the day before ``origin`` (1-based day)."""
    return sales[:, origin - 1 - days : origin - 1].mean(axis=1, dtype=np.float64)


def window_total(sales: NDArray[np.integer], start: int) -> Array:
    """Units sold per series in the 28 days beginning at day ``start``."""
    if start + WINDOW_LENGTH - 1 > LAST_ALLOWED_DAY:
        raise ValueError(f"window starting d_{start} would read past d_{LAST_ALLOWED_DAY}")
    return sales[:, start - 1 : start - 1 + WINDOW_LENGTH].sum(axis=1, dtype=np.float64)


def origin_features(panel: Panel, origin: int) -> pd.DataFrame:
    """Features known the day before ``origin``; nothing at or after ``origin`` is read."""
    sales = panel.sales
    feats = {f"mean_{d}": _mean_last(sales, origin, d) for d in (7, 14, 28, 56, 91, 182, 364)}
    last_year = sales[:, origin - 1 - 364 : origin - 1 - 364 + WINDOW_LENGTH]
    feats["same_window_last_year"] = last_year.sum(axis=1, dtype=np.float64)
    recent = sales[:, origin - 1 - 28 : origin - 1]
    feats["zero_share_28"] = (recent == 0).mean(axis=1)
    feats["std_28"] = recent.std(axis=1, dtype=np.float64)
    sold = sales[:, : origin - 1] > 0
    first = np.where(sold.any(axis=1), sold.argmax(axis=1), origin - 1)
    feats["days_since_first_sale"] = (origin - 1 - first).astype(np.float64)
    price = panel.prices[:, origin - 1 - 28 : origin - 1]
    listed = ~np.isnan(price)
    # NaN (not zero) for items with no listed price in the last 28 days; LightGBM handles NaN.
    feats["mean_price_28"] = np.where(
        listed.any(axis=1), np.nansum(price, axis=1) / np.maximum(listed.sum(axis=1), 1), np.nan
    )
    frame = pd.DataFrame(feats)
    for col in ("dept_id", "cat_id", "store_id", "state_id"):
        frame[col] = panel.static[col].astype("category").cat.codes.to_numpy()
    return frame


def direct_window_forecast(panel: Panel, start: int, seed: int = 0) -> Array:
    """Predict each unit's window total with a model trained only on earlier windows.

    Training rows come from the ``TRAIN_ORIGINS`` non-overlapping 28-day windows that end before
    ``start``: features as of each earlier origin, target = that earlier window's total. The
    latest training target therefore ends at day ``start - 1``.
    """
    origins = [start - WINDOW_LENGTH * j for j in range(1, TRAIN_ORIGINS + 1)]
    assert max(o + WINDOW_LENGTH - 1 for o in origins) < start, "training target overlaps the window"
    x_train = pd.concat([origin_features(panel, o) for o in origins], ignore_index=True)
    y_train = np.concatenate([panel.sales[:, o - 1 : o - 1 + WINDOW_LENGTH].sum(axis=1) for o in origins])
    import lightgbm as lgb  # lazy: keeps LightGBM out of processes that only need the window dates

    model = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.2, n_estimators=400, learning_rate=0.05,
        num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        verbose=-1, n_jobs=4, random_state=seed,
    )  # fmt: skip
    cats = ["dept_id", "cat_id", "store_id", "state_id"]
    model.fit(x_train, y_train, categorical_feature=cats)
    return np.asarray(model.predict(origin_features(panel, start)), dtype=np.float64)


def build_window(panel: Panel, start: int, extra: dict[str, Array] | None = None) -> WindowData:
    """Assemble outcome, baseline covariates and strata (store x department) for one window."""
    sales = panel.sales
    covariates = {
        "pre_mean_28": _mean_last(sales, start, 28),
        "pre_mean_7": _mean_last(sales, start, 7),
        "pre_mean_91": _mean_last(sales, start, 91),
        "direct_lgbm": direct_window_forecast(panel, start),
        "seasonal_naive": sales[:, start - 1 - 7 : start - 1].sum(axis=1, dtype=np.float64) * 4,
    }
    covariates.update(extra or {})
    strata = panel.static["store_id"].astype(str) + "|" + panel.static["dept_id"].astype(str)
    return WindowData(start, window_total(sales, start), covariates, pd.factorize(strata)[0].astype(np.int64))
