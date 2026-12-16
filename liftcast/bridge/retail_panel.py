"""Panel B: Online Retail II customers with pre-window covariates and an 8-week revenue outcome.

An "experiment" on this panel treats each customer who bought at least once in the 26 weeks
before the window as a unit, runs for 8 weeks, and measures the customer's revenue in the window
(zero for customers who did not buy). Every covariate is computed from weeks strictly before the
window start, so it cannot depend on the arm a unit is later assigned to.

Differences from Panel A (``liftcast.bridge.panel``): the unit set changes with the window, the
outcome is revenue in GBP rather than units sold, and two of the covariates exist only for some
windows (the same-weeks-last-year total needs 52 weeks of history; the CUPAC model needs at least
two earlier non-overlapping 8-week windows, each with its own 26 weeks of history). Forecast
covariates are saved for every customer in the panel and subset to the window's units here.

Heavy libraries (LightGBM, statsforecast, torch) are imported inside the functions that use
them; torch and LightGBM must not share a process on macOS.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from liftcast.bridge import simulate as sim
from liftcast.data.paths import DATA_ROOT
from liftcast.data.retail import CustomerPanel, first_purchase_week

Array = NDArray[np.float64]
WINDOW_WEEKS = 8
HISTORY_WEEKS = 26  # a unit is a customer with a purchase in these weeks before the window
YEAR_WEEKS = 52
MIN_TRAIN_WINDOWS = 2
NEW_CUSTOMER_WEEKS = 8  # "new" = first observed purchase within these weeks before the window
N_STRATA = 10  # spend deciles
WINDOW_STARTS = (
    dt.date(2010, 6, 7), dt.date(2010, 8, 2), dt.date(2010, 9, 27), dt.date(2010, 11, 22),
    dt.date(2011, 1, 17), dt.date(2011, 3, 14), dt.date(2011, 5, 9), dt.date(2011, 7, 4), dt.date(2011, 8, 29),
)  # fmt: skip
CACHE = DATA_ROOT / "cache" / "bridge_b"
FORECAST_NAMES = ("forecast_ets", "forecast_chronos")
SEGMENTS = ("low", "mid", "high", "new")
DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CHRONOS_MODEL_ID = "amazon/chronos-bolt-small"

# name -> (kind, covariates); the Panel B counterpart of liftcast.bridge.simulate.ESTIMATORS.
ESTIMATORS: dict[str, tuple[str, tuple[str, ...]]] = {
    "diff_in_means": ("dim", ()),
    "cuped_pre_mean_8w": ("cuped", ("pre_mean_8w",)),
    "cuped_multi_4_8_26w": ("cuped", ("pre_mean_4w", "pre_mean_8w", "pre_mean_26w")),
    "cuped_seasonal_naive_forecast": ("cuped", ("seasonal_naive",)),
    "cupac_direct_lgbm": ("cuped", ("direct_lgbm",)),
    "forecast_ets": ("cuped", ("forecast_ets",)),
    "forecast_ets_plus_pre_mean_lin": ("lin", ("forecast_ets", "pre_mean_8w")),
    "forecast_chronos_zero_shot": ("cuped", ("forecast_chronos",)),
}


@dataclass(frozen=True)
class RetailWindow:
    """Outcome, covariates, strata and segments for the units of one experiment window."""

    start: dt.date
    index: int  # column of the first window week in the panel
    units: NDArray[np.int64]  # panel rows that are units
    outcome: Array
    covariates: dict[str, Array]
    strata: NDArray[np.int64]  # spend decile (0-9) of the 26 weeks before the window
    spend_26w: Array
    segment: NDArray[np.int64]  # spend tercile: 0 low, 1 mid, 2 high
    is_new: NDArray[np.bool_]
    train_windows: int  # earlier windows the CUPAC model was trained on (0 = not built)

    @property
    def end(self) -> dt.date:
        """Last calendar day of the window."""
        return self.start + dt.timedelta(days=7 * WINDOW_WEEKS - 1)

    @property
    def label(self) -> str:
        return f"{self.start.isoformat()}/{self.end.isoformat()}"


def week_index(panel: CustomerPanel, day: dt.date) -> int:
    """Column of the week starting on ``day``; raises unless ``day`` is a Monday on the panel's grid."""
    offset = (np.datetime64(day) - panel.weeks[0]).astype(int)
    if offset < 0 or offset % 7 or offset // 7 >= panel.weeks.size:
        raise ValueError(
            f"{day} is not a week start inside the panel ({panel.weeks[0]} .. {panel.weeks[-1]})"
        )
    return int(offset // 7)


def window_fits(panel: CustomerPanel, start: dt.date) -> bool:
    """True when the 26-week history and the 8-week window both lie inside the panel."""
    try:
        index = week_index(panel, start)
    except ValueError:
        return False
    return index - HISTORY_WEEKS >= 0 and index + WINDOW_WEEKS <= panel.weeks.size


def usable_windows(panel: CustomerPanel) -> list[dt.date]:
    """The planned window starts that fit inside the panel."""
    return [start for start in WINDOW_STARTS if window_fits(panel, start)]


def _before(revenue: Array, index: int, weeks: int) -> Array:
    """The ``weeks`` columns ending the week before ``index``; raises rather than wrapping around."""
    if index - weeks < 0:
        raise ValueError(f"{weeks} weeks of history before week {index} are not available")
    return revenue[:, index - weeks : index]


def active_units(revenue: Array, index: int) -> NDArray[np.int64]:
    """Rows with a purchase in the ``HISTORY_WEEKS`` weeks before ``index``."""
    return np.flatnonzero((_before(revenue, index, HISTORY_WEEKS) > 0).any(axis=1))


def window_total(revenue: Array, index: int) -> Array:
    """Revenue per customer over the ``WINDOW_WEEKS`` weeks starting at column ``index``."""
    if index + WINDOW_WEEKS > revenue.shape[1]:
        raise ValueError(f"window starting at week {index} runs past the panel")
    return revenue[:, index : index + WINDOW_WEEKS].sum(axis=1)


def pre_mean(revenue: Array, index: int, weeks: int) -> Array:
    """Mean weekly revenue over the ``weeks`` weeks before ``index``."""
    return _before(revenue, index, weeks).mean(axis=1)


def seasonal_naive(revenue: Array, index: int) -> Array:
    """Revenue over the same 8 weeks one year (52 weeks) earlier."""
    return _before(revenue, index, YEAR_WEEKS)[:, :WINDOW_WEEKS].sum(axis=1)


def training_origins(index: int) -> list[int]:
    """Starts of the earlier non-overlapping 8-week windows whose own 26-week history exists."""
    origins = []
    origin = index - WINDOW_WEEKS
    while origin - HISTORY_WEEKS >= 0:
        origins.append(origin)
        origin -= WINDOW_WEEKS
    return origins


def origin_features(revenue: Array, origin: int, last_year: bool) -> pd.DataFrame:
    """Features known the week before ``origin`` for every customer; nothing at or after ``origin`` is read."""
    hist = _before(revenue, origin, HISTORY_WEEKS)
    feats = {f"mean_{w}": pre_mean(revenue, origin, w) for w in (1, 2, 4, 8, 13, 26)}
    bought = hist > 0
    feats["active_weeks_26"] = bought.sum(axis=1).astype(np.float64)
    feats["active_weeks_8"] = bought[:, -NEW_CUSTOMER_WEEKS:].sum(axis=1).astype(np.float64)
    last = np.where(bought.any(axis=1), HISTORY_WEEKS - 1 - np.argmax(bought[:, ::-1], axis=1), np.nan)
    feats["weeks_since_last_purchase"] = HISTORY_WEEKS - last
    first = first_purchase_week(revenue, origin)
    feats["weeks_since_first_purchase"] = origin - first
    feats["max_26"] = hist.max(axis=1)
    feats["std_26"] = hist.std(axis=1)
    feats["mean_per_active_week"] = np.where(
        bought.any(axis=1), hist.sum(axis=1) / np.maximum(bought.sum(axis=1), 1), 0.0
    )
    if last_year:
        feats["same_weeks_last_year"] = seasonal_naive(revenue, origin)
    return pd.DataFrame(feats)


def direct_window_forecast(revenue: Array, index: int, seed: int = 0) -> tuple[Array, int] | None:
    """Predict each customer's window revenue with a model trained only on earlier windows.

    Training rows are the units (customers active in the prior 26 weeks) of every earlier
    non-overlapping 8-week window that has its own 26-week history, with features as of that
    window's start and target = that window's revenue. The latest training target ends the week
    before ``index``. Returns ``None`` when fewer than ``MIN_TRAIN_WINDOWS`` such windows exist.
    """
    origins = training_origins(index)
    if len(origins) < MIN_TRAIN_WINDOWS:
        return None
    assert max(origins) + WINDOW_WEEKS <= index, "training target overlaps the window"
    last_year = min(origins) >= YEAR_WEEKS  # the feature is used only when every origin can compute it
    parts_x, parts_y = [], []
    for origin in origins:
        units = active_units(revenue, origin)
        parts_x.append(origin_features(revenue, origin, last_year).iloc[units])
        parts_y.append(window_total(revenue, origin)[units])
    x_train = pd.concat(parts_x, ignore_index=True)
    y_train = np.concatenate(parts_y)
    import lightgbm as lgb  # lazy: keeps LightGBM out of the torch process

    model = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.2, n_estimators=400, learning_rate=0.05,
        num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        verbose=-1, n_jobs=4, random_state=seed,
    )  # fmt: skip
    model.fit(x_train, y_train)
    pred = np.asarray(model.predict(origin_features(revenue, index, last_year)), dtype=np.float64)
    return pred, len(origins)


def rank_groups(values: Array, groups: int) -> NDArray[np.int64]:
    """Equal-sized groups ``0 .. groups - 1`` by rank (ties broken by position, so edges never collapse)."""
    rank = np.empty(values.size, dtype=np.int64)
    rank[np.argsort(values, kind="stable")] = np.arange(values.size)
    return rank * groups // values.size


def new_customers(revenue: Array, index: int, units: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Units whose first observed purchase is within the ``NEW_CUSTOMER_WEEKS`` weeks before the window."""
    first = first_purchase_week(revenue, index)[units]
    return first >= index - NEW_CUSTOMER_WEEKS


def load_forecasts(
    start: dt.date, n_customers: int, names: tuple[str, ...] = FORECAST_NAMES
) -> dict[str, Array]:
    """Forecast covariates cached by scripts/p5_panel_b_forecasts.py, one value per panel customer."""
    out = {}
    for name in names:
        path = CACHE / f"{name}_{start.isoformat()}.npy"
        if path.exists():
            arr = np.load(path)
            if arr.shape != (n_customers,):
                raise ValueError(f"{path} has shape {arr.shape}, expected ({n_customers},)")
            out[name] = arr
    return out


def build_window(panel: CustomerPanel, start: dt.date, extra: dict[str, Array] | None = None) -> RetailWindow:
    """Assemble outcome, covariates, spend-decile strata and segments for one window.

    ``extra`` holds full-panel covariate arrays (one value per customer, e.g. the cached
    forecasts); they are subset to the window's units here.
    """
    if not window_fits(panel, start):
        raise ValueError(f"window starting {start} does not fit inside the panel")
    index = week_index(panel, start)
    revenue = panel.revenue
    units = active_units(revenue, index)
    covariates = {
        "pre_mean_8w": pre_mean(revenue, index, 8)[units],
        "pre_mean_4w": pre_mean(revenue, index, 4)[units],
        "pre_mean_26w": pre_mean(revenue, index, 26)[units],
    }
    if index >= YEAR_WEEKS:
        covariates["seasonal_naive"] = seasonal_naive(revenue, index)[units]
    direct = direct_window_forecast(revenue, index)
    train_windows = 0
    if direct is not None:
        covariates["direct_lgbm"], train_windows = direct[0][units], direct[1]
    for name, values in (extra or {}).items():
        if values.shape != (revenue.shape[0],):
            raise ValueError(
                f"extra covariate {name} has shape {values.shape}, expected ({revenue.shape[0]},)"
            )
        covariates[name] = np.asarray(values, dtype=np.float64)[units]
    spend = _before(revenue, index, HISTORY_WEEKS).sum(axis=1)[units]
    return RetailWindow(
        start=start,
        index=index,
        units=units,
        outcome=window_total(revenue, index)[units],
        covariates=covariates,
        strata=rank_groups(spend, N_STRATA),
        spend_26w=spend,
        segment=rank_groups(spend, 3),
        is_new=new_customers(revenue, index, units),
        train_windows=train_windows,
    )


def segment_members(window: RetailWindow, label: str) -> NDArray[np.bool_]:
    """Mask of the units in one segment: spend tercile ``low``/``mid``/``high`` or ``new`` customers."""
    if label == "new":
        return window.is_new
    return window.segment == SEGMENTS.index(label)


def simulate(
    outcome: Array, covariates: dict[str, Array], deltas: tuple[float, ...], assign: Array,
    multiplier: Array | None = None,
) -> sim.RunOutput:  # fmt: skip
    """:func:`liftcast.bridge.simulate.simulate` run with Panel B's estimator table.

    The engine reads its estimator table from a module global at call time, so it is swapped
    for the duration of the call and restored afterwards; the maths is shared with Panel A.
    """
    saved = sim.ESTIMATORS
    sim.ESTIMATORS = ESTIMATORS
    try:
        return sim.simulate(outcome, covariates, deltas, assign, multiplier)
    finally:
        sim.ESTIMATORS = saved


def heterogeneous_multiplier(window: RetailWindow) -> Array:
    """Per-unit effect multiplier of 0.5, 1.0 or 1.5 by spend decile, scaled so the average effect is unchanged.

    After scaling, ``mean(multiplier * outcome) == mean(outcome)``, so the true average effect is
    still ``delta * mean(outcome)`` while individual effects differ threefold across decile groups.
    """
    raw = 0.5 + 0.5 * (window.strata % 3)
    return raw * window.outcome.mean() / np.mean(raw * window.outcome)


def _context(revenue: Array, index: int, context_weeks: int) -> tuple[Array, NDArray[np.int64], Array]:
    """Trailing history before ``index``, the rows with a purchase in it, and each row's first purchase week."""
    lo = max(0, index - context_weeks)
    context = revenue[:, lo:index]
    first = first_purchase_week(revenue, index) - lo  # relative to the context start; NaN = never bought
    rows = np.flatnonzero((context > 0).any(axis=1))
    return context, rows, first


def ets_window_forecast(
    revenue: Array, index: int, context_weeks: int = YEAR_WEEKS, min_obs: int = 4, n_jobs: int = 4
) -> Array:
    """Sum of 8-week-ahead AutoETS forecasts (no trend, no seasonality) of each customer's weekly revenue.

    The error type (additive or multiplicative) is chosen by AICc per series. Each series starts
    at the customer's first purchase inside the trailing ``context_weeks`` weeks. Series shorter
    than ``min_obs`` weeks get their mean times 8; customers without a purchase in the context
    get 0. A spec that also searched over a trend (``"ZZN"``) was run first, including a 200-run
    smoke test of the experiment. Compared on four windows, it gave a negative 8-week sum for
    15-22% of the customers with a purchase in the context (clipped to 0) and its correlation
    with the window outcome was 0.000-0.037 lower; the trend was dropped before the 5,000-run
    experiment. The outcome was looked at in that comparison, so the ETS variance-reduction
    figures carry that caveat (estimates stay unbiased either way).
    """
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, Naive

    context, rows, first = _context(revenue, index, context_weeks)
    out = np.zeros(revenue.shape[0])
    start = np.maximum(np.nan_to_num(first, nan=0.0), 0).astype(np.int64)
    n_obs = context.shape[1] - start
    short = rows[n_obs[rows] < min_obs]
    for row in short:
        out[row] = context[row, start[row] :].mean() * WINDOW_WEEKS
    modelled = rows[n_obs[rows] >= min_obs]
    if modelled.size:
        week = np.arange(context.shape[1])
        keep = week[None, :] >= start[modelled, None]
        r, c = np.nonzero(keep)
        frame = pd.DataFrame({"unique_id": modelled[r], "ds": c, "y": context[modelled[r], c]})
        engine = StatsForecast(
            models=[AutoETS(season_length=1, model="ZNN")], freq=1, n_jobs=n_jobs, fallback_model=Naive()
        )
        pred = engine.forecast(df=frame, h=WINDOW_WEEKS)
        column = next(col for col in pred.columns if col not in ("unique_id", "ds"))
        sums = pred.groupby("unique_id")[column].sum()
        out[sums.index.to_numpy()] = sums.to_numpy()
    return np.clip(np.nan_to_num(out), 0.0, None)


def chronos_window_forecast(
    revenue: Array, index: int, context_weeks: int = YEAR_WEEKS, batch_size: int = 512,
    model_id: str = CHRONOS_MODEL_ID, device: str | None = None,
) -> Array:  # fmt: skip
    """Sum over 8 weeks of Chronos-Bolt zero-shot forecasts (mean of the nine deciles) per customer.

    Weeks before a customer's first purchase are passed as missing, as in
    :func:`liftcast.fc.chronos_model.chronos_forecast`; customers without a purchase in the
    trailing ``context_weeks`` weeks get 0.
    """
    import torch
    from chronos import BaseChronosPipeline

    context, rows, first = _context(revenue, index, context_weeks)
    context = context.astype(np.float32).copy()
    week = np.arange(context.shape[1])
    context[week[None, :] < np.nan_to_num(first, nan=np.inf)[:, None]] = np.nan
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    pipeline = BaseChronosPipeline.from_pretrained(model_id, device_map=device)
    out = np.zeros(revenue.shape[0])
    for lo in range(0, rows.size, batch_size):
        batch = rows[lo : lo + batch_size]
        quantiles, _ = pipeline.predict_quantiles(
            torch.from_numpy(context[batch]), prediction_length=WINDOW_WEEKS, quantile_levels=DECILES
        )
        out[batch] = quantiles.cpu().numpy().mean(axis=-1).sum(axis=-1)
    return np.clip(np.nan_to_num(out), 0.0, None)
