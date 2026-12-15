"""M5 Forecasting - Accuracy loader (Walmart unit sales; Makridakis et al., IJF 2022).

The raw Kaggle CSVs are converted once to Parquet under ``PARQUET / "m5"``:

* ``sales_history.parquet``: static ids plus ``d_1 .. d_1941`` (int16), the public history.
* ``sales_eval.parquet``: ids plus ``d_1942 .. d_1969``, the held-out evaluation truth. It is
  kept in its own file and is only ever read through :func:`load_eval_truth`, which only
  ``scripts/m5_final.py`` and the G2 gate call.
* ``prices.parquet``: daily sell price per bottom series, ``d_1 .. d_1969`` (float32, NaN before
  an item is listed). Prices and the calendar are published for the whole horizon in advance.
* ``calendar.parquet``: one row per day with events and SNAP flags.

Days are 1-based (``d_1`` is 2011-01-29); column ``k - 1`` of every matrix is day ``d_k``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from liftcast.data.paths import PARQUET, RAW

RAW_DIR = RAW / "m5" / "m5" / "datasets"
PARQUET_DIR = PARQUET / "m5"
FIRST_DATE = dt.date(2011, 1, 29)
N_SERIES = 30_490
HISTORY_END = 1941
EVAL_START, EVAL_END = 1942, 1969
HORIZON = 28
STATIC_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
EVENT_COLS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
SNAP_COLS = ["snap_CA", "snap_TX", "snap_WI"]


def d_to_date(k: int) -> dt.date:
    """Calendar date of M5 day ``d_k`` (1-based)."""
    return FIRST_DATE + dt.timedelta(days=k - 1)


def date_to_d(date: dt.date) -> int:
    """M5 day number ``k`` (1-based) of a calendar date."""
    return (date - FIRST_DATE).days + 1


@dataclass(frozen=True)
class Panel:
    """A bottom-level sales panel with its known-in-advance covariates.

    Attributes
    ----------
    static : pandas.DataFrame
        One row per bottom series with the columns in ``STATIC_COLS``.
    sales : numpy.ndarray
        Unit sales, shape ``(n_series, n_days_observed)``; column ``k - 1`` is day ``d_k``.
    prices : numpy.ndarray
        Sell prices, shape ``(n_series, n_days_calendar)``, NaN where the item is not listed.
    calendar : pandas.DataFrame
        One row per calendar day (``n_days_calendar`` rows) with ``date``, ``wday``, ``month``,
        ``year``, the event columns and the SNAP flags.
    """

    static: pd.DataFrame
    sales: np.ndarray
    prices: np.ndarray
    calendar: pd.DataFrame

    @property
    def cutoff(self) -> int:
        """Last observed day (1-based), i.e. the number of sales columns."""
        return self.sales.shape[1]

    def truncate(self, cutoff: int) -> Panel:
        """Return a copy whose sales end at day ``d_cutoff`` (covariates are kept whole)."""
        if not 1 <= cutoff <= self.sales.shape[1]:
            raise ValueError(f"cutoff {cutoff} outside 1..{self.sales.shape[1]}")
        return replace(self, sales=self.sales[:, :cutoff])


def _day_cols(first: int, last: int) -> list[str]:
    return [f"d_{k}" for k in range(first, last + 1)]


def convert(force: bool = False) -> None:
    """Convert the raw CSVs to Parquet once (no-op when the files already exist)."""
    targets = [PARQUET_DIR / name for name in ("sales_history", "sales_eval", "prices", "calendar")]
    targets = [t.with_suffix(".parquet") for t in targets]
    if all(t.exists() for t in targets) and not force:
        return
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)

    cat = dict.fromkeys(STATIC_COLS, "category")
    hist = pd.read_csv(
        RAW_DIR / "sales_train_evaluation.csv",
        dtype={**cat, **dict.fromkeys(_day_cols(1, HISTORY_END), np.int16)},
    )[STATIC_COLS + _day_cols(1, HISTORY_END)]
    if len(hist) != N_SERIES:
        raise ValueError(f"expected {N_SERIES} series, found {len(hist)}")
    test = pd.read_csv(RAW_DIR / "sales_test_evaluation.csv")
    keys = ["item_id", "store_id"]
    test = hist[keys].astype(str).merge(test, on=keys, how="left", validate="one_to_one")
    eval_cols = _day_cols(EVAL_START, EVAL_END)
    if test[eval_cols].isna().any().any():
        raise ValueError("evaluation truth does not cover every series")
    test = test[keys + eval_cols].astype(dict.fromkeys(eval_cols, np.int16))

    cal = pd.read_csv(RAW_DIR / "calendar.csv", parse_dates=["date"])
    cal = cal[["date", "wm_yr_wk", "wday", "month", "year", *EVENT_COLS, *SNAP_COLS]].copy()
    cal[EVENT_COLS] = cal[EVENT_COLS].fillna("none")
    cal.insert(0, "d", np.arange(1, len(cal) + 1, dtype=np.int16))
    if len(cal) != EVAL_END or cal["date"].iloc[0].date() != FIRST_DATE:
        raise ValueError("calendar does not span d_1..d_1969 from 2011-01-29")

    prices = pd.read_csv(RAW_DIR / "sell_prices.csv", dtype={"sell_price": np.float32})
    weekly = prices.pivot(index=keys, columns="wm_yr_wk", values="sell_price")
    index = pd.MultiIndex.from_frame(hist[keys].astype(str))
    daily = weekly.reindex(index=index, columns=cal["wm_yr_wk"].to_numpy())
    daily = pd.DataFrame(daily.to_numpy(dtype=np.float32), columns=_day_cols(1, EVAL_END))

    hist.to_parquet(targets[0], index=False)
    test.to_parquet(targets[1], index=False)
    daily.to_parquet(targets[2], index=False)
    cal.to_parquet(targets[3], index=False)


def load_history() -> Panel:
    """Load the public history ``d_1 .. d_1941`` with prices and calendar through ``d_1969``.

    The evaluation truth is *not* part of the returned panel.
    """
    convert()
    hist = pd.read_parquet(PARQUET_DIR / "sales_history.parquet")
    static = hist[STATIC_COLS].astype(str).reset_index(drop=True)
    sales = hist[_day_cols(1, HISTORY_END)].to_numpy(dtype=np.float32)
    prices = pd.read_parquet(PARQUET_DIR / "prices.parquet").to_numpy(dtype=np.float32)
    calendar = pd.read_parquet(PARQUET_DIR / "calendar.parquet")
    return Panel(static=static, sales=sales, prices=prices, calendar=calendar)


def load_eval_truth(static: pd.DataFrame) -> np.ndarray:
    """Evaluation-window truth ``d_1942 .. d_1969`` aligned to ``static`` by item and store.

    Only ``scripts/m5_final.py`` and the G2 gate may call this.
    """
    convert()
    test = pd.read_parquet(PARQUET_DIR / "sales_eval.parquet")
    keys = ["item_id", "store_id"]
    merged = static[keys].merge(test, on=keys, how="left", validate="one_to_one")
    truth = merged[_day_cols(EVAL_START, EVAL_END)].to_numpy(dtype=np.float32)
    if np.isnan(truth).any():
        raise ValueError("evaluation truth missing for some series")
    return truth
