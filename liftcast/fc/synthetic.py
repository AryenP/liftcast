"""A tiny synthetic sales panel for unit tests and examples (no dataset needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from liftcast.data.m5 import Panel


def make_panel(n_days: int = 140, seed: int = 0) -> Panel:
    """Six series (2 stores x 3 items) with a weekly pattern; one launches late."""
    rng = np.random.default_rng(seed)
    static = pd.DataFrame(
        [
            {"item_id": f"F_1_{i}", "dept_id": "F_1", "cat_id": "F", "store_id": s, "state_id": s[:2]}
            for s in ("CA_1", "TX_1")
            for i in range(3)
        ]  # fmt: skip
    )
    weekly = 3 + 2 * np.sin(2 * np.pi * np.arange(n_days) / 7)
    sales = rng.poisson(weekly, size=(6, n_days)).astype(np.float32)
    sales[5, :40] = 0
    prices = np.full((6, n_days), 2.0, dtype=np.float32)
    prices[5, :40] = np.nan
    prices[:, 100:] = 2.5
    dates = pd.date_range("2011-01-29", periods=n_days)
    calendar = pd.DataFrame(
        {
            "d": np.arange(1, n_days + 1),
            "date": dates,
            "wday": (np.arange(n_days) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "event_name_1": np.where(np.arange(n_days) % 30 == 0, "Fest", "none"),
            "event_type_1": np.where(np.arange(n_days) % 30 == 0, "Cultural", "none"),
            "event_name_2": "none",
            "event_type_2": "none",
            "snap_CA": (np.arange(n_days) % 10 == 0).astype(int),
            "snap_TX": (np.arange(n_days) % 10 == 1).astype(int),
        }
    )
    return Panel(static=static, sales=sales, prices=prices, calendar=calendar)
