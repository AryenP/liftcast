"""NHITS wrapper: the frames never reach the origin, and a five-step CPU fit returns a valid array.

The fit runs in a child process because torch and LightGBM must not share a process on macOS
and the test session already imports LightGBM; the frame checks stay in-process (no torch).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from liftcast.data.m5 import Panel
from liftcast.fc.lgbm import first_sale_day
from liftcast.fc.neural import FUTR_EXOG, STAT_EXOG, NeuralConfig, fill_prices, training_frames
from liftcast.fc.synthetic import make_panel

REPO = Path(__file__).resolve().parents[1]
SMALL = NeuralConfig(
    input_size=28, train_days=56, max_steps=5, accelerator="cpu", batch_size=8,
    windows_batch_size=64, num_samples=20,
)  # fmt: skip


def test_training_frame_stops_at_the_origin_and_future_frame_starts_after_it() -> None:
    panel = make_panel().truncate(112)
    frames = training_frames(panel, SMALL)
    assert frames.df["ds"].max() == 112
    assert frames.df["ds"].min() == 112 - (SMALL.input_size + SMALL.train_days) + 1
    assert sorted(frames.futr_df["ds"].unique()) == list(range(113, 141))
    assert set(FUTR_EXOG) <= set(frames.df.columns) and set(FUTR_EXOG) <= set(frames.futr_df.columns)
    assert set(STAT_EXOG) <= set(frames.static_df.columns)
    assert not frames.df.isna().any().any() and not frames.futr_df.isna().any().any()
    # Every series sold before day 112, so all six are in the frames, in panel order.
    np.testing.assert_array_equal(frames.rows, np.arange(6))
    np.testing.assert_array_equal(frames.static_df["unique_id"], np.arange(6))
    # Sorted by series then day, as neuralforecast expects.
    key = frames.df["unique_id"].to_numpy() * 1000 + frames.df["ds"].to_numpy()
    assert (np.diff(key) > 0).all()


def test_frames_ignore_sales_and_prices_after_the_horizon() -> None:
    panel = make_panel()
    later = Panel(panel.static, panel.sales, panel.prices.copy(), panel.calendar)
    later.prices[:, 140:] = 99.0  # beyond day 140 (the horizon end for cutoff 112)
    a = training_frames(panel.truncate(112), SMALL)
    b = training_frames(later.truncate(112), SMALL)
    for x, y in ((a.df, b.df), (a.futr_df, b.futr_df), (a.static_df, b.static_df)):
        np.testing.assert_array_equal(x.to_numpy(), y.to_numpy())


def test_prelaunch_days_are_masked_not_dropped_and_prices_filled() -> None:
    panel = make_panel().truncate(112)
    first = first_sale_day(panel.sales)
    frames = training_frames(panel, SMALL)
    late = frames.df[frames.df["unique_id"] == 5]
    masked = late[late["available_mask"] == 0]
    assert first[5] >= 41 and len(masked) == int(first[5]) - int(late["ds"].min())
    assert (masked["ds"] < first[5]).all() and (late.loc[late["available_mask"] == 1, "ds"] >= first[5]).all()
    # No price before day 41: filled with the first listed price (2.0) and flagged as not listed.
    unlisted = late[late["ds"] <= 40]
    assert (unlisted["listed"] == 0).all() and (unlisted["price"] == 2.0).all()
    assert (late.loc[late["ds"] > 40, "listed"] == 1).all()
    # The price change on day 101 is in the frame; SNAP follows the state (CA days 1, 11, ...).
    assert (late.loc[late["ds"] >= 101, "price"] == 2.5).all()
    ca = frames.df[frames.df["unique_id"] == 0]
    assert ca.loc[ca["ds"] == 101, "snap"].item() == 1.0 and ca.loc[ca["ds"] == 102, "snap"].item() == 0.0
    # Day 91 (index 90) is a "Fest" day in the synthetic calendar.
    assert ca.loc[ca["ds"] == 91, "event"].item() == 1.0 and ca.loc[ca["ds"] == 92, "event"].item() == 0.0


def test_fill_prices_uses_first_listed_price_or_zero() -> None:
    prices = np.array([[np.nan, np.nan, 3.0, 3.5], [np.nan] * 4, [1.0, np.nan, 1.5, 1.5]], dtype=np.float32)
    filled, listed = fill_prices(prices)
    np.testing.assert_array_equal(filled, [[3.0, 3.0, 3.0, 3.5], [0.0] * 4, [1.0, 1.0, 1.5, 1.5]])
    np.testing.assert_array_equal(listed, [[0, 0, 1, 1], [0] * 4, [1, 0, 1, 1]])


def test_never_sold_series_are_left_out_of_the_frames() -> None:
    panel = make_panel()
    sales = panel.sales.copy()
    sales[4] = 0.0
    frames = training_frames(Panel(panel.static, sales, panel.prices, panel.calendar).truncate(112), SMALL)
    np.testing.assert_array_equal(frames.rows, [0, 1, 2, 3, 5])


def test_horizon_must_match_the_configuration() -> None:
    from liftcast.fc.neural import nhits_forecast

    with pytest.raises(ValueError, match="horizon 14"):
        nhits_forecast(make_panel().truncate(112), 14, SMALL)


FIT_SCRIPT = """
import json
from dataclasses import replace
import numpy as np
import torch
from liftcast.data.m5 import Panel
from liftcast.fc.neural import LAST_RUN, NeuralConfig, _make_loss, neural_forecast
from liftcast.fc.synthetic import make_panel

cfg = NeuralConfig(input_size=28, train_days=56, max_steps=5, accelerator="cpu", batch_size=8,
                   windows_batch_size=64, num_samples=20)
# The point output of the loss is the closed-form mean exp(log_mu), not an average of 20 draws.
log_mu = torch.log(torch.tensor([0.05, 0.4, 3.0, 12.0])).reshape(2, 2, 1)
_, mean, quants = _make_loss(cfg).sample((log_mu, cfg.tweedie_rho))
out = {"mean_is_exp_log_mu": bool(torch.allclose(mean.squeeze(-1), torch.exp(log_mu))),
       "quantile_shape": list(quants.shape)}
panel = make_panel()
sales = panel.sales.copy()
sales[4] = 0.0
panel = Panel(panel.static, sales, panel.prices, panel.calendar).truncate(112)
for scope in ("global", "per_store"):
    f = neural_forecast(panel, 28, replace(cfg, scope=scope))
    out[scope] = {"shape": list(f.shape), "min": float(f.min()), "finite": bool(np.isfinite(f).all()),
                  "never_sold_zero": bool((f[4] == 0).all()), "mean_sold": float(f[[0, 1, 2, 3, 5]].mean()),
                  "device": LAST_RUN["device"], "steps": LAST_RUN["steps"]}
print("RESULT " + json.dumps(out))
"""


def test_five_step_cpu_fit_returns_non_negative_forecasts_in_a_torch_only_process() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", FIT_SCRIPT], capture_output=True, text=True, timeout=900, cwd=REPO
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    out = json.loads(line.removeprefix("RESULT "))
    assert out["mean_is_exp_log_mu"] and out["quantile_shape"] == [2, 2, 1, 1]
    for scope in ("global", "per_store"):
        res = out[scope]
        assert res["shape"] == [6, 28] and res["finite"] and res["min"] >= 0.0
        assert res["never_sold_zero"]
        assert 0.1 < res["mean_sold"] < 50.0  # synthetic series average 3 units a day
        assert res["device"] == "cpu" and res["steps"] == 5
