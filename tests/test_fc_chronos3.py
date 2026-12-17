"""Chronos-3 input frames and forecast wrapper on the synthetic panel (no model, no torch)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from liftcast.fc.chronos3_model import (
    COVARIATES,
    DECILES,
    PIPELINE_KWARGS,
    build_covariates,
    chronos3_forecast,
    context_window,
    series_inputs,
)
from liftcast.fc.models.chronos3 import SPECS
from liftcast.fc.synthetic import make_panel

CUTOFF, CTX, H = 112, 56, 28


@pytest.fixture
def panel():
    return make_panel().truncate(CUTOFF)


class FakePipeline:
    """Returns deciles ``base[i] + (-1 .. 1)`` for the i-th series it is given, so the decile mean
    is ``base[i]`` and the median ``base[i]`` too; records every call."""

    def __init__(self, base: np.ndarray):
        self.base = base
        self.calls: list[dict] = []
        self.seen = 0

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kwargs):
        self.calls.append({"inputs": inputs, "prediction_length": prediction_length,
                           "quantile_levels": quantile_levels, **kwargs})  # fmt: skip
        quantiles = []
        for _ in inputs:
            level = self.base[self.seen]
            self.seen += 1
            q = level + np.linspace(-1.0, 1.0, len(quantile_levels))
            quantiles.append(np.broadcast_to(q, (1, prediction_length, len(quantile_levels))).copy())
        return quantiles, [q[..., len(quantile_levels) // 2] for q in quantiles]


def test_context_window_masks_days_before_the_first_sale(panel):
    context, days, first = context_window(panel, CTX)
    assert context.shape == (6, CTX) and days[0] == CUTOFF - CTX + 1 and days[-1] == CUTOFF
    assert np.isnan(first).sum() == 0 and first[5] >= 41  # series 5 is zero for its first 40 days
    launch = replace(panel, sales=panel.sales.copy())
    launch.sales[5, :100] = 0  # now launches inside the window
    context, days, first = context_window(launch, CTX)
    day = np.flatnonzero(launch.sales[5] != 0)[0] + 1
    assert first[5] == day > 100
    assert np.isnan(context[5, days < day]).all() and not np.isnan(context[5, days >= day]).any()
    np.testing.assert_array_equal(context[0], panel.sales[0, CUTOFF - CTX :])


def test_covariate_frames_have_the_right_shapes_days_and_no_target(panel):
    past, future = build_covariates(panel, CTX, H)
    assert tuple(past) == COVARIATES and tuple(future) == COVARIATES
    assert "target" not in past and "target" not in future
    for name in COVARIATES:
        assert past[name].shape == (6, CTX), name
        assert future[name].shape == (6, H), name
    cal = panel.calendar
    # past frame ends on the cutoff day; future frame starts the day after
    np.testing.assert_array_equal(past["wday"][0], cal["wday"].to_numpy()[CUTOFF - CTX : CUTOFF])
    np.testing.assert_array_equal(future["wday"][0], cal["wday"].to_numpy()[CUTOFF : CUTOFF + H])
    np.testing.assert_array_equal(future["month"][3], cal["month"].to_numpy()[CUTOFF : CUTOFF + H])
    np.testing.assert_array_equal(future["price"], panel.prices[:, CUTOFF : CUTOFF + H])
    longer, _ = build_covariates(panel, 100, H)  # days 13..112: series 5 is unlisted before day 41
    assert np.isnan(longer["price"][5, :28]).all() and not np.isnan(longer["price"][5, 28:]).any()
    assert past["event_name_1"].dtype.kind == "U" and future["event_type_1"].dtype.kind == "U"
    assert set(np.unique(past["event_name_1"])) <= {"Fest", "none"}
    assert past["wday"].dtype == np.float32 and past["snap"].dtype == np.float32
    # the panel's sales do not reach the forecast days, so no frame can carry them
    assert panel.sales.shape[1] == CUTOFF


def test_snap_comes_from_the_series_own_state(panel):
    past, future = build_covariates(panel, CTX, H)
    cal = panel.calendar
    for i, state in enumerate(panel.static["state_id"]):
        np.testing.assert_array_equal(past["snap"][i], cal[f"snap_{state}"].to_numpy()[CUTOFF - CTX : CUTOFF])
        np.testing.assert_array_equal(future["snap"][i], cal[f"snap_{state}"].to_numpy()[CUTOFF : CUTOFF + H])
    assert not np.array_equal(past["snap"][0], past["snap"][3])  # CA and TX differ
    with pytest.raises(ValueError):
        build_covariates(panel, CTX, 29)  # d_141 is beyond the synthetic calendar


def test_series_inputs_follow_the_pipeline_schema(panel):
    context, _, _ = context_window(panel, CTX)
    plain = series_inputs(context, None, [1, 4])
    assert [set(d) for d in plain] == [{"target"}] * 2
    np.testing.assert_array_equal(plain[1]["target"], context[4])
    rich = series_inputs(context, build_covariates(panel, CTX, H), [2])[0]
    assert set(rich) == {"target", "past_covariates", "future_covariates"}
    assert set(rich["past_covariates"]) == set(rich["future_covariates"]) == set(COVARIATES)
    assert all(v.shape == (CTX,) for v in rich["past_covariates"].values())
    assert all(v.shape == (H,) for v in rich["future_covariates"].values())


def test_forecast_averages_deciles_clips_and_skips_unsold_series(panel):
    never = replace(panel, sales=panel.sales.copy())
    never.sales[2] = 0  # never sold: no pipeline call, zero forecast
    base = np.array([1.5, 0.25, -0.5, 3.0, 2.0])  # one series per sold row, in panel order
    fake = FakePipeline(base)
    out = chronos3_forecast(never, H, covariates=True, pipeline=fake, chunk_items=2, log=lambda _: None)
    assert out.shape == (6, H)
    assert len(fake.calls) == 3 and [len(c["inputs"]) for c in fake.calls] == [2, 2, 1]
    np.testing.assert_allclose(out[[0, 1]], np.broadcast_to([[1.5], [0.25]], (2, H)))
    np.testing.assert_array_equal(out[2], 0.0)
    np.testing.assert_array_equal(out[3], 0.0)  # decile mean -0.5 clipped at zero
    np.testing.assert_allclose(out[[4, 5]], np.broadcast_to([[3.0], [2.0]], (2, H)))
    call = fake.calls[0]
    assert call["prediction_length"] == H and call["quantile_levels"] == DECILES
    assert call["batch_size"] == 128 and call["context_length"] == 512
    assert all(call[k] == v for k, v in PIPELINE_KWARGS.items())
    assert "target" not in call["inputs"][0]["future_covariates"]
    assert set(call["inputs"][0]["future_covariates"]) == set(COVARIATES)


def test_median_point_and_bad_point(panel):
    fake = FakePipeline(np.full(6, 0.7))
    out = chronos3_forecast(panel, H, pipeline=fake, point="median", log=lambda _: None)
    np.testing.assert_allclose(out, 0.7)
    assert all(set(d) == {"target"} for d in fake.calls[0]["inputs"])
    with pytest.raises(ValueError):
        chronos3_forecast(panel, H, pipeline=fake, point="mean")


def test_specs_are_registered_with_full_configs():
    assert set(SPECS) == {"Chronos3_small", "Chronos3_small_cov"}
    plain, cov = SPECS["Chronos3_small"], SPECS["Chronos3_small_cov"]
    for spec in (plain, cov):
        assert spec.name in SPECS and spec.fn is not None and spec.description
        for key in ("model_id", "context_days", "model_max_context", "point", "covariates", "batch_size",
                    "dtype", "cross_learning", "context_upsampling", "snap_integers"):  # fmt: skip
            assert key in spec.config, key
        assert spec.config["model_id"] == "amazon/chronos-3-small"
        assert spec.config["context_days"] == 512 and spec.config["point"] == "quantile_mean"
    assert plain.config["covariates"] == [] and cov.config["covariates"] == list(COVARIATES)
    assert plain.config_hash != cov.config_hash
    assert plain.description == "zero-shot foundation model (Chronos-3 small), mean of its deciles"
    assert cov.description.endswith("with price, calendar and SNAP covariates")
