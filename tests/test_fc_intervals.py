"""Split-conformal intervals on synthetic count data."""

from __future__ import annotations

import numpy as np
import pytest

from liftcast.fc.intervals import LEVELS, coverage, fit_intervals, measured_coverage


def test_coverage_counts_closed_interval() -> None:
    actual = np.array([0.0, 1.0, 2.0, 3.0])
    assert coverage(actual, np.array([0.0, 2.0, 2.0, 0.0]), np.array([0.0, 3.0, 2.0, 2.0])) == 0.5


def test_offsets_are_residual_quantiles_within_a_single_bin() -> None:
    forecast = np.full(99, 10.0)
    actual = 10.0 + np.arange(-49, 50)  # residuals -49..49, one each
    model = fit_intervals(forecast, actual, levels=(0.5, 0.8), n_bins=1)
    # (n + 1) = 100: 50% -> ranks 25 and 75 -> residuals -25 and +25; 80% -> ranks 10 and 90.
    np.testing.assert_array_equal(model.lower[:, 0], [-25.0, -40.0])
    np.testing.assert_array_equal(model.upper[:, 0], [25.0, 40.0])
    lower, upper = model.interval(np.array([10.0, 20.0, 30.0]), 0.8)
    np.testing.assert_array_equal(lower, [0.0, 0.0, 0.0])  # clipped at zero
    np.testing.assert_array_equal(upper, [50.0, 60.0, 70.0])


def test_measured_coverage_is_close_to_nominal_on_exchangeable_data() -> None:
    rng = np.random.default_rng(0)
    rate = rng.gamma(2.0, 2.0, size=(400, 56))
    sales = rng.poisson(rate)
    model = fit_intervals(rate[:, :28], sales[:, :28])
    measured = measured_coverage(model, rate[:, 28:], sales[:, 28:])
    for level in LEVELS:
        cover, width = measured[level]
        # Counts are discrete, so closed intervals may over-cover, but never under by much.
        assert cover >= level - 0.02 and width > 0
    assert measured[0.5][1] < measured[0.8][1] < measured[0.95][1]
    assert measured[0.95][0] == pytest.approx(0.95, abs=0.04)
