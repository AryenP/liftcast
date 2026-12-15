"""Group-sequential boundaries: published constants, exact alpha spending, validation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from liftcast.exp import sequential as seq


def test_g7a_pocock_constant_matches_jennison_turnbull() -> None:
    bounds = seq.classic_boundaries(5, 0.05, "pocock")
    np.testing.assert_allclose(bounds, 2.413, atol=5e-4)


def test_g7a_obrien_fleming_constants_match_jennison_turnbull() -> None:
    bounds = seq.classic_boundaries(5, 0.05, "obf")
    np.testing.assert_allclose(bounds, [4.562, 3.226, 2.634, 2.281, 2.040], atol=5e-4)


@pytest.mark.parametrize("shape", ["obf", "pocock"])
def test_classic_boundaries_spend_alpha(shape: str) -> None:
    bounds = seq.classic_boundaries(4, 0.01, shape)
    assert seq.exit_probabilities(bounds, np.arange(1, 5)).sum() == pytest.approx(0.01, abs=1e-9)


def test_single_look_is_the_fixed_horizon_test() -> None:
    z = stats.norm.ppf(0.975)
    assert seq.classic_boundaries(1, 0.05, "obf")[0] == pytest.approx(z)
    assert seq.spending_boundaries([1.0], 0.05, "pocock")[0] == pytest.approx(z, abs=1e-9)


@pytest.mark.parametrize("spending", ["obf", "pocock"])
@pytest.mark.parametrize(
    "info", [np.arange(1, 6), np.arange(1, 29), np.array([0.1, 0.15, 0.5, 0.8, 0.83, 1.0])]
)
def test_spending_boundaries_spend_exactly_alpha(spending: str, info: np.ndarray) -> None:
    bounds = seq.spending_boundaries(info, 0.05, spending)
    spent = np.cumsum(seq.exit_probabilities(bounds, info))
    assert spent[-1] == pytest.approx(0.05, abs=1e-8)
    # At every analysed look the cumulative error equals the spending function.
    spend = {"obf": seq.obf_spending, "pocock": seq.pocock_spending}[spending]
    target = spend(info / info[-1], 0.05)
    analysed = np.isfinite(bounds)
    np.testing.assert_allclose(spent[analysed], target[analysed], atol=1e-8)


def test_exit_probabilities_agree_with_monte_carlo() -> None:
    rng = np.random.default_rng(0)
    info = np.array([1.0, 2.0, 4.0])
    bounds = np.array([2.5, 2.2, 2.0])
    steps = rng.standard_normal((400_000, 3)) * np.sqrt(np.diff(info, prepend=0.0))
    z = np.cumsum(steps, axis=1) / np.sqrt(info)
    first = seq.first_crossing(np.abs(z) >= bounds)
    simulated = np.array([(first == k).mean() for k in range(3)])
    np.testing.assert_allclose(simulated, seq.exit_probabilities(bounds, info), atol=1e-3)


def test_spending_functions_reach_alpha_at_full_information() -> None:
    assert seq.obf_spending(1.0, 0.05) == pytest.approx(0.05)
    assert seq.pocock_spending(1.0, 0.05) == pytest.approx(0.05)
    assert seq.obf_spending(0.2, 0.05) < seq.pocock_spending(0.2, 0.05)


def test_partial_spend_fraction_spends_less_than_alpha() -> None:
    info = np.array([1.0, 2.0, 3.0])
    bounds = seq.spending_boundaries(info, 0.05, "pocock", spend_frac=[0.2, 0.4, 0.6])
    spent = seq.exit_probabilities(bounds, info).sum()
    assert spent == pytest.approx(float(seq.pocock_spending(0.6, 0.05)), abs=1e-8)


def test_looks_without_new_information_are_not_analysed() -> None:
    bounds = seq.spending_boundaries([10.0, 10.0, 20.0], 0.05, "pocock")
    assert np.isinf(bounds[1]) and np.isfinite(bounds[[0, 2]]).all()
    assert seq.exit_probabilities(bounds, [10.0, 10.0, 20.0]).sum() == pytest.approx(0.05, abs=1e-8)


def test_gst_test_result_fields() -> None:
    estimate = np.array([[0.1, 0.5, 0.9], [0.0, 0.1, 0.1]])
    variance = np.full((2, 3), 0.04)
    result = seq.gst_test(estimate, variance, [1, 2, 3], spending="pocock")
    assert result.first_rejection.tolist() == [1, -1]
    assert result.rejected.tolist() == [True, False]
    assert np.all(result.lower <= estimate) and np.all(estimate <= result.upper)
    assert result.p_value is None


def test_degenerate_variance_never_rejects() -> None:
    result = seq.critical_value_test([1.0, 1.0], [0.0, np.nan], seq.naive_boundaries(2))
    assert not result.reject.any() and result.first_rejection == -1
    assert np.isinf(result.upper).all()


def test_fixed_horizon_only_tests_the_last_look() -> None:
    result = seq.critical_value_test([5.0, 5.0, 0.0], [1.0, 1.0, 1.0], seq.fixed_horizon_boundaries(3))
    assert not result.reject.any()


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: seq.spending_boundaries([1, 2], alpha=1.5), "alpha"),
        (lambda: seq.spending_boundaries([1, 2], spending="haybittle"), "spending"),
        (lambda: seq.spending_boundaries([2, 1]), "non-decreasing"),
        (lambda: seq.spending_boundaries([0, 1]), "positive"),
        (lambda: seq.spending_boundaries([[1, 2]]), "one-dimensional"),
        (lambda: seq.spending_boundaries([1, 2], spend_frac=[0.5, 1.5]), r"\(0, 1\]"),
        (lambda: seq.spending_boundaries([1, 2], spend_frac=[0.5]), "shape"),
        (lambda: seq.classic_boundaries(0), "positive integer"),
        (lambda: seq.classic_boundaries(3, shape="wang"), "shape"),
        (lambda: seq.exit_probabilities([2.0, 2.0], [1.0, 1.0]), "strictly increasing"),
        (lambda: seq.exit_probabilities([2.0], [1.0, 2.0]), "shape"),
        (lambda: seq.exit_probabilities([-1.0, 2.0], [1.0, 2.0]), "non-negative"),
        (lambda: seq.critical_value_test([1.0, 2.0], [1.0], [2.0]), "shape"),
    ],
)
def test_input_validation(call, match: str) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match=match):
        call()
