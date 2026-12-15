"""mSPRT and asymptotic confidence sequences: identities, monotonicity, validation, peeking."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import optimize

from liftcast.exp import sequential as seq


def _walk(seed: int, runs: int, looks: int, per_look: int, effect: float = 0.0):
    """Cumulative difference in means of two unit-variance arms observed at equally spaced looks."""
    rng = np.random.default_rng(seed)
    n_arm = per_look * np.arange(1, looks + 1)
    variance = np.broadcast_to(2.0 / n_arm, (runs, looks))
    steps = rng.standard_normal((runs, looks)) * math.sqrt(2.0 * per_look) + effect * per_look
    return np.cumsum(steps, axis=1) / n_arm, variance, 2 * n_arm


def test_msprt_p_values_are_non_increasing_and_in_unit_interval() -> None:
    estimate, variance, _ = _walk(1, 200, 50, 20, effect=0.1)
    p = seq.msprt_test(estimate, variance, tau2=0.01).p_value
    assert np.all(p > 0) and np.all(p <= 1)
    assert np.all(np.diff(p, axis=1) <= 0)


def test_msprt_p_value_is_inverse_likelihood_ratio() -> None:
    estimate, variance, tau2 = np.array([0.3, 0.1]), np.array([0.02, 0.01]), 0.05
    lam = np.sqrt(variance / (variance + tau2)) * np.exp(
        tau2 * estimate**2 / (2 * variance * (variance + tau2))
    )
    np.testing.assert_allclose(np.exp(seq.log_likelihood_ratio(estimate, variance, tau2)), lam)
    np.testing.assert_allclose(seq.always_valid_p(estimate, variance, tau2), [1 / lam[0], 1 / lam[0]])


def test_msprt_rejection_matches_p_value_and_interval() -> None:
    estimate, variance, _ = _walk(2, 300, 40, 25, effect=0.15)
    result = seq.msprt_test(estimate, variance, tau2=0.02, alpha=0.05)
    np.testing.assert_array_equal(np.logical_or.accumulate(result.reject, axis=1), result.p_value <= 0.05)
    np.testing.assert_array_equal(result.reject, (result.lower > 0) | (result.upper < 0))
    assert 0.2 < result.rejected.mean() < 1.0


def test_msprt_log_ratio_does_not_overflow() -> None:
    result = seq.msprt_test([1.0, 1.0], [1e-9, 1e-10], tau2=1e-4)
    assert result.reject.all() and np.all(result.p_value == 0.0)
    assert np.isfinite(seq.log_likelihood_ratio([1.0], [1e-10], 1e-4)).all()


def test_intervals_contain_the_estimate() -> None:
    estimate, variance, n = _walk(3, 50, 30, 10, effect=0.2)
    for result in (
        seq.msprt_test(estimate, variance, tau2=0.05),
        seq.cs_test(estimate, variance, n, t_star=n[-1]),
    ):
        assert np.all(result.lower < estimate) and np.all(estimate < result.upper)
        assert np.all(result.critical > 1.96)


def test_confidence_sequence_equals_msprt_interval_with_matching_tuning() -> None:
    # tau^2 = rho^2 sigma^2 with sigma^2 = n V the per-unit variance: the two are the same boundary.
    n = np.array([50.0, 400.0, 5000.0])
    variance = 3.0 / n
    rho = float(seq.rho_for(1000.0, 0.1))
    np.testing.assert_allclose(
        seq.cs_critical_value(n, rho, 0.1), seq.mixture_critical_value(variance, rho**2 * 3.0, 0.1)
    )


def test_cs_radius_matches_published_formula() -> None:
    t, rho, alpha, sigma = 250.0, 0.07, 0.05, 1.7
    radius = sigma * math.sqrt(
        2 * (t * rho**2 + 1) / (t**2 * rho**2) * math.log(math.sqrt(t * rho**2 + 1) / alpha)
    )
    result = seq.cs_test(
        [0.0],
        [sigma**2 / t],
        [t],
        t_star=float(-2 * math.log(alpha) + math.log(-2 * math.log(alpha) + 1)) / rho**2,
    )
    assert result.upper[0] == pytest.approx(radius)


def test_rho_is_close_to_the_width_minimiser_at_t_star() -> None:
    t_star, alpha = 10_000.0, 0.05
    best = optimize.minimize_scalar(
        lambda log_rho: float(seq.cs_critical_value(t_star, math.exp(log_rho), alpha)),
        bounds=(-10, 0), method="bounded",
    )  # fmt: skip
    ours = float(seq.cs_critical_value(t_star, seq.rho_for(t_star, alpha), alpha))
    assert ours == pytest.approx(best.fun, rel=0.01)
    assert ours >= best.fun - 1e-12


def test_tau2_from_design_is_the_squared_mde() -> None:
    assert float(seq.tau2_from_design(0.25)) == pytest.approx((1.959964 + 0.841621) ** 2 * 0.25, rel=1e-5)


def test_naive_peeking_over_rejects_and_anytime_methods_do_not() -> None:
    estimate, variance, n = _walk(7, 4000, 50, 40)
    naive = seq.critical_value_test(estimate, variance, seq.naive_boundaries(50)).rejected.mean()
    tau2 = float(seq.tau2_from_design(variance[0, -1]))
    msprt = seq.msprt_test(estimate, variance, tau2=tau2).rejected.mean()
    cs = seq.cs_test(estimate, variance, n, t_star=n[-1]).rejected.mean()
    obf = seq.gst_test(estimate, variance, n, spending="obf").rejected.mean()
    pocock = seq.gst_test(estimate, variance, n, spending="pocock").rejected.mean()
    assert naive > 0.25
    assert msprt <= 0.05 and cs <= 0.05
    # 4,000 runs: the 99.9% Monte Carlo band around 0.05 is +/- 0.0113.
    assert abs(obf - 0.05) < 0.0115 and abs(pocock - 0.05) < 0.0115


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: seq.msprt_test([0.1], [0.01], tau2=0.0), "tau2"),
        (lambda: seq.msprt_test([0.1], [0.01], tau2=1.0, alpha=0.0), "alpha"),
        (lambda: seq.msprt_test([0.1, 0.2], [0.01], tau2=1.0), "shape"),
        (lambda: seq.tau2_from_design(-1.0), "planned_variance"),
        (lambda: seq.tau2_from_design(1.0, power=1.0), "power"),
        (lambda: seq.cs_test([0.1], [0.01], [0.0], t_star=10), "n must be positive"),
        (lambda: seq.cs_test([0.1], [0.01], [10.0], t_star=0), "t_star"),
        (lambda: seq.cs_critical_value(10.0, -1.0), "rho"),
        (lambda: seq.rho_for(10.0, alpha=2.0), "alpha"),
    ],
)
def test_input_validation(call, match: str) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match=match):
        call()
