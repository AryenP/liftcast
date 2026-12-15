"""Tests for the batched multi-covariate estimators and the injection simulator (synthetic)."""

from __future__ import annotations

import numpy as np
import pytest

from liftcast.bridge.estimators import ArmSums, cuped_multi, difference_in_means, lin_interacted
from liftcast.bridge.simulate import complete_assignment, simulate, stratified_assignment, summarise
from liftcast.exp.cuped import cuped, lin
from liftcast.exp.suffstats import Moments
from liftcast.exp.welch import welch


def arm(y: np.ndarray, x: np.ndarray) -> ArmSums:
    return ArmSums(
        np.array([float(y.size)]), np.array([y.sum()]), np.array([y @ y]),
        x.sum(0)[None], (x.T @ y)[None], (x.T @ x)[None],
    )  # fmt: skip


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.gamma(2.0, 2.0, size=(n, 2))
    t = (rng.random(n) < 0.5).astype(float)
    y = 3 + x @ [1.5, 0.3] + 0.4 * t * (1 + 0.2 * x[:, 0]) + rng.normal(size=n) * 2
    return y, t, x


def test_batched_estimators_match_scalar_reference(data):
    y, t, x = data
    c, tr = t == 0, t == 1
    eff, se = difference_in_means(arm(y[c], x[c]), arm(y[tr], x[tr]))
    ref = welch(Moments.from_arrays(y[c]), Moments.from_arrays(y[tr]))
    assert eff[0] == pytest.approx(ref.effect, rel=1e-10)
    assert se[0] == pytest.approx(ref.se, rel=1e-10)

    eff, se = cuped_multi(arm(y[c], x[c]), arm(y[tr], x[tr]))
    ref_c = cuped(Moments.from_arrays(y[c], x[c]), Moments.from_arrays(y[tr], x[tr])).adjusted
    assert eff[0] == pytest.approx(ref_c.effect, rel=1e-9)
    assert se[0] == pytest.approx(ref_c.se, rel=1e-9)

    eff, se = lin_interacted(arm(y[c], x[c]), arm(y[tr], x[tr]))
    ref_l = lin(y, t, x)
    assert eff[0] == pytest.approx(ref_l.effect, rel=1e-9)
    assert se[0] == pytest.approx(ref_l.se, rel=0.03)  # superpopulation SE vs HC2: same to first order


def test_assignments_are_balanced():
    rng = np.random.default_rng(1)
    a = complete_assignment(rng, 101, 50)
    assert (a.sum(1) == 50).all()
    strata = np.repeat(np.arange(10), 10)
    s = stratified_assignment(rng, strata, 20)
    per_stratum = s.reshape(20, 10, 10).sum(2)
    assert (per_stratum == 5).all()


def test_simulation_recovers_injected_effect_with_valid_coverage():
    rng = np.random.default_rng(2)
    n = 2000
    signal = rng.gamma(1.5, 4.0, n)
    y = rng.poisson(signal).astype(float)
    cov = {"pre_mean_28": signal + rng.normal(0, 0.5, n), "forecast_p2": signal}
    out = simulate(y, cov, (0.0, 0.05), complete_assignment(rng, n, 4000))
    for name in ("diff_in_means", "cuped_pre_mean_28", "forecast_p2_lgbm", "forecast_p2_plus_pre_mean_lin"):
        null = summarise(*out.estimates[(name, 0.0)], out.truth[0.0])
        alt = summarise(*out.estimates[(name, 0.05)], out.truth[0.05])
        assert abs(null["bias"]) < 4 * null["bias_mc_se"]
        assert abs(alt["bias"]) < 4 * alt["bias_mc_se"]
        assert 0.035 <= null["rejection_rate"] <= 0.065
        assert 0.935 <= alt["coverage"] <= 0.965
    raw = summarise(*out.estimates[("diff_in_means", 0.05)], out.truth[0.05])
    adj = summarise(*out.estimates[("forecast_p2_lgbm", 0.05)], out.truth[0.05])
    assert adj["empirical_se"] < 0.8 * raw["empirical_se"]


def test_heterogeneous_multiplier_changes_truth_not_validity():
    rng = np.random.default_rng(3)
    n = 1500
    y = rng.gamma(2.0, 3.0, n)
    mult = np.where(np.arange(n) % 2 == 0, 1.5, 0.5)
    out = simulate(
        y, {"pre_mean_28": y + rng.normal(0, 2, n)}, (0.02,), complete_assignment(rng, n, 3000), mult
    )
    assert out.truth[0.02] == pytest.approx(0.02 * np.mean(y * mult))
    res = summarise(*out.estimates[("cuped_pre_mean_28", 0.02)], out.truth[0.02])
    assert abs(res["bias"]) < 4 * res["bias_mc_se"]
    assert 0.93 <= res["coverage"] <= 0.97


def test_missing_covariates_skip_their_estimators():
    rng = np.random.default_rng(4)
    y = rng.normal(10, 1, 200)
    out = simulate(y, {"pre_mean_28": y + rng.normal(size=200)}, (0.0,), complete_assignment(rng, 200, 10))
    names = {name for name, _ in out.estimates}
    assert names == {"diff_in_means", "cuped_pre_mean_28"}
