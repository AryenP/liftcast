"""Unit, parity and property tests for the estimator core (synthetic data only)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import statsmodels.api as sm
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from liftcast.exp import batch
from liftcast.exp.cuped import ancova, cuped, cuped_from_arrays, lin
from liftcast.exp.delta import naive_ratio_se, ratio_test
from liftcast.exp.multiple import benjamini_hochberg, holm
from liftcast.exp.power import mde, power, sample_size
from liftcast.exp.srm import srm_test
from liftcast.exp.suffstats import Moments, RatioMoments
from liftcast.exp.welch import welch, welch_from_arrays


def make_experiment(seed: int, n: int = 4000, effect: float = 0.3, k: int = 2, share: float = 0.4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, k))
    t = (rng.random(n) < share).astype(float)
    y = 1.0 + effect * t + x @ np.linspace(1.0, 0.5, k) + rng.normal(size=n) * (1 + 0.5 * t)
    return y, t, x


def arms(y, t, x=None):
    c, tr = t == 0, t == 1
    if x is None:
        return Moments.from_arrays(y[c]), Moments.from_arrays(y[tr])
    return Moments.from_arrays(y[c], x[c]), Moments.from_arrays(y[tr], x[tr])


class TestParityWithStatsmodels:
    """Gate G3 on synthetic data: estimates and SEs equal statsmodels OLS with HC2 errors."""

    def test_welch_equals_hc2(self):
        y, t, _ = make_experiment(1)
        est = welch(*arms(y, t))
        ref = sm.OLS(y, sm.add_constant(t)).fit(cov_type="HC2")
        assert est.effect == pytest.approx(ref.params[1], rel=1e-10)
        assert est.se == pytest.approx(ref.bse[1], rel=1e-10)

    def test_cuped_point_estimate_equals_ancova(self):
        y, t, x = make_experiment(2)
        res = cuped(*arms(y, t, x))
        design = np.column_stack([np.ones_like(t), t, x - x.mean(0)])
        ref = sm.OLS(y, design).fit(cov_type="HC2")
        assert res.adjusted.effect == pytest.approx(ref.params[1], rel=1e-10)
        # CUPED's SE treats theta as fixed; it agrees with HC2 to first order, not exactly.
        assert res.adjusted.se == pytest.approx(ref.bse[1], rel=5e-3)

    def test_ancova_and_lin_equal_hc2(self):
        y, t, x = make_experiment(3)
        xc = x - x.mean(0)
        ref_a = sm.OLS(y, np.column_stack([np.ones_like(t), t, xc])).fit(cov_type="HC2")
        ref_l = sm.OLS(y, np.column_stack([np.ones_like(t), t, xc, xc * t[:, None]])).fit(cov_type="HC2")
        for est, ref in ((ancova(y, t, x), ref_a), (lin(y, t, x), ref_l)):
            assert est.effect == pytest.approx(ref.params[1], rel=1e-10)
            assert est.se == pytest.approx(ref.bse[1], rel=1e-10)


class TestWelch:
    def test_matches_scipy_statistic(self):
        y, t, _ = make_experiment(4)
        est = welch_from_arrays(y[t == 0], y[t == 1])
        ref = stats.ttest_ind(y[t == 1], y[t == 0], equal_var=False)
        assert est.effect / est.se == pytest.approx(ref.statistic, rel=1e-10)

    def test_interval_and_relative_lift(self):
        est = welch(Moments(1000, 100.0, 100.0), Moments(1000, 120.0, 120.0))
        assert est.ci_low < est.effect < est.ci_high
        assert est.rel_effect == pytest.approx(0.2)
        assert est.rel_ci_low < 0.2 < est.rel_ci_high

    def test_relative_lift_undefined_for_zero_control_mean(self):
        est = welch(Moments(10, 0.0, 5.0), Moments(10, 3.0, 5.0))
        assert math.isnan(est.rel_effect)

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
    def test_rejects_bad_alpha(self, alpha):
        with pytest.raises(ValueError, match="alpha"):
            welch(Moments(10, 1.0, 5.0), Moments(10, 3.0, 5.0), alpha=alpha)

    def test_rejects_tiny_arm(self):
        with pytest.raises(ValueError, match="at least 2"):
            welch(Moments(1, 1.0, 1.0), Moments(10, 3.0, 5.0))


class TestCuped:
    def test_noise_covariate_gives_no_reduction(self):
        rng = np.random.default_rng(5)
        y, t, _ = make_experiment(5, n=20000)
        res = cuped(*arms(y, t, rng.normal(size=y.size)))
        assert abs(res.theta[0]) < 0.05
        assert abs(res.variance_reduction) < 0.01

    def test_perfect_covariate_removes_all_variance(self):
        rng = np.random.default_rng(6)
        base = rng.normal(size=5000)
        t = (rng.random(5000) < 0.5).astype(float)
        y = base + 0.25 * t  # outcome is the covariate plus a constant effect
        res = cuped(*arms(y, t, base))
        assert res.theta[0] == pytest.approx(1.0)
        assert res.adjusted.effect == pytest.approx(0.25)
        assert res.adjusted.se < 1e-6
        assert res.rho2 == pytest.approx(1.0)

    def test_variance_reduction_tracks_rho_squared(self):
        rng = np.random.default_rng(7)
        n, rho = 200_000, 0.6
        x = rng.normal(size=n)
        y = rho * x + math.sqrt(1 - rho**2) * rng.normal(size=n)
        t = (rng.random(n) < 0.5).astype(float)
        res = cuped(*arms(y, t, x))
        assert res.variance_reduction == pytest.approx(rho**2, abs=0.01)
        assert res.rho2 == pytest.approx(rho**2, abs=0.01)

    def test_unbiased_and_calibrated_over_many_draws(self):
        estimates, covered = [], 0
        for seed in range(400):
            y, t, x = make_experiment(1000 + seed, n=800, effect=0.3)
            est = cuped(*arms(y, t, x)).adjusted
            estimates.append(est.effect)
            covered += est.ci_low <= 0.3 <= est.ci_high
        assert np.mean(estimates) == pytest.approx(0.3, abs=0.01)
        assert 0.92 <= covered / 400 <= 0.98

    def test_requires_covariates(self):
        with pytest.raises(ValueError, match="covariates"):
            cuped(Moments(10, 1.0, 5.0), Moments(10, 3.0, 5.0))

    def test_array_wrapper_matches(self):
        y, t, x = make_experiment(8)
        a = cuped(*arms(y, t, x)).adjusted
        b = cuped_from_arrays(y[t == 0], y[t == 1], x[t == 0], x[t == 1]).adjusted
        assert a == b

    def test_regression_rejects_non_binary_treatment(self):
        y, t, x = make_experiment(9)
        with pytest.raises(ValueError, match="0/1"):
            lin(y, t * 2, x)


finite = st.floats(-50, 50, allow_nan=False, allow_infinity=False)


class TestProperties:
    @given(seed=st.integers(0, 10_000), shift=finite)
    @settings(max_examples=40, deadline=None)
    def test_adding_a_constant_to_y_changes_nothing(self, seed, shift):
        y, t, x = make_experiment(seed, n=300)
        a, b = cuped(*arms(y, t, x)), cuped(*arms(y + shift, t, x))
        assert a.adjusted.effect == pytest.approx(b.adjusted.effect, abs=1e-8)
        assert a.adjusted.se == pytest.approx(b.adjusted.se, rel=1e-6)
        assert welch(*arms(y, t)).effect == pytest.approx(welch(*arms(y + shift, t)).effect, abs=1e-8)

    @given(seed=st.integers(0, 10_000))
    @settings(max_examples=40, deadline=None)
    def test_unit_order_does_not_matter(self, seed):
        y, t, x = make_experiment(seed, n=300)
        perm = np.random.default_rng(seed).permutation(y.size)
        a, b = cuped(*arms(y, t, x)).adjusted, cuped(*arms(y[perm], t[perm], x[perm])).adjusted
        assert a.effect == pytest.approx(b.effect, rel=1e-9, abs=1e-12)
        assert a.se == pytest.approx(b.se, rel=1e-9)

    @given(seed=st.integers(0, 10_000))
    @settings(max_examples=25, deadline=None)
    def test_moments_are_additive(self, seed):
        y, _, x = make_experiment(seed, n=200)
        whole = Moments.from_arrays(y, x)
        parts = Moments.from_arrays(y[:80], x[:80]) + Moments.from_arrays(y[80:], x[80:])
        assert parts.mean == pytest.approx(whole.mean)
        assert parts.var == pytest.approx(whole.var)
        np.testing.assert_allclose(parts.scatter_xx, whole.scatter_xx, rtol=1e-9, atol=1e-9)


class TestMomentsValidation:
    def test_rejects_nan(self):
        with pytest.raises(ValueError, match="NaN"):
            Moments.from_arrays([1.0, float("nan")])

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError, match="rows"):
            Moments.from_arrays([1.0, 2.0], [[1.0], [2.0], [3.0]])

    def test_rejects_2d_outcome(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            Moments.from_arrays([[1.0, 2.0]])


class TestDelta:
    @staticmethod
    def clustered(seed: int, n_users: int = 3000):
        """Users with a varying number of visits and a user-level conversion propensity."""
        rng = np.random.default_rng(seed)
        visits = rng.poisson(3, n_users) + 1
        propensity = rng.beta(1, 6, n_users)
        return rng.binomial(visits, propensity).astype(float), visits.astype(float)

    def test_delta_se_matches_bootstrap(self):
        num_c, den_c = self.clustered(1)
        num_t, den_t = self.clustered(2)
        est = ratio_test(RatioMoments.from_arrays(num_c, den_c), RatioMoments.from_arrays(num_t, den_t))
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(2000):
            i, j = rng.integers(0, num_c.size, num_c.size), rng.integers(0, num_t.size, num_t.size)
            draws.append(num_t[j].sum() / den_t[j].sum() - num_c[i].sum() / den_c[i].sum())
        assert est.se == pytest.approx(np.std(draws, ddof=1), rel=0.05)

    def test_naive_se_understates_clustered_variance(self):
        num_c, den_c = self.clustered(3)
        num_t, den_t = self.clustered(4)
        c, t = RatioMoments.from_arrays(num_c, den_c), RatioMoments.from_arrays(num_t, den_t)
        assert naive_ratio_se(c, t) < ratio_test(c, t).se

    def test_zero_denominator_raises(self):
        zero = RatioMoments.from_arrays([0.0, 0.0], [0.0, 0.0])
        with pytest.raises(ValueError, match="denominator"):
            ratio_test(zero, zero)


class TestSrm:
    def test_balanced_split_passes(self):
        res = srm_test([50_000, 50_100])
        assert not res.mismatch
        assert res.p_value == pytest.approx(stats.chisquare([50_000, 50_100]).pvalue)

    def test_detects_mismatch_against_design(self):
        assert srm_test([85_000, 16_000], design=[0.85, 0.15]).mismatch
        assert not srm_test([85_000, 15_000], design=[0.85, 0.15]).mismatch

    @pytest.mark.parametrize("counts,design", [([5], None), ([1, -1], None), ([1, 2], [1, 0]), ([1, 2], [1])])
    def test_validation(self, counts, design):
        with pytest.raises(ValueError):
            srm_test(counts, design)


class TestPower:
    def test_round_trip(self):
        n = sample_size(0.01, 0.15 * 0.85, power=0.8)
        assert power(0.01, n, 0.15 * 0.85) == pytest.approx(0.8, abs=1e-6)
        assert mde(n, 0.15 * 0.85) == pytest.approx(0.01, rel=1e-6)

    def test_variance_reduction_scales_sample_size(self):
        base = sample_size(0.01, 1.0)
        assert sample_size(0.01, 1.0, rho2=0.36) == pytest.approx(base * 0.64)

    def test_unequal_split_costs_sample(self):
        assert sample_size(0.01, 1.0, treat_share=0.85) > sample_size(0.01, 1.0)

    def test_matches_simulation(self):
        rng = np.random.default_rng(0)
        n, effect, hits = 2000, 0.1, 0
        for _ in range(2000):
            c, t = rng.normal(0, 1, n // 2), rng.normal(effect, 1, n // 2)
            hits += welch_from_arrays(c, t).significant
        assert hits / 2000 == pytest.approx(power(effect, n, 1.0), abs=0.03)

    @pytest.mark.parametrize("kwargs", [{"alpha": 0}, {"rho2": 1.0}, {"treat_share": 1.0}])
    def test_validation(self, kwargs):
        with pytest.raises(ValueError):
            sample_size(0.1, 1.0, **kwargs)


class TestMultiple:
    def test_holm_known_values(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_bh_known_values(self):
        np.testing.assert_allclose(benjamini_hochberg([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])

    def test_adjusted_never_below_raw_and_capped(self):
        p = np.array([0.2, 0.9, 0.5, 0.001])
        for fn in (holm, benjamini_hochberg):
            adj = fn(p)
            assert (adj >= p - 1e-15).all()
            assert (adj <= 1).all()

    def test_rejects_invalid(self):
        with pytest.raises(ValueError):
            holm([0.5, 1.2])


class TestBatchMatchesScalar:
    """The vectorised simulation path must equal the scalar reference implementations."""

    def test_welch_cuped_delta(self):
        y, t, x = make_experiment(11, k=1)
        x = x[:, 0]
        c, tr = t == 0, t == 1

        def s(a):
            return np.array([a.sum()])

        n_c, n_t = np.array([c.sum()], float), np.array([tr.sum()], float)
        eff, se = batch.welch_batch(n_c, s(y[c]), s(y[c] ** 2), n_t, s(y[tr]), s(y[tr] ** 2))
        ref = welch(*arms(y, t))
        assert eff[0] == pytest.approx(ref.effect, rel=1e-12)
        assert se[0] == pytest.approx(ref.se, rel=1e-12)
        assert batch.two_sided_p(eff, se)[0] == pytest.approx(ref.p_value, rel=1e-9)

        eff, se, theta = batch.cuped_batch(
            n_c, s(y[c]), s(y[c] ** 2), s(x[c]), s(x[c] ** 2), s(x[c] * y[c]),
            n_t, s(y[tr]), s(y[tr] ** 2), s(x[tr]), s(x[tr] ** 2), s(x[tr] * y[tr]),
        )  # fmt: skip
        ref_c = cuped(*arms(y, t, x))
        assert eff[0] == pytest.approx(ref_c.adjusted.effect, rel=1e-10)
        assert se[0] == pytest.approx(ref_c.adjusted.se, rel=1e-10)
        assert theta[0] == pytest.approx(ref_c.theta[0], rel=1e-10)

        num_c, den_c = TestDelta.clustered(1)
        num_t, den_t = TestDelta.clustered(2)
        ref_d = ratio_test(RatioMoments.from_arrays(num_c, den_c), RatioMoments.from_arrays(num_t, den_t))
        eff, se = batch.delta_batch(
            np.array([num_c.size], float), s(num_c), s(den_c), s(num_c**2), s(den_c**2), s(num_c * den_c),
            np.array([num_t.size], float), s(num_t), s(den_t), s(num_t**2), s(den_t**2), s(num_t * den_t),
        )  # fmt: skip
        assert eff[0] == pytest.approx(ref_d.effect, rel=1e-12)
        assert se[0] == pytest.approx(ref_d.se, rel=1e-12)

    def test_srm_batch_matches_scalar(self):
        p = batch.srm_p_batch(np.array([15_200.0]), np.array([84_800.0]), 0.85)
        assert p[0] == pytest.approx(srm_test([84_800, 15_200], design=[0.85, 0.15]).p_value, rel=1e-9)

    def test_degenerate_sample_gives_nan_p(self):
        assert np.isnan(batch.two_sided_p(np.array([0.0]), np.array([0.0]))[0])
