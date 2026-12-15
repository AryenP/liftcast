"""Empirical-Bayes deconvolution, thinning and winner scoring (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, stats

from liftcast.exp import eb


def noisy(theta: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    se = rng.uniform(0.1, 0.4, theta.size)
    return theta + rng.normal(size=theta.size) * se, se


class TestPackageEffects:
    def test_two_arm_test_matches_log_odds_ratio(self):
        e = eb.package_effects(np.array([0, 0]), np.array([1000, 1200]), np.array([30, 24]))
        expected = np.log(30.5 / 970.5) - np.log(24.5 / 1176.5)
        assert e.lift == pytest.approx([expected, -expected], rel=1e-12)
        assert e.se[0] == pytest.approx(np.sqrt(1 / 30.5 + 1 / 970.5 + 1 / 24.5 + 1 / 1176.5), rel=1e-12)
        assert e.abs_lift[0] == pytest.approx(0.03 - 0.02)

    def test_comparator_is_the_pooled_other_packages(self):
        e = eb.package_effects(np.array([0, 0, 0]), np.array([100, 200, 300]), np.array([10, 30, 20]))
        assert e.lift[0] == pytest.approx(np.log(10.5 / 90.5) - np.log(50.5 / 450.5))

    def test_null_lifts_are_unbiased_with_honest_standard_errors(self):
        rng = np.random.default_rng(1)
        test = np.repeat(np.arange(20_000), 4)
        e = eb.package_effects(test, np.full(test.size, 1500), rng.binomial(1500, 0.015, test.size))
        assert abs(e.lift.mean()) < 0.005
        assert (e.lift / e.se).std() == pytest.approx(1.0, abs=0.03)

    def test_rejects_single_package_tests_and_bad_counts(self):
        with pytest.raises(ValueError, match="at least 2 packages"):
            eb.package_effects(np.array([0, 0, 1]), np.array([10, 10, 10]), np.array([1, 1, 1]))
        with pytest.raises(ValueError, match="clicks <= impressions"):
            eb.package_effects(np.array([0, 0]), np.array([10, 10]), np.array([11, 1]))


class TestThinning:
    def test_halves_sum_to_the_original(self):
        rng = np.random.default_rng(2)
        n = rng.integers(0, 5000, 2000)
        c = rng.binomial(n, 0.02)
        n_a, c_a, n_b, c_b = eb.thin(n, c, rng)
        assert (n_a + n_b == n).all() and (c_a + c_b == c).all()
        assert (c_a <= n_a).all() and (c_b <= n_b).all() and (c_a >= 0).all() and (c_b >= 0).all()

    def test_halves_are_binomial_and_uncorrelated_given_the_rate(self):
        rng = np.random.default_rng(3)
        p, n = 0.03, np.full(200_000, 2000)
        n_a, c_a, n_b, c_b = eb.thin(n, rng.binomial(n, p), rng)
        # Residuals about the known rate: uncorrelated across halves, each with binomial variance.
        r_a, r_b = c_a - n_a * p, c_b - n_b * p
        assert abs(np.corrcoef(r_a, r_b)[0, 1]) < 0.01
        assert r_a.var() == pytest.approx(1000 * p * (1 - p), rel=0.02)
        assert r_b.var() == pytest.approx(1000 * p * (1 - p), rel=0.02)

    def test_seed_names_one_split(self):
        test = np.repeat(np.arange(50), 3)
        n = np.full(150, 3000)
        c = np.random.default_rng(4).binomial(n, 0.02)
        first, second = eb.thinned_effects(test, n, c, 7), eb.thinned_effects(test, n, c, 7)
        assert np.array_equal(first[0].lift, second[0].lift) and np.array_equal(first[1].lift, second[1].lift)
        assert not np.array_equal(first[0].lift, eb.thinned_effects(test, n, c, 8)[0].lift)


class TestPosterior:
    def test_normal_prior_posterior_equals_closed_form(self):
        prior = eb.NormalMixture(np.ones(1), np.array([0.1]), np.array([0.3]))
        y, s = np.array([0.9, -0.4, 0.1]), np.array([0.2, 0.5, 0.05])
        post = prior.posterior(y, s)
        shrink = 0.09 / (0.09 + s**2)
        assert post.mean() == pytest.approx(0.1 + shrink * (y - 0.1), rel=1e-12)
        assert post.sd() == pytest.approx(np.sqrt(shrink) * s, rel=1e-9)
        assert post.prob_positive() == pytest.approx(stats.norm.sf(0, post.mean(), post.sd()), rel=1e-9)
        low, high = post.interval(0.90)
        assert low == pytest.approx(stats.norm.ppf(0.05, post.mean(), post.sd()), abs=1e-9)
        assert high == pytest.approx(stats.norm.ppf(0.95, post.mean(), post.sd()), abs=1e-9)
        marginal = stats.norm.logpdf(y, 0.1, np.sqrt(0.09 + s**2))
        assert prior.marginal_logpdf(y, s) == pytest.approx(marginal, rel=1e-12)

    @pytest.mark.parametrize("family", ["normal", "student_t", "scale_mixture", "npmle"])
    def test_posterior_mean_shrinks_toward_the_prior_mean(self, family):
        rng = np.random.default_rng(5)
        y, s = noisy(0.05 + 0.2 * rng.standard_t(5, 4000), rng)
        fit = eb.fit_prior(family, y, s)
        centre = float(np.sum(fit.prior.weights * fit.prior.means))
        new_y = np.array([-1.2, -0.3, 0.4, 1.0])
        mean = fit.posterior_mean(new_y, np.full(4, 0.3))
        assert (np.abs(mean - centre) < np.abs(new_y - centre)).all()
        assert (np.sign(mean - centre) == np.sign(new_y - centre)).all()
        # Noisier estimates are shrunk further.
        assert (np.abs(fit.posterior_mean(new_y, np.full(4, 0.6)) - centre) < np.abs(mean - centre)).all()

    def test_point_mass_posterior_and_predictive(self):
        prior = eb.NormalMixture(np.array([0.5, 0.5]), np.array([-1.0, 1.0]), np.zeros(2))
        post = prior.posterior([0.5], [1.0])
        weight = 1 / (1 + np.exp(-1.0))  # likelihood ratio exp(2 * 0.5 / 1) in favour of +1
        assert post.weights[0] == pytest.approx([1 - weight, weight])
        assert post.prob_positive()[0] == pytest.approx(weight)
        assert post.expected_loss()[0] == pytest.approx(1 - weight)
        predictive = post.predictive([0.5])
        assert np.exp(predictive.logpdf([0.2]))[0] == pytest.approx(
            (1 - weight) * stats.norm.pdf(0.2, -1, 0.5) + weight * stats.norm.pdf(0.2, 1, 0.5)
        )
        with pytest.raises(ValueError, match="predictive"):
            post.logpdf([0.2])

    def test_student_t_mixture_matches_numerical_convolution(self):
        prior = eb.student_t_mixture(0.05, 0.2, 4.0)
        for y, s in ((0.0, 0.1), (0.6, 0.25), (1.5, 0.3)):
            reference, _ = integrate.quad(
                lambda theta, y=y, s=s: stats.t.pdf(theta, 4.0, 0.05, 0.2) * stats.norm.pdf(y, theta, s),
                y - 12 * s, y + 12 * s, points=[0.05, y], limit=400,
            )  # fmt: skip
            assert np.exp(prior.marginal_logpdf([y], [s])[0]) == pytest.approx(reference, rel=2e-3)


class TestRecovery:
    """Simulate from a known prior, add known noise, and recover the prior's parameters."""

    def test_normal(self):
        rng = np.random.default_rng(10)
        y, s = noisy(rng.normal(0.05, 0.25, 20_000), rng)
        fit = eb.fit_normal(y, s)
        assert fit.converged
        assert fit.params["mean"] == pytest.approx(0.05, abs=0.01)
        assert fit.params["sd"] == pytest.approx(0.25, rel=0.05)

    def test_student_t(self):
        rng = np.random.default_rng(11)
        y, s = noisy(0.02 + 0.2 * rng.standard_t(4, 20_000), rng)
        fit = eb.fit_student_t(y, s)
        assert fit.params["loc"] == pytest.approx(0.02, abs=0.01)
        assert fit.params["scale"] == pytest.approx(0.2, rel=0.1)
        assert 2.8 < fit.params["df"] < 6.0
        assert fit.loglik > eb.fit_normal(y, s).loglik + 20

    def test_student_t_reports_the_bound_for_normal_effects(self):
        rng = np.random.default_rng(12)
        y, s = noisy(rng.normal(0.0, 0.25, 8000), rng)
        assert eb.fit_student_t(y, s).params["df"] > 25

    def test_scale_mixture(self):
        rng = np.random.default_rng(13)
        wide = rng.random(20_000) < 0.3
        y, s = noisy(rng.normal(size=20_000) * np.where(wide, 0.5, 0.08), rng)
        fit = eb.fit_scale_mixture(y, s)
        assert fit.params["weight_narrow"] == pytest.approx(0.7, abs=0.06)
        assert fit.params["sd_narrow"] == pytest.approx(0.08, abs=0.025)
        assert fit.params["sd_wide"] == pytest.approx(0.5, rel=0.1)

    def test_npmle_recovers_a_two_point_prior(self):
        rng = np.random.default_rng(14)
        theta = np.where(rng.random(8000) < 0.25, 0.8, -0.2)
        y, s = noisy(theta, rng)
        fit = eb.fit_npmle(y, s)
        grid, mass = fit.prior.means, fit.prior.weights
        assert mass[np.abs(grid - 0.8) < 0.15].sum() == pytest.approx(0.25, abs=0.04)
        assert mass[np.abs(grid + 0.2) < 0.15].sum() == pytest.approx(0.75, abs=0.04)
        assert fit.loglik >= eb.fit_normal(y, s).loglik

    def test_weights_reproduce_duplicated_rows(self):
        rng = np.random.default_rng(15)
        y, s = noisy(rng.normal(0, 0.3, 600), rng)
        counts = rng.integers(0, 3, 600).astype(float)
        weighted = eb.fit_normal(y, s, counts)
        repeated = eb.fit_normal(np.repeat(y, counts.astype(int)), np.repeat(s, counts.astype(int)))
        assert weighted.params["sd"] == pytest.approx(repeated.params["sd"], rel=1e-4)
        assert weighted.loglik == pytest.approx(repeated.loglik, rel=1e-8)

    def test_unknown_family_and_bad_inputs(self):
        with pytest.raises(ValueError, match="unknown prior family"):
            eb.fit_prior("laplace", [0.1, 0.2], [0.1, 0.1])
        with pytest.raises(ValueError, match="positive"):
            eb.fit_normal([0.1, 0.2], [0.1, 0.0])
        with pytest.raises(ValueError, match="strictly increasing"):
            eb.fit_npmle([0.1, 0.2], [0.1, 0.1], grid=[0.0, 0.0])


def simulate_tests(seed: int, n_tests: int = 3000, arms: int = 4, n: int = 3000):
    """Tests whose packages have log-odds ``logit(0.015) + theta``, ``theta ~ 0.15 t_4``."""
    rng = np.random.default_rng(seed)
    test = np.repeat(np.arange(n_tests), arms)
    theta = 0.15 * rng.standard_t(4, test.size)
    p = 1 / (1 + np.exp(-(np.log(0.015 / 0.985) + theta)))
    impressions = np.full(test.size, n)
    return test, impressions, rng.binomial(impressions, p)


class TestWinners:
    def test_winner_is_the_largest_lift_with_ties_to_the_first_row(self):
        effects = eb.Effects(
            np.array([0, 0, 0, 1, 1]),
            np.array([0.1, 0.3, 0.3, -0.2, -0.5]),
            np.ones(5),
            np.zeros(5),
            np.ones(5),
        )
        assert eb.winner_rows(effects).tolist() == [1, 3]

    @pytest.mark.parametrize("family", ["normal", "student_t", "scale_mixture", "npmle"])
    def test_shrinkage_beats_naive_on_simulated_winners(self, family):
        test, n, c = simulate_tests(20)
        half_a, half_b = eb.thinned_effects(test, n, c, seed=1)
        naive = eb.score_winners(half_a, half_b, None)
        shrunk = eb.score_winners(half_a, half_b, eb.fit_prior(family, half_a.lift, half_a.se))
        assert np.array_equal(naive.row, shrunk.row)
        assert shrunk.squared_error.mean() < 0.8 * naive.squared_error.mean()
        # Winner's curse: naive winners replicate far below their half-A lift; shrunk ones do not.
        naive_gap = (naive.prediction - naive.target).mean()
        assert naive_gap > 0.1
        assert abs((shrunk.prediction - shrunk.target).mean()) < 0.25 * naive_gap
        assert shrunk.covered.mean() == pytest.approx(0.90, abs=0.03)
        assert naive.covered.mean() < shrunk.covered.mean()

    def test_naive_scores_are_the_half_a_estimates(self):
        test, n, c = simulate_tests(21, n_tests=200)
        half_a, half_b = eb.thinned_effects(test, n, c, seed=2)
        naive = eb.score_winners(half_a, half_b, None)
        assert np.array_equal(naive.prediction, half_a.lift[naive.row])
        assert np.array_equal(naive.target, half_b.lift[naive.row])
        z = naive.naive / naive.naive_se
        assert naive.p_value == pytest.approx(2 * stats.norm.sf(np.abs(z)))
        assert naive.prob_positive == pytest.approx(stats.norm.cdf(z))


class TestBootstrapSums:
    def test_resampled_sums_have_the_right_mean_and_spread(self):
        rng = np.random.default_rng(30)
        per_test = rng.normal(1.0, 2.0, (400, 2))
        sums = eb.bootstrap_sums(per_test, reps=4000, seed=0)
        assert sums.shape == (4000, 2)
        assert sums.mean(axis=0) == pytest.approx(per_test.sum(axis=0), abs=4.0)
        assert sums.std(axis=0) == pytest.approx(per_test.std(axis=0) * np.sqrt(400), rel=0.06)
        assert np.array_equal(sums, eb.bootstrap_sums(per_test, reps=4000, seed=0))

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError, match="two-dimensional"):
            eb.bootstrap_sums(np.ones(5), 10, 0)
