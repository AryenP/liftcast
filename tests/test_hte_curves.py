"""Policy-value curve and calibration deciles of scripts/p6_curves.py (synthetic data only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from liftcast.hte import metrics as m

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
E = 0.85


def load_curves():
    spec = importlib.util.spec_from_file_location("p6_curves", SCRIPTS / "p6_curves.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["p6_curves"] = module
    spec.loader.exec_module(module)
    return module


curves = load_curves()


def true_uplift(x: np.ndarray) -> np.ndarray:
    return 0.02 + 0.25 * x**2


def make_data(seed: int, n: int = 60_000, exact: bool = True):
    """Randomised 85/15 experiment; the score is the true uplift (``exact``) or noisy."""
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    t = (rng.random(n) < E).astype(np.int8)
    tau = true_uplift(x)
    y = (rng.random(n) < 0.05 + 0.10 * x + tau * t).astype(np.int8)
    score = tau if exact else tau + rng.normal(scale=0.05, size=n)
    bucket = rng.integers(0, 40, n)
    return y, score, t, bucket


class TestPolicyCurve:
    def test_matches_policy_value_at_every_depth_and_treat_all_at_100(self):
        y, score, t, _ = make_data(0)
        curve = curves.policy_curve(y, score, t, propensity=E)
        assert curve.shape == (20,)
        for j, k in enumerate(curves.FRACTIONS[:-1]):
            assert curve[j] == pytest.approx(
                m.policy_value(y, score, t, k=float(k), propensity=E).top_k, rel=1e-12
            )
        reference = m.policy_value(y, score, t, propensity=E)
        assert curve[-1] == pytest.approx(reference.treat_all, rel=1e-12)
        assert curves.FRACTIONS[-1] == 1.0

    def test_a_good_score_beats_treat_none_at_every_depth_and_random_at_the_top(self):
        y, score, t, _ = make_data(1)
        rng = np.random.default_rng(9)
        good = curves.policy_curve(y, score, t, propensity=E)
        random = curves.policy_curve(y, rng.random(y.size), t, propensity=E)
        reference = m.policy_value(y, score, t, propensity=E)
        assert (good > reference.treat_none).all()
        assert good[3] > random[3]  # top 20%

    def test_replicates_from_band_sums_match_the_point_and_cover_it(self):
        y, score, t, bucket = make_data(2)
        labels, sums = curves.group_sums(
            y, score, t, bucket, edges=curves.rank_edges(y.size, curves.FRACTIONS)
        )
        assert sums.shape == (40, 21, 6) and sums[:, -1].sum() == 0  # nothing lies past position n
        sums = sums[:, :20]
        pooled = curves.policy_from_sums(sums.sum(axis=0), propensity=E)
        np.testing.assert_allclose(
            pooled["curve"], curves.policy_curve(y, score, t, propensity=E), rtol=1e-12
        )
        reference = m.policy_value(y, score, t, propensity=E)
        assert pooled["treat_all"] == pytest.approx(reference.treat_all) and pooled[
            "treat_none"
        ] == pytest.approx(reference.treat_none)
        weights = m.bootstrap_weights(40, 50, 0)
        reps = curves.policy_from_sums(np.tensordot(weights, sums, axes=1), propensity=E)
        assert reps["curve"].shape == (50, 20) and reps["treat_all"].shape == (50,)
        np.testing.assert_allclose(reps["curve"][:, -1], reps["treat_all"], rtol=1e-12)
        low, high = m.percentile_interval(reps["curve"])
        assert (low <= pooled["curve"]).all() and (pooled["curve"] <= high).all()

    def test_ties_split_by_row_order_separate_the_arms_but_the_fixed_random_order_does_not(self):
        # One score for 40% of the users, file laid out treated-first as in the Criteo CSV: a rank cut
        # inside the block then puts one arm on each side. Decile 10 and the 90% policy cut sit in it.
        rng = np.random.default_rng(11)
        n = 100_000
        t = np.r_[np.ones(85_000, dtype=np.int8), np.zeros(15_000, dtype=np.int8)]
        y = (rng.random(n) < 0.04 + 0.01 * t).astype(np.int8)  # the same +0.01 effect everywhere
        score = rng.random(n)
        score[rng.random(n) < 0.4] = 0.5
        bucket = rng.integers(0, 40, n)
        by_row = np.argsort(score, kind="stable")[::-1]
        edges = curves.rank_edges(n, np.arange(1, 10) / 10)
        _, bad = curves.group_sums(y, score, t, bucket, edges=edges, order=by_row)
        _, good = curves.group_sums(y, score, t, bucket, edges=edges)
        share_bad = bad.sum(axis=0)[:, 2] / bad.sum(axis=0)[:, 0]
        share_good = good.sum(axis=0)[:, 2] / good.sum(axis=0)[:, 0]
        assert share_bad.max() > 0.95 or share_bad.min() < 0.6  # arms separated somewhere
        assert np.abs(share_good - 0.85).max() < 0.03
        obs_good = curves.calibration(good.sum(axis=0))["obs"]
        assert np.abs(obs_good - 0.01).max() < 0.02
        # The policy value is a Horvitz-Thompson estimate and stays close to the truth under the fixed order.
        curve = curves.policy_curve(y, score, t, propensity=E)
        assert np.abs(curve - (0.04 + 0.01 * curves.FRACTIONS)).max() < 0.004


class TestCalibration:
    def test_decile_sums_partition_the_sample_from_the_top(self):
        y, score, t, bucket = make_data(3, n=10_000)
        labels, sums = curves.decile_sums(y, score, t, bucket)
        assert sums.shape == (labels.size, 10, 6) and labels.size == 40
        pooled = sums.sum(axis=0)
        np.testing.assert_array_equal(pooled[:, 0], 1_000)
        assert pooled[:, 2].sum() == t.sum() and pooled[:, 3].sum() == y[t == 1].sum()
        assert pooled[:, 4].sum() == (t == 0).sum() and pooled[:, 5].sum() == y[t == 0].sum()
        pred = pooled[:, 1] / pooled[:, 0]
        assert (np.diff(pred) < 0).all()  # decile 0 holds the highest scores
        top = np.argsort(score, kind="stable")[::-1][:1_000]
        assert pooled[0, 1] == pytest.approx(score[top].sum())
        assert pooled[0, 3] == y[top][t[top] == 1].sum()

    def test_slope_near_one_when_the_score_is_the_true_uplift(self):
        y, score, t, bucket = make_data(4, n=400_000)
        _, sums = curves.decile_sums(y, score, t, bucket)
        cal = curves.calibration(sums.sum(axis=0))
        assert cal["slope"] == pytest.approx(1.0, abs=0.15)
        assert abs(cal["intercept"]) < 0.02
        assert np.abs(cal["obs"] - cal["pred"]).max() < 0.03
        # Observed in a decile is the plain difference of arm means inside it.
        top = np.argsort(score, kind="stable")[::-1][: y.size // 10]
        assert cal["obs"][0] == pytest.approx(y[top][t[top] == 1].mean() - y[top][t[top] == 0].mean())
        # The overall observed uplift is the treated-minus-control visit rate of everyone.
        assert cal["overall"] == pytest.approx(y[t == 1].mean() - y[t == 0].mean())

    def test_slope_shrinks_for_a_noisy_score_and_is_near_zero_for_noise(self):
        y, score, t, bucket = make_data(5, n=200_000, exact=False)
        _, sums = curves.decile_sums(y, score, t, bucket)
        assert 0.3 < curves.calibration(sums.sum(axis=0))["slope"] < 0.9
        noise = np.random.default_rng(1).random(y.size)
        _, sums = curves.decile_sums(y, noise, t, bucket)
        assert abs(curves.calibration(sums.sum(axis=0))["slope"]) < 0.2

    def test_replicates_broadcast(self):
        y, score, t, bucket = make_data(6, n=20_000)
        _, sums = curves.decile_sums(y, score, t, bucket)
        weights = m.bootstrap_weights(40, 30, 0)
        reps = curves.calibration(np.tensordot(weights, sums, axes=1))
        assert (
            reps["pred"].shape == (30, 10) and reps["slope"].shape == (30,) and reps["overall"].shape == (30,)
        )
        low, high = m.percentile_interval(reps["slope"])
        assert low < curves.calibration(sums.sum(axis=0))["slope"] < high


class TestRows:
    def test_curve_rows_cover_the_curve_and_the_deciles(self):
        y, score, t, bucket = make_data(7, n=30_000)
        rows = curves.curve_rows(y, score, t, bucket, learner="toy", n_boot=20, seed=0, note="test")
        metrics = {row["metric"] for row in rows}
        assert {f"policy_value_top{k:02d}" for k in range(5, 101, 5)} <= metrics
        assert {"policy_value_treat_all", "policy_value_treat_none", "policy_value_peak_fraction"} <= metrics
        assert {
            f"calib_decile_{d:02d}_{kind}" for d in range(1, 11) for kind in ("pred", "obs", "n")
        } <= metrics
        assert {"calib_slope", "calib_intercept", "calib_overall_obs", "calib_worst_gap"} <= metrics
        by_metric = {row["metric"]: row for row in rows}
        reference = m.policy_value(y, score, t, propensity=E)
        assert by_metric["policy_value_top100"]["value"] == pytest.approx(1000 * reference.treat_all)
        assert by_metric["policy_value_top20"]["value"] == pytest.approx(1000 * reference.top_k)
        assert by_metric["policy_value_top20"]["ci_low"] < by_metric["policy_value_top20"]["value"]
        assert by_metric["policy_value_top20"]["value"] < by_metric["policy_value_top20"]["ci_high"]
        assert all(
            row["estimator_or_model"] == "toy" and row["subset"] == "test_buckets_700-999" for row in rows
        )
        assert by_metric["calib_decile_01_n"]["value"] == 3_000
