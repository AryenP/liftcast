"""Reconciliation algebra and covariance estimators on a tiny synthetic hierarchy (2 stores x 3 items)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from liftcast.fc.reconcile import (
    covariance,
    dense_covariance,
    dense_mint,
    reconcile,
    shrinkage_intensity,
    structural_weights,
    upper_block,
)
from liftcast.fc.synthetic import make_panel
from liftcast.fc.wrmsse import build_hierarchy

H, T = 4, 20
METHODS = ("wls_struct", "wls_var", "mint_shrink")


@pytest.fixture(scope="module")
def case():
    """Hierarchy, aggregation matrix, incoherent base forecasts and correlated, biased residuals."""
    panel = make_panel()
    hierarchy = build_hierarchy(panel.static)
    n = len(panel.static)
    A = upper_block(hierarchy.agg, n)
    n_a = A.shape[0]
    rng = np.random.default_rng(0)
    yhat_b = rng.gamma(3.0, 1.0, size=(n, H))
    yhat_a = (A @ yhat_b) * rng.uniform(0.8, 1.2, size=(n_a, H))
    loadings = rng.normal(size=(n_a + n, 3))
    R = (
        loadings @ rng.normal(size=(3, T))
        + rng.normal(size=(n_a + n, T))
        + 0.5 * rng.normal(size=(n_a + n, 1))
    )
    return hierarchy, A, yhat_a, yhat_b, R


def _agg_order(hierarchy, upper_rows: np.ndarray, bottom_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stack rows in ``hierarchy.agg`` order; row ``i`` of the bottom block is bottom series ``perm[i]``."""
    n = bottom_rows.shape[0]
    perm = hierarchy.agg[-n:].tocsr().indices
    return np.vstack([upper_rows, bottom_rows[perm]]), perm


def test_upper_block_checks_the_bottom_permutation(case) -> None:
    hierarchy, A, *_ = case
    n = A.shape[1]
    assert A.shape == (hierarchy.agg.shape[0] - n, n)
    perm = hierarchy.agg[-n:].tocsr().indices
    assert sorted(perm) == list(range(n)) and not np.array_equal(perm, np.arange(n))  # store-major panel
    np.testing.assert_array_equal(structural_weights(A)[-n:], 1.0)
    assert structural_weights(A)[0] == n  # the grand total
    with pytest.raises(ValueError, match="permutation"):
        upper_block(hierarchy.agg, n + 1)  # the last n + 1 rows cover a column twice


@pytest.mark.parametrize("method", METHODS)
def test_projection_path_matches_dense_textbook_mint(case, method) -> None:
    """One SPD solve of size n_a equals S (S'W^-1 S)^-1 S'W^-1 y_hat on the agg-ordered dense system."""
    hierarchy, A, yhat_a, yhat_b, R = case
    n_a, n = A.shape
    cov = covariance(method, A, R)
    out = reconcile(A, yhat_a, yhat_b, cov)

    yhat_agg, perm = _agg_order(hierarchy, yhat_a, yhat_b)
    idx = np.concatenate([np.arange(n_a), n_a + perm])
    W_agg = dense_covariance(cov)[np.ix_(idx, idx)]
    ref = dense_mint(hierarchy.agg.toarray(), W_agg, yhat_agg)
    np.testing.assert_allclose(out.bottom, ref[n_a:][np.argsort(perm)], atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(out.upper, ref[:n_a], atol=1e-8, rtol=1e-8)


def test_shrinkage_intensity_matches_the_pairwise_formula(case) -> None:
    *_, R = case
    Rc = R - R.mean(axis=1, keepdims=True)
    X = Rc / Rc.std(axis=1)[:, None]
    m, t = X.shape
    num = den = 0.0
    for i in range(m):
        for j in range(m):
            if i != j:
                w = X[i] * X[j]
                num += ((w - w.mean()) ** 2).sum() / (t * (t - 1))
                den += w.mean() ** 2
    lam = shrinkage_intensity(X)
    assert 0.0 < lam < 1.0
    assert lam == pytest.approx(min(max(num / den, 0.0), 1.0), abs=1e-12)
    # the production path adds the 2e-8 ridge to the variances before standardising
    assert covariance("mint_shrink", None, R).lam == pytest.approx(lam, abs=1e-6)
    assert shrinkage_intensity(np.random.default_rng(2).normal(size=(3, 400))) > 0.9  # independent rows


@pytest.mark.parametrize("method", ["wls_var", "mint_shrink"])
def test_parity_with_hierarchicalforecast_mintrace(case, method) -> None:
    """Same covariance conventions as hierarchicalforecast 1.5.3: wls_var is the uncentred mean
    square, mint_shrink the row-centred (T - 1) sample covariance with the Schafer-Strimmer lambda."""
    from hierarchicalforecast.methods import MinTrace

    hierarchy, A, yhat_a, yhat_b, R = case
    n_a, n = A.shape
    S = np.vstack([A.toarray(), np.eye(n)])
    y_in = np.random.default_rng(1).gamma(2.0, 1.0, size=(n_a + n, T))
    ref = MinTrace(method=method).fit_predict(
        S=S, y_hat=np.vstack([yhat_a, yhat_b]), y_insample=y_in, y_hat_insample=y_in - R
    )["mean"]
    out = reconcile(A, yhat_a, yhat_b, covariance(method, A, R))
    np.testing.assert_allclose(out.bottom, ref[n_a:], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(out.upper, ref[:n_a], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_reconciled_forecasts_are_coherent_and_coherent_input_is_unchanged(case, method) -> None:
    hierarchy, A, yhat_a, yhat_b, R = case
    cov = covariance(method, A, R)
    out = reconcile(A, yhat_a, yhat_b, cov)
    assert out.coherence_gap(A) < 1e-10 * np.abs(out.upper).max()
    assert np.abs(out.bottom - yhat_b).max() > 1e-3  # the incoherent base forecasts did move
    fixed = reconcile(A, A @ yhat_b, yhat_b, cov)
    np.testing.assert_allclose(fixed.bottom, yhat_b, atol=1e-10)
    np.testing.assert_allclose(fixed.upper, A @ yhat_b, atol=1e-10)


def test_bottom_up_returns_the_base_forecasts(case) -> None:
    hierarchy, A, yhat_a, yhat_b, R = case
    assert covariance("bottom_up", A) is None
    out = reconcile(A, yhat_a, yhat_b, None)
    np.testing.assert_array_equal(out.bottom, yhat_b)
    np.testing.assert_allclose(out.upper, A @ yhat_b)


def test_zero_residual_rows_are_floored_and_still_solve(case) -> None:
    hierarchy, A, yhat_a, yhat_b, R = case
    R = R.copy()
    R[[0, -1]] = 0.0
    for method in ("wls_var", "mint_shrink"):
        cov = covariance(method, A, R)
        assert cov.n_floored == 2
        assert np.isfinite(reconcile(A, yhat_a, yhat_b, cov).bottom).all()


def test_residual_windows_follow_the_expanding_rule() -> None:
    from liftcast.fc.models.reconciled import residual_windows, resolve_method

    assert [w.name for w in residual_windows(1829)] == []
    assert [w.name for w in residual_windows(1857)] == ["BT1"]
    assert [w.name for w in residual_windows(1885)] == ["BT1", "BT2"]
    assert [w.name for w in residual_windows(1913)] == ["BT1", "BT2", "BT3"]
    assert [w.name for w in residual_windows(1941)] == ["BT1", "BT2", "BT3", "BT4"]
    assert sum(w.horizon for w in residual_windows(1913)) == 84
    assert resolve_method("mint_shrink", 1829) == "wls_struct"
    assert resolve_method("wls_var", 1829) == "wls_struct"
    assert resolve_method("mint_shrink", 1857) == "mint_shrink"
    assert resolve_method("wls_struct", 1941) == "wls_struct"


def test_reconciled_specs_are_registered_with_the_base_hashes() -> None:
    from liftcast.fc.models.reconciled import BASES, SPECS, VARIANTS
    from liftcast.fc.registry import MODELS

    assert len(SPECS) == len(BASES) * len(VARIANTS) == 6
    for base, digest in BASES.items():
        assert MODELS[base].config_hash == digest
    for name, spec in SPECS.items():
        assert MODELS[name] is spec and spec.description
        assert spec.config["base_config"] == BASES[spec.config["base_model"]]
        assert spec.config["method"] in METHODS
        if spec.config["method"] == "wls_struct":
            assert spec.config["residuals"] == "none"
        else:
            assert spec.config["residuals"] == "expanding_backtests_before_window"
            assert spec.config["fallback"] == "wls_struct"
    assert len({spec.config_hash for spec in SPECS.values()}) == 6


def test_merge_diag_rows_replaces_only_this_model_and_window() -> None:
    from liftcast.fc.models.reconciled import merge_diag_rows

    existing = pd.DataFrame(
        [
            {"estimator_or_model": "A_MinT", "window": "BT1", "metric": "m", "value": 1.0},
            {"estimator_or_model": "A_MinT", "window": "BT2", "metric": "m", "value": 2.0},
            {"estimator_or_model": "B_MinT", "window": "BT1", "metric": "m", "value": 3.0},
        ]
    )
    new = [{"estimator_or_model": "A_MinT", "window": "BT1", "metric": "m", "value": 9.0}]
    merged = merge_diag_rows(existing, new, "A_MinT", "BT1")
    assert sorted((r["estimator_or_model"], r["window"], r["value"]) for r in merged) == [
        ("A_MinT", "BT1", 9.0),
        ("A_MinT", "BT2", 2.0),
        ("B_MinT", "BT1", 3.0),
    ]
    assert merge_diag_rows(None, new, "A_MinT", "BT1") == new
