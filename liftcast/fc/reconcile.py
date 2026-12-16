"""Hierarchical forecast reconciliation of the MinT family at M5 scale.

Notation: ``n`` bottom series, ``n_a`` aggregate nodes, ``m = n_a + n`` nodes in all. ``A`` is the
``(n_a, n)`` 0/1 matrix that sums bottom series into aggregates, so the summing matrix is
``S = [A; I]`` and coherence means ``J y = 0`` with ``J = [I, -A]``. Base forecasts ``y_hat`` stack
the aggregate forecasts over the bottom ones.

The MinT reconciliation (Wickramasuriya, Athanasopoulos and Hyndman, 2019) with error covariance
``W`` is ``S (S' W^-1 S)^-1 S' W^-1 y_hat``. The same vector is the projection
``y_hat - W J' (J W J')^-1 J y_hat``, which never inverts ``W`` or forms an ``n x n`` matrix. With
``W = D + F F'`` (``D`` diagonal, ``F`` an ``(m, T)`` factor) the only dense object is
``J W J' = D_a + A D_b A' + E E'`` with ``E = F_a - A F_b``, an ``(n_a, n_a)`` SPD matrix: one
Cholesky factorisation of 12,350 x 12,350 for M5. With ``mu = (J W J')^-1 (y_hat_a - A y_hat_b)``::

    bottom = y_hat_b + D_b A' mu - F_b (E' mu)
    upper  = y_hat_a - D_a mu   - F_a (E' mu)

and ``upper == A @ bottom`` up to rounding. The covariance estimators follow hierarchicalforecast
1.5.3 (tests check parity): ``wls_struct`` uses ``D = diag(S 1)``; ``wls_var`` uses the uncentred
mean squared residual; ``mint_shrink`` shrinks the sample covariance (row-centred, ``T - 1``) toward
its diagonal with the Schafer-Strimmer intensity ``lambda`` computed on the correlation scale. The
sums over pairs that ``lambda`` needs are written with the ``(T, T)`` Gram matrix of the
standardised residuals, so the cost is ``O(m T^2)`` and no ``m x m`` matrix is formed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse

METHODS = ("bottom_up", "wls_struct", "wls_var", "mint_shrink")
RIDGE = 2e-8  # added to every variance, as hierarchicalforecast does
FLOOR_REL = 1e-6  # variances below this fraction of the median are raised to it
_BLOCK = 1024


@dataclass(frozen=True)
class Covariance:
    """``W = diag(d) + factor @ factor.T`` plus what was estimated along the way.

    Attributes
    ----------
    d : numpy.ndarray
        ``(m,)`` diagonal.
    factor : numpy.ndarray or None
        ``(m, T)`` low-rank factor, ``None`` for a diagonal ``W``.
    lam : float or None
        Shrinkage intensity (``mint_shrink`` only).
    n_floored : int
        Number of variances raised to the floor.
    """

    d: np.ndarray
    factor: np.ndarray | None = None
    lam: float | None = None
    n_floored: int = 0


@dataclass(frozen=True)
class Reconciled:
    """Reconciled forecasts before any clipping.

    Attributes
    ----------
    bottom : numpy.ndarray
        ``(n, h)`` bottom-level forecasts.
    upper : numpy.ndarray
        ``(n_a, h)`` aggregate forecasts, equal to ``A @ bottom`` up to rounding.
    """

    bottom: np.ndarray
    upper: np.ndarray

    def coherence_gap(self, A: sparse.csr_matrix) -> float:
        """Largest absolute difference between ``upper`` and ``A @ bottom``."""
        return float(np.abs(self.upper - A @ self.bottom).max())


def upper_block(agg: sparse.spmatrix, n_bottom: int) -> sparse.csr_matrix:
    """The aggregate rows of a summing matrix whose last ``n_bottom`` rows permute the bottom.

    Raises
    ------
    ValueError
        If the last ``n_bottom`` rows are not a permutation matrix.
    """
    agg = sparse.csr_matrix(agg)
    if agg.shape[0] <= n_bottom:
        raise ValueError(f"summing matrix has {agg.shape[0]} rows for {n_bottom} bottom series")
    bottom = agg[agg.shape[0] - n_bottom :]
    row_nnz = np.diff(bottom.indptr)
    col_nnz = np.bincount(bottom.indices, minlength=n_bottom)
    if not ((row_nnz == 1).all() and (col_nnz == 1).all() and (bottom.data == 1).all()):
        raise ValueError("the bottom block of the summing matrix is not a permutation")
    return agg[: agg.shape[0] - n_bottom].tocsr()


def structural_weights(A: sparse.spmatrix) -> np.ndarray:
    """``diag(S 1)``: number of bottom series under each node, 1 for the bottom nodes."""
    counts = np.asarray(sparse.csr_matrix(A).sum(axis=1)).ravel()
    return np.concatenate([counts, np.ones(A.shape[1])]).astype(np.float64)


def _floor(var: np.ndarray, floor_rel: float, ridge: float) -> tuple[np.ndarray, int]:
    floor = floor_rel * float(np.median(var))
    low = var < floor
    return np.where(low, floor, var) + ridge, int(low.sum())


def residual_variances(
    R: np.ndarray, center: bool, ddof: int, floor_rel: float = FLOOR_REL, ridge: float = RIDGE
) -> tuple[np.ndarray, int]:
    """Per-row residual variance ``sum_t r^2 / (T - ddof)`` after optional centring, floored.

    Returns
    -------
    var : numpy.ndarray
        ``(m,)`` variances.
    n_floored : int
        Number of rows raised to the floor.
    """
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 2 or R.shape[1] <= ddof:
        raise ValueError(f"residual matrix of shape {R.shape} cannot give a variance with ddof={ddof}")
    if center:
        R = R - R.mean(axis=1, keepdims=True)
    return _floor((R**2).sum(axis=1) / (R.shape[1] - ddof), floor_rel, ridge)


def shrinkage_intensity(X: np.ndarray) -> float:
    """Schafer-Strimmer shrinkage of a correlation matrix toward the identity, from standardised rows.

    Parameters
    ----------
    X : numpy.ndarray
        ``(m, T)`` residuals divided by their standard deviation (any consistent scaling; the
        intensity does not depend on it). Row means are *not* removed here.

    Returns
    -------
    float
        ``lambda = sum_{i != j} Var(r_ij) / sum_{i != j} r_ij^2`` clipped to ``[0, 1]``, where
        ``r_ij = mean_t(x_ti x_tj)`` and ``Var(r_ij) = sum_t (x_ti x_tj - r_ij)^2 / (T (T - 1))``.
        Both sums are computed from the ``(T, T)`` Gram matrix ``X' X``.
    """
    X = np.asarray(X, dtype=np.float64)
    m, T = X.shape
    if T < 2:
        raise ValueError("at least two residual columns are needed for the shrinkage intensity")
    gram = X.T @ X
    sq_all = float((gram**2).sum()) / T**2  # sum_ij r_ij^2
    sq_diag = float((((X**2).sum(axis=1) / T) ** 2).sum())  # sum_i r_ii^2
    sq_off = sq_all - sq_diag
    if sq_off <= 0:
        return 1.0
    s_t = np.diag(gram)  # sum_i x_ti^2
    q_t = (X**4).sum(axis=0)  # sum_i x_ti^4
    sum_w2_off = float((s_t**2 - q_t).sum())  # sum_{i != j} sum_t (x_ti x_tj)^2
    var_off = (sum_w2_off - T * sq_off) / (T * (T - 1))
    return float(np.clip(var_off / sq_off, 0.0, 1.0))


def shrunk_covariance(
    R: np.ndarray,
    center: bool = True,
    ddof: int = 1,
    floor_rel: float = FLOOR_REL,
    ridge: float = RIDGE,
) -> Covariance:
    """``lambda * diag(Sigma) + (1 - lambda) * Sigma`` as ``diag(d) + F F'`` without forming ``Sigma``.

    ``Sigma = Rc Rc' / (T - ddof)`` with ``Rc`` the (optionally row-centred) residuals, so
    ``F = sqrt((1 - lambda) / (T - ddof)) * Rc``. Defaults reproduce hierarchicalforecast's
    ``mint_shrink``; ``center=False, ddof=0`` is the uncentred estimator of the MinT paper.
    """
    R = np.asarray(R, dtype=np.float64)
    var, n_floored = residual_variances(R, center, ddof, floor_rel, ridge)
    Rc = R - R.mean(axis=1, keepdims=True) if center else R
    lam = shrinkage_intensity(Rc / np.sqrt(var)[:, None])
    factor = np.sqrt((1.0 - lam) / (R.shape[1] - ddof)) * Rc
    return Covariance(d=lam * var, factor=factor, lam=lam, n_floored=n_floored)


def covariance(method: str, A: sparse.spmatrix, R: np.ndarray | None = None, **kwargs) -> Covariance | None:
    """Build ``W`` for ``method``: ``None`` for ``bottom_up``, no residuals for ``wls_struct``, ``R`` otherwise."""
    if method == "bottom_up":
        return None
    if method == "wls_struct":
        return Covariance(d=structural_weights(A))
    if R is None:
        raise ValueError(f"method {method!r} needs a residual matrix")
    if method == "wls_var":
        var, n_floored = residual_variances(R, center=False, ddof=0, **kwargs)
        return Covariance(d=var, n_floored=n_floored)
    if method == "mint_shrink":
        return shrunk_covariance(R, **kwargs)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def reconcile(
    A: sparse.spmatrix, yhat_a: np.ndarray, yhat_b: np.ndarray, cov: Covariance | None
) -> Reconciled:
    """MinT reconciliation with ``W = diag(cov.d) + cov.factor @ cov.factor.T``.

    Parameters
    ----------
    A : scipy.sparse matrix
        ``(n_a, n)`` aggregation matrix (bottom columns in the order of ``yhat_b``).
    yhat_a, yhat_b : numpy.ndarray
        ``(n_a, h)`` aggregate and ``(n, h)`` bottom base forecasts.
    cov : Covariance or None
        ``None`` is bottom-up: the bottom forecasts are returned unchanged.

    Returns
    -------
    Reconciled
    """
    A = sparse.csr_matrix(A)
    n_a, n = A.shape
    yhat_a = np.asarray(yhat_a, dtype=np.float64)
    yhat_b = np.asarray(yhat_b, dtype=np.float64)
    if yhat_a.shape[0] != n_a or yhat_b.shape[0] != n or yhat_a.shape[1] != yhat_b.shape[1]:
        raise ValueError(f"shapes A {A.shape}, upper {yhat_a.shape}, bottom {yhat_b.shape} do not agree")
    if cov is None:
        return Reconciled(bottom=yhat_b.copy(), upper=A @ yhat_b)
    if cov.d.shape != (n_a + n,):
        raise ValueError(f"covariance diagonal has shape {cov.d.shape}, expected ({n_a + n},)")
    d_a, d_b = cov.d[:n_a], cov.d[n_a:]

    M = (A @ sparse.diags(d_b) @ A.T).toarray()
    M[np.diag_indices_from(M)] += d_a
    E = None
    if cov.factor is not None:
        E = cov.factor[:n_a] - A @ cov.factor[n_a:]
        for lo in range(0, n_a, _BLOCK):  # M += E E' in row blocks to bound the temporary
            M[lo : lo + _BLOCK] += E[lo : lo + _BLOCK] @ E.T
    # M is symmetric, so its Fortran-ordered transpose view holds the same matrix: no 1 GiB copy
    chol = linalg.cho_factor(M.T, lower=True, overwrite_a=True, check_finite=False)
    mu = linalg.cho_solve(chol, yhat_a - A @ yhat_b, check_finite=False)
    bottom = yhat_b + d_b[:, None] * (A.T @ mu)
    upper = yhat_a - d_a[:, None] * mu
    if E is not None:
        e_mu = E.T @ mu
        bottom -= cov.factor[n_a:] @ e_mu
        upper -= cov.factor[:n_a] @ e_mu
    return Reconciled(bottom=bottom, upper=upper)


def dense_mint(S: np.ndarray, W: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    """Textbook ``S (S' W^-1 S)^-1 S' W^-1 yhat`` on dense arrays (test reference only)."""
    S, W, yhat = (np.asarray(x, dtype=np.float64) for x in (S, W, yhat))
    W_inv = np.linalg.inv(W)
    P = np.linalg.solve(S.T @ W_inv @ S, S.T @ W_inv)
    return S @ (P @ yhat)


def dense_covariance(cov: Covariance) -> np.ndarray:
    """``W`` as a dense matrix (test reference only)."""
    W = np.diag(cov.d)
    if cov.factor is not None:
        W = W + cov.factor @ cov.factor.T
    return W
