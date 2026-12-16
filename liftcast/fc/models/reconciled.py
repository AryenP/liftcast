"""Reconciled M5 forecasts: cached bottom forecasts of a base model plus AutoETS forecasts of the
12,350 aggregate series, combined by WLS or MinT (see ``liftcast.fc.reconcile``).

Six specs: ``<base>_WLSs`` (structural weights ``diag(S 1)``), ``<base>_WLSv`` (weights from the
residual variances) and ``<base>_MinT`` (MinT with the Schafer-Strimmer shrunk covariance) for
``base`` in ``LGBM_nonrec`` and ``LGBM_blend``. The bottom-level result is clipped at zero.

Residual rule (expanding): the residuals that estimate ``W`` for a window come only from the
backtest windows that end at or before that window's training cutoff, so no model sees a day
after its cutoff. BT1 has no such window and falls back to structural weights; BT2 uses BT1
(``T = 28`` days), BT3 uses BT1-BT2 (56), BT4 uses BT1-BT3 (84) and the evaluation window uses
BT1-BT4 (112). The residuals are the cached base bottom forecasts and the cached AutoETS aggregate
forecasts of those windows minus the sales in ``panel.sales`` (all at or before the cutoff).

The aggregate forecasts are AutoETS with the ``ES_bu`` settings (season 7, no trend, last 364
days) fitted at each window origin, cached once under
``$LIFTCAST_DATA/forecasts/m5_upper_AutoETS_<window>.parquet`` (rows in ``Hierarchy.agg`` order
without the bottom level) with a JSON sidecar holding the settings and the wall time, and reused
by every reconciled model. Compute the backtest windows in order (BT1 first) so the residual
windows of later ones are cached. Every call also appends diagnostics (covariance rule used,
``T``, ``lambda``, share of bottom forecasts clipped, AutoETS wall time) to
``results/rows/p2_m5_reconcile_diag.csv``, merging with the rows of other models.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from liftcast.data.m5 import Panel
from liftcast.data.paths import RESULTS
from liftcast.fc.backtest import BACKTEST_WINDOWS, Window
from liftcast.fc.reconcile import FLOOR_REL, RIDGE, Reconciled, covariance, reconcile, upper_block
from liftcast.fc.spec import ModelSpec, forecast_path, load_forecast, save_forecast, window_name
from liftcast.fc.wrmsse import build_hierarchy
from liftcast.report.record import record

UPPER_MODEL = "upper_AutoETS"  # cache files m5_upper_AutoETS_<window>.parquet
UPPER_WORKERS = 4
UPPER_CONFIG: dict[str, Any] = {
    "family": "statsforecast",
    "model": "AutoETS",
    "season": 7,
    "ets_search": "ZNZ",
    "history_days": 364,
    "min_obs": 28,
}
# Config hashes of the base models whose cached bottom forecasts are reconciled; checked against
# the registry when a forecast is made (the registry cannot be imported here).
BASES: dict[str, str] = {"LGBM_nonrec": "d66abcd109", "LGBM_blend": "c4955678aa"}
VARIANTS: dict[str, str] = {"WLSs": "wls_struct", "WLSv": "wls_var", "MinT": "mint_shrink"}
COVARIANCE_CONFIG: dict[str, dict[str, Any]] = {
    "wls_struct": {"weights": "diag(S 1): bottom series under each node"},
    "wls_var": {
        "estimate": "uncentred mean squared residual",
        "center": False,
        "ddof": 0,
        "ridge": RIDGE,
        "floor_rel": FLOOR_REL,
    },
    "mint_shrink": {
        "estimate": "sample covariance shrunk toward its diagonal, Schafer-Strimmer intensity",
        "center": True,
        "ddof": 1,
        "ridge": RIDGE,
        "floor_rel": FLOOR_REL,
        "reference": "hierarchicalforecast 1.5.3 MinTrace(mint_shrink)",
    },
}
DIAG_NAME = "p2_m5_reconcile_diag"


def upper_info_path(window: str) -> Path:
    """Sidecar with the settings and wall time of the cached aggregate forecasts."""
    return forecast_path(UPPER_MODEL, window).with_suffix(".json")


def upper_forecasts(panel: Panel, A: sparse.csr_matrix, horizon: int, window: str) -> tuple[np.ndarray, dict]:
    """AutoETS forecasts of the aggregate series for ``window``, from the cache or computed now.

    Parameters
    ----------
    panel : Panel
        History ending at the window's cutoff.
    A : scipy.sparse.csr_matrix
        ``(n_a, n)`` aggregation matrix.
    horizon : int
        Days to forecast.
    window : str
        Window name used in the cache file name.

    Returns
    -------
    forecast : numpy.ndarray
        ``(n_a, horizon)`` non-negative forecasts.
    info : dict
        Sidecar contents (``wall_s`` is the AutoETS wall time when they were computed).
    """
    path, info_path = forecast_path(UPPER_MODEL, window), upper_info_path(window)
    if path.exists():
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        if info.get("config") != UPPER_CONFIG or info.get("cutoff") != panel.cutoff:
            raise ValueError(
                f"{path} was written with other settings ({info}); delete it to recompute with {UPPER_CONFIG}"
            )
        forecast = load_forecast(UPPER_MODEL, window)
        if forecast.shape != (A.shape[0], horizon):
            raise ValueError(f"{path} has shape {forecast.shape}, expected {(A.shape[0], horizon)}")
        return forecast, info

    from liftcast.fc.stats_models import stat_forecast

    t0 = time.perf_counter()
    aggregate = replace(panel, sales=np.asarray(A @ panel.sales, dtype=np.float32))
    forecast = stat_forecast(
        aggregate,
        horizon,
        model="ES_bu",
        history_days=UPPER_CONFIG["history_days"],
        min_obs=UPPER_CONFIG["min_obs"],
        n_jobs=UPPER_WORKERS,
    )
    wall = time.perf_counter() - t0
    save_forecast(UPPER_MODEL, window, forecast)
    forecast = load_forecast(UPPER_MODEL, window)  # the float32 cache values, same as every later run
    info = {
        "config": UPPER_CONFIG,
        "window": window,
        "cutoff": panel.cutoff,
        "horizon": horizon,
        "n_series": int(forecast.shape[0]),
        "workers": UPPER_WORKERS,
        "wall_s": wall,
    }
    info_path.write_text(json.dumps(info, indent=1))
    return forecast, info


def residual_windows(cutoff: int) -> list[Window]:
    """Backtest windows whose days all lie at or before ``cutoff``."""
    return [w for w in BACKTEST_WINDOWS if w.end <= cutoff]


def resolve_method(method: str, cutoff: int) -> str:
    """The covariance rule actually used at ``cutoff``: structural weights when no residuals exist."""
    if method != "wls_struct" and not residual_windows(cutoff):
        return "wls_struct"
    return method


def residual_matrix(panel: Panel, A: sparse.csr_matrix, base: str, windows: Iterable[Window]) -> np.ndarray:
    """``(n_a + n, T)`` forecast-minus-sales residuals of the cached base and aggregate forecasts.

    Raises
    ------
    FileNotFoundError
        If a window's base or aggregate forecasts are not cached.
    """
    blocks = []
    for w in windows:
        if w.end > panel.cutoff:
            raise ValueError(f"{w.name} ends after the panel cutoff d_{panel.cutoff}")
        for model in (base, UPPER_MODEL):
            if not forecast_path(model, w.name).exists():
                raise FileNotFoundError(
                    f"no cached {model} forecast for {w.name} ({forecast_path(model, w.name)}); "
                    "run the backtests in window order first"
                )
        yhat_b, yhat_a = load_forecast(base, w.name), load_forecast(UPPER_MODEL, w.name)
        actual_b = panel.sales[:, w.cutoff : w.end].astype(np.float64)
        if yhat_b.shape != actual_b.shape or yhat_a.shape != (A.shape[0], actual_b.shape[1]):
            raise ValueError(f"cached forecasts for {w.name} do not match {actual_b.shape}")
        blocks.append(np.vstack([yhat_a - A @ actual_b, yhat_b - actual_b]))
    return np.hstack(blocks)


def _check_base(base: str) -> None:
    from liftcast.fc.registry import MODELS  # fully imported by the time a forecast is made

    actual = MODELS[base].config_hash
    if actual != BASES[base]:
        raise ValueError(
            f"{base} now has config hash {actual}, not {BASES[base]}: update BASES in "
            "liftcast/fc/models/reconciled.py and recompute its cached forecasts"
        )


def merge_diag_rows(existing: pd.DataFrame | None, rows: list[dict], model: str, window: str) -> list[dict]:
    """Rows of the diagnostics file with this model's rows for ``window`` replaced by ``rows``."""
    kept: list[dict] = []
    if existing is not None and len(existing):
        drop = (existing["estimator_or_model"] == model) & (existing["window"] == window)
        kept = existing.loc[~drop].to_dict("records")
    return [*kept, *rows]


def _write_diag(model: str, window: str, rows: list[dict]) -> None:
    path = RESULTS / "rows" / f"{DIAG_NAME}.csv"
    existing = pd.read_csv(path) if path.exists() else None
    record(DIAG_NAME, merge_diag_rows(existing, rows, model, window))


def _diagnostics(
    name: str,
    window: str,
    used: str,
    n_days: int,
    out: Reconciled,
    yhat_a: np.ndarray,
    yhat_b: np.ndarray,
    A: sparse.csr_matrix,
    lam: float | None,
    n_floored: int,
    upper_info: Mapping[str, Any],
    reconcile_wall: float,
    windows: list[Window],
) -> list[dict]:
    clipped = np.clip(out.bottom, 0.0, None)
    if used == "wls_struct":
        note = "structural weights diag(S 1)" + (
            "" if windows else "; no backtest window ends before the cutoff"
        )
    else:
        names = ", ".join(w.name for w in windows)
        note = f"{used} on residuals of {names} ({n_days} days)"
    base = {
        "phase": "P2",
        "dataset": "m5",
        "n": int(yhat_b.shape[0]),
        "estimator_or_model": name,
        "window": window,
        "backend": used,
        "notes": note,
    }
    rows = [
        {**base, "metric": "residual_days", "value": n_days},
        {**base, "metric": "share_clipped", "value": float((out.bottom < 0).mean())},
        {**base, "metric": "clip_volume_ratio", "value": float(clipped.sum() / out.bottom.sum())},
        {
            **base,
            "metric": "adjustment_l1_share",
            "value": float(np.abs(out.bottom - yhat_b).sum() / np.abs(yhat_b).sum()),
        },
        {**base, "metric": "coherence_gap", "value": out.coherence_gap(A)},
        {**base, "metric": "n_floored_variances", "value": n_floored},
        {**base, "metric": "upper_zero_forecasts", "value": int((yhat_a.sum(axis=1) == 0).sum())},
        {**base, "metric": "reconcile_wall_s", "value": reconcile_wall, "wall_s": reconcile_wall},
        {
            **base,
            "metric": "upper_autoets_wall_s",
            "value": upper_info.get("wall_s", np.nan),
            "wall_s": upper_info.get("wall_s", np.nan),
            "notes": f"AutoETS on {A.shape[0]} aggregate series, {upper_info.get('workers')} workers",
        },
    ]
    if lam is not None:
        rows.append({**base, "metric": "mint_lambda", "value": lam})
    return rows


def reconciled_forecast(panel: Panel, horizon: int, base: str, method: str, name: str) -> np.ndarray:
    """Bottom-level forecasts of ``base`` for the window after ``panel.cutoff``, reconciled by ``method``.

    Parameters
    ----------
    panel : Panel
        History ending at the window's cutoff (a backtest or the evaluation window).
    horizon : int
        Days to forecast (28).
    base : str
        Base model whose cached bottom forecasts are reconciled.
    method : str
        ``wls_struct``, ``wls_var`` or ``mint_shrink``; the latter two fall back to ``wls_struct``
        when no earlier backtest window exists.
    name : str
        Spec name, used in the diagnostics rows.

    Returns
    -------
    numpy.ndarray
        ``(n_series, horizon)`` reconciled bottom forecasts clipped at zero.
    """
    window = window_name(panel.cutoff)
    _check_base(base)
    if not forecast_path(base, window).exists():
        raise FileNotFoundError(
            f"no cached {base} forecast for {window} ({forecast_path(base, window)}): run "
            f"scripts/m5_backtest.py --model {base} first"
        )
    n = len(panel.static)
    yhat_b = load_forecast(base, window)
    if yhat_b.shape != (n, horizon):
        raise ValueError(
            f"cached {base} forecast for {window} has shape {yhat_b.shape}, expected {(n, horizon)}"
        )
    A = upper_block(build_hierarchy(panel.static).agg, n)
    yhat_a, upper_info = upper_forecasts(panel, A, horizon, window)

    used = resolve_method(method, panel.cutoff)
    windows = residual_windows(panel.cutoff) if used != "wls_struct" else []
    t0 = time.perf_counter()
    R = residual_matrix(panel, A, base, windows) if windows else None
    cov = covariance(used, A, R)
    out = reconcile(A, yhat_a, yhat_b, cov)
    wall = time.perf_counter() - t0
    n_days = 0 if R is None else int(R.shape[1])
    rows = _diagnostics(
        name, window, used, n_days, out, yhat_a, yhat_b, A, cov.lam, cov.n_floored, upper_info, wall, windows
    )
    _write_diag(name, window, rows)
    print(
        f"{name} {window}: {used}, T={n_days}, lambda={cov.lam}, clipped {100 * float((out.bottom < 0).mean()):.3f}%,"
        f" coherence gap {out.coherence_gap(A):.2e}, {wall:.1f}s",
        flush=True,
    )
    return np.clip(out.bottom, 0.0, None)


def _spec(base: str, variant: str) -> ModelSpec:
    method = VARIANTS[variant]
    name = f"{base}_{variant}"
    config = {
        "family": "reconciled",
        "base_model": base,
        "base_config": BASES[base],
        "upper_model": "AutoETS",
        "upper": UPPER_CONFIG,
        "method": method,
        "residuals": "none" if method == "wls_struct" else "expanding_backtests_before_window",
        "fallback": None if method == "wls_struct" else "wls_struct",
        "covariance": COVARIANCE_CONFIG[method],
        "clip": "bottom_at_zero",
    }
    how = {
        "wls_struct": "WLS with structural weights",
        "wls_var": "WLS with residual-variance weights from earlier backtest windows (structural on BT1)",
        "mint_shrink": "MinT-shrink with residuals from earlier backtest windows (structural on BT1)",
    }[method]
    description = f"{base} item-store forecasts and AutoETS aggregate forecasts, reconciled by {how}"
    fn = partial(reconciled_forecast, base=base, method=method, name=name)
    return ModelSpec(name, fn, config, description=description)


SPECS: dict[str, ModelSpec] = {
    f"{base}_{variant}": _spec(base, variant) for base in BASES for variant in VARIANTS
}
