"""Chronos-Bolt zero-shot forecasts of the bottom level (not trained or fine-tuned on M5 here).

The pretrained model sees each series' recent history only (no prices, calendar or hierarchy)
and returns quantile forecasts. Days before a series' first sale are passed as missing.

Chronos-Bolt's "mean" output is its median quantile. For intermittent demand the median of a
day's sales is usually zero, so summing medians up a hierarchy under-forecasts badly (about 37%
below actual sales on a 3,000-series sample of BT4), and WRMSSE, a squared-error metric scored
at twelve aggregation levels, punishes that. ``point="quantile_mean"`` instead averages the nine
decile forecasts (0.1 to 0.9), a crude estimate of the mean that ignores both tails. Both
variants are registered so the difference is measured, not asserted.

``torch`` and ``chronos`` are imported inside the functions, not at module load. PyTorch and
LightGBM each ship their own OpenMP runtime, and loading both into one process on macOS can
crash it; keeping the import lazy means only a process that actually runs Chronos loads torch.
"""

from __future__ import annotations

import numpy as np

from liftcast.data.m5 import Panel
from liftcast.fc.lgbm import first_sale_day

MODEL_ID = "amazon/chronos-bolt-small"
DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def pick_device() -> str:
    """``"mps"`` when Apple's GPU backend is available, otherwise ``"cpu"``."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def chronos_forecast(
    panel: Panel,
    horizon: int,
    model_id: str = MODEL_ID,
    context_days: int = 512,
    batch_size: int = 512,
    device: str | None = None,
    point: str = "quantile_mean",
) -> np.ndarray:
    """Zero-shot mean forecasts for the ``horizon`` days after ``panel.cutoff``.

    Parameters
    ----------
    panel : Panel
        History ending at the forecast origin (only ``sales`` is used).
    horizon : int
        Number of days to forecast.
    model_id : str
        Hugging Face id of a Chronos-Bolt checkpoint.
    context_days : int
        Trailing days of history given to the model.
    batch_size : int
        Series per forward pass.
    device : str, optional
        Torch device; MPS if available, else CPU.
    point : str
        ``"quantile_mean"`` (average of the nine deciles) or ``"median"``.

    Returns
    -------
    numpy.ndarray
        ``(n_series, horizon)`` non-negative forecasts; zero for series that never sold.
    """
    import torch
    from chronos import BaseChronosPipeline

    if point not in ("quantile_mean", "median"):
        raise ValueError(f"point must be 'quantile_mean' or 'median', got {point!r}")
    device = device or pick_device()
    pipeline = BaseChronosPipeline.from_pretrained(model_id, device_map=device)
    first = first_sale_day(panel.sales)
    start = panel.cutoff - min(context_days, panel.cutoff)
    context = panel.sales[:, start:].astype(np.float32)
    day = np.arange(start + 1, panel.cutoff + 1)
    context[day[None, :] < np.nan_to_num(first, nan=np.inf)[:, None]] = np.nan
    out = np.zeros((len(context), horizon))
    sold = np.flatnonzero(~np.isnan(first))
    for lo in range(0, len(sold), batch_size):
        rows = sold[lo : lo + batch_size]
        quantiles, _ = pipeline.predict_quantiles(
            torch.from_numpy(context[rows]), prediction_length=horizon, quantile_levels=DECILES
        )
        quantiles = quantiles.cpu().numpy()
        out[rows] = quantiles.mean(axis=-1) if point == "quantile_mean" else quantiles[:, :, 4]
    return np.clip(np.nan_to_num(out), 0.0, None)
