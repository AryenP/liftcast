"""Chronos-3 zero-shot forecasts of the bottom level, with and without known covariates.

``amazon/chronos-3-small`` (155,645,134 parameters, chronos-forecasting 3.0.0) is run as shipped:
nothing here is trained or fine-tuned on M5. Each series gets its last 512 days (the model would
read up to 32,768; 512 keeps it comparable with Chronos-Bolt), with the days before its first
sale passed as missing. The covariate variant adds six series per item through the pipeline's
list-of-dicts interface: the daily sell price, calendar weekday and month, the SNAP flag of the
series' own state (numeric), and ``event_name_1`` / ``event_type_1`` as strings, which the
pipeline target-encodes per item from that item's context sales only. All six are known for the
28 forecast days, so they are passed as ``future_covariates``; the future frames never contain
the target.

Point forecast: the mean of the nine deciles 0.1..0.9, the project's convention for Chronos-Bolt
(for intermittent demand the median is mostly zero and sums badly up the hierarchy). The
pipeline's own ``mean`` output is its median, not a mean, so it is not used.

Pipeline settings, all recorded in the spec config (``PIPELINE_KWARGS``): ``cross_learning``
off, so every item is forecast on its own, like Chronos-Bolt, and the forecast does not depend
on which other series share its batch (the library default is on); ``context_upsampling`` on
(library default: a history of at most 1,024 steps is read at 4x resolution, which a 512-day
context always triggers and which costs about 3x the compute); ``snap_integers`` off (the
default rounds every quantile of an integer-valued series before we average them);
``trend_differencing`` off (the ``predict`` default); ``symmetric_averaging`` and
``clip_nonnegative`` on (defaults).

Apple GPU: chronos-forecasting 3.0.0 computes one statistic of the model's frame token in
float64, which the MPS backend cannot hold, so this checkpoint fails on MPS out of the box.
:func:`load_pipeline` wraps that one function to run on the CPU on its small inputs and move the
result back; on 1,280 series the MPS forecasts then agreed with a CPU run to 5e-5 units. If the
MPS smoke test still fails, the loader falls back to the CPU and says so.

``torch`` and ``chronos`` are imported inside functions, never at module level: PyTorch and
LightGBM each ship their own OpenMP runtime and loading both into one macOS process can crash it.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Sequence
from importlib import metadata

import numpy as np

from liftcast.data.m5 import Panel
from liftcast.fc.chronos_model import pick_device
from liftcast.fc.lgbm import first_sale_day

MODEL_ID = "amazon/chronos-3-small"
MODEL_MAX_CONTEXT = 32_768
CONTEXT_DAYS = 512
BATCH_SIZE = 128
CHUNK_ITEMS = 1024
DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
COVARIATES = ("price", "wday", "month", "snap", "event_name_1", "event_type_1")
CATEGORICAL = ("event_name_1", "event_type_1")
PIPELINE_KWARGS: dict[str, object] = {
    "cross_learning": False,
    "context_upsampling": True,
    "symmetric_averaging": True,
    "trend_differencing": False,
    "snap_integers": False,
    "clip_nonnegative": True,
    "nan_context_fallback": "zero",
}

Covariates = tuple[dict[str, np.ndarray], dict[str, np.ndarray]]


def library_version() -> str:
    """Installed ``chronos-forecasting`` version, read from package metadata (no import)."""
    try:
        return metadata.version("chronos-forecasting")
    except metadata.PackageNotFoundError:
        return "unknown"


def context_window(panel: Panel, context_days: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trailing ``context_days`` of sales with the days before each first sale set to NaN.

    Returns
    -------
    context : numpy.ndarray
        ``(n_series, k)`` float32, ``k = min(context_days, panel.cutoff)``.
    days : numpy.ndarray
        The 1-based day numbers of the ``k`` columns.
    first : numpy.ndarray
        ``(n_series,)`` first-sale day, NaN for a series that never sold.
    """
    first = first_sale_day(panel.sales)
    start = panel.cutoff - min(context_days, panel.cutoff)
    context = panel.sales[:, start:].astype(np.float32)
    days = np.arange(start + 1, panel.cutoff + 1)
    context[days[None, :] < np.nan_to_num(first, nan=np.inf)[:, None]] = np.nan
    return context, days, first


def build_covariates(panel: Panel, context_days: int, horizon: int) -> Covariates:
    """Past and future covariate frames for every series, aligned to :func:`context_window`.

    Parameters
    ----------
    panel : Panel
        History ending at the forecast origin; its prices and calendar cover the forecast days.
    context_days : int
        Days of context (the past frames have ``min(context_days, panel.cutoff)`` columns).
    horizon : int
        Forecast days (the future frames have ``horizon`` columns, days ``cutoff+1 .. cutoff+h``).

    Returns
    -------
    past, future : dict of str to numpy.ndarray
        One ``(n_series, n_days)`` array per name in ``COVARIATES``. ``price`` is the sell price
        (NaN where the item is not listed), ``wday``, ``month`` and ``snap`` are float32, the two
        event columns are strings. Calendar covariates are read-only broadcast views, so the
        frames cost one row of memory each. Neither frame contains the target.
    """
    cutoff = panel.cutoff
    start = cutoff - min(context_days, cutoff)
    past_days = np.arange(start + 1, cutoff + 1)
    future_days = np.arange(cutoff + 1, cutoff + horizon + 1)
    cal = panel.calendar
    if future_days[-1] > len(cal) or future_days[-1] > panel.prices.shape[1]:
        raise ValueError(f"covariates end at d_{len(cal)}, forecast needs d_{future_days[-1]}")
    states = panel.static["state_id"].to_numpy()
    uniq = np.unique(states)
    snap_table = np.stack([cal[f"snap_{s}"].to_numpy(dtype=np.float32) for s in uniq])
    state_row = np.searchsorted(uniq, states)
    n = len(states)

    def frame(days: np.ndarray) -> dict[str, np.ndarray]:
        idx = days - 1
        shape = (n, len(idx))
        out = {
            "price": panel.prices[:, idx].astype(np.float32),
            "wday": np.broadcast_to(cal["wday"].to_numpy(dtype=np.float32)[idx], shape),
            "month": np.broadcast_to(cal["month"].to_numpy(dtype=np.float32)[idx], shape),
            "snap": snap_table[state_row][:, idx],
        }
        for name in CATEGORICAL:
            out[name] = np.broadcast_to(cal[name].to_numpy().astype(str)[idx], shape)
        return {name: out[name] for name in COVARIATES}

    return frame(past_days), frame(future_days)


def series_inputs(context: np.ndarray, covariates: Covariates | None, rows: Sequence[int]) -> list[dict]:
    """The pipeline's list-of-dicts input for the series ``rows``."""
    if covariates is None:
        return [{"target": context[i]} for i in rows]
    past, future = covariates
    return [
        {
            "target": context[i],
            "past_covariates": {name: values[i] for name, values in past.items()},
            "future_covariates": {name: values[i] for name, values in future.items()},
        }
        for i in rows
    ]


def _frame_statistics_on_cpu() -> bool:
    """Run chronos-forecasting's frame-token statistics on the CPU (they use float64, which MPS lacks).

    Wraps ``chronos.chronos3.text_layers.context_scale_features`` in place; the original code
    runs unchanged on CPU copies of its inputs and the result moves back to the model's device.
    Returns False when the function is not where version 3.0.0 keeps it.
    """
    import chronos.chronos3.text_layers as text_layers

    original = getattr(text_layers, "context_scale_features", None)
    if original is None:
        return False
    if getattr(original, "liftcast_on_cpu", False):
        return True

    def on_cpu(context, scale):
        return original(context.cpu(), scale.cpu()).to(context.device)

    on_cpu.liftcast_on_cpu = True  # type: ignore[attr-defined]
    text_layers.context_scale_features = on_cpu
    return True


def _smoke_test(pipeline) -> None:
    """One tiny forecast with a covariate, so a device problem surfaces before the real run."""
    y = np.arange(64, dtype=np.float32) % 7
    item = {
        "target": y,
        "past_covariates": {"x": y},
        "future_covariates": {"x": np.ones(4, dtype=np.float32)},
    }
    pipeline.predict_quantiles(
        [item], prediction_length=4, quantile_levels=[0.5], batch_size=8, **PIPELINE_KWARGS
    )


def load_pipeline(model_id: str = MODEL_ID, device: str | None = None):
    """Load a Chronos-3 pipeline on ``device`` (MPS if available, else CPU) in float32.

    Returns
    -------
    pipeline : chronos.Chronos3Pipeline
    device : str
        The device actually used: ``"cpu"`` after a fallback.
    """
    from chronos import Chronos3Pipeline

    device = device or pick_device()
    if device == "mps" and not _frame_statistics_on_cpu():
        warnings.warn("chronos3.text_layers.context_scale_features not found; MPS may fail", stacklevel=2)
    pipeline = Chronos3Pipeline.from_pretrained(model_id, device_map=device)
    if device != "cpu":
        try:
            _smoke_test(pipeline)
        except Exception as err:
            warnings.warn(f"Chronos-3 failed on {device} ({err!r}); falling back to the CPU", stacklevel=2)
            device = "cpu"
            pipeline = Chronos3Pipeline.from_pretrained(model_id, device_map=device)
    return pipeline, device


def parameter_count(pipeline) -> int:
    """Number of parameters of a loaded Chronos pipeline's model."""
    return int(sum(p.numel() for p in pipeline.inner_model.parameters()))


def chronos3_forecast(
    panel: Panel,
    horizon: int,
    *,
    model_id: str = MODEL_ID,
    context_days: int = CONTEXT_DAYS,
    batch_size: int = BATCH_SIZE,
    device: str | None = None,
    covariates: bool = False,
    point: str = "quantile_mean",
    pipeline=None,
    chunk_items: int = CHUNK_ITEMS,
    log: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Zero-shot forecasts for the ``horizon`` days after ``panel.cutoff``.

    Parameters
    ----------
    panel : Panel
        History ending at the forecast origin.
    horizon : int
        Number of days to forecast.
    model_id : str
        Hugging Face id of a Chronos-3 checkpoint.
    context_days : int
        Trailing days of history given to the model.
    batch_size : int
        Rows per forward pass; the pipeline counts the target and each covariate as one row.
    device : str, optional
        Torch device; MPS if available, else CPU (ignored when ``pipeline`` is given).
    covariates : bool
        Pass the six known covariates of :func:`build_covariates`.
    point : str
        ``"quantile_mean"`` (average of the nine deciles) or ``"median"``.
    pipeline : Chronos3Pipeline, optional
        A loaded pipeline; by default one is loaded with :func:`load_pipeline`.
    chunk_items : int
        Series per pipeline call. With ``cross_learning`` off this changes memory only, not the
        forecasts.
    log : callable, optional
        Receives one progress line per chunk (``print`` by default).

    Returns
    -------
    numpy.ndarray
        ``(n_series, horizon)`` non-negative forecasts; zero for series that never sold.
    """
    if point not in ("quantile_mean", "median"):
        raise ValueError(f"point must be 'quantile_mean' or 'median', got {point!r}")
    if log is None:

        def log(line: str) -> None:
            print(line, flush=True)

    if pipeline is None:
        pipeline, device = load_pipeline(model_id, device)
    device = device or "given"
    context, _, first = context_window(panel, context_days)
    cov = build_covariates(panel, context_days, horizon) if covariates else None
    out = np.zeros((len(context), horizon))
    sold = np.flatnonzero(~np.isnan(first))
    t0 = time.perf_counter()
    for lo in range(0, len(sold), chunk_items):
        rows = sold[lo : lo + chunk_items]
        quantiles, _ = pipeline.predict_quantiles(
            series_inputs(context, cov, rows),
            prediction_length=horizon,
            quantile_levels=DECILES,
            batch_size=batch_size,
            context_length=context_days,
            **PIPELINE_KWARGS,
        )
        q = np.stack([np.asarray(x) for x in quantiles])[:, 0]  # (rows, horizon, 9)
        out[rows] = q.mean(axis=-1) if point == "quantile_mean" else q[:, :, DECILES.index(0.5)]
        log(
            f"chronos3 {model_id} on {device}: {min(lo + chunk_items, len(sold))}/{len(sold)} series, "
            f"{time.perf_counter() - t0:.0f}s"
        )
    return np.clip(np.nan_to_num(out), 0.0, None)
