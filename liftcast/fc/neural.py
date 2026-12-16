"""NHITS global neural forecaster for the M5 bottom level (neuralforecast).

One NHITS network is trained on every item-store series at once and forecasts the 28 days after
the origin directly. Each training window is ``input_size`` days of sales followed by a 28-day
target block; the frame fed to the network covers the last ``input_size + train_days`` days, so
the target blocks of the usable windows start on each of the last ``train_days`` days before
the origin (the same span of target days as the LightGBM models in ``liftcast.fc.lgbm``).

The target is modelled with a neuralforecast ``DistributionLoss`` and the point forecast is the
mean of the fitted distribution. The library's default point output is the average of
``num_samples`` random draws from that distribution; it is replaced here by the closed-form mean
so that the forecast carries no sampling noise. Medians are not used: most series sell nothing
on most days, so a median forecast is zero and summing it up the hierarchy under-forecasts (see
``liftcast.fc.chronos_model``).

The design was fixed in advance with the Tweedie likelihood (variance power 1.1). On store CA_1
at the d_1913 origin that fit diverged between steps 600 and 800 of 2,000 and ended with every
mean at the ``1e-8`` floor of the library's ``log(softplus(raw * scale + loc) + 1e-8)``
parameterisation (training loss 92.5, the Tweedie value at that floor for mean sales 1.47). The
Poisson likelihood with every other setting unchanged trained through all 2,000 steps on the
same store, so ``DEFAULT`` registers Poisson; the config carries this in ``chosen_on``. A likely
cause is the per-window robust scaling of the near-constant price column against the 28 zero
rows the library pads onto each training series (price z-scores up to 4,400 in those rows).

Pre-launch handling. Days before a series' first sale are kept in the frame but marked with
``available_mask = 0``: neuralforecast then excludes them from the loss and from the per-window
scaling statistics, which is the counterpart of ``lgbm.training_matrix`` dropping those rows.
The rows are not dropped because the library requires every series to be at least
``input_size`` days long unless it pads the start with zeros, and that padding would add target
days outside the intended span. Series with no sale before the origin are forecast as zero and
are not shown to the network.

Known covariates (published in advance for the whole horizon): the daily sell price (NaN before
an item is listed is filled with its first listed price, read only up to the end of the
horizon, plus a ``listed`` flag), weekday, month, an any-event flag and the SNAP flag of the
series' state; static covariates are integer codes of store, department, category and state.

``torch``, ``pytorch_lightning`` and ``neuralforecast`` are imported inside the functions so
that importing this module never loads torch into a process that also runs LightGBM (the two
cannot share a process on macOS). ``python -m liftcast.fc.neural`` runs a timing smoke test on
one store of the public history; it writes no result rows and never reads the evaluation window.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from liftcast.data.m5 import Panel
from liftcast.fc.lgbm import first_sale_day

if TYPE_CHECKING:
    import pytorch_lightning as pl

# Read by torch at import time; the Makefile sets it too. Lets Lightning run any operator that
# Metal lacks on the CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

THREADS = int(os.environ.get("LIFTCAST_THREADS", "4"))
FUTR_EXOG = ["price", "listed", "wday", "month", "event", "snap"]
STAT_EXOG = ["store", "dept", "cat", "state"]
STATIC_SOURCE = {"store": "store_id", "dept": "dept_id", "cat": "cat_id", "state": "state_id"}
MODEL_NAME = "NHITS"

#: Facts about the most recent fit in this process (device, steps, timings, memory); the model
#: function also prints them, since the backtest script's result rows cannot carry them.
LAST_RUN: dict = {}


@dataclass(frozen=True)
class NeuralConfig:
    """Everything that determines an NHITS forecast (hashed into the model's configuration).

    Attributes
    ----------
    scope : str
        ``"global"`` (one network for all series) or ``"per_store"`` (one network per store).
    input_size : int
        Days of sales the network reads per window.
    horizon : int
        Forecast days per window; the backtest passes 28 and anything else is rejected.
    train_days : int
        Span of target days before the origin; the frame covers ``input_size + train_days`` days.
    loss : str
        ``"Tweedie"`` or ``"Poisson"`` (neuralforecast ``DistributionLoss`` families).
    tweedie_rho : float
        Tweedie variance power (1 < rho < 2); ignored by the Poisson loss.
    max_steps, batch_size, windows_batch_size, learning_rate, num_lr_decays
        Training budget: gradient steps, series per step, windows sampled from those series per
        step, Adam learning rate and the number of halvings of the learning rate.
    scaler_type : str
        neuralforecast per-window scaler for the target and covariates.
    random_seed : int
        Torch seed for the weights and the window sampler.
    num_samples : int
        Draws used only for the library's quantile columns, which this module does not return.
    stack_types, n_blocks, mlp_units, n_pool_kernel_size, n_freq_downsample
        NHITS architecture (the library defaults, written out so the hash covers them).
    accelerator : str
        ``"auto"`` picks ``"mps"`` when Apple's GPU backend is available, else ``"cpu"``.
    chosen_on : str
        Where any departure from the pre-fixed design was decided (empty for the design itself).
    """

    scope: str = "global"
    input_size: int = 364
    horizon: int = 28
    train_days: int = 365
    loss: str = "Tweedie"
    tweedie_rho: float = 1.1
    max_steps: int = 2000
    batch_size: int = 256
    windows_batch_size: int = 1024
    learning_rate: float = 1e-3
    num_lr_decays: int = 3
    scaler_type: str = "robust"
    random_seed: int = 0
    num_samples: int = 100
    stack_types: tuple[str, ...] = ("identity", "identity", "identity")
    n_blocks: tuple[int, ...] = (1, 1, 1)
    mlp_units: tuple[tuple[int, int], ...] = ((512, 512), (512, 512), (512, 512))
    n_pool_kernel_size: tuple[int, ...] = (2, 2, 1)
    n_freq_downsample: tuple[int, ...] = (4, 2, 1)
    accelerator: str = "auto"
    chosen_on: str = ""

    def as_dict(self) -> dict:
        """JSON-serialisable form used for the configuration hash."""
        return {
            "family": "neuralforecast",
            "model": MODEL_NAME,
            **asdict(self),
            "futr_exog": FUTR_EXOG,
            "stat_exog": STAT_EXOG,
            "point": "distribution_mean",
            "pre_launch": "available_mask=0",
            "validation": "none",
        }


CHOSEN_ON = "store CA_1 at the d_1913 origin, after the Tweedie run collapsed to zero; no other comparison"
#: Registered "NHITS": the pre-fixed design with the loss switched to Poisson (see module docstring).
DEFAULT = NeuralConfig(loss="Poisson", chosen_on=CHOSEN_ON)
#: Registered "NHITS_perstore": same loss (a single store is exactly a per-store fit), 500 steps each.
PER_STORE = NeuralConfig(scope="per_store", max_steps=500, loss="Poisson", chosen_on=CHOSEN_ON)


@dataclass(frozen=True)
class Frames:
    """Long-format inputs for neuralforecast, covering the series that sold before the origin.

    Attributes
    ----------
    df : pandas.DataFrame
        Training rows ``unique_id, ds, y, available_mask`` plus ``FUTR_EXOG``; ``ds`` is the
        1-based M5 day and ``unique_id`` the row index of the series in the panel.
    static_df : pandas.DataFrame
        ``unique_id`` plus ``STAT_EXOG`` integer codes.
    futr_df : pandas.DataFrame
        ``unique_id, ds`` plus ``FUTR_EXOG`` for the ``horizon`` days after the origin.
    rows : numpy.ndarray
        Panel row index of each series in the frames (ascending).
    """

    df: pd.DataFrame
    static_df: pd.DataFrame
    futr_df: pd.DataFrame
    rows: np.ndarray


def pick_device(accelerator: str = "auto") -> str:
    """Resolve ``"auto"`` to ``"mps"`` when available, else ``"cpu"``; other values pass through."""
    if accelerator != "auto":
        return accelerator
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def _codes(values: pd.Series) -> np.ndarray:
    return pd.Categorical(values, categories=sorted(values.unique())).codes.astype(np.float32)


def fill_prices(prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replace NaN prices by the series' first listed price (0 if never listed) and flag listing.

    Returns
    -------
    filled : numpy.ndarray
        ``(n, T)`` float32 prices without NaN.
    listed : numpy.ndarray
        ``(n, T)`` float32, 1 where the original price was present.
    """
    listed = ~np.isnan(prices)
    ever = listed.any(axis=1)
    first = np.where(ever, prices[np.arange(len(prices)), listed.argmax(axis=1)], 0.0)
    filled = np.where(listed, prices, first[:, None]).astype(np.float32)
    return filled, listed.astype(np.float32)


def known_exog(panel: Panel, days: np.ndarray, rows: np.ndarray) -> dict[str, np.ndarray]:
    """``FUTR_EXOG`` matrices ``(len(rows), len(days))`` for 1-based ``days`` (sales unread).

    Prices are read for ``days`` only, so a price published after the last requested day never
    enters the fill.
    """
    days = np.asarray(days, dtype=np.int64)
    idx = days - 1
    cal = panel.calendar.iloc[idx]
    price, listed = fill_prices(panel.prices[rows][:, : int(idx.max()) + 1].astype(np.float32))
    event = (cal["event_name_1"].to_numpy() != "none") | (cal["event_name_2"].to_numpy() != "none")
    states = sorted(panel.static["state_id"].unique())
    snap_by_state = np.stack([cal[f"snap_{s}"].to_numpy(dtype=np.float32) for s in states])
    state_idx = _codes(panel.static["state_id"]).astype(int)[rows]
    m = len(rows)
    return {
        "price": price[:, idx],
        "listed": listed[:, idx],
        "wday": np.broadcast_to(cal["wday"].to_numpy(dtype=np.float32), (m, len(days))),
        "month": np.broadcast_to(cal["month"].to_numpy(dtype=np.float32), (m, len(days))),
        "event": np.broadcast_to(event.astype(np.float32), (m, len(days))),
        "snap": snap_by_state[state_idx],
    }


def training_frames(panel: Panel, cfg: NeuralConfig) -> Frames:
    """Build the neuralforecast frames from a panel whose sales end at the forecast origin.

    The training frame holds the last ``min(input_size + train_days, cutoff)`` days of every
    series that sold before the origin; days before a series' first sale carry
    ``available_mask = 0``. No row of the training frame is dated after ``panel.cutoff``.
    """
    n, cutoff = panel.sales.shape
    h = cfg.horizon
    first = first_sale_day(panel.sales)
    rows = np.flatnonzero(~np.isnan(first))
    history = min(cfg.input_size + cfg.train_days, cutoff)
    start = cutoff - history + 1
    train_days = np.arange(start, cutoff + 1, dtype=np.int64)
    future_days = np.arange(cutoff + 1, cutoff + h + 1, dtype=np.int64)
    all_days = np.concatenate([train_days, future_days])
    exog = known_exog(panel, all_days, rows)
    m = len(rows)

    def long(block: dict[str, np.ndarray], days: np.ndarray) -> pd.DataFrame:
        data = {
            "unique_id": np.repeat(rows.astype(np.int64), len(days)),
            "ds": np.tile(days, m),
        }
        data.update({k: np.ascontiguousarray(v, dtype=np.float32).ravel() for k, v in block.items()})
        return pd.DataFrame(data)

    mask = (train_days[None, :] >= first[rows, None]).astype(np.float32)
    train_block = {
        "y": panel.sales[rows][:, start - 1 : cutoff],
        "available_mask": mask,
        **{k: v[:, :history] for k, v in exog.items()},
    }
    futr_block = {k: v[:, history:] for k, v in exog.items()}
    static_df = pd.DataFrame({"unique_id": rows.astype(np.int64)})
    for name, col in STATIC_SOURCE.items():
        static_df[name] = _codes(panel.static[col])[rows]
    return Frames(long(train_block, train_days), static_df, long(futr_block, future_days), rows)


def _make_loss(cfg: NeuralConfig):
    """``DistributionLoss`` whose point output is the closed-form mean of the fitted distribution."""
    from neuralforecast.losses.pytorch import DistributionLoss

    class MeanDistributionLoss(DistributionLoss):
        """The first output column is ``distr.mean`` instead of an average of random draws."""

        def sample(self, distr_args, num_samples=None):
            samples, _, quants = super().sample(distr_args, num_samples)
            distr = self.get_distribution(distr_args=distr_args, **self.distribution_kwargs)
            return samples, distr.mean.unsqueeze(-1), quants

    kwargs = {"rho": cfg.tweedie_rho} if cfg.loss == "Tweedie" else {}
    if cfg.loss not in ("Tweedie", "Poisson"):
        raise ValueError(f"loss must be 'Tweedie' or 'Poisson', got {cfg.loss!r}")
    return MeanDistributionLoss(cfg.loss, quantiles=[0.5], num_samples=cfg.num_samples, **kwargs)


def _device_probe() -> pl.Callback:
    """Lightning callback that records the device the network trained on and the steps run.

    It writes into the module-level ``LAST_RUN`` because ``NeuralForecast`` deep-copies the
    model (and with it the callback) before fitting, so attributes on this object would be lost.
    """
    import pytorch_lightning as pl

    class DeviceProbe(pl.Callback):
        def on_train_start(self, trainer, pl_module) -> None:
            LAST_RUN["device"] = str(pl_module.device)
            LAST_RUN["loss_trace"] = []

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
            every = max(1, trainer.max_steps // 10)
            loss = trainer.callback_metrics.get("train_loss")
            if trainer.global_step % every == 0 and loss is not None:
                LAST_RUN["loss_trace"].append((int(trainer.global_step), round(float(loss), 3)))

        def on_train_end(self, trainer, pl_module) -> None:
            LAST_RUN["steps"] = int(trainer.global_step)

    return DeviceProbe()


def fit_predict(frames: Frames, cfg: NeuralConfig) -> np.ndarray:
    """Train one NHITS on ``frames`` and return ``(len(frames.rows), horizon)`` mean forecasts."""
    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS

    from liftcast.report.record import peak_rss_mb

    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)  # drop the per-fit banner
    torch.set_num_threads(THREADS)
    device = pick_device(cfg.accelerator)
    LAST_RUN.clear()
    LAST_RUN.update(device="unset", steps=0)
    model = NHITS(
        h=cfg.horizon,
        input_size=cfg.input_size,
        futr_exog_list=FUTR_EXOG,
        stat_exog_list=STAT_EXOG,
        loss=_make_loss(cfg),
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        num_lr_decays=cfg.num_lr_decays,
        early_stop_patience_steps=-1,
        val_check_steps=cfg.max_steps,
        batch_size=cfg.batch_size,
        windows_batch_size=cfg.windows_batch_size,
        start_padding_enabled=False,
        scaler_type=cfg.scaler_type,
        random_seed=cfg.random_seed,
        stack_types=list(cfg.stack_types),
        n_blocks=list(cfg.n_blocks),
        mlp_units=[list(u) for u in cfg.mlp_units],
        n_pool_kernel_size=list(cfg.n_pool_kernel_size),
        n_freq_downsample=list(cfg.n_freq_downsample),
        accelerator=device,
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[_device_probe()],
    )
    nf = NeuralForecast(models=[model], freq=1)
    t0 = time.perf_counter()
    nf.fit(df=frames.df, static_df=frames.static_df, val_size=0)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = nf.predict(futr_df=frames.futr_df)
    predict_s = time.perf_counter() - t0

    future_days = frames.futr_df["ds"].unique()
    table = pred.pivot(index="unique_id", columns="ds", values=MODEL_NAME)
    table = table.reindex(index=frames.rows, columns=future_days)
    if table.isna().any().any():
        raise RuntimeError("neuralforecast returned no forecast for some series or days")
    if float(table.to_numpy().max()) < 1e-6:
        # Every mean sits at the 1e-8 floor of neuralforecast's softplus parameterisation: the
        # network diverged. Refuse rather than let a backtest cache and score zeros.
        raise RuntimeError("NHITS collapsed: every forecast is at the distribution floor (training diverged)")
    mps_mb = torch.mps.driver_allocated_memory() / 2**20 if device == "mps" else 0.0
    train_loss = getattr(nf.models[0], "metrics", {}).get("train_loss")
    LAST_RUN.update(
        n_series=len(frames.rows),
        n_rows=len(frames.df),
        fit_s=round(fit_s, 1),
        predict_s=round(predict_s, 1),
        peak_rss_mb=round(peak_rss_mb(), 0),
        mps_driver_mb=round(mps_mb, 0),
        last_train_loss=None if train_loss is None else round(float(train_loss), 4),
    )
    print(f"{MODEL_NAME} run: " + " ".join(f"{k}={v}" for k, v in LAST_RUN.items()), flush=True)
    return table.to_numpy(dtype=np.float64)


def nhits_forecast(panel: Panel, horizon: int, cfg: NeuralConfig = DEFAULT) -> np.ndarray:
    """Fit one global NHITS on ``panel`` and forecast the ``horizon`` days after its origin.

    Returns
    -------
    numpy.ndarray
        ``(n_series, horizon)`` non-negative forecasts; zero for series with no sale so far.
    """
    if horizon != cfg.horizon:
        raise ValueError(f"horizon {horizon} does not match the configured horizon {cfg.horizon}")
    t0 = time.perf_counter()
    frames = training_frames(panel, cfg)
    build_s = time.perf_counter() - t0
    out = np.zeros((len(panel.static), horizon))
    if len(frames.rows):
        out[frames.rows] = fit_predict(frames, cfg)
        LAST_RUN["build_s"] = round(build_s, 1)
    return np.clip(np.nan_to_num(out), 0.0, None)


def _subpanel(panel: Panel, rows: np.ndarray) -> Panel:
    return Panel(
        panel.static.iloc[rows].reset_index(drop=True), panel.sales[rows], panel.prices[rows], panel.calendar
    )


def nhits_perstore_forecast(panel: Panel, horizon: int, cfg: NeuralConfig = PER_STORE) -> np.ndarray:
    """Fit one NHITS per store (``cfg.max_steps`` steps each) and assemble the bottom-level forecast.

    A training step costs the same whatever the number of series, so ten per-store fits cost
    ten times one global fit at equal ``max_steps``; this path trades compute for a smaller
    frame in memory and store-local weights.
    """
    out = np.zeros((len(panel.static), horizon))
    stores = panel.static["store_id"].to_numpy()
    for store in sorted(set(stores)):
        rows = np.flatnonzero(stores == store)
        out[rows] = nhits_forecast(_subpanel(panel, rows), horizon, replace(cfg, scope="global"))
    return out


def neural_forecast(panel: Panel, horizon: int, cfg: NeuralConfig = DEFAULT) -> np.ndarray:
    """Dispatch on ``cfg.scope`` (the registry's ``ModelFn`` for both NHITS specs)."""
    if cfg.scope == "global":
        return nhits_forecast(panel, horizon, cfg)
    if cfg.scope == "per_store":
        return nhits_perstore_forecast(panel, horizon, cfg)
    raise ValueError(f"scope must be 'global' or 'per_store', got {cfg.scope!r}")


def _smoke(store: str, cutoff: int, max_steps: int, accelerator: str) -> None:
    """Time a short fit on one store of the public history; prints facts, writes no rows."""
    from liftcast.data import m5

    history = m5.load_history()
    if cutoff > m5.HISTORY_END - DEFAULT.horizon:
        raise ValueError(f"cutoff must leave {DEFAULT.horizon} public days after it for the check")
    rows = np.flatnonzero(history.static["store_id"].to_numpy() == store)
    panel = _subpanel(history, rows).truncate(cutoff)
    cfg = replace(DEFAULT, max_steps=max_steps, accelerator=accelerator)
    print(f"smoke: store={store} series={len(rows)} cutoff=d_{cutoff} steps={max_steps}", flush=True)
    t0 = time.perf_counter()
    forecast = nhits_forecast(panel, DEFAULT.horizon, cfg)
    total_s = time.perf_counter() - t0
    actual = history.sales[rows, cutoff : cutoff + DEFAULT.horizon]
    naive = np.tile(panel.sales[:, -7:], (1, DEFAULT.horizon // 7))
    rmse = float(np.sqrt(np.mean((forecast - actual) ** 2)))
    rmse_naive = float(np.sqrt(np.mean((naive - actual) ** 2)))
    print(
        f"smoke: total_s={total_s:.1f} forecast_sum={forecast.sum():.0f} actual_sum={actual.sum():.0f} "
        f"rmse={rmse:.3f} seasonal_naive_rmse={rmse_naive:.3f} zero_share={np.mean(forecast == 0):.3f} "
        f"max={forecast.max():.1f}",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="NHITS timing smoke test on one store (no result rows)")
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--cutoff", type=int, default=1913, help="last training day (at most 1913)")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--accelerator", default="auto", choices=["auto", "mps", "cpu"])
    args = parser.parse_args()
    _smoke(args.store, args.cutoff, args.max_steps, args.accelerator)
