"""Global LightGBM Tweedie models for the M5 bottom level.

One gradient-boosted model is trained on all 30,490 series at once. Two strategies share the
same feature code and differ only in the smallest sales lag they may use:

* ``"nonrecursive"`` (``min_lag = 28``): every sales feature of day ``t`` uses sales up to
  ``t - 28`` only, so a single model forecasts the whole 28-day horizon directly from history.
* ``"recursive"`` (``min_lag = 1``): features use sales up to ``t - 1``; the horizon is
  forecast one day at a time and each day's forecast is fed back as if it were a sale. What is
  fed back is set by ``feedback``: the Tweedie mean itself (``"mean"``, the default), the mean
  rounded to a whole number (``"round"``), the mean with values below 0.5 set to zero
  (``"zero_lt_half"``) or a Poisson draw with the mean as its rate (``"sample"``). The returned
  forecast is the mean in every case; only the lag buffer differs.

Leak safety is structural. :func:`sales_features` receives a sales matrix that ends at the
forecast origin and raises if any requested day would need a later column, so a rolling
statistic cannot reach into the horizon. Prices, the calendar and SNAP days are published in
advance for the whole horizon and are used as known covariates; price statistics are expanding
(through day ``t``) or same-day cross-sectional, so they do not depend on the origin either.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import sparse

from liftcast.data.m5 import EVENT_COLS, STATIC_COLS, Panel

if TYPE_CHECKING:
    import lightgbm as lgb

THREADS = int(os.environ.get("LIFTCAST_THREADS", "8"))
CATEGORICAL = [*STATIC_COLS, *EVENT_COLS]
KNOWN_FEATURES = [
    *STATIC_COLS, "wday", "month", "mday", "week", *EVENT_COLS, "snap", "price",
    "price_chg_7", "price_rel_item", "price_rel_dept", "age",
]  # fmt: skip
FEEDBACK_MODES = ("mean", "round", "zero_lt_half", "sample")
# Fields added after the LGBM_rec and LGBM_nonrec backtests were run and cached. At their defaults
# they are left out of as_dict(), so the configuration hashes of those two models (logged in every
# result row as config=<hash>) are the same as before the fields existed.
LATER_FIELDS = ("feedback", "drop_features")


@dataclass(frozen=True)
class LgbmConfig:
    """Configuration of one LightGBM model (everything that determines its forecasts).

    Attributes
    ----------
    strategy : str
        ``"nonrecursive"`` or ``"recursive"``.
    lags : tuple of int
        Individual sales lags in days (each at least ``min_lag``).
    roll_windows : tuple of int
        Lengths of the rolling means, all ending at day ``t - min_lag``.
    train_days : int
        Number of most recent days used as training rows.
    tweedie_power : float
        Tweedie variance power (1 < p < 2).
    n_rounds, learning_rate, num_leaves, min_data_in_leaf, feature_fraction, bagging_fraction,
    max_bin, seed
        LightGBM training parameters; the number of rounds is fixed (no early stopping).
    feedback : str
        Recursive strategy only: what a day's forecast becomes in the lag buffer, one of
        ``FEEDBACK_MODES`` (see :func:`fed_back`). ``"sample"`` draws with ``seed``.
    drop_features : tuple of str
        Sales features left out of the model, by name (see ``available_sales_features``).
    """

    strategy: str = "nonrecursive"
    lags: tuple[int, ...] = (28, 35, 42, 49, 56)
    roll_windows: tuple[int, ...] = (7, 14, 28, 56, 182)
    train_days: int = 365
    tweedie_power: float = 1.1
    n_rounds: int = 300
    learning_rate: float = 0.1
    num_leaves: int = 127
    min_data_in_leaf: int = 200
    feature_fraction: float = 0.7
    bagging_fraction: float = 0.5
    max_bin: int = 63
    seed: int = 0
    feedback: str = "mean"
    drop_features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.feedback not in FEEDBACK_MODES:
            raise ValueError(f"unknown feedback {self.feedback!r}; expected one of {FEEDBACK_MODES}")
        if self.feedback != "mean" and self.strategy != "recursive":
            raise ValueError("feedback applies to the recursive strategy only")
        unknown = set(self.drop_features) - set(self.available_sales_features)
        if unknown:
            raise ValueError(f"drop_features names unknown features: {sorted(unknown)}")

    @property
    def min_lag(self) -> int:
        """Smallest sales lag the strategy may use."""
        if self.strategy == "nonrecursive":
            return 28
        if self.strategy == "recursive":
            return 1
        raise ValueError(f"unknown strategy {self.strategy!r}")

    @property
    def dow_lags(self) -> tuple[int, ...]:
        """The four most recent usable same-weekday lags."""
        first = -(-self.min_lag // 7) * 7
        return tuple(first + 7 * i for i in range(4))

    @property
    def available_sales_features(self) -> list[str]:
        """Every sales feature :func:`sales_features` can compute, before ``drop_features``."""
        return [
            *(f"lag_{k}" for k in self.lags),
            *(f"rmean_{w}" for w in self.roll_windows),
            "rstd_28",
            "rnonzero_28",
            "dow_mean_4",
        ]

    @property
    def sales_feature_names(self) -> list[str]:
        """Names of the columns produced by :func:`sales_features` (``drop_features`` left out)."""
        return [name for name in self.available_sales_features if name not in self.drop_features]

    @property
    def feature_names(self) -> list[str]:
        """All feature names in matrix column order."""
        return [*self.sales_feature_names, *KNOWN_FEATURES]

    def as_dict(self) -> dict:
        """JSON-serialisable form used for the configuration hash.

        A field in ``LATER_FIELDS`` is included only when it differs from its default, so that
        configurations written before the field existed keep their hash.
        """
        out = {"family": "lightgbm", **asdict(self)}
        for f in fields(self):
            if f.name in LATER_FIELDS and getattr(self, f.name) == f.default:
                del out[f.name]
        return out


def first_sale_day(sales: np.ndarray) -> np.ndarray:
    """1-based day of each series' first non-zero sale (NaN if it never sold)."""
    nonzero = sales != 0
    return np.where(nonzero.any(axis=1), nonzero.argmax(axis=1) + 1.0, np.nan)


def sales_features(sales: np.ndarray, days: np.ndarray, cfg: LgbmConfig) -> np.ndarray:
    """Lag and rolling features of ``days`` computed from ``sales``.

    Parameters
    ----------
    sales : numpy.ndarray
        ``(n, T)`` sales for days ``d_1 .. d_T``; nothing after ``d_T`` exists for this call.
    days : numpy.ndarray
        1-based target days; each must satisfy ``day - cfg.min_lag <= T``.
    cfg : LgbmConfig
        Lags and windows.

    Returns
    -------
    numpy.ndarray
        ``(n, len(days), n_sales_features)`` float32; NaN where a feature reaches before ``d_1``.

    Raises
    ------
    ValueError
        If a feature would need sales after ``d_T`` (a look-ahead) or a lag below ``min_lag``.
    """
    days = np.asarray(days, dtype=np.int64)
    n, t = sales.shape
    if min(cfg.lags) < cfg.min_lag:
        raise ValueError(f"lag {min(cfg.lags)} is below min_lag {cfg.min_lag}")
    if days.max() - cfg.min_lag > t:
        raise ValueError(f"day {days.max()} needs sales after d_{t} (min_lag {cfg.min_lag})")

    def at(day: np.ndarray) -> np.ndarray:
        out = np.full((n, len(day)), np.nan, dtype=np.float32)
        ok = day >= 1
        out[:, ok] = sales[:, day[ok] - 1]
        return out

    # Cumulative sums over just the columns the rolling windows can reach.
    end = days - cfg.min_lag  # last day inside every rolling window
    lo = max(int(end.min()) - max(*cfg.roll_windows, 28), 0)
    block = sales[:, lo : int(end.max())].astype(np.float64)
    zero = np.zeros((n, 1))
    csum = np.hstack([zero, block.cumsum(axis=1)])
    csum_sq = np.hstack([zero, (block**2).cumsum(axis=1)])
    csum_nz = np.hstack([zero, (block > 0).cumsum(axis=1)])

    def rolling(cum: np.ndarray, window: int) -> np.ndarray:
        out = np.full((n, len(days)), np.nan)
        ok = end - window >= 0
        out[:, ok] = (cum[:, end[ok] - lo] - cum[:, end[ok] - window - lo]) / window
        return out

    feats = {f"lag_{k}": at(days - k) for k in cfg.lags}
    feats |= {f"rmean_{w}": rolling(csum, w) for w in cfg.roll_windows}
    mean28 = rolling(csum, 28)
    feats["rstd_28"] = np.sqrt(np.maximum(rolling(csum_sq, 28) - mean28**2, 0.0))
    feats["rnonzero_28"] = rolling(csum_nz, 28)
    feats["dow_mean_4"] = np.mean([at(days - k) for k in cfg.dow_lags], axis=0)
    return np.stack([feats[name] for name in cfg.sales_feature_names], axis=-1).astype(np.float32)


def _codes(values: pd.Series) -> np.ndarray:
    return pd.Categorical(values, categories=sorted(values.unique())).codes.astype(np.float32)


def known_features(panel: Panel, days: np.ndarray, first_sale: np.ndarray) -> np.ndarray:
    """Static, calendar and price features of ``days`` (all known in advance).

    Parameters
    ----------
    panel : Panel
        Supplies ``static``, ``prices`` and ``calendar``; its sales are not read.
    days : numpy.ndarray
        1-based target days within the calendar.
    first_sale : numpy.ndarray
        ``(n,)`` first-sale day of each series as known at the forecast origin (NaN if none).

    Returns
    -------
    numpy.ndarray
        ``(n, len(days), len(KNOWN_FEATURES))`` float32 in ``KNOWN_FEATURES`` order.
    """
    days = np.asarray(days, dtype=np.int64)
    n, d = len(panel.static), len(days)
    idx = days - 1
    cal = panel.calendar
    out = np.empty((n, d, len(KNOWN_FEATURES)), dtype=np.float32)
    col = {name: j for j, name in enumerate(KNOWN_FEATURES)}

    for name in STATIC_COLS:
        out[:, :, col[name]] = _codes(panel.static[name])[:, None]
    dates = pd.DatetimeIndex(cal["date"])
    calendar_cols = {
        "wday": cal["wday"].to_numpy(),
        "month": cal["month"].to_numpy(),
        "mday": dates.day.to_numpy(),
        "week": dates.isocalendar().week.to_numpy(),
        **{name: _codes(cal[name]) for name in EVENT_COLS},
    }
    for name, values in calendar_cols.items():
        out[:, :, col[name]] = values[idx][None, :]
    snap = np.stack([cal[f"snap_{s}"].to_numpy() for s in sorted(panel.static["state_id"].unique())])
    out[:, :, col["snap"]] = snap[_codes(panel.static["state_id"]).astype(int)][:, idx]

    last = int(idx.max()) + 1
    prices = panel.prices[:, :last].astype(np.float64)
    listed = ~np.isnan(prices)
    filled = np.where(listed, prices, 0.0)
    price = prices[:, idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        expanding = (filled.cumsum(axis=1) / listed.cumsum(axis=1))[:, idx]
        prev = np.full((n, d), np.nan)
        ok = idx >= 7
        prev[:, ok] = prices[:, idx[ok] - 7]
        group = _codes(panel.static["store_id"] + "/" + panel.static["dept_id"]).astype(int)
        member = sparse.csr_matrix((np.ones(n), (group, np.arange(n))))
        dept_mean = (member @ filled[:, idx]) / (member @ listed[:, idx].astype(np.float64))
        out[:, :, col["price"]] = price
        out[:, :, col["price_chg_7"]] = price / prev - 1.0
        out[:, :, col["price_rel_item"]] = price / expanding
        out[:, :, col["price_rel_dept"]] = price / dept_mean[group]
    out[:, :, col["age"]] = days[None, :] - first_sale[:, None]
    return out


def training_matrix(panel: Panel, cfg: LgbmConfig) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix and target for the last ``cfg.train_days`` days of ``panel``.

    Days before a series' first sale are dropped (pre-launch zeros are not demand).

    Returns
    -------
    x : numpy.ndarray
        ``(n_rows, n_features)`` float32 in ``cfg.feature_names`` order.
    y : numpy.ndarray
        ``(n_rows,)`` unit sales.
    """
    days = np.arange(max(panel.cutoff - cfg.train_days, 0) + 1, panel.cutoff + 1)
    first = first_sale_day(panel.sales)
    n_sales = len(cfg.sales_feature_names)
    x = np.empty((len(panel.static), len(days), len(cfg.feature_names)), dtype=np.float32)
    x[:, :, :n_sales] = sales_features(panel.sales, days, cfg)
    x[:, :, n_sales:] = known_features(panel, days, first)
    keep = (days[None, :] >= first[:, None]).ravel()
    y = panel.sales[:, days - 1].ravel()[keep]
    return x.reshape(-1, x.shape[-1])[keep], y


def fit(x: np.ndarray, y: np.ndarray, cfg: LgbmConfig, threads: int = THREADS) -> lgb.Booster:
    """Train the Tweedie model for a fixed number of rounds.

    LightGBM is imported here, not at module load, so that importing this module's feature
    helpers or configuration never pulls its OpenMP runtime into a process that also runs torch.
    """
    import lightgbm as lgb

    params = {
        "objective": "tweedie",
        "tweedie_variance_power": cfg.tweedie_power,
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "min_data_in_leaf": cfg.min_data_in_leaf,
        "feature_fraction": cfg.feature_fraction,
        "bagging_fraction": cfg.bagging_fraction,
        "bagging_freq": 1,
        "max_bin": cfg.max_bin,
        "lambda_l2": 0.1,
        "seed": cfg.seed,
        "num_threads": threads,
        "force_col_wise": True,
        "verbosity": -1,
    }
    data = lgb.Dataset(x, label=y, feature_name=cfg.feature_names, categorical_feature=CATEGORICAL)
    return lgb.train(params, data, num_boost_round=cfg.n_rounds)


def fed_back(forecast: np.ndarray, feedback: str, rng: np.random.Generator) -> np.ndarray:
    """Value of a day's forecast that the recursive strategy writes into its sales buffer.

    Parameters
    ----------
    forecast : numpy.ndarray
        ``(n,)`` forecast means of one day.
    feedback : str
        ``"mean"`` returns the forecast as it is; ``"round"`` rounds it to the nearest whole
        number (halves to even); ``"zero_lt_half"`` replaces values below 0.5 by zero and keeps
        the rest; ``"sample"`` draws a Poisson count with the forecast as its rate from ``rng``.
    rng : numpy.random.Generator
        Source of the ``"sample"`` draws; unused by the other modes.
    """
    if feedback == "mean":
        return forecast
    if feedback == "round":
        return np.rint(forecast)
    if feedback == "zero_lt_half":
        return np.where(forecast < 0.5, 0.0, forecast)
    if feedback == "sample":
        return rng.poisson(np.maximum(forecast, 0.0)).astype(np.float64)
    raise ValueError(f"unknown feedback {feedback!r}; expected one of {FEEDBACK_MODES}")


def predict(model: lgb.Booster, panel: Panel, horizon: int, cfg: LgbmConfig) -> np.ndarray:
    """Forecast the ``horizon`` days after ``panel.cutoff`` with a fitted model.

    The non-recursive strategy predicts all days at once. The recursive strategy predicts day
    by day, appending each day's forecast, transformed by :func:`fed_back` according to
    ``cfg.feedback``, to the sales matrix before building the next day's features; the returned
    forecasts are the untransformed means. Series that never sold before the origin are forecast
    as zero.

    Returns
    -------
    numpy.ndarray
        ``(n_series, horizon)`` non-negative forecasts.
    """
    n, cutoff = len(panel.static), panel.cutoff
    days = np.arange(cutoff + 1, cutoff + horizon + 1)
    first = first_sale_day(panel.sales)
    known = known_features(panel, days, first)
    n_sales = len(cfg.sales_feature_names)
    x = np.empty((n, len(cfg.feature_names)), dtype=np.float32)
    out = np.zeros((n, horizon))
    if cfg.strategy == "nonrecursive":
        lagged = sales_features(panel.sales, days, cfg)
        for h in range(horizon):
            x[:, :n_sales], x[:, n_sales:] = lagged[:, h], known[:, h]
            out[:, h] = model.predict(x)
    else:
        rng = np.random.default_rng(cfg.seed)  # drawn from by the "sample" feedback only
        extended = np.concatenate([panel.sales, np.zeros((n, horizon), np.float32)], axis=1)
        for h in range(horizon):
            x[:, :n_sales] = sales_features(extended[:, : cutoff + h], days[h : h + 1], cfg)[:, 0]
            x[:, n_sales:] = known[:, h]
            out[:, h] = model.predict(x)
            extended[:, cutoff + h] = fed_back(out[:, h], cfg.feedback, rng)
    out[np.isnan(first)] = 0.0
    return np.clip(out, 0.0, None)


def lgbm_forecast(panel: Panel, horizon: int, cfg: LgbmConfig) -> np.ndarray:
    """Train on ``panel`` and forecast the next ``horizon`` days (a backtest ``ModelFn``)."""
    x, y = training_matrix(panel, cfg)
    model = fit(x, y, cfg)
    del x, y
    return predict(model, panel, horizon, cfg)
