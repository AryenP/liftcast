"""Backtest harness, baselines and the statsforecast wrapper on a synthetic panel."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from liftcast.data.m5 import Panel, d_to_date, date_to_d
from liftcast.fc.backtest import BACKTEST_WINDOWS, EVAL_WINDOW, Window, run_backtest
from liftcast.fc.baselines import naive, seasonal_naive
from liftcast.fc.registry import MODELS
from liftcast.fc.stats_models import long_frame, stat_forecast
from liftcast.fc.synthetic import make_panel
from liftcast.fc.wrmsse import build_hierarchy

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_day_date_mapping_matches_the_m5_calendar() -> None:
    assert str(d_to_date(1)) == "2011-01-29"
    assert str(d_to_date(1941)) == "2016-05-22"
    assert str(d_to_date(1969)) == "2016-06-19"
    assert date_to_d(d_to_date(1830)) == 1830


def test_windows_are_contiguous_and_precede_eval() -> None:
    assert [w.name for w in BACKTEST_WINDOWS] == ["BT1", "BT2", "BT3", "BT4"]
    assert BACKTEST_WINDOWS[0].start == 1830 and BACKTEST_WINDOWS[3].end == 1941
    for prev, nxt in zip(BACKTEST_WINDOWS, [*BACKTEST_WINDOWS[1:], EVAL_WINDOW], strict=True):
        assert nxt.start == prev.end + 1 and prev.horizon == 28
    assert EVAL_WINDOW.cutoff == 1941


def test_baselines() -> None:
    panel = make_panel()
    np.testing.assert_array_equal(naive(panel, 3), np.repeat(panel.sales[:, -1:], 3, axis=1))
    snaive = seasonal_naive(panel, 10)
    np.testing.assert_array_equal(snaive[:, :7], panel.sales[:, -7:])
    np.testing.assert_array_equal(snaive[:, 7:], panel.sales[:, -7:-4])


def test_run_backtest_truncates_history_and_scores_oracle_as_zero() -> None:
    panel = make_panel()
    windows = [Window("A", 85, 112), Window("B", 113, 140)]
    seen = []

    def spy(train: Panel, horizon: int) -> np.ndarray:
        seen.append(train.cutoff)
        return seasonal_naive(train, horizon)

    results = run_backtest(spy, panel, windows, build_hierarchy(panel.static))
    assert seen == [84, 112]
    assert all(0 < r.score.total < 5 and r.score.per_level.shape == (12,) for r in results)

    def oracle(train: Panel, horizon: int) -> np.ndarray:
        return panel.sales[:, train.cutoff : train.cutoff + horizon]

    assert [r.score.total for r in run_backtest(oracle, panel, windows)] == [0.0, 0.0]


def test_run_backtest_rejects_windows_beyond_the_panel() -> None:
    with pytest.raises(ValueError, match="ends after the panel"):
        run_backtest(naive, make_panel(), [Window("late", 120, 147)])


def test_long_frame_drops_prelaunch_days_and_sets_fallbacks() -> None:
    sales = np.zeros((3, 50), dtype=np.float32)
    sales[0, 10:] = 1.0  # launches on day index 10
    sales[1, 45:] = 2.0  # only 5 observed days -> fallback to their mean
    frame, fallback = long_frame(sales, history_days=30, min_obs=14)
    assert fallback == {1: 2.0, 2: 0.0}
    assert set(frame["unique_id"]) == {0}
    assert frame["ds"].min() == 20 and len(frame) == 30


def test_stat_forecast_shapes_and_fallbacks() -> None:
    panel = make_panel()
    sales = panel.sales.copy()
    sales[4] = 0.0  # never sold -> zero forecast
    panel = Panel(panel.static, sales, panel.prices, panel.calendar)
    out = stat_forecast(panel, 14, model="ES_bu", history_days=84, min_obs=28, n_jobs=1)
    assert out.shape == (6, 14) and (out >= 0).all()
    assert (out[4] == 0).all()
    assert out[:4].mean() == pytest.approx(3.0, abs=1.0)


def test_final_log_appends_one_line_per_invocation(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("m5_final", SCRIPTS / "m5_final.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    log = tmp_path / "log.csv"
    assert module.append_log(log, "A", "abc", 0.61) == 1
    assert module.append_log(log, "B", "def", 0.72) == 1
    assert module.append_log(log, "A", "abc", 0.61) == 2
    lines = log.read_text().strip().splitlines()
    assert lines[0] == "timestamp,model,config_hash,wrmsse,commit" and len(lines) == 4
    assert [line.split(",")[1] for line in lines[1:]] == ["A", "B", "A"]


def test_registry_hashes_are_stable_and_distinct() -> None:
    hashes = {name: spec.config_hash for name, spec in MODELS.items()}
    assert len(set(hashes.values())) == len(hashes)
    assert MODELS["LGBM_blend"].components == ("LGBM_nonrec", "LGBM_rec")
    assert MODELS["LGBM_nonrec"].config_hash == MODELS["LGBM_nonrec"].config_hash
