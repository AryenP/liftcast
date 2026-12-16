"""Core-scaling report (P9 item 3): table and plot from hand-made rows, and the child-process protocol."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from liftcast.fc.lgbm import LgbmConfig
from liftcast.fc.synthetic import make_panel
from liftcast.report.p9_scaling import build, derived_rows, threads_of
from liftcast.report.record import COLUMNS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "p9_scaling.py"


def _row(estimator: str, k: int, value: float, lo: float, hi: float, metric: str = "wall_s", **extra) -> dict:
    return {"phase": "P9", "dataset": "m5", "subset": "store_CA_1", "n": 1000 if estimator == "lightgbm_fit" else 3049,
            "estimator_or_model": estimator, "metric": metric, "value": value, "ci_low": lo, "ci_high": hi,
            "sims": 3, "backend": f"threads={k}", **extra}  # fmt: skip


def _hardware(metric: str, value: float) -> dict:
    return {"phase": "P9", "dataset": "m5", "subset": "store_CA_1", "estimator_or_model": "hardware",
            "metric": metric, "value": value, "notes": "Apple M2 Pro"}  # fmt: skip


def _unrelated() -> list[dict]:
    return [
        {"phase": "P9", "dataset": "criteo", "subset": "treated_users", "estimator_or_model": "aa_welch",
         "metric": "sims_per_second", "value": 3.8, "backend": "pandas"},
        {"phase": "P5", "dataset": "m5", "subset": "panel_A_item_store", "estimator_or_model": "diff_in_means",
         "metric": "rho", "value": 0.5},
    ]  # fmt: skip


def scaling_rows() -> pd.DataFrame:
    """Rows in shuffled thread order, round-tripped through CSV so dtypes match ``results.csv``."""
    rows = [
        _row("lightgbm_fit", 4, 2.5, 2.4, 2.7), _row("lightgbm_fit", 12, 2.0, 1.9, 2.2),
        _row("lightgbm_fit", 1, 10.0, 9.8, 10.4), _row("lightgbm_fit", 2, 5.5, 5.4, 5.6),
        _row("autoets_fit", 2, 30.0, 29.0, 31.0), _row("autoets_fit", 12, 10.0, 9.0, 11.0),
        _row("autoets_fit", 1, 50.0, 49.0, 51.0), _row("autoets_fit", 4, 20.0, 19.0, 21.0),
        _row("lightgbm_fit", 4, 2.4, float("nan"), float("nan"), metric="wall_s_repeat", seed_start=0),
        _row("lightgbm_fit", 4, 2.7, float("nan"), float("nan"), metric="wall_s_repeat", seed_start=1),
        _hardware("performance_cores", 8), _hardware("efficiency_cores", 4),
        *_unrelated(),
    ]  # fmt: skip
    frame = pd.DataFrame(rows).reindex(columns=COLUMNS)
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)))


def test_threads_of_parses_the_backend_label() -> None:
    assert threads_of("threads=12") == 12
    with pytest.raises(ValueError):
        threads_of("pandas")


def test_derived_rows_compute_speedup_and_efficiency_per_estimator() -> None:
    derived = pd.DataFrame(derived_rows(scaling_rows().to_dict("records")))
    assert set(derived.metric) == {"speedup_vs_1_thread", "parallel_efficiency"}
    assert len(derived) == 2 * 2 * 4  # two metrics, two estimators, four thread counts
    lgbm = derived[derived.estimator_or_model == "lightgbm_fit"].set_index(["metric", "backend"]).value
    assert lgbm[("speedup_vs_1_thread", "threads=1")] == pytest.approx(1.0)
    assert lgbm[("speedup_vs_1_thread", "threads=4")] == pytest.approx(4.0)
    assert lgbm[("parallel_efficiency", "threads=4")] == pytest.approx(1.0)
    assert lgbm[("speedup_vs_1_thread", "threads=12")] == pytest.approx(5.0)
    assert lgbm[("parallel_efficiency", "threads=12")] == pytest.approx(5.0 / 12)
    ets = derived[derived.estimator_or_model == "autoets_fit"].set_index(["metric", "backend"]).value
    assert ets[("speedup_vs_1_thread", "threads=2")] == pytest.approx(50 / 30)
    # wall_s_repeat rows are ignored: the 4-thread speedup above used the median row (2.5), not 2.4 or 2.7.
    assert int(derived.n.iloc[0]) in (1000, 3049)


def test_table_orders_threads_numerically_and_shows_speedups(tmp_path: Path) -> None:
    build(scaling_rows(), root=tmp_path)
    text = (tmp_path / "tables" / "p9_scaling.md").read_text()
    body = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert [line.split("|")[1].strip() for line in body] == ["1", "2", "4", "12"]
    cells = {int(line.split("|")[1]): [c.strip() for c in line.strip("|").split("|")] for line in body}
    assert cells[1][1:4] == ["10.0 [9.80-10.4]", "1.00x", "100%"]
    assert cells[4][1:4] == ["2.50 [2.40-2.70]", "4.00x", "100%"]
    assert cells[12][1:4] == ["2.00 [1.90-2.20]", "5.00x", "42%"]
    assert cells[2][4:7] == ["30.0 [29.0-31.0]", "1.67x", "83%"]
    assert "store CA_1 of M5" in text and "1,000 training rows" in text and "3,049 series" in text
    assert "8 performance and 4 efficiency cores (Apple M2 Pro)" in text
    plot = tmp_path / "plots" / "p9_scaling.png"
    assert plot.exists() and plot.stat().st_size > 1000


def test_table_marks_a_missing_family_without_failing(tmp_path: Path) -> None:
    rows = scaling_rows()
    build(rows[rows.estimator_or_model != "autoets_fit"], root=tmp_path)
    text = (tmp_path / "tables" / "p9_scaling.md").read_text()
    body = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert all([c.strip() for c in line.strip("|").split("|")][4:7] == ["—", "—", "—"] for line in body)
    assert "AutoETS:" not in text.splitlines()[0]


def test_build_writes_nothing_without_scaling_rows(tmp_path: Path) -> None:
    frame = pd.DataFrame(_unrelated()).reindex(columns=COLUMNS)
    build(frame, root=tmp_path)
    assert not (tmp_path / "tables").exists() and not (tmp_path / "plots").exists()


def _script_module():
    spec = importlib.util.spec_from_file_location("p9_scaling", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_child_output_parser_takes_the_last_json_line() -> None:
    module = _script_module()
    payload = {"kind": "lgbm", "threads": 2, "wall_s": 1.5}
    noisy = "[LightGBM] [Warning] something\n" + json.dumps(payload) + "\n"
    assert module.parse_child_output(noisy) == payload
    with pytest.raises(ValueError, match="no JSON line"):
        module.parse_child_output("nothing here\n")


def test_lgbm_child_times_a_fit_on_the_synthetic_panel(tmp_path: Path) -> None:
    module = _script_module()
    panel = module.store_panel(make_panel(), "CA_1")
    assert len(panel.static) == 3 and panel.sales.shape == (3, 140) and panel.prices.shape == (3, 140)
    cfg = replace(LgbmConfig(), train_days=100, n_rounds=5, num_leaves=4, min_data_in_leaf=5, max_bin=15)
    meta = module.prepare_workdir(panel, cfg, tmp_path)
    assert meta["n_rows"] == 300 and meta["train_window"] == "d_41-140"
    cmd = [sys.executable, str(SCRIPT), "--child", "lgbm", "--workdir", str(tmp_path), "--threads", "1"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)
    out = module.parse_child_output(proc.stdout)
    assert out["kind"] == "lgbm" and out["threads"] == 1 and out["n"] == 300 and out["n_rounds"] == 5
    assert out["wall_s"] > 0 and out["peak_rss_mb"] > 0
