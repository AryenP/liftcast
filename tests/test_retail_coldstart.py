"""Panel B cold-start check: ρ without the top unit, the cold-start rule, the report table and the G8 JSON.

Everything runs on hand-made arrays and rows; the script is loaded from scripts/p5_panel_b_coldstart.py.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from liftcast.bridge import retail_panel as rp
from liftcast.report import p5b
from liftcast.report.record import COLUMNS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "p5_panel_b_coldstart.py"
W1, W2 = "2010-06-07/2010-08-01", "2010-08-02/2010-09-26"
BAND_RUNS = 45_000  # 99% band at this many runs: coverage 94.74-95.26%, FPR 4.74-5.26%


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("p5_panel_b_coldstart", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tables(tmp_path, monkeypatch) -> Path:
    """Point the report at a scratch results folder so no real table is touched."""
    monkeypatch.setattr(p5b, "RESULTS", tmp_path)
    (tmp_path / "tables").mkdir()
    return tmp_path / "tables"


def row(**fields) -> dict[str, object]:
    base: dict[str, object] = dict.fromkeys(COLUMNS)
    base.update(phase="P5", dataset="online_retail_ii", subset="panel_B_customers")
    base.update(fields)
    return base


def test_rho_without_the_dominant_unit(mod) -> None:
    cov = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    y = np.array([2.0, 1.0, 4.0, 3.0, 100.0])
    assert mod.rho(cov, y) > 0.99  # one unit carries the correlation
    assert mod.top_unit(cov) == 4
    assert mod.rho_without(cov, y, mod.top_unit(cov)) == pytest.approx(0.6)  # the other four alone
    flipped = cov[::-1].copy()
    assert mod.top_unit(flipped) == 0 and mod.rho_without(flipped, y[::-1], 0) == pytest.approx(0.6)
    assert mod.top_unit(np.array([3.0, 7.0, 7.0])) == 1  # ties: first position
    assert np.isnan(mod.rho_without(np.array([1.0, 1.0, 5.0]), np.array([1.0, 2.0, 3.0]), 2))  # constant left
    assert np.isnan(mod.rho(np.array([1.0]), np.array([2.0])))


def test_coldstart_rule_first_purchase_within_8_weeks_and_history_under_4_weeks(mod) -> None:
    index = 40
    revenue = np.zeros((9, 50))
    revenue[0, index - 1] = 30.0  # one order the week before the window: 1 week of history, cold start
    revenue[1, index - 3] = 30.0  # 3 weeks of history, cold start
    revenue[1, index - 1] = 10.0  # a second order changes nothing
    revenue[2, index - 4] = 30.0  # 4 weeks of history: the ETS forecaster fits a model, not cold start
    revenue[3, index - 8] = 30.0  # new (within 8 weeks) but 8 weeks of history
    revenue[4, index - 9] = 30.0  # not new
    revenue[5, index - 30] = 30.0
    revenue[5, index - 1] = 30.0  # returning customer who also bought last week
    revenue[6, index] = 30.0  # buys only inside the window: not a unit at all
    revenue[7, index - 2] = 30.0  # 2 weeks of history, cold start
    revenue[8, index - 3 : index] = [5.0, 5.0, 5.0]  # bought in each of the 3 weeks before: still cold start
    units = rp.active_units(revenue, index)
    assert units.tolist() == [0, 1, 2, 3, 4, 5, 7, 8]
    cold = mod.coldstart_units(revenue, index, units)
    assert units[cold].tolist() == [0, 1, 7, 8]
    assert np.all(rp.new_customers(revenue, index, units)[cold])  # a subset of the "new" segment
    assert mod.MAX_HISTORY_WEEKS == 4 and mod.PREFIX == p5b.COLDSTART_PREFIX


def small_window(y, ets, chronos, pre8, pre26) -> rp.RetailWindow:
    n = y.size
    return rp.RetailWindow(
        start=dt.date(2010, 6, 7), index=27, units=np.arange(n), outcome=y,
        covariates={"forecast_ets": ets, "forecast_chronos": chronos, "pre_mean_8w": pre8, "pre_mean_26w": pre26},
        strata=np.zeros(n, dtype=np.int64), spend_26w=pre26 * 26, segment=np.zeros(n, dtype=np.int64),
        is_new=np.zeros(n, dtype=bool), train_windows=0,
    )  # fmt: skip


def test_rows_carry_only_correlations_counts_and_flags_and_render_as_the_table(mod, tables) -> None:
    y = np.array([2.0, 1.0, 4.0, 3.0, 0.0])
    window = small_window(
        y, np.array([1.0, 2.0, 3.0, 4.0, 100.0]), np.array([4.0, 3.0, 2.0, 1.0, 50.0]),
        np.array([2.0, 1.0, 4.0, 3.0, 10.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
    )  # fmt: skip
    is_cold = np.array([False, False, False, False, True])
    base = {"phase": "P5", "dataset": "online_retail_ii", "subset": "panel_B_customers", "n": 5, "window": W1}
    rows = mod.coldstart_rows(window, is_cold, base)
    assert len(rows) == 2 + 4 * 3 + 2 * 2
    assert all(r["metric"].startswith("coldstart|") for r in rows)
    assert all(set(r.keys()) - set(COLUMNS) == set() for r in rows)
    by = {(r["estimator_or_model"], r["metric"]): r["value"] for r in rows}
    assert by[("units", "coldstart|n_units")] == 5 and by[("units", "coldstart|n_coldstart")] == 1
    assert by[("forecast_ets", "coldstart|rho|drop=top_forecast_ets")] == pytest.approx(0.6)
    assert by[("forecast_chronos", "coldstart|rho|drop=top_forecast_chronos")] == pytest.approx(-0.6)
    assert by[("pre_mean_8w", "coldstart|rho|drop=top_forecast_ets")] == pytest.approx(1.0)
    assert by[("forecast_ets", "coldstart|rho|drop=none")] == pytest.approx(
        mod.rho(window.covariates["forecast_ets"], y)
    )
    assert by[("forecast_ets", "coldstart|top_unit_is_coldstart")] == 1
    assert by[("forecast_ets", "coldstart|top_unit_zero_outcome")] == 1
    assert by[("forecast_chronos", "coldstart|top_unit_is_coldstart")] == 1
    # No id, revenue or forecast value leaves the rows: every value is a correlation, a count or a flag.
    values = [r["value"] for r in rows]
    assert all(-1 <= v <= 5 for v in values if not np.isnan(v))
    assert not any("100" in str(r.get("notes", "")) for r in rows)

    p5b.build(pd.DataFrame([row(**r) for r in rows]))
    text = (tables / "p5b_coldstart.md").read_text()
    assert not (tables / "p5_table5b.md").exists()  # cold-start rows alone build only their own table
    assert text.startswith("**Cold-start units.**") and "fewer than 4 weeks" in text
    assert "| Jun 7–Aug 1, 2010 | 5 | 1 | " in text
    assert "/ 0.600 | " in text and "/ -0.600 | " in text and "/ 1.000 | yes / yes |" in text


def panel_b_rows() -> list[dict[str, object]]:
    """The smallest Panel B row set the existing tables need: one window, three estimators, pooled rows."""
    outcome = {"n_units": 2000, "n_new_customers": 300, "outcome_mean": 300.0, "outcome_median": 0.0,
               "outcome_skew": 20.0, "outcome_zero_share": 0.6, "outcome_top1pct_share": 0.3}  # fmt: skip
    rows = [
        row(window=W1, n=2000, estimator_or_model="outcome", metric=m, value=v) for m, v in outcome.items()
    ]
    rows.append(row(window=W1, n=2000, estimator_or_model="forecast_ets", metric="rho", value=0.65))
    # (estimator, complete coverage, complete FPR, stratified coverage, stratified FPR)
    pooled = [
        ("diff_in_means", 0.9505, 0.0495, 0.972, 0.028),  # inside both bands; conservative under stratified
        ("cuped_pre_mean_8w", 0.9563, 0.044, 0.9563, 0.044),  # above the band: fails complete only
        ("forecast_ets", 0.939, 0.061, 0.943, 0.057),  # anti-conservative: fails both
    ]
    for est, c_cov, c_fpr, s_cov, s_fpr in pooled:
        for design in ("complete", "stratified"):
            rows += [
                row(window=W1, n=2000, estimator_or_model=est, metric=f"bias|{design}|delta=0.01", value=0.1,
                    ci_low=-1.0, ci_high=1.0, sims=100),
                row(window=W1, n=2000, estimator_or_model=est, metric=f"units_for_80pct_power|{design}|delta=0.01",
                    value=1000.0 if est == "diff_in_means" else 600.0, sims=100),
                row(window=W1, n=2000, estimator_or_model=est, metric=f"variance_reduction|{design}", value=0.4, sims=100),
                row(window=W1, n=2000, estimator_or_model=est, metric=f"coverage_heterogeneous|{design}|delta=0.01",
                    value=0.95, sims=100),
            ]  # fmt: skip
        for design, cov, fpr in (("complete", c_cov, c_fpr), ("stratified", s_cov, s_fpr)):
            rows += [
                row(window="pooled", n=2000, estimator_or_model=est, metric=f"coverage|{design}|delta=0.01",
                    value=cov, sims=BAND_RUNS),
                row(window="pooled", n=2000, estimator_or_model=est, metric=f"fpr|{design}|delta=0.0",
                    value=fpr, sims=BAND_RUNS),
            ]  # fmt: skip
    return rows


def coldstart_rows_by_hand() -> list[dict[str, object]]:
    rows = []
    for window, n, k, flags in ((W1, 2000, 120, (1, 1)), (W2, 2100, 90, (0, 1))):
        rows += [row(window=window, n=n, estimator_or_model="units", metric="coldstart|n_units", value=float(n)),
                 row(window=window, n=n, estimator_or_model="units", metric="coldstart|n_coldstart", value=float(k))]  # fmt: skip
        for i, cov in enumerate(("forecast_ets", "forecast_chronos", "pre_mean_8w", "pre_mean_26w")):
            rows += [row(window=window, n=n, estimator_or_model=cov, metric="coldstart|rho|drop=none", value=0.5 + 0.01 * i),
                     row(window=window, n=n - 1, estimator_or_model=cov, metric="coldstart|rho|drop=top_forecast_ets", value=0.7 + 0.01 * i),
                     row(window=window, n=n - 1, estimator_or_model=cov, metric="coldstart|rho|drop=top_forecast_chronos", value=0.6 + 0.01 * i)]  # fmt: skip
        for by in ("forecast_ets", "forecast_chronos"):
            rows += [row(window=window, n=n, estimator_or_model=by, metric="coldstart|top_unit_is_coldstart", value=float(flags[0])),
                     row(window=window, n=n, estimator_or_model=by, metric="coldstart|top_unit_zero_outcome", value=float(flags[1]))]  # fmt: skip
    return rows


def test_build_writes_the_coldstart_table_from_rows_and_skips_it_without_them(tables) -> None:
    p5b.build(pd.DataFrame(panel_b_rows()))
    assert (tables / "p5_table5b.md").exists() and not (tables / "p5b_coldstart.md").exists()
    table5b_without = (tables / "p5_table5b.md").read_bytes()
    headline_without = (tables / "p5b_headline.md").read_bytes()

    p5b.build(pd.DataFrame(panel_b_rows() + coldstart_rows_by_hand()))
    text = (tables / "p5b_coldstart.md").read_text()
    lines = text.splitlines()
    assert lines[0].startswith("**Cold-start units.**") and "8 weeks before the window" in lines[0]
    assert lines[2].startswith(
        "| Window | Units | Cold-start units | ρ ETS (all / without its top unit) | ρ Chronos"
    )
    assert lines[3] == "|---|---:|---:|---:|---:|---:|---|"
    assert (
        lines[4]
        == "| Jun 7–Aug 1, 2010 | 2,000 | 120 | 0.500 / 0.700 | 0.510 / 0.610 | 0.520 / 0.720 | yes / yes |"
    )
    assert (
        lines[5]
        == "| Aug 2–Sep 26, 2010 | 2,100 | 90 | 0.500 / 0.700 | 0.510 / 0.610 | 0.520 / 0.720 | no / yes |"
    )
    assert len(lines) == 6
    # The cold-start rows leave the other tables byte-identical.
    assert (tables / "p5_table5b.md").read_bytes() == table5b_without
    assert (tables / "p5b_headline.md").read_bytes() == headline_without
    assert (
        "forecast_ets, forecast_ets" not in table5b_without.decode()
    )  # the covariate list is not duplicated


def test_g8_json_mirrors_the_dagger_logic_per_design(tables) -> None:
    p5b.build(pd.DataFrame(panel_b_rows()))
    g8 = json.loads((tables / "p5b_g8.json").read_text())
    assert [set(r) for r in g8] == [{"design", "estimator", "coverage", "fpr", "runs", "pass"}] * 6
    verdict = {(r["design"], r["estimator"]): r["pass"] for r in g8}
    assert verdict == {
        ("complete", "diff_in_means"): True, ("stratified", "diff_in_means"): True,
        ("complete", "cuped_pre_mean_8w"): False, ("stratified", "cuped_pre_mean_8w"): True,
        ("complete", "forecast_ets"): False, ("stratified", "forecast_ets"): False,
    }  # fmt: skip
    first = next(r for r in g8 if r["design"] == "complete" and r["estimator"] == "cuped_pre_mean_8w")
    assert first["coverage"] == pytest.approx(0.9563) and first["fpr"] == pytest.approx(0.044)
    assert all(r["runs"] == BAND_RUNS for r in g8)
    # The daggers in the written table agree with the JSON, design by design.
    text = (tables / "p5_table5b.md").read_text()
    complete = text[text.index("**Complete") : text.index("**Stratified")]
    stratified = text[text.index("**Stratified") :]
    assert complete.count("†") == 1 + sum(
        not r["pass"] for r in g8 if r["design"] == "complete"
    )  # + the legend
    assert stratified.count("†") == 1 + sum(not r["pass"] for r in g8 if r["design"] == "stratified")


def test_build_is_a_no_op_without_panel_b_rows(tables) -> None:
    other = pd.DataFrame(
        [{**row(), "phase": "P1", "subset": "x", "metric": "m", "value": 1.0, "window": "w"}]
    )
    p5b.build(other)
    assert list(tables.iterdir()) == []
