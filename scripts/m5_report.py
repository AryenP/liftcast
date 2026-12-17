"""Build the M5 tables and the per-level plot from ``results/rows/p2_*.csv``.

Usage: ``uv run python scripts/m5_report.py``

Outputs ``results/tables/m5_table3.md``, ``results/tables/m5_per_level.md`` and
``results/plots/m5_per_level_wrmsse.png``. Every number is read from the row files written by
``m5_backtest.py``, ``m5_final.py`` and ``m5_g2.py``; nothing is typed by hand except the
published score of the winning submission, which is labelled as such.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from liftcast.data.paths import RESULTS
from liftcast.fc.registry import MODELS

SELECTION = RESULTS / "m5_selection.json"

PUBLISHED_WINNER = 0.520
LEVEL_NAMES = [
    "1 total", "2 state", "3 store", "4 category", "5 department", "6 state x cat",
    "7 state x dept", "8 store x cat", "9 store x dept", "10 item", "11 item x state",
    "12 item x store",
]  # fmt: skip
ORDER = ["Naive", "SeasonalNaive", "Croston_bu", "TSB_bu", "ADIDA_bu", "IMAPA_bu", "Theta_bu",
         "ARIMA_bu", "ES_bu", "Chronos_bolt_small_median", "Chronos_bolt_small", "LGBM_nonrec",
         "LGBM_rec", "LGBM_blend"]  # fmt: skip
WINNER = "M5 winner (published)"
PER_LEVEL_MODELS = ["ES_bu", "Chronos_bolt_small", "LGBM_nonrec", "LGBM_rec", "LGBM_blend",
                    "LGBM_blend_sample", "LGBM_blend_MinT"]  # fmt: skip
PLOT_MODELS = ["ES_bu", "LGBM_nonrec", "LGBM_rec", "LGBM_blend"]
COLORS = {"ES_bu": "#9aa0a6", "LGBM_nonrec": "#7fb3f5", "LGBM_rec": "#e8a05c", "LGBM_blend": "#1f6feb",
          WINNER: "#3c4043"}  # fmt: skip
DESCRIPTION = {
    "Naive": "last day's sales, repeated",
    "SeasonalNaive": "same weekday last week",
    "ES_bu": "exponential smoothing (AutoETS) per item-store, summed up the hierarchy",
    "Chronos_bolt_small_median": "zero-shot foundation model, median forecast",
    "Chronos_bolt_small": "zero-shot foundation model, mean of its deciles",
    "LGBM_nonrec": "LightGBM, Tweedie loss, lags of 28-56 days, all 28 days at once",
    "LGBM_rec": "LightGBM, Tweedie loss, lags of 1-28 days, one day at a time",
    "LGBM_blend": "average of the two LightGBM forecasts",
}


def load_rows() -> pd.DataFrame:
    """All P2 M5 rows (backtests, final evaluations and diagnostics)."""
    files = sorted((RESULTS / "rows").glob("p2_m5_*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_selection() -> dict:
    """The committed model-selection record: rule, rounds, candidates and the model chosen in each."""
    return json.loads(SELECTION.read_text())


def table_models(rows: pd.DataFrame, selection: dict) -> list[str]:
    """Models shown in Table 3: registered models or selection candidates with a total WRMSSE row.

    Diagnostic row files (volume ratios, unregistered blends of cached forecasts) share the
    ``p2_m5_`` prefix but are not models and never appear here.
    """
    candidates = {m for r in selection["rounds"] for m in r["candidates"]}
    scored = set(rows.loc[rows["metric"] == "wrmsse", "estimator_or_model"])
    return sorted(scored & (set(MODELS) | candidates), key=_order_key)


def _order_key(model: str) -> tuple[int, int, str]:
    registry_order = list(MODELS)
    return (
        ORDER.index(model) if model in ORDER else len(ORDER),
        registry_order.index(model) if model in registry_order else len(registry_order),
        model,
    )


def _describe(model: str) -> str:
    """One-line description: the registry's, or the legacy table for models no longer registered."""
    if model in MODELS and MODELS[model].description:
        return MODELS[model].description
    return DESCRIPTION.get(model, "")


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def _check_selection(score: pd.DataFrame, selection: dict) -> None:
    """The chosen model of every round must be what the rule picks among that round's candidates."""
    for rnd in selection["rounds"]:
        cands = [m for m in rnd["candidates"] if m in score.index]
        missing = set(rnd["candidates"]) - set(cands)
        if missing:
            raise SystemExit(f"round {rnd['round']}: no backtest rows for {sorted(missing)}")
        sub = score.loc[cands, ["mean_BT1-4", "BT4"]].round(6)
        best = sub.sort_values(["mean_BT1-4", "BT4"]).index[0]
        if best != rnd["chosen"]:
            raise SystemExit(
                f"round {rnd['round']}: the rule picks {best}, but {SELECTION.name} says {rnd['chosen']}"
            )


def table3(rows: pd.DataFrame, selection: dict) -> tuple[str, list[str]]:
    """Markdown Table 3 and the models ordered as displayed."""
    total = rows[rows["metric"] == "wrmsse"]
    score = total.pivot_table(index="estimator_or_model", columns="window", values="value")
    wall = total.pivot_table(index="estimator_or_model", columns="window", values="wall_s")
    rss = rows.groupby("estimator_or_model")["peak_rss_mb"].max()
    models = table_models(rows, selection)
    _check_selection(score, selection)
    rounds_of = {m: [] for m in models}
    chosen = {}
    for rnd in selection["rounds"]:
        for m in rnd["candidates"]:
            rounds_of.setdefault(m, []).append(str(rnd["round"]))
        chosen[rnd["chosen"]] = rnd["round"]
    several = len(selection["rounds"]) > 1
    lines = [
        "**Table 3. M5 accuracy, WRMSSE (lower is better).** Backtests BT1-BT4 are d_1830-1941 in four",
        "28-day blocks (BT4 is the official validation window), and every choice was made on their",
        "mean. Eval is d_1942-1969, scored once per model through `scripts/m5_final.py`",
        "(`results/m5_final_log.csv`). **Bold** is the model chosen on the backtests"
        + (" in each selection round (`results/m5_selection.json`)." if several else "."),
    ]
    if several:
        lines.append(
            "Round 2 candidates were built after the round 1 evaluation scores were known; "
            "the rule and the candidate list were committed before any of them was scored on eval."
        )
    head = "| Model | What it is | Mean BT1-4 | BT4 | Eval | Wall time | Peak RAM |"
    sep = "|---|---|---:|---:|---:|---|---:|"
    if several:
        head, sep = head.replace("| Model |", "| Model | Round |"), sep.replace("|---|", "|---|---|", 1)
    lines += ["", head, sep]
    for model in models:
        get = score.loc[model].get
        bt_wall = wall.loc[model].get("mean_BT1-4")
        ev_wall = wall.loc[model].get("eval")
        walls = []
        if not pd.isna(bt_wall):
            walls.append(f"{bt_wall:.0f} s (4 backtests)")
        if ev_wall is not None and not pd.isna(ev_wall):
            walls.append(f"{ev_wall:.0f} s (final fit)")
        name = f"**{model}**" if model in chosen else model
        rnd = f" {', '.join(rounds_of.get(model) or ['-'])} |" if several else ""
        lines.append(
            f"| {name} |{rnd} {_describe(model)} | {_fmt(get('mean_BT1-4'))} | {_fmt(get('BT4'))} "
            f"| {_fmt(get('eval'))} | {', '.join(walls)} | {rss[model] / 1024:.1f} GiB |"
        )
    rnd = " n/a |" if several else ""
    lines.append(
        f"| M5 winner (YJ_STU) |{rnd} published score, reproduced by gate G2; not our model | n/a | n/a "
        f"| {PUBLISHED_WINNER:.3f} | n/a | n/a |"
    )
    lines += [
        "",
        "Peak RAM is the peak resident set size of the scoring process (it includes the data and",
        "the WRMSSE scorer; statsforecast worker processes are not counted). Wall time is the",
        "model call only, on a shared machine.",
    ]
    return "\n".join(lines) + "\n", models


def per_level(rows: pd.DataFrame, models: list[str], window: str) -> pd.DataFrame:
    """Levels x models frame of per-level WRMSSE for one window."""
    sub = rows[rows["metric"].str.startswith("wrmsse_level_") & (rows["window"] == window)].copy()
    sub["level"] = sub["metric"].str.rsplit("_", n=1).str[-1].astype(int)
    frame = sub.pivot_table(index="level", columns="estimator_or_model", values="value")
    return frame.reindex(columns=[m for m in models if m in frame.columns])


def diagnostics(rows: pd.DataFrame) -> None:
    """Volume ratios per backtest and the recursive/non-recursive gap (``scripts/m5_diagnostics.py``)."""
    volume = rows[rows["metric"] == "volume_ratio"]
    if not volume.empty:
        frame = volume.pivot_table(index="estimator_or_model", columns="window", values="value")
        frame = frame.reindex([m for m in ORDER if m in frame.index])
        lines = ["**Forecast volume relative to actual sales** (total forecast over all item-stores and 28 days, "
                 "divided by total actual sales; 1.000 is unbiased in total).", "",
                 "| Model | " + " | ".join(frame.columns) + " |", "|---|" + "---:|" * frame.shape[1]]  # fmt: skip
        lines += [f"| {m} | " + " | ".join(f"{v:.3f}" for v in frame.loc[m]) + " |" for m in frame.index]
        (RESULTS / "tables" / "m5_volume.md").write_text("\n".join(lines) + "\n")
    gap = rows[rows["metric"].str.startswith("rec_over_nonrec")]
    if not gap.empty:
        frame = gap.pivot_table(index="window", columns="metric", values="value")
        lines = ["**Recursive over non-recursive LightGBM, ratio of total forecasts.** Day 1 is forecast "
                 "from real sales only; from day 2 the recursive model reads its own forecasts.", "",
                 "| Window | Day 1 | Days 2-28 |", "|---|---:|---:|"]  # fmt: skip
        for window in [w for w in ("BT1", "BT2", "BT3", "BT4", "eval") if w in frame.index]:
            day1, rest = (
                frame.loc[window, "rec_over_nonrec_day1"],
                frame.loc[window, "rec_over_nonrec_days2_28"],
            )
            lines.append(f"| {window} | {day1:.3f} | {rest:.3f} |")
        (RESULTS / "tables" / "m5_recursive_gap.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    """Write the tables and the plot."""
    rows = load_rows()
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "plots").mkdir(parents=True, exist_ok=True)
    text, models = table3(rows, load_selection())
    (RESULTS / "tables" / "m5_table3.md").write_text(text)
    print(text)

    shown = [m for m in PER_LEVEL_MODELS if m in models]
    g2 = pd.read_csv(RESULTS / "rows" / "p2_g2.csv")
    lines = []
    for window, label in (("eval", "evaluation window d_1942-1969"), ("BT4", "BT4 d_1914-1941")):
        frame = per_level(rows, shown, window)
        if frame.empty:
            continue
        winner = g2[g2["metric"].str.startswith("wrmsse_level_") & (g2["window"] == window)]
        if len(winner):
            frame[WINNER] = winner["value"].to_numpy()
        lines += [f"**Per-level WRMSSE, {label}.**", "",
                  "| Level | " + " | ".join(frame.columns) + " |", "|---|" + "---:|" * frame.shape[1]]  # fmt: skip
        for level, values in frame.iterrows():
            lines.append(f"| {LEVEL_NAMES[level - 1]} | " + " | ".join(_fmt(v) for v in values) + " |")
        lines.append("")
    (RESULTS / "tables" / "m5_per_level.md").write_text("\n".join(lines))
    print("\n".join(lines))

    diagnostics(rows)

    window = "eval" if (rows["window"] == "eval").any() else "BT4"
    frame = per_level(rows, [m for m in PLOT_MODELS if m in models], window)
    winner = g2[g2["metric"].str.startswith("wrmsse_level_") & (g2["window"] == window)]
    if len(winner):
        frame[WINNER] = winner["value"].to_numpy()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    width = 0.84 / frame.shape[1]
    for j, name in enumerate(frame.columns):
        ax.bar(frame.index + (j - (frame.shape[1] - 1) / 2) * width, frame[name], width,
               label=name, color=COLORS.get(name, "#5f6368"))  # fmt: skip
    ax.set_xticks(frame.index)
    ax.set_xticklabels([n.split(" ", 1)[1] for n in LEVEL_NAMES], rotation=35, ha="right")
    ax.set_ylabel("WRMSSE of the level")
    label = "evaluation window d_1942-1969" if window == "eval" else "BT4 d_1914-1941"
    ax.set_title(f"M5 WRMSSE by aggregation level, {label}", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "m5_per_level_wrmsse.png", dpi=160)


if __name__ == "__main__":
    main()
