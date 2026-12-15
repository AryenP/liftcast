"""Build the M5 tables and the per-level plot from ``results/rows/p2_*.csv``.

Usage: ``uv run python scripts/m5_report.py``

Outputs ``results/tables/m5_table3.md``, ``results/tables/m5_per_level.md`` and
``results/plots/m5_per_level_wrmsse.png``. Every number is read from the row files written by
``m5_backtest.py``, ``m5_final.py`` and ``m5_g2.py``; nothing is typed by hand except the
published score of the winning submission, which is labelled as such.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from liftcast.data.paths import RESULTS

PUBLISHED_WINNER = 0.520
LEVEL_NAMES = [
    "1 total", "2 state", "3 store", "4 category", "5 department", "6 state x cat",
    "7 state x dept", "8 store x cat", "9 store x dept", "10 item", "11 item x state",
    "12 item x store",
]  # fmt: skip
ORDER = ["Naive", "SeasonalNaive", "Croston_bu", "TSB_bu", "ADIDA_bu", "IMAPA_bu", "Theta_bu",
         "ARIMA_bu", "ES_bu", "LGBM_nonrec", "LGBM_rec", "LGBM_blend"]  # fmt: skip


def load_rows() -> pd.DataFrame:
    """All P2 M5 model rows (backtests and final evaluations)."""
    files = sorted((RESULTS / "rows").glob("p2_m5_*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def table3(rows: pd.DataFrame) -> tuple[str, list[str]]:
    """Markdown Table 3 and the models ordered as displayed."""
    total = rows[rows["metric"] == "wrmsse"]
    score = total.pivot_table(index="estimator_or_model", columns="window", values="value")
    wall = total.pivot_table(index="estimator_or_model", columns="window", values="wall_s")
    rss = rows.groupby("estimator_or_model")["peak_rss_mb"].max()
    models = sorted(score.index, key=lambda m: ORDER.index(m) if m in ORDER else len(ORDER))
    lines = [
        "# Table 3: M5 accuracy (WRMSSE, lower is better)",
        "",
        "Backtest windows BT1-BT4 are d_1830-1941 in four 28-day blocks (BT4 is the official",
        "validation window); every choice was made on their mean. Eval is d_1942-1969, scored",
        "once per model through `scripts/m5_final.py` (see `results/m5_final_log.csv`).",
        "",
        "| Model | Mean BT1-4 | BT4 | Eval | wall time | peak RAM | notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in models:
        get = score.loc[model].get
        bt_wall = wall.loc[model].get("mean_BT1-4")
        ev_wall = wall.loc[model].get("eval")
        walls = []
        if not pd.isna(bt_wall):
            walls.append(f"{bt_wall:.0f} s (4 backtests)")
        if ev_wall is not None and not pd.isna(ev_wall):
            walls.append(f"{ev_wall:.0f} s (final fit)")
        note = total.loc[total["estimator_or_model"] == model, "notes"].iloc[0].split(";")[0]
        lines.append(
            f"| {model} | {_fmt(get('mean_BT1-4'))} | {_fmt(get('BT4'))} | {_fmt(get('eval'))} "
            f"| {', '.join(walls)} | {rss[model] / 1024:.1f} GiB | {note} |"
        )
    lines.append(
        f"| M5 winner (YJ_STU) | n/a | n/a | {PUBLISHED_WINNER:.3f} | n/a | n/a "
        "| published; reproduced by gate G2, not our model |"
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


def main() -> None:
    """Write the tables and the plot."""
    rows = load_rows()
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "plots").mkdir(parents=True, exist_ok=True)
    text, models = table3(rows)
    (RESULTS / "tables" / "m5_table3.md").write_text(text)
    print(text)

    means = rows[(rows["metric"] == "wrmsse") & (rows["window"] == "mean_BT1-4")]
    lgbm = means[means["estimator_or_model"].str.startswith("LGBM")]
    chosen = ["ES_bu"] if "ES_bu" in models else []
    if len(lgbm):
        chosen.append(lgbm.sort_values("value")["estimator_or_model"].iloc[0])
    lines = ["# Per-level WRMSSE (12 M5 aggregation levels)", ""]
    for window in ("BT4", "eval"):
        frame = per_level(rows, chosen, window)
        if frame.empty:
            continue
        lines += [f"## Window: {window}", "", "| Level | " + " | ".join(frame.columns) + " |",
                  "|---|" + "---|" * frame.shape[1]]  # fmt: skip
        for level, values in frame.iterrows():
            cells = " | ".join(_fmt(v) for v in values)
            lines.append(f"| {LEVEL_NAMES[level - 1]} | {cells} |")
        lines.append("")
    lines.append("The best LightGBM model is the one with the lowest mean WRMSSE over BT1-BT4.")
    (RESULTS / "tables" / "m5_per_level.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    window = "eval" if (rows["window"] == "eval").any() else "BT4"
    frame = per_level(rows, chosen, window)
    g2 = pd.read_csv(RESULTS / "rows" / "p2_g2.csv")
    winner = g2[g2["metric"].str.startswith("wrmsse_level_") & (g2["window"] == window)]
    if len(winner):
        frame["M5 winner (published forecasts)"] = winner["value"].to_numpy()
    colors = ["#8a8f98", "#1f6feb", "#d97706"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / frame.shape[1]
    for j, name in enumerate(frame.columns):
        ax.bar(frame.index + (j - (frame.shape[1] - 1) / 2) * width, frame[name], width,
               label=name, color=colors[j % len(colors)])  # fmt: skip
    ax.set_xticks(frame.index)
    ax.set_xticklabels([n.split(" ", 1)[1] for n in LEVEL_NAMES], rotation=35, ha="right")
    ax.set_ylabel("weighted RMSSE of the level")
    label = "evaluation window d_1942-1969" if window == "eval" else "BT4 d_1914-1941"
    ax.set_title(f"M5 WRMSSE by aggregation level ({label})", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "m5_per_level_wrmsse.png", dpi=160)


if __name__ == "__main__":
    main()
