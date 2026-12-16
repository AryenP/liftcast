"""Phase P9, item 3: how LightGBM and AutoETS fit time scale with threads on one M5 store.

Store CA_1 (3,049 series) with history to d_1913. LightGBM trains the LGBM_nonrec model on the
store's training matrix with ``num_threads`` = 1, 2, 4, 8, 12; AutoETS (statsforecast with the
ES_bu settings: season 7, no-trend search, 364 days of history) forecasts the store's series with
``n_jobs`` = 1, 2, 4, 8, 12 worker processes. Every timing runs in a fresh process that this
script starts with ``--child``; repeats are round-robin over the thread counts so thermal drift
is not confounded with the thread count, and a cool-down separates runs. The matrix and the
panel are built once by the parent and read by the children, so only the fit is timed. Run it
with nothing else heavy on the machine.

``--smoke`` runs the same code on the synthetic panel with threads 1 and 2, one repeat each, and
writes rows, table and plot under a temporary directory instead of ``results/``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from liftcast.data.m5 import Panel
from liftcast.report.record import peak_rss_mb

SCRIPT = Path(__file__).resolve()
THREADS = (1, 2, 4, 8, 12)
HORIZON = 28
HISTORY_DAYS, MIN_OBS = 364, 28  # the ES_bu settings in liftcast.fc.registry
ESTIMATOR = {"lgbm": "lightgbm_fit", "autoets": "autoets_fit"}


def thermal() -> str:
    """``pmset -g therm`` on one line (empty when the command is unavailable)."""
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    except OSError:
        return ""
    return "; ".join(part.strip() for part in " ".join(out.split()).split("Note:") if part.strip())[:200]


def sysctl(name: str) -> str:
    """Value of one ``sysctl`` key, or an empty string when it cannot be read."""
    try:
        return subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def store_panel(panel: Panel, store_id: str) -> Panel:
    """The series of one store as a new panel (static rows, sales and prices filtered together)."""
    mask = (panel.static["store_id"] == store_id).to_numpy()
    if not mask.any():
        raise ValueError(f"no series for store {store_id!r}")
    return Panel(
        static=panel.static[mask].reset_index(drop=True),
        sales=panel.sales[mask],
        prices=panel.prices[mask],
        calendar=panel.calendar,
    )


def save_panel(panel: Panel, workdir: Path) -> None:
    panel.static.to_parquet(workdir / "static.parquet", index=False)
    np.save(workdir / "sales.npy", panel.sales)
    np.save(workdir / "prices.npy", panel.prices)
    panel.calendar.to_parquet(workdir / "calendar.parquet", index=False)


def load_panel(workdir: Path) -> Panel:
    return Panel(
        static=pd.read_parquet(workdir / "static.parquet"),
        sales=np.load(workdir / "sales.npy"),
        prices=np.load(workdir / "prices.npy"),
        calendar=pd.read_parquet(workdir / "calendar.parquet"),
    )


def prepare_workdir(panel: Panel, cfg: Any, workdir: Path) -> dict[str, Any]:
    """Write the LightGBM matrix, its configuration and the panel for the children to read."""
    from liftcast.fc.lgbm import training_matrix

    x, y = training_matrix(panel, cfg)
    np.save(workdir / "x.npy", x)
    np.save(workdir / "y.npy", y)
    (workdir / "config.json").write_text(json.dumps(asdict(cfg)))
    save_panel(panel, workdir)
    first_day = max(panel.cutoff - cfg.train_days, 0) + 1
    return {
        "n_rows": int(len(y)),
        "n_features": int(x.shape[1]),
        "n_series": int(len(panel.static)),
        "cutoff": int(panel.cutoff),
        "train_window": f"d_{first_day}-{panel.cutoff}",
        "history_window": f"d_{max(panel.cutoff - HISTORY_DAYS, 0) + 1}-{panel.cutoff}",
    }


def child_lgbm(workdir: Path, threads: int) -> dict[str, Any]:
    """Time one LightGBM fit with ``threads`` threads (runs in its own process)."""
    from liftcast.fc.lgbm import LgbmConfig, fit

    x, y = np.load(workdir / "x.npy"), np.load(workdir / "y.npy")
    raw = json.loads((workdir / "config.json").read_text())
    cfg = LgbmConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
    fit(x[:1000], y[:1000], replace(cfg, n_rounds=1), threads=threads)  # warm-up, not timed
    start = time.perf_counter_ns()
    fit(x, y, cfg, threads=threads)
    wall = (time.perf_counter_ns() - start) / 1e9
    return {"kind": "lgbm", "threads": threads, "n": int(len(y)), "wall_s": wall, "peak_rss_mb": peak_rss_mb(),
            "n_features": int(x.shape[1]), "n_rounds": cfg.n_rounds}  # fmt: skip


def child_autoets(workdir: Path, threads: int) -> dict[str, Any]:
    """Time one statsforecast AutoETS pass with ``threads`` worker processes (runs in its own process)."""
    from statsforecast import StatsForecast

    from liftcast.fc.stats_models import STAT_MODELS, long_frame

    sales = np.load(workdir / "sales.npy")
    start = time.perf_counter_ns()
    frame, fallback = long_frame(sales, HISTORY_DAYS, MIN_OBS)
    frame_s = (time.perf_counter_ns() - start) / 1e9
    ids = frame["unique_id"].unique()
    warm = frame[frame["unique_id"].isin(ids[:10])]
    StatsForecast(models=[STAT_MODELS["ES_bu"]()], freq=1, n_jobs=1).forecast(df=warm, h=HORIZON)  # warm-up
    engine = StatsForecast(models=[STAT_MODELS["ES_bu"]()], freq=1, n_jobs=threads)
    start = time.perf_counter_ns()
    pred = engine.forecast(df=frame, h=HORIZON)
    wall = (time.perf_counter_ns() - start) / 1e9
    if len(pred) != len(ids) * HORIZON:
        raise RuntimeError(f"expected {len(ids) * HORIZON} forecast rows, got {len(pred)}")
    return {"kind": "autoets", "threads": threads, "n": int(len(ids)), "wall_s": wall, "peak_rss_mb": peak_rss_mb(),
            "n_fallback": len(fallback), "frame_build_s": frame_s}  # fmt: skip


def parse_child_output(stdout: str) -> dict[str, Any]:
    """The last JSON object line a child printed (libraries may print other lines before it)."""
    for line in reversed(stdout.strip().splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line)
    raise ValueError("child printed no JSON line")


def run_child(kind: str, workdir: Path, threads: int, timeout: float) -> dict[str, Any]:
    cmd = [sys.executable, str(SCRIPT), "--child", kind, "--workdir", str(workdir), "--threads", str(threads)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{kind} with threads={threads} failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}"
        )
    return parse_child_output(proc.stdout)


def benchmark(
    workdir: Path, repeats: dict[str, int], threads: tuple[int, ...], cooldown: float, timeout: float
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    """Run every (kind, thread count) ``repeats[kind]`` times, round-robin over the thread counts."""
    runs: dict[str, dict[int, list[dict[str, Any]]]] = {kind: {k: [] for k in threads} for kind in repeats}
    total = sum(r * len(threads) for r in repeats.values())
    done = 0
    for kind, n_rep in repeats.items():
        for rep in range(n_rep):
            for k in threads:
                out = run_child(kind, workdir, k, timeout)
                runs[kind][k].append(out)
                done += 1
                print(
                    f"[{done}/{total}] {kind} threads={k} repeat {rep + 1}/{n_rep}: {out['wall_s']:.2f} s",
                    flush=True,
                )
                if done < total:
                    time.sleep(cooldown)
    return runs


def rows_from_runs(
    runs: dict[str, dict[int, list[dict[str, Any]]]],
    meta: dict[str, Any],
    base: dict[str, Any],
    cfg_hash: str,
    cooldown: float,
    therm: str,
) -> list[dict[str, Any]]:
    """One ``wall_s`` row (median, min-max) and one ``wall_s_repeat`` row per run, per kind and thread count."""
    rows = []
    for kind, per_k in runs.items():
        for k, outs in per_k.items():
            if not outs:
                continue
            walls = np.array([o["wall_s"] for o in outs])
            n_rep = len(outs)
            if kind == "lgbm":
                window = meta["train_window"]
                what = (
                    f"config={cfg_hash}; LightGBM num_threads={k}; {outs[0]['n_rounds']} rounds, "
                    f"{outs[0]['n_features']} features, training rows {window} ({meta['n_series']:,} series)"
                )
            else:
                window = meta["history_window"]
                where = "in-process" if k == 1 else f"{k} worker processes started inside the timed call"
                what = (
                    f"AutoETS season 7, no-trend search (ES_bu settings), history {HISTORY_DAYS} days, "
                    f"n_jobs={k} {where}; {outs[0]['n_fallback']} of {meta['n_series']:,} series below "
                    f"{MIN_OBS} observations take the mean fallback outside the timing; frame build "
                    f"{np.median([o['frame_build_s'] for o in outs]):.2f} s, not timed"
                )
            rep_word = f"{n_rep} repeat" + ("s" if n_rep != 1 else "")
            common = (
                f"{what}; {rep_word} in fresh processes, round-robin over thread counts, "
                f"{cooldown:g} s cool-down, one small warm-up fit before the timed fit; peak RSS is the "
                f"timing process only; thermal {therm}"
            )
            head = {**base, "n": outs[0]["n"], "estimator_or_model": ESTIMATOR[kind], "window": window,
                    "backend": f"threads={k}"}  # fmt: skip
            rows.append({**head, "metric": "wall_s", "value": float(np.median(walls)), "ci_low": float(walls.min()),
                         "ci_high": float(walls.max()), "sims": n_rep, "seed_start": 0, "seed_end": n_rep - 1,
                         "wall_s": float(np.median(walls)), "peak_rss_mb": float(max(o["peak_rss_mb"] for o in outs)),
                         "notes": common})  # fmt: skip
            for rep, out in enumerate(outs):
                rows.append({**head, "metric": "wall_s_repeat", "value": float(out["wall_s"]), "sims": 1,
                             "seed_start": rep, "seed_end": rep, "wall_s": float(out["wall_s"]),
                             "peak_rss_mb": float(out["peak_rss_mb"]),
                             "notes": f"repeat {rep + 1} of {n_rep}; seed columns index the repeat"})  # fmt: skip
    return rows


def hardware_rows(base: dict[str, Any]) -> list[dict[str, Any]]:
    """Performance and efficiency core counts from ``sysctl`` (NaN where unavailable)."""
    chip = sysctl("machdep.cpu.brand_string")
    rows = []
    for metric, key in (
        ("performance_cores", "hw.perflevel0.physicalcpu"),
        ("efficiency_cores", "hw.perflevel1.physicalcpu"),
    ):
        raw = sysctl(key)
        rows.append({**base, "estimator_or_model": "hardware", "metric": metric,
                     "value": float(raw) if raw.isdigit() else math.nan, "notes": chip})  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--child", choices=sorted(ESTIMATOR), help="internal: time one fit and print a JSON line"
    )
    parser.add_argument("--workdir", type=Path, help="internal: directory prepared by the parent")
    parser.add_argument(
        "--threads", default=",".join(map(str, THREADS)), help="comma-separated thread counts"
    )
    parser.add_argument("--repeats-lgbm", type=int, default=3)
    parser.add_argument("--repeats-autoets", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=5.0, help="seconds between runs")
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds allowed per child process")
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--cutoff", type=int, default=1913, help="last history day used (d_<cutoff>)")
    parser.add_argument("--smoke", action="store_true", help="synthetic panel, threads 1 and 2, one repeat")
    parser.add_argument("--out", type=Path, help="smoke only: directory for rows, table and plot")
    args = parser.parse_args()
    threads = tuple(int(t) for t in args.threads.split(","))

    if args.child:
        fn = child_lgbm if args.child == "lgbm" else child_autoets
        print(json.dumps(fn(args.workdir, threads[0])), flush=True)
        return

    from liftcast.fc.registry import LGBM_NONRECURSIVE, MODELS
    from liftcast.report import record as record_module

    cfg, cfg_hash = LGBM_NONRECURSIVE, MODELS["LGBM_nonrec"].config_hash
    if args.smoke:
        from liftcast.fc.synthetic import make_panel

        panel = store_panel(make_panel(), args.store)
        cfg = replace(cfg, train_days=100, n_rounds=20, num_leaves=7, min_data_in_leaf=5, max_bin=15)
        cfg_hash = "smoke (reduced configuration)"
        threads, repeats, dataset, name = (1, 2), {"lgbm": 1, "autoets": 1}, "synthetic", "p9_scaling_smoke"
        out_dir = args.out or Path(tempfile.mkdtemp(prefix="p9_scaling_smoke_"))
        out_dir.mkdir(parents=True, exist_ok=True)
        record_module.RESULTS = out_dir  # keep smoke rows out of results/rows
    else:
        from liftcast.data.m5 import load_history

        panel = store_panel(load_history().truncate(args.cutoff), args.store)
        repeats, dataset, name = (
            {"lgbm": args.repeats_lgbm, "autoets": args.repeats_autoets},
            "m5",
            "p9_scaling",
        )
        out_dir = None
    base = {"phase": "P9", "dataset": dataset, "subset": f"store_{args.store}"}

    before = thermal()
    workdir = Path(tempfile.mkdtemp(prefix="p9_scaling_work_"))
    try:
        meta = prepare_workdir(panel, cfg, workdir)
        print(f"{meta['n_series']:,} series, {meta['n_rows']:,} training rows x {meta['n_features']} features; "
              f"threads {threads}, repeats {repeats}", flush=True)  # fmt: skip
        runs = benchmark(workdir, repeats, threads, args.cooldown, args.timeout)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    therm = f"before: {before} | after: {thermal()}"

    rows = rows_from_runs(runs, meta, base, cfg_hash, args.cooldown, therm)
    from liftcast.report.p9_scaling import build, derived_rows

    rows += derived_rows(rows)
    rows += hardware_rows(base)
    rows.append({**base, "estimator_or_model": "thermal_state", "metric": "pmset_therm", "value": math.nan,
                 "notes": therm})  # fmt: skip
    frame = record_module.record(name, rows)
    print(f"{len(frame)} rows -> {record_module.RESULTS / 'rows' / f'{name}.csv'}", flush=True)
    if out_dir is not None:
        build(frame, root=out_dir)
        print((out_dir / "tables" / "p9_scaling.md").read_text())
        print(f"plot -> {out_dir / 'plots' / 'p9_scaling.png'}")


if __name__ == "__main__":
    main()
