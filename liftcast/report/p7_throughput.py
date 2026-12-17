"""Table for the foundation-model throughput benchmark (phase P7), from recorded rows only.

``scripts/p7_fm_throughput.py`` records, per model and device, a ``series_per_second`` row
(median over the repeats, min-max in ``ci_low``/``ci_high``, peak RSS of the worker process in
``peak_rss_mb``), a ``checkpoint_load_s`` row and a ``parameter_count`` row, plus one
``system_state`` row whose notes hold the ``uptime`` and ``pmset -g therm`` output before and
after the run. The batch size, context length, horizon, repeat count and warm-up size are read
from the notes of the ``series_per_second`` rows, so nothing in the table is typed by hand.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from liftcast.data.paths import RESULTS

MODELS = {"Chronos_bolt_small": "Chronos-Bolt small", "Chronos3_small": "Chronos-3 small"}
DEVICES = {"mps": "MPS (Apple GPU)", "cpu": "CPU"}
METRICS = ("series_per_second", "checkpoint_load_s", "parameter_count")
MISSING = "—"
NOTE_FIELDS = {
    "batch_size": r"batch_size=(\d+)",
    "context_days": r"context_days=(\d+)",
    "horizon": r"horizon=(\d+)",
    "repeats": r"repeats=(\d+)",
    "warmup": r"warm-up on (\d+) series",
    "torch_threads": r"torch_threads=(\d+)",
    "requested": r"device requested (\w+), used (\w+)",
}


def format_parameters(count: float) -> str:
    """``47718016`` -> ``"47.7M"``, ``155645134`` -> ``"156M"``: three significant figures, M or B suffix."""
    if count is None or math.isnan(count):
        return MISSING
    for unit, scale in (("B", 1e9), ("M", 1e6)):
        if count >= scale:
            scaled = count / scale
            digits = 2 if scaled < 10 else 1 if scaled < 100 else 0
            return f"{scaled:.{digits}f}{unit}"
    return f"{count:,.0f}"


def note_fields(notes: object) -> dict[str, str]:
    """The settings the script writes into the notes of a ``series_per_second`` row.

    Keys are those of :data:`NOTE_FIELDS`; a key is absent when its pattern is not in the notes.
    ``requested`` holds the requested device only when it differs from the device used.
    """
    text = notes if isinstance(notes, str) else ""
    out: dict[str, str] = {}
    for key, pattern in NOTE_FIELDS.items():
        hit = re.search(pattern, text)
        if hit is None:
            continue
        if key == "requested":
            if hit.group(1) != hit.group(2):
                out[key] = hit.group(1)
        else:
            out[key] = hit.group(1)
    return out


def _merged_fields(notes: Iterable[object]) -> dict[str, str]:
    """Fields over several rows; a key with more than one distinct value gets them joined with ``/``."""
    seen: dict[str, list[str]] = {}
    for text in notes:
        for key, value in note_fields(text).items():
            values = seen.setdefault(key, [])
            if value not in values:
                values.append(value)
    return {key: "/".join(values) for key, values in seen.items()}


def _rate(value: float) -> str:
    if pd.isna(value):
        return MISSING
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


def _secs(value: float) -> str:
    if pd.isna(value):
        return MISSING
    return f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def _gib(megabytes: float) -> str:
    return MISSING if pd.isna(megabytes) else f"{megabytes / 1024:.1f} GiB"


def _rate_cell(row: pd.Series) -> str:
    if pd.isna(row["value"]):
        return MISSING
    text = _rate(row["value"])
    if not pd.isna(row["ci_low"]) and not pd.isna(row["ci_high"]):
        text += f" [{_rate(row['ci_low'])}-{_rate(row['ci_high'])}]"
    return text


def _place(row: pd.Series) -> str:
    subset = str(row["subset"])
    dataset = str(row["dataset"])
    label = subset.replace("store_", "store ") if subset.startswith("store_") else f"store {subset}"
    return f"{label} of {dataset.upper() if dataset == 'm5' else dataset}"


def _device_cell(backend: str, fields: dict[str, str]) -> str:
    label = DEVICES.get(backend, backend)
    if backend == "cpu" and "torch_threads" in fields:
        label += f" ({fields['torch_threads']} threads)"
    if "requested" in fields:
        label += f", requested {fields['requested']}"
    return label


def _caption(rates: pd.DataFrame) -> str:
    fields = _merged_fields(rates[~rates.value.isna()].notes)
    first = rates.iloc[0]
    sizes = []
    n = rates.n.dropna()
    if not n.empty:
        sizes.append(f"{int(n.iloc[0]):,} series")
    settings = []
    if "batch_size" in fields:
        settings.append(f"batch size {fields['batch_size']}")
    if "context_days" in fields:
        settings.append(f"{fields['context_days']} days of context")
    if "horizon" in fields:
        settings.append(f"{fields['horizon']} days ahead")
    if settings:
        sizes.append(", ".join(settings))
    repeats = fields.get("repeats")
    median = (
        f"median of {repeats} repeat{'s' if repeats != '1' else ''}" if repeats else "median of the repeats"
    )
    warmup = (
        f"a warm-up on {fields['warmup']} series discarded" if "warmup" in fields else "a warm-up discarded"
    )
    text = f"**Zero-shot throughput of the Chronos checkpoints on {_place(first)}**"
    if sizes:
        text += f" ({'; '.join(sizes)})"
    text += (
        f". Load time and rate are the {median}, each in a fresh process with {warmup}; brackets give the "
        "min-max, and peak RSS is the maximum over the repeats."
    )
    if any("includes checkpoint load" in str(t) for t in rates.notes):
        text += " The timed span includes loading the checkpoint from the local cache, which is also shown on its own."
    return text


def _system_line(results: pd.DataFrame) -> str:
    state = results[
        (results.phase == "P7")
        & (results.estimator_or_model == "system_state")
        & (results.metric == "uptime_and_thermal")
    ]
    notes = state.notes.iloc[0] if not state.empty else None
    if not isinstance(notes, str) or not notes.strip():
        return "The machine state (uptime, load averages and thermal notes) was not recorded for this run."
    text = " ".join(notes.split()).replace(" | ", "; ").rstrip(".")
    return f"Machine state from `uptime` and `pmset -g therm`, {text}."


def build(results: pd.DataFrame, root: Path | None = None) -> None:
    """Write ``results/tables/p7_fm_throughput.md``: one row per model and device.

    Returns without writing when there are no ``series_per_second`` rows. ``root`` replaces the
    results directory (tests point it at a temporary directory).
    """
    root = root or RESULTS
    p7 = results[
        (results.phase == "P7")
        & results.metric.isin(METRICS)
        & (results.estimator_or_model != "system_state")
    ].copy()
    rates = p7[p7.metric == "series_per_second"].copy()
    if rates.empty:
        return
    rates["backend"] = rates.backend.fillna("")
    models = [*MODELS, *(m for m in rates.estimator_or_model.unique() if m not in MODELS)]
    devices = [*DEVICES, *(d for d in rates.backend.unique() if d not in DEVICES)]
    rates["_model"] = rates.estimator_or_model.map(models.index)
    rates["_device"] = rates.backend.map(devices.index)
    rates = rates.sort_values(["_model", "_device"], kind="stable")

    def lookup(metric: str, model: str, backend: str) -> float:
        hit = p7[(p7.metric == metric) & (p7.estimator_or_model == model) & (p7.backend == backend)]
        return math.nan if hit.empty else float(hit.value.iloc[0])

    lines = [
        _caption(rates),
        "",
        "| Model | Device | Parameters | Checkpoint load (s) | Series per second | Peak RSS |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in rates.iterrows():
        model, backend = str(row["estimator_or_model"]), str(row["backend"])
        label = f"{model} ({MODELS[model]})" if model in MODELS else model
        cells = [
            label,
            _device_cell(backend, note_fields(row["notes"])),
            format_parameters(lookup("parameter_count", model, backend)),
            _secs(lookup("checkpoint_load_s", model, backend)),
            _rate_cell(row),
            _gib(row["peak_rss_mb"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", _system_line(results)]
    (root / "tables").mkdir(parents=True, exist_ok=True)
    (root / "tables" / "p7_fm_throughput.md").write_text("\n".join(lines) + "\n")
