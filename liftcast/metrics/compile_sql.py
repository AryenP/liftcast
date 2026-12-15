"""Compile an experiment spec to one DuckDB query that returns per-arm sufficient statistics.

The generated statement has two parts. The ``unit`` CTE yields one row per randomisation unit
with every metric and covariate as a ``DOUBLE`` column. The outer query collapses it to one row
per arm holding counts, sums, sums of squares and cross-products. Those few numbers are all the
estimators in :mod:`liftcast.exp` need, so after a single scan an analysis costs
O(arms x metrics) whether the experiment had sixty thousand units or fourteen million.

Every value is cast to ``DOUBLE`` *before* it is squared or multiplied: flags stored as
``TINYINT`` would overflow and ``FLOAT`` features would lose half their digits otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from liftcast.exp.suffstats import Moments, RatioMoments
from liftcast.metrics.spec import ExperimentSpec, Metric

MAX_THREADS = 4


@dataclass(frozen=True)
class CompiledQuery:
    """The generated SQL for a spec.

    ``unit_sql`` returns one row per unit; ``sql`` is the complete statement (unit CTE plus the
    per-arm aggregation) that the scorecard executes and that is written to ``sql/<name>.sql``.
    """

    spec: ExperimentSpec
    unit_sql: str
    sql: str


@dataclass(frozen=True)
class ArmStats:
    """Sufficient statistics of one arm: its size and one moments object per metric.

    Mean metrics carry a :class:`Moments` whose covariates are ``Metric.all_covariates`` in
    order; ratio metrics carry a :class:`RatioMoments`.
    """

    n: float
    metrics: dict[str, Moments | RatioMoments]


class DataError(ValueError):
    """The data does not satisfy what the spec assumes; the message is safe to show to a user."""


def _quote(identifier: str) -> str:
    return f'"{identifier}"'


def _metric_columns(metric: Metric) -> list[tuple[str, str]]:
    """``(unit column alias, source expression)`` pairs a metric contributes to the unit CTE."""
    if metric.kind == "mean":
        return [(f"m_{metric.name}", metric.expression or "")]
    return [
        (f"m_{metric.name}__num", metric.numerator or ""),
        (f"m_{metric.name}__den", metric.denominator or ""),
    ]


def _used_covariates(spec: ExperimentSpec) -> list[str]:
    """Declared covariates that at least one metric uses, in declaration order."""
    used = {c for metric in spec.all_metrics for c in metric.all_covariates}
    return [name for name in spec.covariates if name in used]


def _unit_select(spec: ExperimentSpec) -> str:
    lines = [
        f"{_quote(spec.unit)} AS unit_id",
        f"CAST({_quote(spec.arm_column)} AS VARCHAR) AS arm",
    ]
    for metric in spec.all_metrics:
        lines += [f"CAST({expression} AS DOUBLE) AS {alias}" for alias, expression in _metric_columns(metric)]
    lines += [f"CAST({spec.covariates[name]} AS DOUBLE) AS x_{name}" for name in _used_covariates(spec)]
    body = ",\n".join(f"    {line}" for line in lines)
    group = "\nGROUP BY 1, 2" if spec.source.grain == "event" else ""
    return f"SELECT\n{body}\nFROM {_quote(spec.source.table)}{group}"


def _aggregate_select(spec: ExperimentSpec) -> str:
    value_columns = [alias for metric in spec.all_metrics for alias, _ in _metric_columns(metric)]
    value_columns += [f"x_{name}" for name in _used_covariates(spec)]
    null_test = "\n        OR ".join(f"{column} IS NULL" for column in value_columns)
    lines = [
        "arm",
        "COUNT(*) AS n",
        "COUNT(DISTINCT unit_id) AS n_units",
        f"COUNT(*) FILTER (\n        WHERE {null_test}\n    ) AS null_rows",
    ]
    covariates = _used_covariates(spec)
    for name in covariates:
        lines.append(f"SUM(x_{name}) AS {name}__sx")
    for i, a in enumerate(covariates):
        for b in covariates[i:]:
            if any(a in m.all_covariates and b in m.all_covariates for m in spec.all_metrics):
                lines.append(f"SUM(x_{a} * x_{b}) AS {a}__{b}__sxx")
    for metric in spec.all_metrics:
        name = metric.name
        if metric.kind == "mean":
            lines += [f"SUM(m_{name}) AS {name}__sy", f"SUM(m_{name} * m_{name}) AS {name}__syy"]
            lines += [f"SUM(x_{c} * m_{name}) AS {name}__{c}__sxy" for c in metric.all_covariates]
        else:
            num, den = f"m_{name}__num", f"m_{name}__den"
            lines += [
                f"SUM({num}) AS {name}__s_num",
                f"SUM({den}) AS {name}__s_den",
                f"SUM({num} * {num}) AS {name}__s_num2",
                f"SUM({den} * {den}) AS {name}__s_den2",
                f"SUM({num} * {den}) AS {name}__s_numden",
            ]
    body = ",\n".join(f"    {line}" for line in lines)
    return f"SELECT\n{body}\nFROM unit\nGROUP BY arm\nORDER BY arm"


def compile_spec(spec: ExperimentSpec) -> CompiledQuery:
    """Generate the sufficient-statistics query for ``spec``.

    The output is deterministic (no timestamps or paths) so the committed ``sql/<name>.sql``
    only changes when the spec or the compiler does.
    """
    unit_sql = _unit_select(spec)
    header = "\n".join(
        [
            f"-- Generated by `liftcast sql specs/{spec.name}.yaml`. Do not edit: change the spec and regenerate.",
            f"-- Experiment: {spec.name}. Source table: {spec.source.table} "
            f"({'one row per unit' if spec.source.grain == 'unit' else 'event rows, grouped to one row per unit'}).",
            "-- Output: one row per arm with the sufficient statistics (counts, sums, sums of squares and",
            "-- cross-products) from which every estimate in the scorecard is computed.",
        ]
    )
    indented = "\n".join(f"    {line}" for line in unit_sql.splitlines())
    sql = f"{header}\nWITH unit AS (\n{indented}\n)\n{_aggregate_select(spec)};\n"
    return CompiledQuery(spec, unit_sql, sql)


def write_sql(spec: ExperimentSpec, directory: str | Path) -> Path:
    """Write the compiled query to ``<directory>/<spec name>.sql`` and return the path."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{spec.name}.sql"
    path.write_text(compile_spec(spec).sql)
    return path


def connect(spec: ExperimentSpec, parquet: str | Path) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection with ``spec.source.table`` bound to a Parquet file.

    The table is a view, so only the columns the query touches are read. The thread count is
    capped because analyses share the machine with simulation and forecasting jobs.
    """
    path = Path(parquet).expanduser()
    if not path.is_file():
        raise DataError(f"data file not found: {path}")
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads = {MAX_THREADS}")
    literal = str(path).replace("'", "''")
    con.execute(f"CREATE VIEW {_quote(spec.source.table)} AS SELECT * FROM read_parquet('{literal}')")
    return con


def sufficient_statistics(spec: ExperimentSpec, con: duckdb.DuckDBPyConnection) -> dict[str, ArmStats]:
    """Run the compiled query and return :class:`ArmStats` keyed by arm *name*.

    Raises :class:`DataError` when the data contradicts the spec in a way that would bias the
    analysis silently: arm values the spec does not list, a declared arm with no rows, NULLs in
    a metric or covariate (``SUM`` skips them while ``COUNT(*)`` does not), or more than one row
    per unit in a table declared to be at unit grain.
    """
    try:
        cursor = con.execute(compile_spec(spec).sql)
    except duckdb.Error as error:
        raise DataError(f"the compiled query for spec {spec.name!r} failed in DuckDB: {error}") from error
    columns = [d[0] for d in cursor.description]
    rows = {row[0]: dict(zip(columns, row, strict=True)) for row in cursor.fetchall()}
    by_key = {arm.key: arm for arm in spec.arms}
    unknown = sorted(str(key) for key in rows if key not in by_key)
    if unknown:
        raise DataError(
            f"column {spec.arm_column!r} contains values the spec does not declare as arms: {unknown}. "
            "Declare them, or filter the source table before analysis."
        )
    missing = [arm.name for arm in spec.arms if arm.key not in rows]
    if missing:
        raise DataError(f"no rows found for arms {missing} (looked for {spec.arm_column!r} = their 'value')")
    out: dict[str, ArmStats] = {}
    for key, arm in by_key.items():
        row = rows[key]
        if row["null_rows"]:
            raise DataError(
                f"arm {arm.name!r} has {row['null_rows']} rows where a metric or covariate is NULL; "
                "make the expressions total (for example with coalesce) so every unit is counted"
            )
        if row["n_units"] != row["n"]:
            raise DataError(
                f"arm {arm.name!r} has {row['n']} rows but {row['n_units']} distinct {spec.unit!r} values; "
                "the unit must identify rows uniquely within an arm (use 'grain: event' with aggregate expressions)"
            )
        out[arm.name] = ArmStats(float(row["n"]), {m.name: _moments(m, row) for m in spec.all_metrics})
    return out


def _moments(metric: Metric, row: dict[str, float]) -> Moments | RatioMoments:
    name, n = metric.name, float(row["n"])
    if metric.kind == "ratio":
        return RatioMoments(
            n, *(float(row[f"{name}__{part}"]) for part in ("s_num", "s_den", "s_num2", "s_den2", "s_numden"))
        )
    covariates = metric.all_covariates
    sx = np.array([row[f"{c}__sx"] for c in covariates], dtype=np.float64)
    sxy = np.array([row[f"{name}__{c}__sxy"] for c in covariates], dtype=np.float64)
    sxx = np.empty((len(covariates), len(covariates)), dtype=np.float64)
    for i, a in enumerate(covariates):
        for j, b in enumerate(covariates):
            sxx[i, j] = row[f"{a}__{b}__sxx"] if f"{a}__{b}__sxx" in row else row[f"{b}__{a}__sxx"]
    return Moments(n, float(row[f"{name}__sy"]), float(row[f"{name}__syy"]), sx, sxx, sxy)


def select_covariates(moments: Moments, available: tuple[str, ...], wanted: tuple[str, ...]) -> Moments:
    """Restrict a :class:`Moments` to a subset of its covariates (a sub-block of each sum).

    One query collects the union of a metric's covariates; each adjustment set is then a slice,
    which is why several CUPED variants cost no extra scan.
    """
    index = [available.index(name) for name in wanted]
    return Moments(
        moments.n,
        moments.sy,
        moments.syy,
        moments.sx[index],
        moments.sxx[np.ix_(index, index)],
        moments.sxy[index],
    )
