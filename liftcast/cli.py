"""Command-line interface: ``liftcast analyze``, ``liftcast power`` and ``liftcast sql``.

Every command validates its input before doing any work and exits with a non-zero status and a
one-line reason when the input is wrong, so the tool is safe to call from scripts and CI.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from liftcast.exp import power as power_calc
from liftcast.exp.scorecard import Scorecard, analyze, fmt_effect, fmt_level, fmt_p, fmt_rel
from liftcast.metrics.compile_sql import DataError, compile_spec, write_sql
from liftcast.metrics.spec import ExperimentSpec, SpecError, load_spec
from liftcast.report.scorecard_html import write_scorecard

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="liftcast: analyse A/B tests from a YAML metric spec, and size them before they run.",
)


def _fail(message: str) -> typer.Exit:
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=2)


def _load(spec_path: Path) -> ExperimentSpec:
    try:
        return load_spec(spec_path)
    except SpecError as error:
        raise _fail(str(error)) from error


def text_table(card: Scorecard) -> str:
    """Compact fixed-width rendering of a scorecard for the terminal."""
    header = (
        "metric",
        "arm",
        "control",
        "treatment",
        "change",
        "rel. lift",
        "CI (relative)",
        "adj. p",
        "result",
    )
    rows = [header]
    for item in card.comparisons:
        est = item.decision
        result = item.guardrail_status or ("significant" if item.significant else "not significant")
        rows.append(
            (
                item.metric, item.arm, fmt_level(est.control_mean, item.format),
                fmt_level(est.treatment_mean, item.format), fmt_effect(est.effect, item.format),
                fmt_rel(est.rel_effect), f"{fmt_rel(est.rel_ci_low)} to {fmt_rel(est.rel_ci_high)}",
                fmt_p(item.p_adjusted), result,
            )
        )  # fmt: skip
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    left = {0, 1, 8}
    lines = [
        "  ".join(
            cell.ljust(w) if i in left else cell.rjust(w)
            for i, (cell, w) in enumerate(zip(row, widths, strict=True))
        )
        for row in rows
    ]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(line.rstrip() for line in lines)


@app.command("analyze")
def analyze_command(
    spec_path: Annotated[
        Path, typer.Argument(metavar="SPEC", help="YAML experiment spec, e.g. specs/hillstrom.yaml.")
    ],
    data: Annotated[
        Path | None,
        typer.Option(
            "--data", help="Parquet file with one row per unit. Defaults to the file named in the spec."
        ),
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", help="Directory for <name>_scorecard.html and <name>_scorecard.json.")
    ] = Path("reports"),
) -> None:
    """Analyse an experiment: sample-ratio check, metric table, and an HTML + JSON scorecard."""
    spec = _load(spec_path)
    if data is not None and not data.is_file():
        raise _fail(f"data file not found: {data}")
    start = time.perf_counter()
    try:
        card = analyze(spec, data)
    except DataError as error:
        raise _fail(str(error)) from error
    elapsed = time.perf_counter() - start
    html_path = write_scorecard(card, out / f"{spec.name}_scorecard.html")
    json_path = out / f"{spec.name}_scorecard.json"
    json_path.write_text(card.model_dump_json(indent=2))
    split = ", ".join(f"{arm.name} {arm.n:,.0f}" for arm in card.arms)
    if card.srm.mismatch:
        typer.secho(
            f"SAMPLE RATIO MISMATCH (p {fmt_p(card.srm.p_value)}): {split}. Do not trust the metric results below.",
            fg=typer.colors.RED,
        )
    else:
        typer.echo(f"Sample ratio check passed (p = {fmt_p(card.srm.p_value)}): {split}.")
    typer.echo("")
    typer.echo(text_table(card))
    typer.echo("")
    typer.echo(f"{card.n_units:,.0f} units analysed in {elapsed:.2f} s. Wrote {html_path} and {json_path}.")


@app.command("power")
def power_command(
    baseline: Annotated[
        float, typer.Option(help="Baseline rate of the metric, a proportion in (0, 1), e.g. 0.15.")
    ],
    mde: Annotated[
        float, typer.Option(help="Smallest absolute change worth detecting, e.g. 0.01 for one point.")
    ],
    rho: Annotated[
        float,
        typer.Option(help="Correlation between the pre-period covariate and the metric (0 = no CUPED)."),
    ] = 0.0,
    alpha: Annotated[float, typer.Option(help="Two-sided significance level.")] = 0.05,
    power: Annotated[float, typer.Option(help="Probability of detecting a true effect of size --mde.")] = 0.8,
    treat_share: Annotated[float, typer.Option(help="Fraction of units assigned to treatment.")] = 0.5,
) -> None:
    """Required sample size for a two-arm test on a rate, with and without variance reduction."""
    checks = (
        (0 < baseline < 1, f"--baseline must be a proportion in (0, 1), got {baseline}"),
        (mde != 0, "--mde must be non-zero"),
        (0 < baseline + mde < 1, f"--baseline + --mde must stay inside (0, 1), got {baseline + mde:g}"),
        (-1 < rho < 1, f"--rho is a correlation and must lie in (-1, 1), got {rho}"),
        (0 < power < 1, f"--power must be in (0, 1), got {power}"),
    )
    for ok, message in checks:
        if not ok:
            raise _fail(message)
    variance, rho2 = baseline * (1 - baseline), rho**2
    try:
        plain = power_calc.sample_size(mde, variance, alpha=alpha, power=power, treat_share=treat_share)
        reduced = power_calc.sample_size(
            mde, variance, alpha=alpha, power=power, treat_share=treat_share, rho2=rho2
        )
    except ValueError as error:
        raise _fail(str(error)) from error
    typer.echo(
        f"Baseline {baseline:.4g}, minimum detectable change {mde:+.4g} absolute ({mde / baseline:+.1%} relative); "
        f"alpha {alpha:g} two-sided, power {power:g}, treatment share {treat_share:g}."
    )
    typer.echo(f"  Without variance reduction:            {plain:>14,.0f} units in total")
    typer.echo(f"  With CUPED (rho = {rho:g}, rho^2 = {rho2:.4g}): {reduced:>14,.0f} units in total")
    typer.echo(
        f"  Units saved: {plain - reduced:,.0f} ({1 - reduced / plain:.1%} of the unadjusted requirement)."
    )


@app.command("sql")
def sql_command(
    spec_path: Annotated[Path, typer.Argument(metavar="SPEC", help="YAML experiment spec.")],
    write: Annotated[
        Path | None, typer.Option("--write", help="Also write the query to <DIR>/<spec name>.sql.")
    ] = None,
) -> None:
    """Print the DuckDB query compiled from a spec (the only query the analysis runs)."""
    spec = _load(spec_path)
    typer.echo(compile_spec(spec).sql, nl=False)
    if write is not None:
        typer.echo(f"wrote {write_sql(spec, write)}", err=True)


if __name__ == "__main__":
    app()
