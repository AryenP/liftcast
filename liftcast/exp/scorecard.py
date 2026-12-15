"""Experiment scorecard: a spec plus one table of sufficient statistics in, a readout out.

:func:`analyze` runs the query compiled from a spec, checks the sample ratio *first*, then
compares every treatment arm with control on every metric using the estimators in
:mod:`liftcast.exp`. The inference rules are fixed here, in code, so that no choice is made
after seeing results:

* A mean metric that declares ``covariates`` is judged on its CUPED estimate; any other mean
  metric on Welch's difference in means; a ratio metric on the delta method.
* Primary metrics x treatment arms form one family, adjusted with Holm (family-wise error).
* Secondary metrics x treatment arms form another, adjusted with Benjamini-Hochberg (false
  discovery rate).
* Guardrails are not adjusted: each is tested at ``alpha`` on its own, because for a guardrail
  the costly mistake is missing harm, and an adjustment would make harm harder to see.
* ``sensitivity_covariates`` are reported and never used for a decision.
* CUPED is unbiased only if the covariate has the same distribution in every arm, which holds for
  anything measured before assignment. Each pre-specified covariate is therefore tested for
  balance; if one differs between the arms (p below :data:`BALANCE_THRESHOLD`) the metric is
  judged on its unadjusted estimate and the adjusted one is shown only for reference.

The summary paragraph is assembled from the numbers by a fixed template.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
from pydantic import BaseModel

from liftcast.data.paths import DATA_ROOT
from liftcast.exp.cuped import cuped, cuped_from_arrays
from liftcast.exp.delta import ratio_test
from liftcast.exp.multiple import benjamini_hochberg, holm
from liftcast.exp.srm import srm_test
from liftcast.exp.suffstats import Moments, RatioMoments
from liftcast.exp.welch import Estimate, welch, welch_from_arrays
from liftcast.metrics.compile_sql import (
    ArmStats,
    DataError,
    connect,
    select_covariates,
    sufficient_statistics,
)
from liftcast.metrics.spec import ExperimentSpec, Metric

Role = Literal["primary", "secondary", "guardrail"]
BALANCE_THRESHOLD = 0.001
"""p-value below which a covariate is called imbalanced; as strict as the SRM alarm, for the same reason."""


class EstimateOut(BaseModel):
    """Serialisable copy of :class:`liftcast.exp.welch.Estimate`."""

    method: str
    control_mean: float
    treatment_mean: float
    effect: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    rel_effect: float
    rel_ci_low: float
    rel_ci_high: float

    @classmethod
    def from_estimate(cls, estimate: Estimate) -> EstimateOut:
        """Copy the fields a readout needs."""
        return cls(
            method=estimate.method, control_mean=estimate.control_mean, treatment_mean=estimate.treatment_mean,
            effect=estimate.effect, se=estimate.se, ci_low=estimate.ci_low, ci_high=estimate.ci_high,
            p_value=estimate.p_value, rel_effect=estimate.rel_effect, rel_ci_low=estimate.rel_ci_low,
            rel_ci_high=estimate.rel_ci_high,
        )  # fmt: skip


class Adjustment(BaseModel):
    """A CUPED estimate with the variance reduction it measured on this data.

    ``variance_reduction`` is ``1 - se_adjusted^2 / se_raw^2`` for this comparison; ``rho`` is the
    (multiple) correlation between the covariates and the outcome pooled within the two arms.
    """

    label: str
    covariates: list[str]
    estimate: EstimateOut
    variance_reduction: float
    rho: float


class BalanceCheck(BaseModel):
    """Difference in a pre-period covariate's mean between a treatment arm and control."""

    covariate: str
    arm: str
    control_mean: float
    treatment_mean: float
    difference: float
    p_value: float
    imbalanced: bool


class Comparison(BaseModel):
    """One treatment arm against control on one metric.

    ``decision`` is the estimate the verdict rests on: the CUPED estimate when covariates were
    pre-specified and passed the balance check, otherwise the unadjusted one.
    """

    metric: str
    label: str
    role: Role
    kind: Literal["mean", "ratio"]
    format: Literal["number", "percent"]
    direction: str
    arm: str
    control: str
    n_treatment: float
    n_control: float
    raw: EstimateOut
    adjusted: Adjustment | None
    sensitivity: list[Adjustment]
    balance: list[BalanceCheck]
    adjustment_used: bool
    decision: EstimateOut
    p_adjusted: float
    correction: Literal["holm", "benjamini-hochberg", "none"]
    family_size: int
    significant: bool
    guardrail_status: Literal["no significant harm", "significant harm"] | None = None


class ArmSummary(BaseModel):
    """An arm's size against its designed share."""

    name: str
    control: bool
    n: float
    observed_share: float
    designed_share: float


class SrmOut(BaseModel):
    """Sample-ratio check against the designed allocation."""

    chi2: float
    p_value: float
    threshold: float
    mismatch: bool


class Scorecard(BaseModel):
    """Everything a readout shows; serialises to JSON with ``model_dump_json``."""

    spec_name: str
    description: str
    hypothesis: str
    unit: str
    alpha: float
    n_units: float
    arms: list[ArmSummary]
    srm: SrmOut
    comparisons: list[Comparison]
    rules: list[str]
    summary_points: list[str]
    caveat: str
    summary: str
    citation: str | None
    query_wall_s: float

    def comparison(self, metric: str, arm: str) -> Comparison:
        """Look up one comparison by metric name and treatment arm name."""
        for item in self.comparisons:
            if item.metric == metric and item.arm == arm:
                return item
        raise KeyError(f"no comparison for metric {metric!r} and arm {arm!r}")


# --- number formatting (shared by the summary, the CLI table and the HTML report) ---------------


def fmt_p(p: float) -> str:
    """p-value with enough digits to compare against any conventional threshold."""
    if math.isnan(p):
        return "n/a"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def fmt_level(value: float, fmt: str) -> str:
    """A metric level: a percentage for rates, otherwise four significant figures."""
    if math.isnan(value):
        return "n/a"
    return f"{100 * value:.2f}%" if fmt == "percent" else f"{value:,.4g}"


def fmt_effect(value: float, fmt: str) -> str:
    """An absolute difference: percentage points for rates, otherwise signed units."""
    if math.isnan(value):
        return "n/a"
    return f"{100 * value:+.2f} pp" if fmt == "percent" else f"{value:+,.4g}"


def fmt_rel(value: float) -> str:
    """A relative lift as a signed percentage."""
    return "n/a" if math.isnan(value) else f"{100 * value:+.1f}%"


def fmt_share(value: float) -> str:
    """A proportion as an unsigned percentage."""
    return "n/a" if math.isnan(value) else f"{100 * value:.1f}%"


# --- analysis ---------------------------------------------------------------------------------------


def _resolve_source(spec: ExperimentSpec, source: duckdb.DuckDBPyConnection | str | Path | None):
    """Return ``(connection, owned)``; ``owned`` says whether this module must close it."""
    if isinstance(source, duckdb.DuckDBPyConnection):
        return source, False
    if source is None:
        if spec.source.parquet is None:
            raise DataError(
                f"spec {spec.name!r} names no parquet file; pass a data path or a DuckDB connection"
            )
        path = Path(spec.source.parquet).expanduser()
        source = path if path.is_absolute() else DATA_ROOT / path
    return connect(spec, source), True


def _adjustment(
    label: str, names: tuple[str, ...], metric: Metric, control: Moments, treatment: Moments, alpha: float
):
    available = metric.all_covariates
    result = cuped(
        select_covariates(control, available, names), select_covariates(treatment, available, names), alpha
    )
    return Adjustment(
        label=label,
        covariates=list(names),
        estimate=EstimateOut.from_estimate(result.adjusted),
        variance_reduction=result.variance_reduction,
        rho=math.sqrt(max(result.rho2, 0.0)),
    )


def _balance(metric: Metric, arm: str, control: Moments, treatment: Moments) -> list[BalanceCheck]:
    """Welch test of each of the metric's covariates between a treatment arm and control."""
    checks = []
    for i, name in enumerate(metric.all_covariates):
        est = welch(
            Moments(control.n, float(control.sx[i]), float(control.sxx[i, i])),
            Moments(treatment.n, float(treatment.sx[i]), float(treatment.sxx[i, i])),
        )
        checks.append(
            BalanceCheck(
                covariate=name, arm=arm, control_mean=est.control_mean, treatment_mean=est.treatment_mean,
                difference=est.effect, p_value=est.p_value, imbalanced=est.p_value < BALANCE_THRESHOLD,
            )
        )  # fmt: skip
    return checks


def _compare(
    spec: ExperimentSpec, metric: Metric, arm: str, control: ArmStats, treatment: ArmStats
) -> Comparison:
    """Raw, adjusted and sensitivity estimates for one metric and one treatment arm."""
    mc, mt = control.metrics[metric.name], treatment.metrics[metric.name]
    adjusted, sensitivity, balance = None, [], []
    if isinstance(mc, RatioMoments) and isinstance(mt, RatioMoments):
        raw = EstimateOut.from_estimate(ratio_test(mc, mt, spec.alpha))
    elif isinstance(mc, Moments) and isinstance(mt, Moments):
        raw = EstimateOut.from_estimate(welch(mc, mt, spec.alpha))
        if metric.covariates:
            adjusted = _adjustment("pre-specified", metric.covariates, metric, mc, mt, spec.alpha)
        sensitivity = [
            _adjustment(label, names, metric, mc, mt, spec.alpha)
            for label, names in metric.sensitivity_covariates.items()
        ]
        balance = _balance(metric, arm, mc, mt)
    else:
        raise TypeError(f"metric {metric.name!r}: control and treatment statistics have different kinds")
    unbalanced = {check.covariate for check in balance if check.imbalanced}
    used = adjusted is not None and not unbalanced.intersection(metric.covariates)
    decision = adjusted.estimate if adjusted and used else raw
    return Comparison(
        metric=metric.name, label=metric.title, role=spec.role_of(metric), kind=metric.kind, format=metric.format,
        direction=metric.direction, arm=arm, control=spec.control.name, n_treatment=treatment.n,
        n_control=control.n, raw=raw, adjusted=adjusted, sensitivity=sensitivity, balance=balance,
        adjustment_used=used, decision=decision,
        p_adjusted=decision.p_value, correction="none", family_size=1, significant=decision.p_value < spec.alpha,
    )  # fmt: skip


def _harmed(item: Comparison) -> bool:
    """Whether the decision interval lies entirely on the bad side of zero."""
    if item.direction == "higher is better":
        return item.decision.ci_high < 0
    return item.decision.ci_low > 0


def _apply_corrections(comparisons: list[Comparison], alpha: float) -> list[Comparison]:
    """Fill adjusted p-values per family and the guardrail status."""
    out = list(comparisons)
    for role, correction, adjust in (
        ("primary", "holm", holm),
        ("secondary", "benjamini-hochberg", benjamini_hochberg),
    ):
        index = [i for i, item in enumerate(out) if item.role == role]
        if not index:
            continue
        adjusted = adjust([out[i].decision.p_value for i in index])
        for i, p in zip(index, adjusted, strict=True):
            update = {"p_adjusted": float(p), "correction": correction, "family_size": len(index)}
            out[i] = out[i].model_copy(update={**update, "significant": bool(p < alpha)})
    for i, item in enumerate(out):
        if item.role == "guardrail":
            status = "significant harm" if _harmed(item) else "no significant harm"
            out[i] = item.model_copy(update={"guardrail_status": status})
    return out


def _rules(spec: ExperimentSpec, comparisons: list[Comparison]) -> list[str]:
    """The inference rules that applied to this scorecard, stated for the reader."""
    level = f"{100 * (1 - spec.alpha):g}%"
    rules = [
        f"Intervals are two-sided {level} normal-approximation intervals for treatment minus control; "
        "relative lifts use the delta method.",
        "Sample ratio mismatch is flagged when the chi-square p-value against the designed split is below 0.001.",
    ]
    if any(item.adjusted for item in comparisons):
        rules.append(
            "Metrics with pre-specified covariates are judged on the CUPED-adjusted estimate; the unadjusted "
            "estimate is shown next to it. Variance reduction is measured on this data, not assumed."
        )
        rules.append(
            "CUPED is only unbiased when the covariate is balanced across arms. Each covariate is tested between "
            f"every treatment arm and control; if a pre-specified one differs (p below {BALANCE_THRESHOLD:g}) the "
            "metric is judged on its unadjusted estimate instead."
        )
    if any(item.kind == "ratio" for item in comparisons):
        rules.append(
            "Ratio metrics are ratios of per-unit sums; their standard errors use the delta method with the "
            "unit as the independent observation."
        )
    primary = sum(item.role == "primary" for item in comparisons)
    secondary = sum(item.role == "secondary" for item in comparisons)
    rules.append(
        f"Primary family ({primary} comparison{'s' if primary != 1 else ''}): Holm-adjusted p-values."
    )
    if secondary:
        rules.append(f"Secondary family ({secondary} comparisons): Benjamini-Hochberg-adjusted p-values.")
    if any(item.role == "guardrail" for item in comparisons):
        rules.append(
            f"Guardrails are tested one at a time at alpha = {spec.alpha:g} without adjustment; 'significant harm' "
            "means the interval lies entirely on the bad side of zero."
        )
    if spec.sequential:
        looks = f", {spec.sequential.looks} planned looks" if spec.sequential.looks else ""
        rules.append(
            f"A sequential plan is declared ({spec.sequential.kind}{looks}). The intervals here are fixed-horizon: "
            "they are valid at the final planned look only, and interim decisions must use the sequential boundaries."
        )
    return rules


def _movement(item: Comparison, level: str) -> str:
    """One clause describing a comparison: levels, absolute and relative change, interval, p-value."""
    est = item.decision
    p_label = {"holm": "Holm-adjusted p", "benjamini-hochberg": "BH-adjusted p", "none": "p"}[item.correction]
    p_text = fmt_p(item.p_adjusted)
    p_clause = f"{p_label} {p_text}" if p_text.startswith("<") else f"{p_label} = {p_text}"
    method = ", CUPED-adjusted" if item.adjustment_used else ""
    return (
        f"{item.arm}: {fmt_level(est.control_mean, item.format)} to {fmt_level(est.treatment_mean, item.format)} "
        f"({fmt_effect(est.effect, item.format)}, {fmt_rel(est.rel_effect)} relative, {level} CI "
        f"{fmt_rel(est.rel_ci_low)} to {fmt_rel(est.rel_ci_high)}; {p_clause}{method})"
    )


def _summary_points(
    spec: ExperimentSpec, card_arms: list[ArmSummary], srm: SrmOut, comparisons: list[Comparison]
):
    """The summary as an ordered list of sentences, generated only from computed numbers."""
    level = f"{100 * (1 - spec.alpha):g}%"
    total = sum(arm.n for arm in card_arms)
    treatments = " and ".join(arm.name for arm in spec.treatments)
    counts = " / ".join(f"{arm.n:,.0f}" for arm in card_arms)
    observed = " / ".join(fmt_share(arm.observed_share) for arm in card_arms)
    designed = " / ".join(fmt_share(arm.designed_share) for arm in card_arms)
    names = " / ".join(arm.name for arm in card_arms)
    split = f"{counts} units ({observed}) in {names} against a designed {designed}"
    tested = f"This experiment compared {treatments} with {spec.control.name} across {total:,.0f} units."
    points = []
    if srm.mismatch:
        points.append(
            f"DO NOT TRUST THE METRIC RESULTS BELOW: the sample ratio check failed. The data has {split} "
            f"(chi-square p {fmt_p(srm.p_value)}, alarm threshold {srm.threshold:g}), which random assignment would "
            "almost never produce. Assignment or logging is broken; find the cause before reading any metric."
        )
        points.append(tested)
    else:
        points.append(tested)
        points.append(f"The split is healthy: {split} (sample ratio p = {fmt_p(srm.p_value)}).")
    for metric in spec.metrics.primary:
        items = [c for c in comparisons if c.metric == metric.name]
        verdicts = "; ".join(
            f"{_movement(c, level)}, {'a significant change' if c.significant else 'not significant'}"
            for c in items
        )
        points.append(f"Primary metric, {metric.title}. {verdicts}.")
    secondary = [c for c in comparisons if c.role == "secondary"]
    moved = [c for c in secondary if c.significant]
    flat = [c for c in secondary if not c.significant]
    if moved:
        points.append(
            "Secondary metrics that moved: "
            + "; ".join(f"{c.label}, {_movement(c, level)}" for c in moved)
            + "."
        )
    if flat:
        flat_text = "; ".join(
            f"{c.label} for {c.arm} ({fmt_rel(c.decision.rel_effect)}, {level} CI {fmt_rel(c.decision.rel_ci_low)} "
            f"to {fmt_rel(c.decision.rel_ci_high)})"
            for c in flat
        )
        points.append(f"No detectable change in: {flat_text}.")
    for c in (c for c in comparisons if c.role == "guardrail"):
        verdict = "SIGNIFICANT HARM" if c.guardrail_status == "significant harm" else "no significant harm"
        points.append(f"Guardrail {c.label} ({c.direction}), {_movement(c, level)}: {verdict}.")
    for c in (c for c in comparisons if c.adjusted and not c.adjustment_used):
        bad = "; ".join(
            f"{b.covariate} averages {b.treatment_mean:.5g} in {b.arm} against {b.control_mean:.5g} in "
            f"{c.control} (p {fmt_p(b.p_value)})"
            for b in c.balance
            if b.imbalanced and b.covariate in c.adjusted.covariates
        )
        points.append(
            f"Covariate balance check failed for {c.label}, {c.arm}: {bad}. A covariate measured before assignment "
            "should not differ between arms, so the variance-reduced estimate "
            f"({fmt_effect(c.adjusted.estimate.effect, c.format)}) is not used and {c.label} is judged on the "
            f"unadjusted estimate ({fmt_effect(c.raw.effect, c.format)})."
        )
    adjusted_family = [c for c in comparisons if c.correction != "none"]
    lost = [c for c in adjusted_family if c.decision.p_value < spec.alpha and not c.significant]
    if lost:
        lost_text = "; ".join(
            f"{c.label} for {c.arm} (unadjusted p = {fmt_p(c.decision.p_value)}, adjusted p = {fmt_p(c.p_adjusted)})"
            for c in lost
        )
        points.append(
            f"The multiple-testing adjustment changed {len(lost)} of {len(adjusted_family)} conclusions: {lost_text} "
            f"would have been called significant on unadjusted p-values and {'is' if len(lost) == 1 else 'are'} not "
            "after adjustment."
        )
    elif len(adjusted_family) == 1:
        points.append(
            "There is a single pre-specified comparison, so the multiple-testing adjustment changes nothing."
        )
    else:
        kept = sum(c.significant for c in adjusted_family)
        points.append(
            f"The multiple-testing adjustment changed no conclusion: {kept} of {len(adjusted_family)} comparisons "
            f"are significant at {spec.alpha:g} both before and after adjustment."
        )
    return points


def _caveat(spec: ExperimentSpec, srm: SrmOut) -> str:
    """The single caveat line: the most important reason not to over-read this scorecard."""
    if srm.mismatch:
        return (
            "Caveat: with a failed sample ratio check the arms are not comparable, so every estimate above may be "
            "biased by an unknown amount in an unknown direction."
        )
    ratio = [m.title for m in spec.all_metrics if m.kind == "ratio"]
    if ratio:
        return (
            f"Caveat: {', '.join(ratio)} {'is' if len(ratio) == 1 else 'are'} measured only among units with a "
            "non-zero denominator, a group the treatment itself changes, so a difference there describes a changed "
            "mix of units and is not the effect of treatment on any one of them."
        )
    return (
        "Caveat: these are fixed-horizon estimates of the average effect over the measured window; they say nothing "
        "about effects after the window or for any particular subgroup."
    )


def scorecard_from_statistics(
    spec: ExperimentSpec, stats: dict[str, ArmStats], query_wall_s: float = 0.0
) -> Scorecard:
    """Build the scorecard from per-arm sufficient statistics (no data access)."""
    counts = [stats[arm.name].n for arm in spec.arms]
    weights = [arm.weight for arm in spec.arms]
    result = srm_test(counts, weights)
    srm = SrmOut(
        chi2=result.chi2, p_value=result.p_value, threshold=result.threshold, mismatch=result.mismatch
    )
    total, weight_total = sum(counts), sum(weights)
    arms = [
        ArmSummary(
            name=arm.name,
            control=arm.control,
            n=n,
            observed_share=n / total,
            designed_share=arm.weight / weight_total,
        )
        for arm, n in zip(spec.arms, counts, strict=True)
    ]
    control = stats[spec.control.name]
    comparisons = [
        _compare(spec, metric, arm.name, control, stats[arm.name])
        for metric in spec.all_metrics
        for arm in spec.treatments
    ]
    comparisons = _apply_corrections(comparisons, spec.alpha)
    points, caveat = _summary_points(spec, arms, srm, comparisons), _caveat(spec, srm)
    return Scorecard(
        spec_name=spec.name, description=spec.description, hypothesis=spec.hypothesis, unit=spec.unit,
        alpha=spec.alpha, n_units=total, arms=arms, srm=srm, comparisons=comparisons,
        rules=_rules(spec, comparisons), summary_points=points, caveat=caveat,
        summary=" ".join([*points, caveat]), citation=spec.source.citation, query_wall_s=query_wall_s,
    )  # fmt: skip


def analyze(spec: ExperimentSpec, source: duckdb.DuckDBPyConnection | str | Path | None = None) -> Scorecard:
    """Analyse an experiment end to end.

    Parameters
    ----------
    spec
        The validated experiment specification.
    source
        A DuckDB connection in which ``spec.source.table`` already exists, or the path of a
        Parquet file to bind to that name. ``None`` uses ``spec.source.parquet`` (resolved
        against the data root when relative).

    Returns
    -------
    Scorecard
        Sample-ratio check, every arm-versus-control comparison with multiplicity-adjusted
        p-values, and a template-generated summary.
    """
    con, owned = _resolve_source(spec, source)
    try:
        start = time.perf_counter()
        stats = sufficient_statistics(spec, con)
        elapsed = time.perf_counter() - start
    finally:
        if owned:
            con.close()
    return scorecard_from_statistics(spec, stats, elapsed)


def row_level_gap(
    spec: ExperimentSpec, card: Scorecard, arm: np.ndarray, columns: dict[str, np.ndarray]
) -> dict[str, float]:
    """Largest relative difference between the scorecard and the row-level estimators.

    The scorecard computes Welch and CUPED from SQL sufficient statistics. This recomputes the
    same effects and standard errors with :func:`liftcast.exp.welch.welch_from_arrays` and
    :func:`liftcast.exp.cuped.cuped_from_arrays` on arrays the caller loaded independently of
    the generated SQL, and returns the worst relative disagreement per estimator. It is the
    gate that licenses analysing aggregates instead of rows.

    Parameters
    ----------
    spec, card
        The spec and the scorecard :func:`analyze` produced from it.
    arm
        Arm *name* of every unit.
    columns
        Row-level values keyed by metric name (mean metrics) and covariate name.
    """
    gaps = {"welch": 0.0, "cuped": 0.0}

    def update(key: str, ours: EstimateOut, reference: Estimate) -> None:
        for a, b in ((ours.effect, reference.effect), (ours.se, reference.se)):
            gaps[key] = max(gaps[key], abs(a - b) / abs(b))

    is_control = arm == spec.control.name
    for metric in (m for m in spec.all_metrics if m.kind == "mean"):
        y = np.asarray(columns[metric.name], dtype=np.float64)
        for treatment in spec.treatments:
            item, is_treated = card.comparison(metric.name, treatment.name), arm == treatment.name
            update("welch", item.raw, welch_from_arrays(y[is_control], y[is_treated], spec.alpha))
            for adjustment in ([item.adjusted] if item.adjusted else []) + item.sensitivity:
                x = np.column_stack([np.asarray(columns[c], dtype=np.float64) for c in adjustment.covariates])
                reference = cuped_from_arrays(
                    y[is_control], y[is_treated], x[is_control], x[is_treated], spec.alpha
                )
                update("cuped", adjustment.estimate, reference.adjusted)
    return gaps
