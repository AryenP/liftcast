"""Render a :class:`liftcast.exp.scorecard.Scorecard` as one self-contained HTML page.

The page makes no network request: styles are inline and the forest plot is an SVG generated
here. The sample-ratio banner is always the first thing after the title, because a failed check
invalidates everything below it. All text that originates in a spec passes through Jinja's
autoescaping.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup, escape

from liftcast.exp.scorecard import Comparison, Scorecard, fmt_effect, fmt_level, fmt_p, fmt_rel

TEMPLATES = Path(__file__).parent / "templates"
_INK, _MUTED, _RULE, _ACCENT = "#1b1f24", "#57606a", "#d8dde3", "#1d4f7c"


@dataclass(frozen=True)
class ForestRow:
    """One line of a forest plot, in the units of the axis."""

    label: str
    sublabel: str
    value: float
    low: float
    high: float
    filled: bool
    text: str
    group_start: bool = False


class _Formats:
    """Formatting helpers exposed to the template as ``f``."""

    p = staticmethod(fmt_p)
    effect = staticmethod(fmt_effect)

    @staticmethod
    def share(value: float, digits: int = 1) -> str:
        return f"{100 * value:.{digits}f}%"


def _ticks(low: float, high: float, target: int = 6) -> list[float]:
    """Round tick positions covering ``[low, high]`` (steps of 1, 2 or 5 times a power of ten)."""
    span = high - low
    raw = span / target
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)
    first = math.floor(low / step) * step
    count = math.ceil((high - first) / step) + 1
    return [first + i * step for i in range(count)]


def forest_svg(rows: list[ForestRow], axis_label: str, unit: str = "%") -> Markup:
    """Draw a forest plot as inline SVG.

    Significance is encoded by marker fill (and repeated in the text column), never by colour
    alone, so the figure reads in greyscale and for colour-blind readers.
    """
    finite = [r for r in rows if all(math.isfinite(v) for v in (r.value, r.low, r.high))]
    if not finite:
        return Markup("<p>No finite estimates to plot.</p>")
    low = min(0.0, min(r.low for r in finite))
    high = max(0.0, max(r.high for r in finite))
    if high == low:
        high = low + 1.0
    ticks = _ticks(low, high)
    lo, hi = ticks[0], ticks[-1]
    # SVG text cannot be measured without a renderer, so the label column is sized from the longest
    # label at a generous average glyph width for the 12.5px semi-bold face.
    longest = max(len(r.label) + len(r.sublabel) + 3 for r in rows)
    label_w, plot_w, text_w, row_h, top = max(200, round(7.1 * longest) + 12), 440, 250, 30, 14
    width = label_w + plot_w + text_w
    gaps = sum(1 for i, r in enumerate(rows) if r.group_start and i > 0)
    plot_h = row_h * len(rows) + 10 * gaps
    height = top + plot_h + 46

    def x(value: float) -> float:
        return label_w + (value - lo) / (hi - lo) * plot_w

    decimals = 0 if all(float(t).is_integer() for t in ticks) else 1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{escape(axis_label)}: point estimates with confidence intervals" '
        'font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif" '
        'font-size="12.5">'
    ]
    for tick in ticks:
        is_zero = abs(tick) < 1e-12
        parts.append(
            f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top}" y2="{top + plot_h}" '
            f'stroke="{_INK if is_zero else _RULE}" stroke-width="{1.2 if is_zero else 1}"/>'
        )
        parts.append(
            f'<text x="{x(tick):.1f}" y="{top + plot_h + 16}" text-anchor="middle" fill="{_MUTED}">'
            f"{tick:+.{decimals}f}{unit}</text>"
            if not is_zero
            else f'<text x="{x(tick):.1f}" y="{top + plot_h + 16}" text-anchor="middle" fill="{_MUTED}">0</text>'
        )
    parts.append(
        f'<text x="{label_w + plot_w / 2:.1f}" y="{top + plot_h + 36}" text-anchor="middle" fill="{_MUTED}">'
        f"{escape(axis_label)}</text>"
    )
    y = float(top)
    for i, row in enumerate(rows):
        if row.group_start and i > 0:
            y += 10
        mid = y + row_h / 2
        parts.append(f'<text x="0" y="{mid + 4:.1f}" fill="{_INK}">')
        if row.label:
            parts.append(
                f'<tspan font-weight="600">{escape(row.label)}</tspan><tspan fill="{_MUTED}"> · </tspan>'
            )
        parts.append(f'<tspan fill="{_MUTED}">{escape(row.sublabel)}</tspan></text>')
        if row in finite:
            parts.append(
                f'<line x1="{x(row.low):.1f}" x2="{x(row.high):.1f}" y1="{mid:.1f}" y2="{mid:.1f}" '
                f'stroke="{_ACCENT}" stroke-width="2"/>'
            )
            for end in (row.low, row.high):
                parts.append(
                    f'<line x1="{x(end):.1f}" x2="{x(end):.1f}" y1="{mid - 4:.1f}" y2="{mid + 4:.1f}" '
                    f'stroke="{_ACCENT}" stroke-width="2"/>'
                )
            parts.append(
                f'<circle cx="{x(row.value):.1f}" cy="{mid:.1f}" r="4.5" stroke="{_ACCENT}" stroke-width="2" '
                f'fill="{_ACCENT if row.filled else "#ffffff"}"/>'
            )
        parts.append(
            f'<text x="{label_w + plot_w + 16}" y="{mid + 4:.1f}" fill="{_INK if row.filled else _MUTED}" '
            f'style="font-variant-numeric: tabular-nums">{escape(row.text)}</text>'
        )
        y += row_h
    parts.append("</svg>")
    return Markup("".join(parts))


def _verdict(item: Comparison) -> tuple[str, str]:
    """Result text and its CSS class for one comparison."""
    if item.guardrail_status is not None:
        harmed = item.guardrail_status == "significant harm"
        return ("Significant harm" if harmed else "No significant harm"), ("harm" if harmed else "flat")
    if not item.significant:
        return "No detectable change", "flat"
    return ("Significant increase" if item.decision.effect > 0 else "Significant decrease"), ""


def _metric_rows(card: Scorecard) -> list[dict[str, Any]]:
    rows, previous = [], None
    corrections = {"holm": "Holm", "benjamini-hochberg": "BH", "none": "unadjusted"}
    for item in card.comparisons:
        est = item.decision
        verdict, verdict_class = _verdict(item)
        kind_note = (
            " · ratio, delta method" if item.kind == "ratio" else (" · CUPED" if item.adjustment_used else "")
        )
        reduction = "n/a"
        if item.adjusted:
            reduction = (
                f"{100 * item.adjusted.variance_reduction:.2f}%" if item.adjustment_used else "not applied"
            )
        rows.append(
            {
                "first": item.metric != previous, "label": item.label, "role": item.role, "kind_note": kind_note,
                "arm": item.arm, "control": fmt_level(est.control_mean, item.format),
                "treatment": fmt_level(est.treatment_mean, item.format), "effect": fmt_effect(est.effect, item.format),
                "rel": fmt_rel(est.rel_effect), "rel_ci": f"{fmt_rel(est.rel_ci_low)} to {fmt_rel(est.rel_ci_high)}",
                "p": fmt_p(est.p_value), "p_adjusted": fmt_p(item.p_adjusted),
                "correction": corrections[item.correction], "variance_reduction": reduction,
                "verdict": verdict, "verdict_class": verdict_class,
            }
        )  # fmt: skip
        previous = item.metric
    return rows


def _adjustment_rows(card: Scorecard) -> list[dict[str, str]]:
    rows = []
    for item in card.comparisons:
        primary_use = "decision" if item.adjustment_used else "not used: covariate imbalanced"
        named = [(primary_use, item.adjusted)] if item.adjusted else []
        named += [("sensitivity only", s) for s in item.sensitivity]
        for use, adj in named:
            rows.append(
                {
                    "label": item.label, "arm": item.arm, "covariates": ", ".join(adj.covariates), "use": use,
                    "raw_effect": fmt_effect(item.raw.effect, item.format),
                    "effect": fmt_effect(adj.estimate.effect, item.format),
                    "raw_se": f"{item.raw.se:.4g}", "se": f"{adj.estimate.se:.4g}", "rho": f"{adj.rho:.3f}",
                    "variance_reduction": f"{100 * adj.variance_reduction:.2f}%",
                }
            )  # fmt: skip
    return rows


def _balance_rows(card: Scorecard) -> list[dict[str, Any]]:
    """One row per covariate and treatment arm (a covariate shared by two metrics is listed once)."""
    seen, rows = set(), []
    for item in card.comparisons:
        for check in item.balance:
            if (check.covariate, check.arm) in seen:
                continue
            seen.add((check.covariate, check.arm))
            rows.append(
                {
                    "covariate": check.covariate, "arm": check.arm, "control": f"{check.control_mean:,.5g}",
                    "treatment": f"{check.treatment_mean:,.5g}", "difference": f"{check.difference:+,.3g}",
                    "p": fmt_p(check.p_value), "imbalanced": check.imbalanced,
                }
            )  # fmt: skip
    return rows


def _forest_rows(card: Scorecard) -> list[ForestRow]:
    rows, previous = [], None
    for item in card.comparisons:
        est = item.decision
        rows.append(
            ForestRow(
                label=item.label, sublabel=item.arm, value=100 * est.rel_effect, low=100 * est.rel_ci_low,
                high=100 * est.rel_ci_high, filled=item.significant,
                text=f"{fmt_rel(est.rel_effect)}  ({fmt_rel(est.rel_ci_low)} to {fmt_rel(est.rel_ci_high)})",
                group_start=item.metric != previous,
            )
        )  # fmt: skip
        previous = item.metric
    return rows


def _hte_forest_rows(hte: Any) -> list[ForestRow]:
    rows, previous = [], None
    for seg in hte.segments:
        rows.append(
            ForestRow(
                label=seg.segment, sublabel=seg.arm, value=100 * seg.effect, low=100 * seg.ci_low,
                high=100 * seg.ci_high, filled=seg.p_value < hte.alpha,
                text=f"{fmt_effect(seg.effect, 'percent')}  ({100 * seg.ci_low:+.2f} to {100 * seg.ci_high:+.2f})",
                group_start=seg.factor != previous,
            )
        )  # fmt: skip
        previous = seg.factor
    return rows


def render_scorecard(
    card: Scorecard, *, hte: Any | None = None, generated_at: dt.datetime | None = None
) -> str:
    """Return the scorecard as a complete HTML document.

    Parameters
    ----------
    card
        The analysed scorecard.
    hte
        Optional heterogeneity report (:class:`liftcast.hte.hillstrom.HteReport`) rendered as
        an extra section.
    generated_at
        Timestamp shown in the footer; injectable so tests can render deterministically.
    """
    env = Environment(
        loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(default=True, default_for_string=True),
        trim_blocks=True, lstrip_blocks=True,
    )  # fmt: skip
    stamp = generated_at or dt.datetime.now(dt.UTC)
    control = next(arm.name for arm in card.arms if arm.control)
    split = {
        "observed": " / ".join(f"{arm.n:,.0f}" for arm in card.arms)
        + " ("
        + " / ".join(_Formats.share(arm.observed_share, 2) for arm in card.arms)
        + ")",
        "designed": " / ".join(_Formats.share(arm.designed_share, 2) for arm in card.arms)
        + " across "
        + " / ".join(arm.name for arm in card.arms),
    }
    return env.get_template("scorecard.html.j2").render(
        card=card, f=_Formats, split=split, control=control, level=f"{100 * (1 - card.alpha):g}%",
        rows=_metric_rows(card), adjustments=_adjustment_rows(card), balance=_balance_rows(card),
        forest=forest_svg(_forest_rows(card), f"Relative lift against {control}"),
        hte=hte, hte_forest=forest_svg(_hte_forest_rows(hte), "Change in percentage points", " pp") if hte else "",
        generated_at=stamp.strftime("%Y-%m-%d %H:%M UTC"),
    )  # fmt: skip


def write_scorecard(card: Scorecard, path: str | Path, **kwargs: Any) -> Path:
    """Render the scorecard and write it to ``path`` (parent directories are created)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_scorecard(card, **kwargs), encoding="utf-8")
    return out


def scorecard_markdown(card: Scorecard) -> str:
    """The scorecard's metric table and summary as Markdown, for ``results/tables``."""
    lines = [
        f"### Scorecard: {card.spec_name}",
        "",
        f"Sample ratio check: {'FAILED' if card.srm.mismatch else 'passed'} "
        f"(chi-square {card.srm.chi2:.3f}, p = {fmt_p(card.srm.p_value)}; "
        + ", ".join(f"{arm.name} {arm.n:,.0f}" for arm in card.arms)
        + ").",
        "",
        "| Metric | Role | Arm | Control | Treatment | Change | Relative lift | CI (relative) | p | Adjusted p | "
        "Correction | Variance reduction | Significant |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for item, row in zip(card.comparisons, _metric_rows(card), strict=True):
        lines.append(
            f"| {item.label} | {item.role} | {item.arm} | {row['control']} | {row['treatment']} | {row['effect']} | "
            f"{row['rel']} | {row['rel_ci']} | {row['p']} | {row['p_adjusted']} | {row['correction']} | "
            f"{row['variance_reduction']} | {'yes' if item.significant else 'no'} |"
        )
    lines += ["", card.summary, ""]
    return "\n".join(lines)
