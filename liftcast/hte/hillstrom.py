"""Heterogeneous effects of the Hillstrom e-mails on visit rate.

Two complementary views, both fixed before looking at results:

* **Pre-specified segments.** The effect of each e-mail against control within segments of four
  pre-period attributes, and a short list of interaction tests (:data:`INTERACTIONS`) asking
  whether the effect differs between two segments. The classic hypothesis is that the women's
  e-mail works better for customers who previously bought women's merchandise. An interaction
  is the difference of two independent subgroup effects, so its standard error is the root sum
  of squares of theirs. The family is adjusted with Holm.
* **A cross-fitted T-learner.** Two LightGBM classifiers per e-mail (treated, control) predict
  each customer's visit probability; their difference is a predicted uplift. Predictions for a
  customer always come from models that never saw that customer, and customers are then grouped
  into quintiles of predicted uplift, where the *observed* uplift is measured with Welch
  intervals. If the model has found real heterogeneity, observed uplift rises across quintiles.

Subgroup effects are descriptive. Only the interaction tests support a claim that segments differ.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import duckdb
import lightgbm as lgb
import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy import stats

from liftcast.data import hillstrom
from liftcast.exp.multiple import holm
from liftcast.exp.scorecard import fmt_effect, fmt_p
from liftcast.exp.suffstats import Moments
from liftcast.exp.welch import welch, welch_from_arrays

OUTCOME, OUTCOME_LABEL = "visit", "visit rate"
TREATMENTS = ("Mens E-Mail", "Womens E-Mail")
SEGMENT_FACTORS: dict[str, tuple[str, ...]] = {
    "womens": ("1", "0"),
    "mens": ("1", "0"),
    "newbie": ("1", "0"),
    "channel": ("Web", "Phone", "Multichannel"),
}
FACTOR_TEXT = {
    "womens": {"1": "Bought women's merchandise", "0": "Did not buy women's merchandise"},
    "mens": {"1": "Bought men's merchandise", "0": "Did not buy men's merchandise"},
    "newbie": {"1": "New customer in past year", "0": "Established customer"},
    "channel": {
        "Web": "Purchased via web",
        "Phone": "Purchased via phone",
        "Multichannel": "Purchased via both",
    },
}
MODEL_FEATURES = ("recency", "history", "mens", "womens", "newbie", "zip_code", "channel")
N_FOLDS, N_BINS, SEED = 5, 5, 20080320


@dataclass(frozen=True)
class InteractionPlan:
    """One pre-specified question: does ``arm``'s effect differ between two levels of ``factor``?"""

    question: str
    arm: str
    factor: str
    level_a: str
    level_b: str


# The whole family, declared before any result was computed. The three-level channel attribute is
# contrasted as web against phone (the two single-channel groups); multichannel customers appear
# in the segment table but in no test.
INTERACTIONS: tuple[InteractionPlan, ...] = (
    InteractionPlan(
        "Women's e-mail works better for past buyers of women's merchandise", "Womens E-Mail", "womens", "1", "0"
    ),
    InteractionPlan(
        "Men's e-mail works better for past buyers of men's merchandise", "Mens E-Mail", "mens", "1", "0"
    ),
    InteractionPlan("Women's e-mail effect differs for new customers", "Womens E-Mail", "newbie", "1", "0"),
    InteractionPlan("Men's e-mail effect differs for new customers", "Mens E-Mail", "newbie", "1", "0"),
    InteractionPlan("Women's e-mail effect differs between web and phone buyers", "Womens E-Mail", "channel", "Web", "Phone"),
    InteractionPlan("Men's e-mail effect differs between web and phone buyers", "Mens E-Mail", "channel", "Web", "Phone"),
)  # fmt: skip


class SegmentEffect(BaseModel):
    """Effect of one e-mail against control within one segment."""

    factor: str
    level: str
    segment: str
    arm: str
    n_control: float
    n_treatment: float
    control_mean: float
    treatment_mean: float
    effect: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float


class Interaction(BaseModel):
    """Difference between the effects in two segments, with a Holm-adjusted p-value."""

    question: str
    arm: str
    factor: str
    group_a: str
    group_b: str
    effect_a: float
    effect_b: float
    difference: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    p_holm: float
    significant: bool


class UpliftBin(BaseModel):
    """Observed uplift among customers in one quintile of cross-fitted predicted uplift."""

    arm: str
    quintile: int
    n: float
    predicted: float
    observed: float
    ci_low: float
    ci_high: float


class HteReport(BaseModel):
    """Everything the heterogeneity section of the scorecard shows."""

    alpha: float
    outcome_label: str
    intro: str
    summary_points: list[str]
    segments: list[SegmentEffect]
    interactions: list[Interaction]
    uplift_bins: list[UpliftBin]
    uplift_note: str


def segment_effects(
    con: duckdb.DuckDBPyConnection, table: str = "hillstrom", alpha: float = 0.05
) -> list[SegmentEffect]:
    """Welch effect of each e-mail on visit within every pre-specified segment.

    One grouped query per attribute returns the sufficient statistics of every arm x level cell,
    so the row-level data is never loaded.
    """
    out: list[SegmentEffect] = []
    for factor, levels in SEGMENT_FACTORS.items():
        rows = con.execute(
            f'SELECT segment, CAST("{factor}" AS VARCHAR), COUNT(*), SUM(CAST({OUTCOME} AS DOUBLE)), '
            f'SUM(CAST({OUTCOME} AS DOUBLE) * CAST({OUTCOME} AS DOUBLE)) FROM "{table}" GROUP BY 1, 2'
        ).fetchall()
        cells = {(arm, level): Moments(float(n), float(sy), float(syy)) for arm, level, n, sy, syy in rows}
        unexpected = sorted({level for _, level in cells} - set(levels))
        if unexpected:
            raise ValueError(
                f"attribute {factor!r} has levels {unexpected} that the segment plan does not list"
            )
        for level in levels:
            for arm in TREATMENTS:
                est = welch(cells[(hillstrom.CONTROL, level)], cells[(arm, level)], alpha)
                out.append(
                    SegmentEffect(
                        factor=factor, level=level, segment=FACTOR_TEXT[factor][level], arm=arm,
                        n_control=est.n_control, n_treatment=est.n_treatment, control_mean=est.control_mean,
                        treatment_mean=est.treatment_mean, effect=est.effect, se=est.se, ci_low=est.ci_low,
                        ci_high=est.ci_high, p_value=est.p_value,
                    )
                )  # fmt: skip
    return out


def interaction_tests(segments: list[SegmentEffect], alpha: float = 0.05) -> list[Interaction]:
    """Test every question in :data:`INTERACTIONS` and Holm-adjust across the family."""
    lookup = {(s.arm, s.factor, s.level): s for s in segments}
    z = stats.norm.ppf(1 - alpha / 2)
    raw = []
    for plan in INTERACTIONS:
        a, b = lookup[(plan.arm, plan.factor, plan.level_a)], lookup[(plan.arm, plan.factor, plan.level_b)]
        difference, se = a.effect - b.effect, math.hypot(a.se, b.se)
        raw.append((plan, a, b, difference, se, float(2 * stats.norm.sf(abs(difference) / se))))
    adjusted = holm([item[-1] for item in raw])
    return [
        Interaction(
            question=plan.question, arm=plan.arm, factor=plan.factor, group_a=a.segment, group_b=b.segment,
            effect_a=a.effect, effect_b=b.effect, difference=difference, se=se, ci_low=difference - z * se,
            ci_high=difference + z * se, p_value=p, p_holm=float(p_holm), significant=bool(p_holm < alpha),
        )
        for (plan, a, b, difference, se, p), p_holm in zip(raw, adjusted, strict=True)
    ]  # fmt: skip


def _features(frame: pl.DataFrame) -> np.ndarray:
    """Model matrix: numeric attributes as they are, the two categorical ones as integer codes."""
    columns = []
    for name in MODEL_FEATURES:
        column = frame[name]
        if column.dtype == pl.String:
            column = column.cast(pl.Categorical).to_physical()
        columns.append(column.cast(pl.Float64).to_numpy())
    return np.column_stack(columns)


def t_learner_bins(frame: pl.DataFrame, alpha: float = 0.05) -> list[UpliftBin]:
    """Cross-fitted T-learner uplift, summarised by quintile of predicted uplift.

    Parameters
    ----------
    frame
        Row-level Hillstrom data with ``segment``, the outcome and :data:`MODEL_FEATURES`.
    alpha
        Significance level of the Welch interval on each quintile's observed uplift.
    """
    categorical = [i for i, name in enumerate(MODEL_FEATURES) if frame[name].dtype == pl.String]
    x_all, y_all = _features(frame), frame[OUTCOME].cast(pl.Float64).to_numpy()
    arm_all = frame["segment"].to_numpy()
    folds_all = np.random.default_rng(SEED).integers(0, N_FOLDS, size=frame.height)
    params = {
        "n_estimators": 150, "learning_rate": 0.05, "num_leaves": 8, "min_child_samples": 200, "subsample": 0.8,
        "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 5.0, "n_jobs": 4, "random_state": SEED,
        "verbose": -1,
    }  # fmt: skip
    out: list[UpliftBin] = []
    for arm in TREATMENTS:
        keep = (arm_all == arm) | (arm_all == hillstrom.CONTROL)
        x, y, folds = x_all[keep], y_all[keep], folds_all[keep]
        treated = arm_all[keep] == arm
        predicted = np.empty(y.size)
        for fold in range(N_FOLDS):
            held_out = folds == fold
            score = []
            for group in (treated, ~treated):
                model = lgb.LGBMClassifier(**params)
                train = group & ~held_out
                model.fit(x[train], y[train], categorical_feature=categorical)
                score.append(model.predict_proba(x[held_out])[:, 1])
            predicted[held_out] = score[0] - score[1]
        order = np.argsort(predicted, kind="stable")
        quintile = np.empty(y.size, dtype=np.int64)
        quintile[order] = np.arange(y.size) * N_BINS // y.size
        for q in range(N_BINS):
            in_bin = quintile == q
            est = welch_from_arrays(y[in_bin & ~treated], y[in_bin & treated], alpha)
            out.append(
                UpliftBin(
                    arm=arm, quintile=q + 1, n=float(in_bin.sum()), predicted=float(predicted[in_bin].mean()),
                    observed=est.effect, ci_low=est.ci_low, ci_high=est.ci_high,
                )
            )  # fmt: skip
    return out


def _summary(interactions: list[Interaction], bins: list[UpliftBin], alpha: float) -> list[str]:
    """Template sentences for the heterogeneity section, generated from the numbers."""
    level = f"{100 * (1 - alpha):g}%"
    classic = interactions[0]
    verdict = (
        "The data support the hypothesis."
        if classic.significant and classic.difference > 0
        else "The data contradict the hypothesis: the effect is significantly smaller in that group."
        if classic.significant
        else "The data do not establish a difference in either direction."
    )
    points = [
        f"Classic hypothesis: {classic.question.lower()}. The women's e-mail changed {OUTCOME_LABEL} by "
        f"{fmt_effect(classic.effect_a, 'percent')} among customers who had bought women's merchandise and by "
        f"{fmt_effect(classic.effect_b, 'percent')} among those who had not: a difference of "
        f"{fmt_effect(classic.difference, 'percent')} ({level} CI {100 * classic.ci_low:+.2f} to "
        f"{100 * classic.ci_high:+.2f}; p {_p(classic.p_value)}, Holm-adjusted across {len(interactions)} "
        f"pre-specified tests p {_p(classic.p_holm)}). {verdict}"
    ]
    others = interactions[1:]
    found = [i for i in others if i.significant]
    if found:
        text = "; ".join(
            f"{i.question.lower()} ({fmt_effect(i.difference, 'percent')}, Holm p {_p(i.p_holm)})"
            for i in found
        )
        points.append(
            f"Of the other {len(others)} pre-specified interaction tests, {len(found)} found a difference: {text}."
        )
    else:
        points.append(
            f"None of the other {len(others)} pre-specified interaction tests found a difference after Holm adjustment."
        )
    for arm in TREATMENTS:
        arm_bins = [b for b in bins if b.arm == arm]
        if arm_bins:
            low, high = arm_bins[0], arm_bins[-1]
            est_gap = high.observed - low.observed
            points.append(
                f"{arm}, customers ranked by a cross-fitted uplift model: observed uplift was "
                f"{fmt_effect(low.observed, 'percent')} ({level} CI {100 * low.ci_low:+.2f} to {100 * low.ci_high:+.2f}) "
                f"in the lowest predicted quintile and {fmt_effect(high.observed, 'percent')} ({100 * high.ci_low:+.2f} "
                f"to {100 * high.ci_high:+.2f}) in the highest, a gap of {fmt_effect(est_gap, 'percent')}."
            )
    return points


def _p(p: float) -> str:
    text = fmt_p(p)
    return text if text.startswith("<") else f"= {text}"


def analyze_hte(alpha: float = 0.05, with_model: bool = True) -> HteReport:
    """Run the full heterogeneity analysis on the converted Hillstrom Parquet file."""
    hillstrom.convert()
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET threads = 4")
        literal = str(hillstrom.PARQUET_FILE).replace("'", "''")
        con.execute(f"CREATE VIEW hillstrom AS SELECT * FROM read_parquet('{literal}')")
        segments = segment_effects(con, "hillstrom", alpha)
    finally:
        con.close()
    interactions = interaction_tests(segments, alpha)
    bins = t_learner_bins(hillstrom.load(["segment", OUTCOME, *MODEL_FEATURES]), alpha) if with_model else []
    return HteReport(
        alpha=alpha,
        outcome_label=OUTCOME_LABEL,
        intro=(
            f"Segments and the {len(INTERACTIONS)} interaction tests below were fixed before results were computed. "
            "A segment's own interval describes that segment; only an interaction test can show that two segments "
            "respond differently."
        ),
        summary_points=_summary(interactions, bins, alpha),
        segments=segments,
        interactions=interactions,
        uplift_bins=bins,
        uplift_note=(
            f"T-learner: one LightGBM classifier per arm, {N_FOLDS}-fold cross-fitted so each customer is scored by "
            "models that never saw them. Customers in each e-mail-versus-control pair are split into quintiles of "
            "predicted uplift (1 = lowest); observed uplift is the Welch difference in visit rate within the quintile."
        ),
    )
