"""Experiment specification: what was tested, on which data, and how it will be judged.

A spec is a YAML file that an analyst writes *before* looking at results. It names the arms and
their designed allocation, the primary / secondary / guardrail metrics, the pre-period covariates
used for variance reduction, and the significance level. :mod:`liftcast.metrics.compile_sql`
turns it into one DuckDB query and :mod:`liftcast.exp.scorecard` turns that query's result into
a scorecard, so the analysis that runs is exactly the analysis that was declared.

Metric and covariate expressions are SQL fragments interpolated into the generated query.
They are therefore validated against a deliberately small grammar: arithmetic, comparisons,
``CASE``, a short list of scalar/aggregate functions, numbers and column names. Quotes,
semicolons, comments and any statement keyword are rejected, which rules out string literals,
sub-queries and file-reading functions. Everything else in a spec that reaches SQL (column
names, table name, arm values) is checked against an even stricter pattern.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ARM_VALUE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.\-]*")
_EXPRESSION_CHARS = re.compile(r"[A-Za-z0-9_ .+\-*/%()<>=!,]+")
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|<=|>=|<>|!=|[-+*/%()<>=,]")

ALLOWED_FUNCTIONS = frozenset(
    {
        "abs", "avg", "cast", "ceil", "coalesce", "count", "exp", "floor", "greatest", "least",
        "ln", "log10", "max", "min", "nullif", "pow", "round", "sign", "sqrt", "sum",
    }
)  # fmt: skip
ALLOWED_KEYWORDS = frozenset(
    {
        "and", "as", "between", "bigint", "case", "double", "else", "end", "false", "in",
        "integer", "is", "not", "null", "or", "then", "true", "when",
    }
)  # fmt: skip
FORBIDDEN_WORDS = frozenset(
    {
        "all", "alter", "analyze", "attach", "call", "checkpoint", "copy", "create", "delete",
        "describe", "detach", "drop", "except", "execute", "exists", "explain", "export", "from",
        "group", "having", "import", "insert", "install", "intersect", "into", "join", "limit",
        "load", "order", "over", "pragma", "select", "set", "show", "summarize", "table",
        "union", "update", "use", "using", "vacuum", "values", "where", "with",
    }
)  # fmt: skip

Direction = Literal["higher is better", "lower is better"]


def validate_identifier(value: str, what: str) -> str:
    """Return ``value`` if it is a plain SQL identifier, else raise ``ValueError``.

    Identifiers become column names and aliases in generated SQL. ``__`` is reserved because the
    compiler joins names with it to build aggregate column aliases.
    """
    if not IDENTIFIER.fullmatch(value):
        raise ValueError(
            f"{what} {value!r} must match [A-Za-z_][A-Za-z0-9_]* (it is used as a SQL identifier)"
        )
    if "__" in value:
        raise ValueError(
            f"{what} {value!r} must not contain a double underscore (reserved by the SQL compiler)"
        )
    if value.lower() in FORBIDDEN_WORDS | ALLOWED_KEYWORDS:
        raise ValueError(f"{what} {value!r} is a SQL keyword; choose another name")
    return value


def validate_expression(expression: str, what: str = "expression") -> str:
    """Return ``expression`` if it fits the conservative metric grammar, else raise ``ValueError``.

    The check is an allow-list, not a block-list: every character and every token must be one the
    grammar knows. The specific messages for semicolons, comments and keywords exist only to tell
    the author *why* a spec was refused.
    """
    text = expression.strip()
    if not text:
        raise ValueError(f"{what} is empty")
    if ";" in text:
        raise ValueError(
            f"{what} {expression!r} contains a semicolon; only a single SQL expression is allowed"
        )
    if "--" in text or "/*" in text or "*/" in text:
        raise ValueError(f"{what} {expression!r} contains a SQL comment sequence, which is not allowed")
    bad = sorted(set(_EXPRESSION_CHARS.sub("", text)))
    if bad:
        raise ValueError(
            f"{what} {expression!r} contains characters outside the allowed set "
            f"(letters, digits, _ . + - * / % ( ) < > = ! , and spaces): {' '.join(map(repr, bad))}"
        )
    tokens = _TOKEN.findall(text)
    if "".join(tokens) != re.sub(r"\s+", "", text):
        raise ValueError(f"{what} {expression!r} could not be tokenised into names, numbers and operators")
    depth = 0
    for i, token in enumerate(tokens):
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"{what} {expression!r} has unbalanced parentheses")
        elif IDENTIFIER.fullmatch(token):
            word = token.lower()
            if word in FORBIDDEN_WORDS:
                raise ValueError(
                    f"{what} {expression!r} contains the SQL keyword {token!r}; "
                    "statements and sub-queries are not allowed in a metric expression"
                )
            is_call = i + 1 < len(tokens) and tokens[i + 1] == "("
            if (
                is_call
                and word not in ALLOWED_FUNCTIONS
                and word not in {"in", "and", "or", "not", "when", "then", "else"}
            ):
                raise ValueError(
                    f"{what} {expression!r} calls {token!r}, which is not in the allowed function list: "
                    f"{', '.join(sorted(ALLOWED_FUNCTIONS))}"
                )
    if depth != 0:
        raise ValueError(f"{what} {expression!r} has unbalanced parentheses")
    return text


class _Strict(BaseModel):
    """Base model: unknown keys are errors, so a typo in a spec cannot silently change an analysis."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(_Strict):
    """Where the experiment's rows live.

    ``table`` is the name the generated SQL reads from. ``parquet`` optionally says which file
    backs it; a relative path is resolved against the data root, so committed specs never contain
    machine-specific paths. ``grain`` states whether the table already has one row per unit
    (``unit``) or several (``event``), in which case expressions must be aggregates such as
    ``sum(revenue)`` and the compiler groups by unit.
    """

    table: str
    parquet: str | None = None
    grain: Literal["unit", "event"] = "unit"
    citation: str | None = None

    @field_validator("table")
    @classmethod
    def _table(cls, value: str) -> str:
        return validate_identifier(value, "source table")


class Arm(_Strict):
    """One experiment arm: display name, the value of the arm column that marks it, and its weight."""

    name: str
    value: str | int | None = None
    weight: Annotated[float, Field(gt=0)]
    control: bool = False

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not _ARM_VALUE.fullmatch(value):
            raise ValueError(f"arm name {value!r} may only contain letters, digits, spaces, '_', '.' and '-'")
        return value

    @field_validator("value", mode="before")
    @classmethod
    def _value(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("arm value must be a string or an integer, not a boolean")
        if isinstance(value, str) and not _ARM_VALUE.fullmatch(value):
            raise ValueError(
                f"arm value {value!r} may only contain letters, digits, spaces, '_', '.' and '-'"
            )
        return value

    @property
    def key(self) -> str:
        """The arm column's value rendered as text, which is how the SQL groups arms."""
        return self.name if self.value is None else str(self.value)


class Metric(_Strict):
    """A metric: a per-unit mean, or a ratio of two per-unit sums.

    ``covariates`` is the pre-specified adjustment set: when present, the CUPED estimate is the
    one used for decisions. ``sensitivity_covariates`` are additional named sets that are reported
    next to it but never used for decisions, so adding one cannot change which results are
    declared significant.
    """

    name: str
    label: str | None = None
    kind: Literal["mean", "ratio"]
    expression: str | None = None
    numerator: str | None = None
    denominator: str | None = None
    direction: Direction = "higher is better"
    format: Literal["number", "percent"] = "number"
    covariates: tuple[str, ...] = ()
    sensitivity_covariates: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return validate_identifier(value, "metric name")

    @model_validator(mode="after")
    def _shape(self) -> Metric:
        if self.kind == "mean":
            if self.expression is None or self.numerator is not None or self.denominator is not None:
                raise ValueError(f"mean metric {self.name!r} needs 'expression' and no numerator/denominator")
            validate_expression(self.expression, f"metric {self.name!r} expression")
        else:
            if self.numerator is None or self.denominator is None or self.expression is not None:
                raise ValueError(
                    f"ratio metric {self.name!r} needs 'numerator' and 'denominator' and no 'expression'"
                )
            validate_expression(self.numerator, f"metric {self.name!r} numerator")
            validate_expression(self.denominator, f"metric {self.name!r} denominator")
            if self.covariates or self.sensitivity_covariates:
                raise ValueError(
                    f"ratio metric {self.name!r} declares covariates; CUPED is only implemented for mean metrics"
                )
        for label, names in (("covariates", self.covariates), *self.sensitivity_covariates.items()):
            if not names:
                continue
            if len(set(names)) != len(names):
                raise ValueError(f"metric {self.name!r}: covariate set {label!r} lists a covariate twice")
        for label, names in self.sensitivity_covariates.items():
            validate_identifier(label, f"metric {self.name!r} sensitivity set name")
            if not names:
                raise ValueError(f"metric {self.name!r}: sensitivity set {label!r} is empty")
        return self

    @property
    def title(self) -> str:
        """Human-readable name for tables and summaries."""
        return self.label or self.name

    @property
    def all_covariates(self) -> tuple[str, ...]:
        """Union of every covariate this metric uses, in first-mention order."""
        seen: dict[str, None] = dict.fromkeys(self.covariates)
        for names in self.sensitivity_covariates.values():
            seen.update(dict.fromkeys(names))
        return tuple(seen)


class Metrics(_Strict):
    """Metrics grouped by the role they play in the decision."""

    primary: tuple[Metric, ...] = Field(min_length=1)
    secondary: tuple[Metric, ...] = ()
    guardrail: tuple[Metric, ...] = ()


class SequentialPlan(_Strict):
    """A declared interim-analysis plan.

    The scorecard itself is a fixed-horizon analysis; the plan is carried so the readout can say
    that looking early requires the sequential boundaries rather than these intervals.
    """

    kind: Literal["obrien_fleming", "pocock", "always_valid"]
    looks: Annotated[int, Field(ge=1)] | None = None

    @model_validator(mode="after")
    def _looks(self) -> SequentialPlan:
        if self.kind != "always_valid" and self.looks is None:
            raise ValueError(f"sequential plan {self.kind!r} needs the planned number of looks")
        return self


class ExperimentSpec(_Strict):
    """A complete, validated experiment specification."""

    name: str
    description: str
    hypothesis: str
    source: Source
    unit: str
    arm_column: str
    arms: tuple[Arm, ...] = Field(min_length=2)
    metrics: Metrics
    covariates: dict[str, str] = Field(default_factory=dict)
    alpha: Annotated[float, Field(gt=0, lt=1)] = 0.05
    sequential: SequentialPlan | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return validate_identifier(value, "spec name")

    @field_validator("unit", "arm_column")
    @classmethod
    def _columns(cls, value: str) -> str:
        return validate_identifier(value, "column name")

    @field_validator("covariates")
    @classmethod
    def _covariates(cls, value: dict[str, str]) -> dict[str, str]:
        for name, expression in value.items():
            validate_identifier(name, "covariate name")
            validate_expression(expression, f"covariate {name!r} expression")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> ExperimentSpec:
        controls = [arm.name for arm in self.arms if arm.control]
        if len(controls) != 1:
            raise ValueError(f"exactly one arm must be marked 'control: true', found {len(controls)}")
        for what, values in (("name", [a.name for a in self.arms]), ("value", [a.key for a in self.arms])):
            duplicates = sorted({v for v in values if values.count(v) > 1})
            if duplicates:
                raise ValueError(f"duplicate arm {what}: {duplicates}")
        names = [m.name for m in self.all_metrics]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate metric names: {duplicates}")
        for metric in self.all_metrics:
            missing = [c for c in metric.all_covariates if c not in self.covariates]
            if missing:
                raise ValueError(
                    f"metric {metric.name!r} uses covariates {missing} that are not declared under 'covariates'"
                )
        return self

    @property
    def all_metrics(self) -> tuple[Metric, ...]:
        """Every metric, primary first, then secondary, then guardrails."""
        return (*self.metrics.primary, *self.metrics.secondary, *self.metrics.guardrail)

    @property
    def control(self) -> Arm:
        """The control arm."""
        return next(arm for arm in self.arms if arm.control)

    @property
    def treatments(self) -> tuple[Arm, ...]:
        """Every non-control arm, in declaration order."""
        return tuple(arm for arm in self.arms if not arm.control)

    def role_of(self, metric: Metric) -> Literal["primary", "secondary", "guardrail"]:
        """Which decision role a metric plays."""
        if metric in self.metrics.primary:
            return "primary"
        return "secondary" if metric in self.metrics.secondary else "guardrail"


class SpecError(ValueError):
    """A spec could not be read or failed validation; the message is safe to show to a user."""


def format_validation_error(error: ValidationError) -> str:
    """Flatten a pydantic error into one line per problem, addressed by its YAML path."""
    lines = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "spec"
        lines.append(f"{where}: {item['msg'].removeprefix('Value error, ')}")
    return "\n".join(lines)


def parse_spec(data: Any) -> ExperimentSpec:
    """Validate an already-parsed mapping (from YAML or a JSON request body)."""
    if not isinstance(data, dict):
        raise SpecError("a spec must be a mapping of keys to values")
    try:
        return ExperimentSpec.model_validate(data)
    except ValidationError as error:
        raise SpecError(format_validation_error(error)) from error


def load_spec(path: str | Path) -> ExperimentSpec:
    """Read and validate a YAML spec file."""
    file = Path(path)
    if not file.is_file():
        raise SpecError(f"spec file not found: {file}")
    try:
        data = yaml.safe_load(file.read_text())
    except yaml.YAMLError as error:
        raise SpecError(f"{file} is not valid YAML: {error}") from error
    try:
        return parse_spec(data)
    except SpecError as error:
        raise SpecError(f"{file}:\n{error}") from error
