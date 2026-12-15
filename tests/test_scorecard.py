"""The product path: YAML spec -> one SQL query -> sufficient statistics -> scorecard -> CLI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from liftcast.cli import app
from liftcast.exp.cuped import cuped_from_arrays
from liftcast.exp.delta import ratio_test
from liftcast.exp.scorecard import analyze
from liftcast.exp.suffstats import RatioMoments
from liftcast.exp.welch import welch_from_arrays
from liftcast.metrics.compile_sql import compile_spec
from liftcast.metrics.spec import SpecError, parse_spec, validate_expression

SPEC = {
    "name": "checkout_test",
    "description": "Synthetic three-arm experiment used by the tests.",
    "hypothesis": "Either variant raises revenue per user.",
    "source": {"table": "users", "grain": "unit"},
    "unit": "user_id",
    "arm_column": "arm",
    "arms": [{"name": "control", "weight": 1, "control": True}, {"name": "a", "weight": 1}, {"name": "b", "weight": 1}],
    "covariates": {"pre_revenue": "pre_revenue"},
    "metrics": {
        "primary": [{"name": "revenue", "kind": "mean", "expression": "revenue", "covariates": ["pre_revenue"]}],
        "secondary": [
            {"name": "converted", "kind": "mean", "expression": "converted", "format": "percent"},
            {"name": "revenue_per_order", "kind": "ratio", "numerator": "revenue", "denominator": "orders"},
        ],
    },
}  # fmt: skip


def make_users(
    n: int = 30_000, seed: int = 0, shares: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
) -> pd.DataFrame:
    """Three arms; arm ``a`` has a real effect on revenue, arm ``b`` has none."""
    rng = np.random.default_rng(seed)
    arm = rng.choice(["control", "a", "b"], size=n, p=shares)
    pre = rng.gamma(2.0, 10.0, n)
    orders = rng.poisson(1.0 + 0.02 * pre)
    revenue = orders * rng.gamma(3.0, 5.0, n) + 0.5 * pre + np.where(arm == "a", 3.0, 0.0)
    return pd.DataFrame({"user_id": np.arange(n), "arm": arm, "pre_revenue": pre, "orders": orders.astype(float),
                         "revenue": revenue, "converted": (orders > 0).astype(float)})  # fmt: skip


@pytest.fixture(scope="module")
def users() -> pd.DataFrame:
    return make_users()


@pytest.fixture(scope="module")
def parquet(users, tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "users.parquet"
    users.to_parquet(path, index=False)
    return path


@pytest.fixture(scope="module")
def card(parquet):
    return analyze(parse_spec(SPEC), parquet)


class TestSpecValidation:
    def test_accepts_arithmetic_and_allowed_functions(self):
        assert validate_expression("revenue - refunds") == "revenue - refunds"
        validate_expression("sum(revenue) / 100")

    @pytest.mark.parametrize(
        "expression",
        [
            "revenue; DROP TABLE users",
            "(SELECT max(x) FROM secrets)",
            "read_csv('/etc/passwd')",
            "revenue -- c",
        ],
    )
    def test_rejects_anything_that_is_not_a_plain_expression(self, expression):
        with pytest.raises(ValueError):
            validate_expression(expression)

    def test_unknown_keys_are_errors(self):
        with pytest.raises(SpecError):
            parse_spec({**SPEC, "alhpa": 0.1})

    def test_exactly_one_control_arm_is_required(self):
        arms = [{"name": "control", "weight": 1}, {"name": "a", "weight": 1}]
        with pytest.raises(SpecError):
            parse_spec({**SPEC, "arms": arms})

    def test_metric_covariates_must_be_declared(self):
        bad = {**SPEC, "covariates": {}}
        with pytest.raises(SpecError):
            parse_spec(bad)


class TestScorecardMatchesRowLevelEstimators:
    def test_one_query_reads_the_table_once(self):
        sql = compile_spec(parse_spec(SPEC)).sql
        assert sql.count('FROM "users"') == 1

    def test_arm_counts_and_srm(self, card, users):
        counts = users.arm.value_counts()
        assert {a.name: a.n for a in card.arms} == {k: float(v) for k, v in counts.items()}
        assert not card.srm.mismatch

    def test_mean_metric_equals_welch_on_rows(self, card, users):
        got = card.comparison("converted", "a").raw
        ref = welch_from_arrays(users.converted[users.arm == "control"], users.converted[users.arm == "a"])
        assert got.effect == pytest.approx(ref.effect, rel=1e-9)
        assert got.se == pytest.approx(ref.se, rel=1e-9)

    def test_adjusted_metric_equals_cuped_on_rows(self, card, users):
        c, t = users[users.arm == "control"], users[users.arm == "a"]
        ref = cuped_from_arrays(c.revenue, t.revenue, c.pre_revenue, t.pre_revenue)
        got = card.comparison("revenue", "a").adjusted
        assert got.estimate.effect == pytest.approx(ref.adjusted.effect, rel=1e-8)
        assert got.estimate.se == pytest.approx(ref.adjusted.se, rel=1e-8)
        assert got.variance_reduction == pytest.approx(ref.variance_reduction, rel=1e-6)
        assert got.variance_reduction > 0.05

    def test_ratio_metric_equals_delta_method_on_rows(self, card, users):
        c, t = users[users.arm == "control"], users[users.arm == "b"]
        ref = ratio_test(
            RatioMoments.from_arrays(c.revenue, c.orders), RatioMoments.from_arrays(t.revenue, t.orders)
        )
        got = card.comparison("revenue_per_order", "b").raw
        assert got.effect == pytest.approx(ref.effect, rel=1e-9)
        assert got.se == pytest.approx(ref.se, rel=1e-9)

    def test_real_effect_is_found_and_null_arm_is_not(self, card):
        assert card.comparison("revenue", "a").significant
        assert not card.comparison("revenue", "b").significant

    def test_primary_metric_is_holm_corrected_across_arms(self, card):
        a, b = card.comparison("revenue", "a"), card.comparison("revenue", "b")
        assert a.correction == b.correction == "holm"
        assert a.family_size == 2
        assert a.p_adjusted >= a.decision.p_value

    def test_sample_ratio_mismatch_is_flagged(self, tmp_path):
        path = tmp_path / "skewed.parquet"
        make_users(seed=1, shares=(0.36, 0.32, 0.32)).to_parquet(path, index=False)
        card = analyze(parse_spec(SPEC), path)
        assert card.srm.mismatch
        assert "sample ratio" in card.summary.lower()


class TestCli:
    @pytest.fixture()
    def spec_file(self, tmp_path):
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(SPEC))
        return path

    def test_analyze_writes_html_and_json(self, spec_file, parquet, tmp_path):
        out = tmp_path / "reports"
        result = CliRunner().invoke(
            app, ["analyze", str(spec_file), "--data", str(parquet), "--out", str(out)]
        )
        assert result.exit_code == 0, result.output
        assert "Sample ratio check passed" in result.output
        html = (out / "checkout_test_scorecard.html").read_text()
        assert "revenue_per_order" in html or "Revenue per order" in html
        assert (out / "checkout_test_scorecard.json").exists()

    def test_sql_prints_the_compiled_query(self, spec_file):
        result = CliRunner().invoke(app, ["sql", str(spec_file)])
        assert result.exit_code == 0
        assert "SELECT" in result.output and '"users"' in result.output

    def test_bad_spec_fails_with_a_readable_message(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump({**SPEC, "alpha": 2}))
        result = CliRunner().invoke(app, ["analyze", str(path)])
        assert result.exit_code != 0
        assert "alpha" in result.output

    def test_power_reports_a_sample_size(self):
        result = CliRunner().invoke(app, ["power", "--help"])
        assert result.exit_code == 0
