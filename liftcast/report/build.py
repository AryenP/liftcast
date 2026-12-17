"""Rebuild ``results/results.csv`` and every generated table and plot.

``make report`` runs this. Phase-specific builders read only the consolidated results table
(plus cached simulation arrays for distribution plots), so a number in the README can always be
traced to a row with its seed range, sample size and commit.
"""

from __future__ import annotations

import re

import pandas as pd

from liftcast.data.paths import REPO, RESULTS
from liftcast.report import gates, p1, p4, p5, p5b, p7_throughput, p9, p9_scaling
from liftcast.report.record import load_results

MARKER = re.compile(r"(<!-- BEGIN (\S+) -->\n).*?(<!-- END \2 -->)", re.DOTALL)


def inject(path: str) -> None:
    """Replace ``<!-- BEGIN name --> ... <!-- END name -->`` blocks with ``results/tables/name.md``."""
    target = REPO / path
    if not target.exists():
        return

    def repl(match: re.Match[str]) -> str:
        table = RESULTS / "tables" / f"{match.group(2)}.md"
        body = table.read_text().rstrip() + "\n" if table.exists() else "_not yet measured_\n"
        return f"{match.group(1)}{body}{match.group(3)}"

    target.write_text(MARKER.sub(repl, target.read_text()))


def main() -> None:
    """Consolidate rows, build phase outputs, refresh generated blocks in the docs."""
    results = load_results()
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "plots").mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS / "results.csv", index=False)
    print(f"results.csv: {len(results)} rows from {results['phase'].nunique()} phases")
    for builder in (
        p1.build,
        p4.build,
        p5.build,
        p5b.build,
        p9.build,
        p9_scaling.build,
        p7_throughput.build,
        gates.build,
    ):
        builder(results)
    for doc in ("README.md", *sorted(str(p.relative_to(REPO)) for p in (REPO / "docs").glob("*.md"))):
        inject(doc)


def fmt_pct(value: float, digits: int = 2) -> str:
    """Format a proportion as a percentage string; em dash for missing values."""
    return "—" if pd.isna(value) else f"{100 * value:.{digits}f}%"


if __name__ == "__main__":
    main()
