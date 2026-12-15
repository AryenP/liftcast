"""Upworthy Research Archive loaders (headline/image A/B tests, 2013-2015).

Source: J. Nathan Matias, Kevin Munger, Marianne Aubin Le Quere and Charles Ebersole, "The
Upworthy Research Archive, a time series of 32,487 experiments in U.S. media", Scientific Data
8, 195 (2021). Licence CC BY 4.0. Documentation: https://upworthy.natematias.com/ ; files:
https://osf.io/jd64p/ .

A *test* (``clickability_test_id``) is a set of *packages* (a headline plus image bundle);
visitors to upworthy.com were randomly assigned to one package of the test. The archive holds
only aggregate counts: ``impressions`` is the number of viewers assigned to the package and
``clicks`` the number of those who clicked it. The ``winner``, ``first_place`` and
``significance`` columns are editorial by-products whose computation could not be recovered by
the archive's authors; nothing in this project uses them as outcomes.

The authors split the archive into an exploratory sample (22,666 packages, 4,873 tests) and a
confirmatory sample (105,551 packages, 22,743 tests), both stratified by week, so that analyses
can be registered before the confirmatory data are seen. This module enforces that order:
:func:`load_confirmatory` refuses to download or read the confirmatory file until
``docs/PREREGISTRATION.md`` is part of a commit on ``origin/main``.

The archive's authors later found that randomisation was unreliable for tests run between
25 June 2013 and 10 January 2014 and advise against using them. The exploratory file predates
their ``problem`` flag, so :func:`apply_exclusions` applies the rule by date (and also honours
the flag when a file carries it).
"""

from __future__ import annotations

import hashlib
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from liftcast.data.paths import RAW, REPO

RAW_DIR = RAW / "upworthy"
EXPLORATORY_FILE = RAW_DIR / "upworthy-archive-exploratory-packages-03.12.2020.csv"
EXPLORATORY_SHA256 = "8368313b060f4015a0c6fb34e6d788163cee29554144aba9390b14922eb9d8ce"
EXPLORATORY_ROWS = 22_666
EXPLORATORY_TESTS = 4_873
CONFIRMATORY_URL = "https://osf.io/download/vy8mj/"
CONFIRMATORY_FILE = RAW_DIR / "upworthy-archive-confirmatory-packages.csv"
PREREGISTRATION = "docs/PREREGISTRATION.md"
CITATION = (
    "Matias, Munger, Aubin Le Quere & Ebersole (2021), The Upworthy Research Archive, a time "
    "series of 32,487 experiments in U.S. media, Scientific Data 8, 195. CC BY 4.0."
)

PROBLEM_START = pd.Timestamp("2013-06-25")
PROBLEM_END = pd.Timestamp("2014-01-10")
MIN_IMPRESSIONS = 1_000
SRM_P_THRESHOLD = 1e-3
COLUMNS = (
    "package_id", "test_id", "created_at", "test_week", "headline", "eyecatcher_id",
    "impressions", "clicks", "problem",
)  # fmt: skip


class PreregistrationError(RuntimeError):
    """The confirmatory data were requested before the preregistration was pushed."""


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, so every reported number can be tied to the exact bytes analysed."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_packages(path: Path) -> pd.DataFrame:
    """Parse and validate one archive packages CSV into the common schema.

    Returns one row per package, sorted by ``(test_id, package_id)`` so that anything drawn
    row by row from a seeded generator (the binomial thinning) does not depend on file order.

    Columns: ``package_id`` (the archive's row index, int32), ``test_id`` (categorical),
    ``created_at`` (timestamp, timezone unknown to the archive), ``test_week`` (int32, YYYYWW),
    ``headline``, ``eyecatcher_id`` (image identifier), ``impressions`` and ``clicks`` (int32)
    and ``problem`` (bool; the archive's randomisation flag, all False when the file has no
    such column). Rows that look like duplicates on headline and image are kept: they were
    separate randomised arms with their own counts, and differ in fields viewers did not see.
    """
    raw = pd.read_csv(path, low_memory=False)
    raw = raw.rename(columns={raw.columns[0]: "package_id", "clickability_test_id": "test_id"})
    missing = {"package_id", "test_id", "created_at", "test_week", "impressions", "clicks"} - set(raw.columns)
    if missing:
        raise ValueError(f"{path.name} lacks expected columns: {sorted(missing)}")
    if raw["test_id"].isna().any():
        raise ValueError(f"{path.name} has packages without a test id")
    if not raw["package_id"].is_unique:
        raise ValueError(f"{path.name} has repeated package ids")
    counts = raw[["impressions", "clicks"]]
    if counts.isna().any().any() or (counts < 0).any().any():
        raise ValueError(f"{path.name} has missing or negative impressions/clicks")
    if (raw["impressions"] < 1).any() or (raw["clicks"] > raw["impressions"]).any():
        raise ValueError(f"{path.name} has packages with no impressions or more clicks than impressions")
    flag = next((c for c in ("problem", "randomization_imbalance_risk") if c in raw.columns), None)
    out = pd.DataFrame(
        {
            "package_id": raw["package_id"].astype(np.int32),
            "test_id": raw["test_id"].astype("category"),
            "created_at": pd.to_datetime(raw["created_at"], format="ISO8601"),
            "test_week": raw["test_week"].astype(np.int32),
            "headline": raw["headline"].astype("string"),
            "eyecatcher_id": raw["eyecatcher_id"].astype("string"),
            "impressions": raw["impressions"].astype(np.int32),
            "clicks": raw["clicks"].astype(np.int32),
            "problem": raw[flag].fillna(0).astype(bool) if flag else False,
        }
    )
    order = np.lexsort((out["package_id"].to_numpy(), out["test_id"].astype(str).to_numpy()))
    return out.iloc[order].reset_index(drop=True)[list(COLUMNS)]


def load_exploratory() -> pd.DataFrame:
    """The exploratory sample: 22,666 packages in 4,873 tests, verified against a pinned hash."""
    if not EXPLORATORY_FILE.is_file():
        raise FileNotFoundError(f"{EXPLORATORY_FILE} not found; download it from https://osf.io/jd64p/")
    digest = file_sha256(EXPLORATORY_FILE)
    if digest != EXPLORATORY_SHA256:
        raise ValueError(f"{EXPLORATORY_FILE} has sha256 {digest}, expected {EXPLORATORY_SHA256}")
    df = parse_packages(EXPLORATORY_FILE)
    if len(df) != EXPLORATORY_ROWS or df["test_id"].nunique() != EXPLORATORY_TESTS:
        raise ValueError(
            f"exploratory file has {len(df)} packages in {df['test_id'].nunique()} tests, "
            f"expected {EXPLORATORY_ROWS} in {EXPLORATORY_TESTS}"
        )
    return df


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    """Run git in the repository (isolated so the guard can be tested without a network)."""
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


def registration_commits() -> list[str]:
    """Hashes of the commits on ``origin/main`` that contain the preregistration, newest first.

    Fails closed: if the remote cannot be fetched or the log cannot be read, the registration
    cannot be verified and a :class:`PreregistrationError` is raised.
    """
    try:
        fetch = _git("fetch", "origin")
        log = _git("log", "origin/main", "--format=%H", "--", PREREGISTRATION)
    except OSError as exc:
        raise PreregistrationError(f"could not run git to verify the preregistration: {exc}") from exc
    if fetch.returncode != 0:
        raise PreregistrationError(
            f"`git fetch origin` failed, registration unverified: {fetch.stderr.strip()}"
        )
    if log.returncode != 0:
        raise PreregistrationError(
            f"`git log origin/main` failed, registration unverified: {log.stderr.strip()}"
        )
    return log.stdout.split()


def require_preregistration() -> str:
    """Return the first commit on ``origin/main`` containing the preregistration, or raise."""
    commits = registration_commits()
    if not commits:
        raise PreregistrationError(
            f"{PREREGISTRATION} is not in any commit on origin/main. The confirmatory Upworthy data may "
            "only be downloaded after the preregistration has been committed and pushed."
        )
    return commits[-1]


def _download(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` atomically (isolated so tests never touch the network)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as fh:  # noqa: S310
        while chunk := response.read(1 << 20):
            fh.write(chunk)
    partial.replace(dest)


def load_confirmatory() -> pd.DataFrame:
    """The confirmatory sample, in the schema of :func:`load_exploratory`.

    Guarded by :func:`require_preregistration`; the guard runs before the file is downloaded
    *and* before an already-downloaded copy is opened.
    """
    require_preregistration()
    if not CONFIRMATORY_FILE.is_file():
        _download(CONFIRMATORY_URL, CONFIRMATORY_FILE)
    return parse_packages(CONFIRMATORY_FILE)


def apply_exclusions(packages: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the registered test-level exclusions and report how many tests each removed.

    Every rule uses the full, un-thinned counts and removes whole tests, applied in this order
    (a test is counted under the first rule it breaks):

    1. ``problem_window``: any package created from 25 June 2013 to 10 January 2014 inclusive
       (dates as recorded, time of day ignored), or flagged ``problem`` by the archive. The
       archive's authors found randomisation unreliable there.
    2. ``low_impressions``: any package with fewer than 1,000 impressions, so that both thinned
       halves keep enough traffic for a normal approximation on the log-odds scale.
    3. ``sample_ratio_mismatch``: a chi-square test of equal allocation across the test's
       packages gives p < 0.001. Traffic was split evenly by design, so a gross imbalance marks
       a test whose assignment or logging broke.
    4. ``single_package``: fewer than two packages, so there is no comparison.

    Returns the retained packages (order preserved, unused test categories dropped) and a dict
    of counts: tests and packages before, tests removed per rule, tests and packages after.
    """
    missing = set(COLUMNS) - set(packages.columns)
    if missing:
        raise ValueError(f"packages frame lacks columns: {sorted(missing)}")
    day = packages["created_at"].dt.normalize()
    in_window = ((day >= PROBLEM_START) & (day <= PROBLEM_END)) | packages["problem"]
    grouped = packages.groupby("test_id", observed=True)
    k = grouped["impressions"].size()
    total = grouped["impressions"].sum()
    expected = total / k
    chi2 = ((packages["impressions"] - packages["test_id"].map(expected).astype(float)) ** 2).groupby(
        packages["test_id"], observed=True
    ).sum() / expected
    srm_p = pd.Series(stats.chi2.sf(chi2, np.maximum(k - 1, 1)), index=k.index)
    rules = {
        "problem_window": in_window.groupby(packages["test_id"], observed=True).any(),
        "low_impressions": grouped["impressions"].min() < MIN_IMPRESSIONS,
        "sample_ratio_mismatch": srm_p < SRM_P_THRESHOLD,
        "single_package": k < 2,
    }
    counts = {"tests_before": int(k.size), "packages_before": int(len(packages))}
    keep = pd.Series(True, index=k.index)
    for name, breaks in rules.items():
        counts[name] = int((keep & breaks).sum())
        keep &= ~breaks
    kept = packages[packages["test_id"].map(keep).astype(bool)].reset_index(drop=True)
    kept["test_id"] = kept["test_id"].cat.remove_unused_categories()
    counts["tests_after"] = int(kept["test_id"].nunique())
    counts["packages_after"] = int(len(kept))
    return kept, counts
