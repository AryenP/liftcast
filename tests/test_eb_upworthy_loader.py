"""Upworthy loader: parsing, exclusions and the preregistration guard (synthetic files, no network)."""

from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd
import pytest

from liftcast.data import upworthy


def write_archive(path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    frame.index.name = ""
    frame.to_csv(path)


def package(test: str, created: str, impressions: int, clicks: int, **extra) -> dict:
    return {
        "created_at": created, "clickability_test_id": test, "headline": f"h-{test}", "eyecatcher_id": "img",
        "impressions": impressions, "clicks": clicks, "test_week": 201446, **extra,
    }  # fmt: skip


ROWS = [
    package("good", "2014-11-20 06:43:16.005", 3000, 40),
    package("good", "2014-11-20 06:44:59", 3100, 55),
    package("window", "2013-06-25 00:00:01", 3000, 40),
    package("window", "2013-06-24 23:00:00", 3000, 41),
    package("edge", "2014-01-10 23:59:59", 3000, 40),
    package("edge", "2014-01-11 00:00:01", 3000, 41),
    package("small", "2014-12-01 10:00:00", 999, 10),
    package("small", "2014-12-01 10:00:00", 3000, 30),
    package("srm", "2014-12-02 10:00:00", 3000, 30),
    package("srm", "2014-12-02 10:00:00", 6000, 60),
    package("alone", "2014-12-03 10:00:00", 3000, 30),
    package("after", "2014-01-11 08:00:00", 3000, 30),
    package("after", "2014-01-11 08:00:00", 3050, 20),
]


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "packages.csv"
    write_archive(path, ROWS[::-1])  # reversed: the loader must not depend on file order
    return path


class TestParse:
    def test_schema_sorting_and_mixed_timestamp_formats(self, archive):
        df = upworthy.parse_packages(archive)
        assert list(df.columns) == list(upworthy.COLUMNS)
        assert df["impressions"].dtype == np.int32 and df["clicks"].dtype == np.int32
        assert df["created_at"].dtype.kind == "M" and not df["problem"].any()
        keys = list(zip(df["test_id"].astype(str), df["package_id"], strict=True))
        assert keys == sorted(keys)

    def test_rejects_impossible_counts_and_missing_columns(self, tmp_path):
        bad = tmp_path / "bad.csv"
        write_archive(
            bad, [package("t", "2014-11-20 06:43:16", 10, 11), package("t", "2014-11-20 06:43:16", 10, 1)]
        )
        with pytest.raises(ValueError, match="more clicks than impressions"):
            upworthy.parse_packages(bad)
        pd.DataFrame({"x": [1], "clickability_test_id": ["t"]}).to_csv(bad)
        with pytest.raises(ValueError, match="lacks expected columns"):
            upworthy.parse_packages(bad)

    def test_exploratory_hash_is_checked(self, archive, monkeypatch):
        monkeypatch.setattr(upworthy, "EXPLORATORY_FILE", archive)
        with pytest.raises(ValueError, match="sha256"):
            upworthy.load_exploratory()


class TestExclusions:
    def test_each_rule_removes_the_intended_test(self, archive):
        kept, counts = upworthy.apply_exclusions(upworthy.parse_packages(archive))
        assert sorted(kept["test_id"].astype(str).unique()) == ["after", "good"]
        assert counts == {
            "tests_before": 7, "packages_before": 13, "problem_window": 2, "low_impressions": 1,
            "sample_ratio_mismatch": 1, "single_package": 1, "tests_after": 2, "packages_after": 4,
        }  # fmt: skip
        assert list(kept["test_id"].cat.categories) == ["after", "good"]

    def test_archive_problem_flag_is_honoured(self, tmp_path):
        path = tmp_path / "flagged.csv"
        rows = [package("flagged", "2014-11-20 06:43:16", 3000, 40, problem=1)] * 2
        rows += [package("clean", "2014-11-20 06:43:16", 3000, 40, problem=0)] * 2
        write_archive(path, rows)
        kept, counts = upworthy.apply_exclusions(upworthy.parse_packages(path))
        assert counts["problem_window"] == 1 and kept["test_id"].astype(str).unique().tolist() == ["clean"]


def completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["git"], returncode, stdout, stderr)


class TestPreregistrationGuard:
    """The confirmatory file may be neither downloaded nor opened before registration."""

    @pytest.fixture
    def downloads(self, tmp_path, monkeypatch, archive):
        calls: list[str] = []

        def fake_download(url, dest):
            calls.append(url)
            dest.write_bytes(archive.read_bytes())

        monkeypatch.setattr(upworthy, "_download", fake_download)
        monkeypatch.setattr(upworthy, "CONFIRMATORY_FILE", tmp_path / "confirmatory.csv")
        return calls

    def fake_git(self, monkeypatch, fetch=None, log=None, calls=None):
        def run(*args):
            if calls is not None:
                calls.append(args)
            return (fetch or completed()) if args[0] == "fetch" else (log or completed())

        monkeypatch.setattr(upworthy, "_git", run)

    def test_refuses_when_the_file_is_not_on_origin_main(self, monkeypatch, downloads):
        git_calls: list[tuple[str, ...]] = []
        self.fake_git(monkeypatch, log=completed(stdout=""), calls=git_calls)
        with pytest.raises(upworthy.PreregistrationError, match="not in any commit on origin/main"):
            upworthy.load_confirmatory()
        assert downloads == []
        assert git_calls == [
            ("fetch", "origin"),
            ("log", "origin/main", "--format=%H", "--", "docs/PREREGISTRATION.md"),
        ]

    def test_refuses_even_if_a_copy_is_already_on_disk(self, monkeypatch, downloads, archive):
        upworthy.CONFIRMATORY_FILE.write_bytes(archive.read_bytes())
        self.fake_git(monkeypatch, log=completed(stdout=""))
        monkeypatch.setattr(
            upworthy, "parse_packages", lambda path: pytest.fail("confirmatory file was opened")
        )
        with pytest.raises(upworthy.PreregistrationError):
            upworthy.load_confirmatory()

    def test_fails_closed_when_fetch_or_log_fails(self, monkeypatch, downloads):
        self.fake_git(monkeypatch, fetch=completed(1, stderr="no network"), log=completed(stdout="abc\n"))
        with pytest.raises(upworthy.PreregistrationError, match="git fetch origin"):
            upworthy.load_confirmatory()
        self.fake_git(monkeypatch, log=completed(128, stderr="unknown revision"))
        with pytest.raises(upworthy.PreregistrationError, match="git log origin/main"):
            upworthy.load_confirmatory()

        def missing_git(*args):
            raise FileNotFoundError("git")

        monkeypatch.setattr(upworthy, "_git", missing_git)
        with pytest.raises(upworthy.PreregistrationError, match="could not run git"):
            upworthy.load_confirmatory()
        assert downloads == []

    def test_downloads_once_and_returns_the_common_schema_after_registration(self, monkeypatch, downloads):
        self.fake_git(monkeypatch, log=completed(stdout="newest\nregistering\n"))
        assert upworthy.require_preregistration() == "registering"
        first = upworthy.load_confirmatory()
        second = upworthy.load_confirmatory()
        assert downloads == [upworthy.CONFIRMATORY_URL]
        assert list(first.columns) == list(upworthy.COLUMNS) and first.equals(second)
