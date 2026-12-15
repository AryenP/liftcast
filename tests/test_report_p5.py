"""Calendar labels for M5 day ranges in the bridge report."""

from liftcast.report.p5 import _window_dates


def test_day_one_is_the_first_m5_date() -> None:
    assert _window_dates("d_1-28") == "Jan 29-Feb 25, 2011"


def test_window_across_new_year_names_both_years() -> None:
    assert _window_dates("d_1774-1801") == "Dec 7, 2015-Jan 3, 2016"


def test_window_inside_one_year_names_it_once() -> None:
    assert _window_dates("d_1886-1913") == "Mar 28-Apr 24, 2016"
