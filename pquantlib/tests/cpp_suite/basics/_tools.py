"""What the cases of this area repeat: short names for dates, periods and the evaluation date."""

from __future__ import annotations

from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

JAN, FEB, MAR, APR, MAY, JUN, JUL, AUG, SEP, OCT, NOV, DEC = Month


def date(day: int, month: Month, year: int) -> Date:
    return Date.from_ymd(day, month, year)


def days(n: int) -> Period:
    return Period(n, TimeUnit.Days)


def weeks(n: int) -> Period:
    return Period(n, TimeUnit.Weeks)


def months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def evaluation_date() -> Date:
    return ObservableSettings().evaluation_date_or_today()


def set_evaluation_date(d: Date) -> None:
    ObservableSettings().evaluation_date = d


def boost_close(a: float, b: float, tolerance: float) -> bool:
    """``BOOST_TEST(a == b, tolerance(...))``: the difference is small relative to both."""
    return abs(a - b) <= tolerance * min(abs(a), abs(b))
