"""What the cases of this area repeat: short names for dates and periods, and a list of what went wrong."""

from __future__ import annotations

from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

JAN, FEB, MAR, APR, MAY, JUN, JUL, AUG, SEP, OCT, NOV, DEC = Month


def date(day: int, month: int, year: int) -> Date:
    return Date.from_ymd(day, Month(month), year)


def days(n: int) -> Period:
    return Period(n, TimeUnit.Days)


def months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def evaluation_date() -> Date:
    """The date of the settings; also for the cases where C++ takes ``Date::todaysDate()``."""
    return ObservableSettings().evaluation_date_or_today()


def set_evaluation_date(d: Date) -> None:
    ObservableSettings().evaluation_date = d


class Checks:
    """Collects what is wrong, so that one run shows all of it."""

    def __init__(self) -> None:
        self._failures: list[str] = []
        self._count = 0

    def that(self, condition: bool, *context: object) -> None:
        self._count += 1
        if not condition:
            self._failures.append(" ".join(map(str, context)))

    def equal(self, calculated: object, expected: object, *context: object) -> None:
        self.that(calculated == expected, *context, f"is {calculated}, expected {expected}")

    def error(self, error: float, tolerance: float, *context: object) -> None:
        self.that(error <= tolerance, *context, f"error {error}, tolerance {tolerance}")

    def close(self, calculated: float, expected: float, tolerance: float, *context: object) -> None:
        self.error(abs(calculated - expected), tolerance, *context, f"is {calculated}, expected {expected},")

    def close_percent(self, calculated: float, expected: float, percent: float, *context: object) -> None:
        """``BOOST_CHECK_CLOSE``: the difference is within ``percent`` of both numbers."""
        tolerance = 0.01 * percent * min(abs(calculated), abs(expected))
        self.close(calculated, expected, tolerance, *context)

    def done(self) -> None:
        assert self._count > 0, "nothing was checked"
        assert not self._failures, f"{len(self._failures)} failures\n" + "\n".join(self._failures)
