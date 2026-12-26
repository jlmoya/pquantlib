"""Periods: their algebra, their conversion and their frequency.

# C++ parity: test-suite/period.cpp (v1.44.1). ``testNegativePeriodComparison`` is in tests/time/test_period_v143.py.
"""

from __future__ import annotations

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.period import months as in_months
from pquantlib.time.period import weeks as in_weeks
from pquantlib.time.period import years as in_years
from pquantlib.time.time_unit import TimeUnit

from ._tools import boost_close, days, months, weeks, years


def test_years_months_algebra() -> None:
    one_year, six_months, three_months = years(1), months(6), months(3)

    assert one_year // 4 == three_months
    assert one_year // 2 == six_months

    total = three_months
    total += six_months
    assert total == months(9)
    total += one_year
    assert total == months(21)

    twelve_months = months(12)
    assert twelve_months.length == 12
    assert twelve_months.units == TimeUnit.Months

    normalized = twelve_months.normalized()
    assert normalized.length == 1
    assert normalized.units == TimeUnit.Years


def test_weeks_days_algebra() -> None:
    two_weeks, one_week = weeks(2), weeks(1)
    three_days, one_day, zero_days = days(3), days(1), days(0)

    assert two_weeks // 2 == one_week
    assert one_week // 7 == one_day

    total = three_days
    total += one_day
    assert total == days(4)
    total += one_week
    assert total == days(11)

    assert one_week + zero_days == one_week
    assert one_week + 3 * one_day == days(10)
    assert one_week + 7 * one_day == two_weeks

    seven_days = days(7)
    assert seven_days.length == 7
    assert seven_days.units == TimeUnit.Days


def test_operators() -> None:
    p = days(3)
    p *= 2
    assert p == days(6)
    p -= days(2)
    assert p == days(4)


def test_convert_to_years() -> None:
    assert in_years(years(0)) == 0
    assert in_years(years(1)) == 1
    assert in_years(years(5)) == 5

    assert boost_close(in_years(months(1)), 1.0 / 12.0, 1e-15)
    assert boost_close(in_years(months(8)), 8.0 / 12.0, 1e-15)
    assert in_years(months(12)) == 1
    assert boost_close(in_years(months(18)), 1.5, 1e-15)


def test_convert_to_months() -> None:
    assert in_months(months(0)) == 0
    assert in_months(months(1)) == 1
    assert in_months(months(5)) == 5

    assert in_months(years(1)) == 12
    assert in_months(years(3)) == 36


def test_convert_to_weeks() -> None:
    assert in_weeks(weeks(0)) == 0
    assert in_weeks(weeks(1)) == 1
    assert in_weeks(weeks(5)) == 5

    assert boost_close(in_weeks(days(1)), 1.0 / 7.0, 1e-15)
    assert boost_close(in_weeks(days(3)), 3.0 / 7.0, 1e-15)
    assert boost_close(in_weeks(days(11)), 11.0 / 7.0, 1e-15)


def _equal(p1: Period, p2: Period) -> bool | None:
    """Whether two periods are equal; ``None`` if that cannot be decided."""
    try:
        return p1 == p2
    except LibraryException:
        return None


def test_normalization() -> None:
    values = [
        *(days(0), weeks(0), months(0), years(0)),
        *(days(n) for n in (3, 7, 14, 30, 60, 365)),
        *(weeks(n) for n in (1, 2, 4, 8, 52)),
        *(months(n) for n in (1, 2, 6, 12, 18, 24)),
        *(years(n) for n in (1, 2)),
    ]
    assert len(values) == 23

    wrong: list[str] = []
    for p1 in values:
        n1 = p1.normalized()
        if n1 != p1:
            wrong.append(f"normalizing {p1} yields {n1}, which compares different")
        for p2 in values:
            n2 = p2.normalized()
            same = n1.units == n2.units and n1.length == n2.length
            # Periods that compare equal must normalize to exactly the same period ...
            if _equal(p1, p2) and not same:
                wrong.append(f"{p1} and {p2} compare equal, but normalize to {n1} and {n2}")
            # ... and the other way round.
            if same and p1 != p2:
                wrong.append(f"{p1} and {p2} compare different, but normalize to {n1} and {n2}")
    assert not wrong, "\n".join(wrong)


def test_frequency_computation() -> None:
    # from a frequency to a period and back
    for f in (
        Frequency.NoFrequency,
        Frequency.Once,
        Frequency.Annual,
        Frequency.Semiannual,
        Frequency.EveryFourthMonth,
        Frequency.Quarterly,
        Frequency.Bimonthly,
        Frequency.Monthly,
        Frequency.EveryFourthWeek,
        Frequency.Biweekly,
        Frequency.Weekly,
        Frequency.Daily,
    ):
        assert Period.from_frequency(f).frequency() == f
    with pytest.raises(LibraryException):
        Period.from_frequency(Frequency.OtherFrequency)

    assert years(1).frequency() == Frequency.Annual
    assert months(6).frequency() == Frequency.Semiannual
    assert months(4).frequency() == Frequency.EveryFourthMonth
    assert months(3).frequency() == Frequency.Quarterly
    assert months(2).frequency() == Frequency.Bimonthly
    assert months(1).frequency() == Frequency.Monthly
    assert weeks(4).frequency() == Frequency.EveryFourthWeek
    assert weeks(2).frequency() == Frequency.Biweekly
    assert weeks(1).frequency() == Frequency.Weekly
    assert days(1).frequency() == Frequency.Daily
