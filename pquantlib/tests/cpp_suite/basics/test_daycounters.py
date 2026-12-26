"""Day counters.

# C++ parity: test-suite/daycounters.cpp (v1.44.1). ``testYearFraction2DateBulk`` and ``testYearFraction2DateRounding``
are in tests/daycounters/test_year_fraction_to_date.py.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from pquantlib.daycounters import thirty_360
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_364 import Actual364
from pquantlib.daycounters.actual_365_25 import Actual36525
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_365_fixed import Convention as Actual365Convention
from pquantlib.daycounters.actual_366 import Actual366
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as _ActAct
from pquantlib.daycounters.business_252 import Business252
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.one_day_counter import OneDayCounter
from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.daycounters.thirty_365 import Thirty365
from pquantlib.exceptions import LibraryException
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.brazil import Brazil
from pquantlib.time.calendars.canada import Canada
from pquantlib.time.calendars.china import China
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

from ._tools import (
    APR,
    AUG,
    DEC,
    FEB,
    JAN,
    JUL,
    JUN,
    MAR,
    MAY,
    NOV,
    OCT,
    SEP,
    date,
    months,
    set_evaluation_date,
    years,
)

_Unadjusted = BusinessDayConvention.Unadjusted


def _isma_year_fraction_with_reference_dates(
    day_counter: DayCounter, start: Date, end: Date, ref_start: Date, ref_end: Date
) -> float:
    reference_day_count = float(day_counter.day_count(ref_start, ref_end))
    # How many coupon periods there are in a year. This is good enough for annual and semiannual payments.
    coupons_per_year = math.floor(365.0 / reference_day_count + 0.5)
    return float(day_counter.day_count(start, end)) / (reference_day_count * coupons_per_year)


def _actual_actual_daycount_computation(schedule: Schedule, start: Date, end: Date) -> float:
    day_counter = ActualActual(_ActAct.ISMA, schedule)
    year_fraction = 0.0
    for i in range(1, schedule.size() - 1):
        reference_start = schedule.date(i)
        reference_end = schedule.date(i + 1)
        if start < reference_end and end > reference_start:
            year_fraction += _isma_year_fraction_with_reference_dates(
                day_counter,
                max(start, reference_start),
                min(end, reference_end),
                reference_start,
                reference_end,
            )
    return year_fraction


# convention, start, end, start and end of the reference period, expected year fraction
_ACTUAL_ACTUAL_ROWS = [
    # first example
    (_ActAct.ISDA, date(1, NOV, 2003), date(1, MAY, 2004), Date(), Date(), 0.497724380567),
    (_ActAct.ISMA, date(1, NOV, 2003), date(1, MAY, 2004), date(1, NOV, 2003), date(1, MAY, 2004), 0.500000000000),
    (_ActAct.AFB, date(1, NOV, 2003), date(1, MAY, 2004), Date(), Date(), 0.497267759563),
    # short first calculation period (first period)
    (_ActAct.ISDA, date(1, FEB, 1999), date(1, JUL, 1999), Date(), Date(), 0.410958904110),
    (_ActAct.ISMA, date(1, FEB, 1999), date(1, JUL, 1999), date(1, JUL, 1998), date(1, JUL, 1999), 0.410958904110),
    (_ActAct.AFB, date(1, FEB, 1999), date(1, JUL, 1999), Date(), Date(), 0.410958904110),
    # short first calculation period (second period)
    (_ActAct.ISDA, date(1, JUL, 1999), date(1, JUL, 2000), Date(), Date(), 1.001377348600),
    (_ActAct.ISMA, date(1, JUL, 1999), date(1, JUL, 2000), date(1, JUL, 1999), date(1, JUL, 2000), 1.000000000000),
    (_ActAct.AFB, date(1, JUL, 1999), date(1, JUL, 2000), Date(), Date(), 1.000000000000),
    # long first calculation period (first period)
    (_ActAct.ISDA, date(15, AUG, 2002), date(15, JUL, 2003), Date(), Date(), 0.915068493151),
    (_ActAct.ISMA, date(15, AUG, 2002), date(15, JUL, 2003), date(15, JAN, 2003), date(15, JUL, 2003), 0.915760869565),
    (_ActAct.AFB, date(15, AUG, 2002), date(15, JUL, 2003), Date(), Date(), 0.915068493151),
    # long first calculation period (second period)
    # the ISDA case is in disagreement with mktc1198.pdf
    (_ActAct.ISDA, date(15, JUL, 2003), date(15, JAN, 2004), Date(), Date(), 0.504004790778),
    (_ActAct.ISMA, date(15, JUL, 2003), date(15, JAN, 2004), date(15, JUL, 2003), date(15, JAN, 2004), 0.500000000000),
    (_ActAct.AFB, date(15, JUL, 2003), date(15, JAN, 2004), Date(), Date(), 0.504109589041),
    # short final calculation period (penultimate period)
    (_ActAct.ISDA, date(30, JUL, 1999), date(30, JAN, 2000), Date(), Date(), 0.503892506924),
    (_ActAct.ISMA, date(30, JUL, 1999), date(30, JAN, 2000), date(30, JUL, 1999), date(30, JAN, 2000), 0.500000000000),
    (_ActAct.AFB, date(30, JUL, 1999), date(30, JAN, 2000), Date(), Date(), 0.504109589041),
    # short final calculation period (final period)
    (_ActAct.ISDA, date(30, JAN, 2000), date(30, JUN, 2000), Date(), Date(), 0.415300546448),
    (_ActAct.ISMA, date(30, JAN, 2000), date(30, JUN, 2000), date(30, JAN, 2000), date(30, JUL, 2000), 0.417582417582),
    (_ActAct.AFB, date(30, JAN, 2000), date(30, JUN, 2000), Date(), Date(), 0.41530054644),
]


def test_actual_actual() -> None:
    wrong: list[str] = []
    for convention, d1, d2, ref1, ref2, expected in _ACTUAL_ACTUAL_ROWS:
        calculated = ActualActual(convention).year_fraction(d1, d2, ref1, ref2)
        if abs(calculated - expected) > 1.0e-10:
            wrong.append(f"{convention.name}, {d1} to {d2}, {ref1} to {ref2}: {calculated}, expected {expected}")
    assert not wrong, "\n".join(wrong)


def test_actual_actual_isma() -> None:
    """An odd last period."""

    def year_fraction(
        frequency: Frequency,
        accrual_date: Date,
        maturity: Date,
        first_coupon: Date,
        penultimate_coupon: Date,
        end_of_month: bool,
    ) -> float:
        schedule = (
            MakeSchedule()
            .from_date(accrual_date)
            .to(maturity)
            .with_frequency(frequency)
            .with_first_date(first_coupon)
            .with_next_to_last_date(penultimate_coupon)
            .with_end_of_month(end_of_month)
            .build()
        )
        return ActualActual(_ActAct.ISMA, schedule).year_fraction(penultimate_coupon, maturity)

    calculated = year_fraction(
        Frequency.Semiannual,
        date(30, JAN, 1999),
        date(30, JUN, 2000),
        date(30, JUL, 1999),
        date(30, JAN, 2000),
        False,
    )
    assert abs(calculated - 152.0 / (182.0 * 2)) <= 1.0e-10

    for end_of_month, expected in (
        (True, 91.0 / (91.0 * 4) + 61.0 / (92.0 * 4)),
        (False, 91.0 / (91.0 * 4) + 61.0 / (90.0 * 4)),
    ):
        calculated = year_fraction(
            Frequency.Quarterly,
            date(31, MAY, 1999),
            date(30, APR, 2000),
            date(31, AUG, 1999),
            date(30, NOV, 1999),
            end_of_month,
        )
        assert abs(calculated - expected) <= 1.0e-10, f"end of month: {end_of_month}"


def _schedule_from_january_2017(frequency: Frequency, end_of_month: bool) -> Schedule:
    return (
        MakeSchedule()
        .from_date(date(10, JAN, 2017))
        .with_first_date(date(31, AUG, 2017))
        .to(date(28, FEB, 2026))
        .with_frequency(frequency)
        .with_calendar(UnitedStates(UnitedStates.Market.GovernmentBond))
        .with_convention(_Unadjusted)
        .backwards()
        .with_end_of_month(end_of_month)
        .build()
    )


def test_actual_actual_with_semiannual_schedule() -> None:
    """The reference periods come from the schedule."""
    calendar = UnitedStates(UnitedStates.Market.GovernmentBond)
    from_date = date(10, JAN, 2017)
    first_coupon = date(31, AUG, 2017)
    quasi_coupon = date(28, FEB, 2017)
    quasi_coupon2 = date(31, AUG, 2016)

    schedule = _schedule_from_january_2017(Frequency.Semiannual, True)
    day_counter = ActualActual(_ActAct.ISMA, schedule)
    without_schedule = ActualActual(_ActAct.ISMA)

    start = schedule.date(1)
    end = schedule.date(2)

    assert day_counter.year_fraction(start, start) == 0.0
    assert without_schedule.year_fraction(start, start) == 0.0
    assert without_schedule.year_fraction(start, start, start, start) == 0.0
    assert day_counter.year_fraction(start, end) == 0.5
    assert without_schedule.year_fraction(start, end, start, end) == 0.5

    wrong: list[str] = []
    test_date = schedule.date(1)
    while test_date < end:
        difference = day_counter.year_fraction(test_date, end, start, end) - day_counter.year_fraction(test_date, end)
        if abs(difference) > 1.0e-10:
            wrong.append(f"the schedule does not give the reference period: {test_date} to {end}")
        test_date = calendar.advance(test_date, 1, TimeUnit.Days)

    # a long first coupon
    calculated = day_counter.year_fraction(from_date, first_coupon)
    expected = 0.5 + float(day_counter.day_count(from_date, quasi_coupon)) / (
        2 * day_counter.day_count(quasi_coupon2, quasi_coupon)
    )
    assert abs(calculated - expected) < 1.0e-10

    # several periods
    schedule = _schedule_from_january_2017(Frequency.Semiannual, False)
    start = schedule.date(1)
    end = schedule.date(2)
    day_counter = ActualActual(_ActAct.ISMA, schedule)
    while end < schedule.date(schedule.size() - 2):
        expected = _actual_actual_daycount_computation(schedule, start, end)
        calculated = day_counter.year_fraction(start, end)
        if abs(expected - calculated) > 1e-8:
            wrong.append(f"{start} to {end}: {calculated}, expected {expected}")
        end = calendar.advance(end, 1, TimeUnit.Days)
    assert not wrong, "\n".join(wrong)


def test_actual_actual_with_annual_schedule() -> None:
    """The reference periods come from the schedule."""
    calendar = UnitedStates(UnitedStates.Market.GovernmentBond)
    schedule = _schedule_from_january_2017(Frequency.Annual, False)
    start = schedule.date(1)
    end = schedule.date(2)
    day_counter = ActualActual(_ActAct.ISMA, schedule)

    wrong: list[str] = []
    test_date = schedule.date(1)
    while test_date < end:
        expected = _isma_year_fraction_with_reference_dates(day_counter, test_date, end, start, end)
        calculated = day_counter.year_fraction(test_date, end)
        if abs(expected - calculated) > 1.0e-10:
            wrong.append(f"{test_date} to {end}, reference {start} to {end}: {calculated}, expected {expected}")
        test_date = calendar.advance(test_date, 1, TimeUnit.Days)
    assert not wrong, "\n".join(wrong)


def test_actual_actual_with_schedule() -> None:
    # a long first coupon
    schedule = (
        MakeSchedule()
        .from_date(date(17, JAN, 2017))
        .with_first_date(date(31, AUG, 2017))
        .to(date(28, FEB, 2026))
        .with_frequency(Frequency.Semiannual)
        .with_calendar(Canada())
        .with_convention(_Unadjusted)
        .backwards()
        .with_end_of_month()
        .build()
    )
    issue_date = schedule.date(0)
    assert issue_date == date(17, JAN, 2017)
    first_coupon = schedule.date(1)
    assert first_coupon == date(31, AUG, 2017)

    def one_tenor_before(d: Date) -> Date:
        return schedule.calendar.advance_period(
            d, -schedule.tenor, schedule.business_day_convention, schedule.end_of_month
        )

    quasi_coupon2 = one_tenor_before(first_coupon)
    quasi_coupon1 = one_tenor_before(quasi_coupon2)
    assert quasi_coupon2 == date(28, FEB, 2017)
    assert quasi_coupon1 == date(31, AUG, 2016)

    day_counter = ActualActual(_ActAct.ISMA, schedule)

    # the full coupon
    with_reference = day_counter.year_fraction(issue_date, first_coupon, quasi_coupon2, first_coupon)
    no_reference = day_counter.year_fraction(issue_date, first_coupon)
    total = (
        _isma_year_fraction_with_reference_dates(
            day_counter, issue_date, quasi_coupon2, quasi_coupon1, quasi_coupon2
        )
        + 0.5
    )
    expected = 0.6160220994
    assert abs(total - expected) <= 1.0e-10
    assert abs(with_reference - expected) <= 1.0e-10
    assert abs(no_reference - with_reference) <= 1.0e-10

    # a settlement date in the first quasi-period
    settlement = date(29, JAN, 2017)
    with_reference = _isma_year_fraction_with_reference_dates(
        day_counter, issue_date, settlement, quasi_coupon1, quasi_coupon2
    )
    no_reference = day_counter.year_fraction(issue_date, settlement)
    expected_first_period = 0.03314917127071823  # 12.0/362
    assert abs(with_reference - expected_first_period) <= 1.0e-10
    assert abs(no_reference - with_reference) <= 1.0e-10
    t2 = day_counter.year_fraction(settlement, first_coupon)
    assert abs(expected_first_period + t2 - expected) <= 1.0e-10

    # a settlement date in the second quasi-period
    settlement = date(29, JUL, 2017)
    no_reference = day_counter.year_fraction(issue_date, settlement)
    with_reference = _isma_year_fraction_with_reference_dates(
        day_counter, issue_date, quasi_coupon2, quasi_coupon1, quasi_coupon2
    ) + _isma_year_fraction_with_reference_dates(
        day_counter, quasi_coupon2, settlement, quasi_coupon2, first_coupon
    )
    assert abs(no_reference - with_reference) <= 1.0e-10
    t2 = day_counter.year_fraction(settlement, first_coupon)
    assert abs(total - (no_reference + t2)) <= 1.0e-10


def _check_tenors(day_counter: DayCounter, first: Date, last: Date, expected: Sequence[float]) -> None:
    """Three months, six months and a year after each day from ``first`` to ``last``."""
    wrong: list[str] = []
    start = first
    while start <= last:
        for period, t in zip((months(3), months(6), years(1)), expected, strict=True):
            end = start + period
            calculated = day_counter.year_fraction(start, end)
            if abs(calculated - t) > 1.0e-12:
                wrong.append(f"{start} to {end}: {calculated}, expected {t}")
        start = start + 1
    assert not wrong, "\n".join(wrong)


def test_simple() -> None:
    # four years should be enough
    _check_tenors(SimpleDayCounter(), date(1, JAN, 2002), date(31, DEC, 2005), [0.25, 0.5, 1.0])


def test_one() -> None:
    # one year should be enough
    _check_tenors(OneDayCounter(), date(1, JAN, 2004), date(31, DEC, 2004), [1.0, 1.0, 1.0])


# the dates of the cases for Business/252, Actual/366 and Actual/365.25
_DATES = [
    date(1, FEB, 2002),
    date(4, FEB, 2002),
    date(16, MAY, 2003),
    date(17, DEC, 2003),
    date(17, DEC, 2004),
    date(19, DEC, 2005),
    date(2, JAN, 2006),
    date(13, MAR, 2006),
    date(15, MAY, 2006),
    date(17, MAR, 2006),
    date(15, MAY, 2006),
    date(26, JUL, 2006),
    date(28, JUN, 2007),
    date(16, SEP, 2009),
    date(26, JUL, 2016),
]


def _check_consecutive(day_counter: DayCounter, expected: Sequence[float]) -> None:
    """The year fractions between each of the dates and the next one."""
    assert len(expected) == len(_DATES) - 1
    wrong: list[str] = []
    for d1, d2, t in zip(_DATES, _DATES[1:], expected, strict=False):
        calculated = day_counter.year_fraction(d1, d2)
        if abs(calculated - t) > 1.0e-12:
            wrong.append(f"{day_counter.name()}, {d1} to {d2}: {calculated}, expected {t}")
    assert not wrong, "\n".join(wrong)


def test_business252() -> None:
    expected = [
        0.0039682539683,
        1.2738095238095,
        0.6031746031746,
        0.9960317460317,
        1.0000000000000,
        0.0396825396825,
        0.1904761904762,
        0.1666666666667,
        -0.1507936507937,
        0.1507936507937,
        0.2023809523810,
        0.912698412698,
        2.214285714286,
        6.84126984127
    ]
    _check_consecutive(Business252(Brazil()), expected)
    _check_consecutive(Business252(), expected)


def test_thirty365() -> None:
    day_counter = Thirty365()
    for d1, d2, expected in (
        (date(17, JUN, 2011), date(30, DEC, 2012), 553),
        # from the end of a month to the end of another
        (date(31, MAR, 2025), date(30, APR, 2025), 30),
        # to the end of a month six months later
        (date(30, SEP, 2024), date(31, MAR, 2025), 180),
        # nothing accrues after the 30th
        (date(30, MAR, 2025), date(31, MAR, 2025), 0),
    ):
        assert day_counter.day_count(d1, d2) == expected, f"{d1} to {d2}"
        assert abs(day_counter.year_fraction(d1, d2) - expected / 365.0) <= 1.0e-12, f"{d1} to {d2}"


def _check_day_counts(day_counter: DayCounter, rows: Sequence[tuple[Date, Date, int]]) -> None:
    wrong = [
        f"{day_counter.name()}, {start} to {end}: {calculated}, expected {expected}"
        for start, end, expected in rows
        if (calculated := day_counter.day_count(start, end)) != expected
    ]
    assert not wrong, "\n".join(wrong)


# The examples are from https://www.isda.org/2008/12/22/30-360-day-count-conventions/.


def test_thirty360_bond_basis() -> None:
    rows = [
    # Example 1: End dates do not involve the last day of February
    (date(20, AUG, 2006), date(20, FEB, 2007), 180),
    (date(20, FEB, 2007), date(20, AUG, 2007), 180),
    (date(20, AUG, 2007), date(20, FEB, 2008), 180),
    (date(20, FEB, 2008), date(20, AUG, 2008), 180),
    (date(20, AUG, 2008), date(20, FEB, 2009), 180),
    (date(20, FEB, 2009), date(20, AUG, 2009), 180),
    # Example 2: End dates include some end-February dates
    (date(31, AUG, 2006), date(28, FEB, 2007), 178),
    (date(28, FEB, 2007), date(31, AUG, 2007), 183),
    (date(31, AUG, 2007), date(29, FEB, 2008), 179),
    (date(29, FEB, 2008), date(31, AUG, 2008), 182),
    (date(31, AUG, 2008), date(28, FEB, 2009), 178),
    (date(28, FEB, 2009), date(31, AUG, 2009), 183),
    # Example 3: Miscellaneous calculations
    (date(31, JAN, 2006), date(28, FEB, 2006), 28),
    (date(30, JAN, 2006), date(28, FEB, 2006), 28),
    (date(28, FEB, 2006), date(3, MAR, 2006), 5),
    (date(14, FEB, 2006), date(28, FEB, 2006), 14),
    (date(30, SEP, 2006), date(31, OCT, 2006), 30),
    (date(31, OCT, 2006), date(28, NOV, 2006), 28),
    (date(31, AUG, 2007), date(28, FEB, 2008), 178),
    (date(28, FEB, 2008), date(28, AUG, 2008), 180),
    (date(28, FEB, 2008), date(30, AUG, 2008), 182),
    (date(28, FEB, 2008), date(31, AUG, 2008), 183),
    (date(26, FEB, 2007), date(28, FEB, 2008), 362),
    (date(26, FEB, 2007), date(29, FEB, 2008), 363),
    (date(29, FEB, 2008), date(28, FEB, 2009), 359),
    (date(28, FEB, 2008), date(30, MAR, 2008), 32),
    (date(28, FEB, 2008), date(31, MAR, 2008), 33),
    ]
    _check_day_counts(Thirty360(thirty_360.Convention.BondBasis), rows)


def test_thirty360_eurobond_basis() -> None:
    rows = [
    # Example 1: End dates do not involve the last day of February
    (date(20, AUG, 2006), date(20, FEB, 2007), 180),
    (date(20, FEB, 2007), date(20, AUG, 2007), 180),
    (date(20, AUG, 2007), date(20, FEB, 2008), 180),
    (date(20, FEB, 2008), date(20, AUG, 2008), 180),
    (date(20, AUG, 2008), date(20, FEB, 2009), 180),
    (date(20, FEB, 2009), date(20, AUG, 2009), 180),
    # Example 2: End dates include some end-February dates
    (date(28, FEB, 2006), date(31, AUG, 2006), 182),
    (date(31, AUG, 2006), date(28, FEB, 2007), 178),
    (date(28, FEB, 2007), date(31, AUG, 2007), 182),
    (date(31, AUG, 2007), date(29, FEB, 2008), 179),
    (date(29, FEB, 2008), date(31, AUG, 2008), 181),
    (date(31, AUG, 2008), date(28, FEB, 2009), 178),
    (date(28, FEB, 2009), date(31, AUG, 2009), 182),
    (date(31, AUG, 2009), date(28, FEB, 2010), 178),
    (date(28, FEB, 2010), date(31, AUG, 2010), 182),
    (date(31, AUG, 2010), date(28, FEB, 2011), 178),
    (date(28, FEB, 2011), date(31, AUG, 2011), 182),
    (date(31, AUG, 2011), date(29, FEB, 2012), 179),
    # Example 3: Miscellaneous calculations
    (date(31, JAN, 2006), date(28, FEB, 2006), 28),
    (date(30, JAN, 2006), date(28, FEB, 2006), 28),
    (date(28, FEB, 2006), date(3, MAR, 2006), 5),
    (date(14, FEB, 2006), date(28, FEB, 2006), 14),
    (date(30, SEP, 2006), date(31, OCT, 2006), 30),
    (date(31, OCT, 2006), date(28, NOV, 2006), 28),
    (date(31, AUG, 2007), date(28, FEB, 2008), 178),
    (date(28, FEB, 2008), date(28, AUG, 2008), 180),
    (date(28, FEB, 2008), date(30, AUG, 2008), 182),
    (date(28, FEB, 2008), date(31, AUG, 2008), 182),
    (date(26, FEB, 2007), date(28, FEB, 2008), 362),
    (date(26, FEB, 2007), date(29, FEB, 2008), 363),
    (date(29, FEB, 2008), date(28, FEB, 2009), 359),
    (date(28, FEB, 2008), date(30, MAR, 2008), 32),
    (date(28, FEB, 2008), date(31, MAR, 2008), 32),
    ]
    _check_day_counts(Thirty360(thirty_360.Convention.EurobondBasis), rows)


def test_thirty360_usa() -> None:
    """See https://en.wikipedia.org/wiki/Day_count_convention#30/360_US."""
    rows = [
    # Example 1: End dates do not involve the last day of February
    (date(20, AUG, 2006), date(20, FEB, 2007), 180),
    (date(20, FEB, 2007), date(20, AUG, 2007), 180),
    (date(20, AUG, 2007), date(20, FEB, 2008), 180),
    (date(20, FEB, 2008), date(20, AUG, 2008), 180),
    (date(20, AUG, 2008), date(20, FEB, 2009), 180),
    (date(20, FEB, 2009), date(20, AUG, 2009), 180),
    # Example 2: End dates include some end-February dates
    (date(31, AUG, 2006), date(28, FEB, 2007), 178),
    (date(28, FEB, 2007), date(31, AUG, 2007), 180),
    (date(31, AUG, 2007), date(29, FEB, 2008), 179),
    (date(29, FEB, 2008), date(31, AUG, 2008), 180),
    (date(31, AUG, 2008), date(28, FEB, 2009), 178),
    (date(28, FEB, 2009), date(31, AUG, 2009), 180),
    # Example 3: Miscellaneous calculations
    (date(31, JAN, 2006), date(28, FEB, 2006), 28),
    (date(30, JAN, 2006), date(28, FEB, 2006), 28),
    (date(28, FEB, 2006), date(3, MAR, 2006), 3),
    (date(14, FEB, 2006), date(28, FEB, 2006), 14),
    (date(30, SEP, 2006), date(31, OCT, 2006), 30),
    (date(31, OCT, 2006), date(28, NOV, 2006), 28),
    (date(31, AUG, 2007), date(28, FEB, 2008), 178),
    (date(28, FEB, 2008), date(28, AUG, 2008), 180),
    (date(28, FEB, 2008), date(30, AUG, 2008), 182),
    (date(28, FEB, 2008), date(31, AUG, 2008), 183),
    (date(26, FEB, 2007), date(28, FEB, 2008), 362),
    (date(26, FEB, 2007), date(29, FEB, 2008), 363),
    (date(29, FEB, 2008), date(28, FEB, 2009), 360),
    (date(28, FEB, 2008), date(30, MAR, 2008), 32),
    (date(28, FEB, 2008), date(31, MAR, 2008), 33),
    ]
    _check_day_counts(Thirty360(thirty_360.Convention.USA), rows)


def test_thirty360_isda() -> None:
    rows = [
    # Example 1: End dates do not involve the last day of February
    (date(20, AUG, 2006), date(20, FEB, 2007), 180),
    (date(20, FEB, 2007), date(20, AUG, 2007), 180),
    (date(20, AUG, 2007), date(20, FEB, 2008), 180),
    (date(20, FEB, 2008), date(20, AUG, 2008), 180),
    (date(20, AUG, 2008), date(20, FEB, 2009), 180),
    (date(20, FEB, 2009), date(20, AUG, 2009), 180),
    ]
    _check_day_counts(Thirty360(thirty_360.Convention.ISDA, date(20, AUG, 2009)), rows)

    rows = [
    # Example 2: End dates include some end-February dates
    (date(28, FEB, 2006), date(31, AUG, 2006), 180),
    (date(31, AUG, 2006), date(28, FEB, 2007), 180),
    (date(28, FEB, 2007), date(31, AUG, 2007), 180),
    (date(31, AUG, 2007), date(29, FEB, 2008), 180),
    (date(29, FEB, 2008), date(31, AUG, 2008), 180),
    (date(31, AUG, 2008), date(28, FEB, 2009), 180),
    (date(28, FEB, 2009), date(31, AUG, 2009), 180),
    (date(31, AUG, 2009), date(28, FEB, 2010), 180),
    (date(28, FEB, 2010), date(31, AUG, 2010), 180),
    (date(31, AUG, 2010), date(28, FEB, 2011), 180),
    (date(28, FEB, 2011), date(31, AUG, 2011), 180),
    (date(31, AUG, 2011), date(29, FEB, 2012), 179),
    ]
    _check_day_counts(Thirty360(thirty_360.Convention.ISDA, date(29, FEB, 2012)), rows)

    rows = [
    # Example 3: Miscellaneous calculations
    (date(31, JAN, 2006), date(28, FEB, 2006), 30),
    (date(30, JAN, 2006), date(28, FEB, 2006), 30),
    (date(28, FEB, 2006), date(3, MAR, 2006), 3),
    (date(14, FEB, 2006), date(28, FEB, 2006), 16),
    (date(30, SEP, 2006), date(31, OCT, 2006), 30),
    (date(31, OCT, 2006), date(28, NOV, 2006), 28),
    (date(31, AUG, 2007), date(28, FEB, 2008), 178),
    (date(28, FEB, 2008), date(28, AUG, 2008), 180),
    (date(28, FEB, 2008), date(30, AUG, 2008), 182),
    (date(28, FEB, 2008), date(31, AUG, 2008), 182),
    (date(28, FEB, 2007), date(28, FEB, 2008), 358),
    (date(28, FEB, 2007), date(29, FEB, 2008), 359),
    (date(29, FEB, 2008), date(28, FEB, 2009), 360),
    (date(29, FEB, 2008), date(30, MAR, 2008), 30),
    (date(29, FEB, 2008), date(31, MAR, 2008), 30),
    ]
    _check_day_counts(Thirty360(thirty_360.Convention.ISDA, date(29, FEB, 2008)), rows)


def test_actual365_canadian() -> None:
    """The Canadian convention needs a reference period between a month and a year."""
    day_counter = Actual365Fixed(Actual365Convention.Canadian)

    # no reference period
    with pytest.raises(LibraryException):
        day_counter.year_fraction(date(10, SEP, 2018), date(10, SEP, 2019))

    # a reference period shorter than a month
    with pytest.raises(LibraryException):
        day_counter.year_fraction(
            date(10, SEP, 2018), date(12, SEP, 2018), date(10, SEP, 2018), date(15, SEP, 2018)
        )

    # a reference period longer than a year
    with pytest.raises(LibraryException):
        day_counter.year_fraction(date(8, JAN, 2025), date(8, JAN, 2027), date(8, JAN, 2025), date(8, JAN, 2027))


def test_actual_actual_out_of_schedule_range() -> None:
    today = date(10, NOV, 2020)
    set_evaluation_date(today)
    schedule = Schedule.from_rule(
        date(21, MAY, 2019),
        date(21, MAY, 2029),
        years(1),
        China(China.Market.IB),
        _Unadjusted,
        _Unadjusted,
        DateGeneration.Backward,
        False,
    )
    day_counter = ActualActual(_ActAct.Bond, schedule)
    with pytest.raises(LibraryException, match="Dates out of range of schedule"):
        day_counter.year_fraction(today, today + years(9))


def test_act366() -> None:
    expected = [
        0.00819672131147541,
        1.27322404371585,
        0.587431693989071,
        1.0000000000000,
        1.00273224043716,
        0.0382513661202186,
        0.191256830601093,
        0.172131147540984,
        -0.16120218579235,
        0.16120218579235,
        0.19672131147541,
        0.920765027322404,
        2.21584699453552,
        6.84426229508197
    ]
    _check_consecutive(Actual366(), expected)


def test_act36525() -> None:
    expected = [
        0.0082135523613963,
        1.27583846680356,
        0.588637919233402,
        1.00205338809035,
        1.00479123887748,
        0.0383299110198494,
        0.191649555099247,
        0.172484599589322,
        -0.161533196440794,
        0.161533196440794,
        0.197125256673511,
        0.922655715263518,
        2.22039698836413,
        6.85831622176591
    ]
    _check_consecutive(Actual36525(), expected)


def test_actual_consistency() -> None:
    today = date(12, JAN, 2022)
    dates = [
    date(1, FEB, 2023),
    date(4, FEB, 2023),
    date(16, MAY, 2024),
    date(17, DEC, 2024),date(17, DEC, 2025),
    date(19, DEC, 2026),
    date(2, JAN, 2027),
    date(13, MAR, 2028),
    date(15, MAY, 2028),
    date(26, JUL, 2036),
    ]
    assert len(dates) == 10

    wrong: list[str] = []
    for d in dates:
        t365 = Actual365Fixed().year_fraction(today, d)
        t366 = Actual366().year_fraction(today, d)
        t364 = Actual364().year_fraction(today, d)
        t360 = Actual360().year_fraction(today, d)
        t360_including = Actual360(True).year_fraction(today, d)
        t36525 = Actual36525().year_fraction(today, d)
        for name, difference in (
            ("366", t365 * 365 / 366.0 - t366),
            ("364", t365 * 365 / 364.0 - t364),
            ("360", t365 * 365 / 360.0 - t360),
            ("365.25", t365 * 365 / 365.25 - t36525),
            ("360, last day included", t365 * 365 / 360.0 - (t360_including * 360 - 1) / 360),
        ):
            if abs(difference) > 1e-14:
                wrong.append(f"{d}, Actual/{name}: {difference}")
    assert not wrong, "\n".join(wrong)
