"""Schedules: end-of-month adjustment, the rules of credit default swaps, stubs and truncation.

# C++ parity: test-suite/schedule.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib.instruments.credit_default_swap import cds_maturity
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.japan import Japan
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule

from ._tools import APR, AUG, DEC, FEB, JAN, JUL, JUN, MAR, MAY, NOV, OCT, SEP, date, months, weeks, years

_Following = BusinessDayConvention.Following
_ModifiedFollowing = BusinessDayConvention.ModifiedFollowing
_Unadjusted = BusinessDayConvention.Unadjusted


def _government_bond() -> UnitedStates:
    return UnitedStates(UnitedStates.Market.GovernmentBond)


def _check_dates(s: Schedule, expected: Sequence[Date]) -> None:
    assert [str(d) for d in s.dates] == [str(d) for d in expected]


def test_daily_schedule() -> None:
    start = date(17, JAN, 2012)
    s = (
        MakeSchedule()
        .from_date(start)
        .to(start + 7)
        .with_calendar(TARGET())
        .with_frequency(Frequency.Daily)
        .with_convention(BusinessDayConvention.Preceding)
        .build()
    )
    # Saturday 21st and Sunday 22nd are skipped; adjusting them would give Friday 20th three times.
    _check_dates(
        s,
        [
            date(17, JAN, 2012),
            date(18, JAN, 2012),
            date(19, JAN, 2012),
            date(20, JAN, 2012),
            date(23, JAN, 2012),
            date(24, JAN, 2012),
        ],
    )


def test_eom_adjustment() -> None:
    start = date(29, FEB, 2024)
    end = start + years(1)

    def schedule(convention: BusinessDayConvention) -> Schedule:
        return (
            MakeSchedule()
            .from_date(start)
            .to(end)
            .with_calendar(TARGET())
            .with_frequency(Frequency.Monthly)
            .with_convention(convention)
            .with_end_of_month()
            .build()
        )

    _check_dates(
        schedule(_Unadjusted),
        [
            date(29, FEB, 2024),
            date(31, MAR, 2024),
            date(30, APR, 2024),
            date(31, MAY, 2024),
            date(30, JUN, 2024),
            date(31, JUL, 2024),
            date(31, AUG, 2024),
            date(30, SEP, 2024),
            date(31, OCT, 2024),
            date(30, NOV, 2024),
            date(31, DEC, 2024),
            date(31, JAN, 2025),
            date(28, FEB, 2025),
        ],
    )
    _check_dates(
        schedule(_Following),
        [
            date(29, FEB, 2024),
            date(2, APR, 2024),
            date(30, APR, 2024),
            date(31, MAY, 2024),
            date(1, JUL, 2024),
            date(31, JUL, 2024),
            date(2, SEP, 2024),
            date(30, SEP, 2024),
            date(31, OCT, 2024),
            date(2, DEC, 2024),
            date(31, DEC, 2024),
            date(31, JAN, 2025),
            date(28, FEB, 2025),
        ],
    )
    _check_dates(
        schedule(BusinessDayConvention.ModifiedPreceding),
        [
            date(29, FEB, 2024),
            date(28, MAR, 2024),
            date(30, APR, 2024),
            date(31, MAY, 2024),
            date(28, JUN, 2024),
            date(31, JUL, 2024),
            date(30, AUG, 2024),
            date(30, SEP, 2024),
            date(31, OCT, 2024),
            date(29, NOV, 2024),
            date(31, DEC, 2024),
            date(31, JAN, 2025),
            date(28, FEB, 2025),
        ],
    )


def test_end_date_with_eom_adjustment() -> None:
    s = (
        MakeSchedule()
        .from_date(date(30, SEP, 2009))
        .to(date(15, JUN, 2012))
        .with_calendar(Japan())
        .with_tenor(months(6))
        .with_convention(_ModifiedFollowing)
        .with_termination_date_convention(_ModifiedFollowing)
        .forwards()
        .with_end_of_month()
        .build()
    )
    _check_dates(
        s,
        [
            date(30, SEP, 2009),
            date(31, MAR, 2010),
            date(30, SEP, 2010),
            date(31, MAR, 2011),
            date(30, SEP, 2011),
            date(30, MAR, 2012),
            date(15, JUN, 2012),
        ],
    )


def test_dates_past_end_date_with_eom_adjustment() -> None:
    s = (
        MakeSchedule()
        .from_date(date(28, MAR, 2013))
        .to(date(30, MAR, 2015))
        .with_calendar(TARGET())
        .with_tenor(years(1))
        .with_convention(_Unadjusted)
        .with_termination_date_convention(_Unadjusted)
        .forwards()
        .with_end_of_month()
        .build()
    )
    # March 31st 2015, which comes from the end-of-month adjustment of March 28th, is past the end date.
    _check_dates(s, [date(28, MAR, 2013), date(31, MAR, 2014), date(30, MAR, 2015)])
    assert not s.is_regular_at(2)


def test_dates_same_as_end_date_with_eom_adjustment() -> None:
    s = (
        MakeSchedule()
        .from_date(date(28, MAR, 2013))
        .to(date(31, MAR, 2015))
        .with_calendar(TARGET())
        .with_tenor(years(1))
        .with_convention(_Unadjusted)
        .with_termination_date_convention(_Unadjusted)
        .forwards()
        .with_end_of_month()
        .build()
    )
    # March 31st 2015, which comes from the end-of-month adjustment of March 28th, is the end date.
    _check_dates(s, [date(28, MAR, 2013), date(31, MAR, 2014), date(31, MAR, 2015)])
    assert s.is_regular_at(2)


def test_forward_dates_with_eom_adjustment() -> None:
    """The last date is not moved to the end of the month if the termination date is unadjusted."""
    s = (
        MakeSchedule()
        .from_date(date(31, AUG, 1996))
        .to(date(15, SEP, 1997))
        .with_calendar(_government_bond())
        .with_tenor(months(6))
        .with_convention(_Unadjusted)
        .with_termination_date_convention(_Unadjusted)
        .forwards()
        .with_end_of_month()
        .build()
    )
    _check_dates(s, [date(31, AUG, 1996), date(28, FEB, 1997), date(31, AUG, 1997), date(15, SEP, 1997)])


def test_backward_dates_with_eom_adjustment() -> None:
    """Going backwards, the first date is not moved to the end of the month."""
    s = (
        MakeSchedule()
        .from_date(date(22, AUG, 1996))
        .to(date(31, AUG, 1997))
        .with_calendar(_government_bond())
        .with_tenor(months(6))
        .with_convention(_Unadjusted)
        .with_termination_date_convention(_Unadjusted)
        .backwards()
        .with_end_of_month()
        .build()
    )
    _check_dates(s, [date(22, AUG, 1996), date(31, AUG, 1996), date(28, FEB, 1997), date(31, AUG, 1997)])


def test_double_first_date_with_eom_adjustment() -> None:
    """Going backwards, the end-of-month adjustment does not give the first date twice."""
    s = (
        MakeSchedule()
        .from_date(date(22, AUG, 1996))
        .to(date(31, AUG, 1997))
        .with_calendar(_government_bond())
        .with_tenor(months(6))
        .with_convention(_ModifiedFollowing)
        .with_termination_date_convention(_Following)
        .backwards()
        .with_end_of_month()
        .build()
    )
    _check_dates(s, [date(22, AUG, 1996), date(30, AUG, 1996), date(28, FEB, 1997), date(2, SEP, 1997)])


def test_first_date_with_eom_adjustment() -> None:
    s = (
        MakeSchedule()
        .from_date(date(10, AUG, 1996))
        .to(date(10, AUG, 1998))
        .with_first_date(date(28, FEB, 1997))
        .with_calendar(_government_bond())
        .with_tenor(months(6))
        .with_convention(_ModifiedFollowing)
        .with_termination_date_convention(_ModifiedFollowing)
        .forwards()
        .with_end_of_month()
        .build()
    )
    _check_dates(
        s,
        [
            date(12, AUG, 1996),
            date(28, FEB, 1997),
            date(29, AUG, 1997),
            date(27, FEB, 1998),
            date(10, AUG, 1998),
        ],
    )


def test_next_to_last_with_eom_adjustment() -> None:
    s = (
        MakeSchedule()
        .from_date(date(10, AUG, 1996))
        .to(date(10, AUG, 1998))
        .with_next_to_last_date(date(28, FEB, 1998))
        .with_calendar(_government_bond())
        .with_tenor(months(6))
        .with_convention(_ModifiedFollowing)
        .with_termination_date_convention(_ModifiedFollowing)
        .backwards()
        .with_end_of_month()
        .build()
    )
    _check_dates(
        s,
        [
            date(12, AUG, 1996),
            date(30, AUG, 1996),
            date(28, FEB, 1997),
            date(29, AUG, 1997),
            date(27, FEB, 1998),
            date(10, AUG, 1998),
        ],
    )


def test_effective_date_with_eom_adjustment() -> None:
    """The effective date and the first date are in the same month."""
    s = (
        MakeSchedule()
        .from_date(date(16, JAN, 2023))
        .to(date(16, MAR, 2023))
        .with_first_date(date(31, JAN, 2023))
        .with_calendar(NullCalendar())
        .with_tenor(months(1))
        .with_convention(_Unadjusted)
        .with_termination_date_convention(_Unadjusted)
        .forwards()
        .with_end_of_month()
        .build()
    )
    # the effective date is not moved to the end of the month
    _check_dates(s, [date(16, JAN, 2023), date(31, JAN, 2023), date(28, FEB, 2023), date(16, MAR, 2023)])


# --- credit default swaps ---


def _make_cds_schedule(start: Date, end: Date, rule: DateGeneration) -> Schedule:
    return (
        MakeSchedule()
        .from_date(start)
        .to(end)
        .with_calendar(WeekendsOnly())
        .with_tenor(months(3))
        .with_convention(_Following)
        .with_termination_date_convention(_Unadjusted)
        .with_rule(rule)
        .build()
    )


def _check_cds_conventions(rows: Sequence[tuple[Date, Period, Date, Date]], rule: DateGeneration) -> None:
    """The start and the end that a schedule gets from its trade date and tenor."""
    wrong: list[str] = []
    for trade_date, tenor, expected_start, expected_end in rows:
        maturity = cds_maturity(trade_date, tenor, rule)
        s = _make_cds_schedule(trade_date, maturity, rule)
        if (maturity, s.start_date, s.end_date) != (expected_end, expected_start, expected_end):
            wrong.append(
                f"{trade_date}, {tenor}: maturity {maturity}, start {s.start_date}, end {s.end_date}; "
                f"expected {expected_start} to {expected_end}"
            )
    assert not wrong, "\n".join(wrong)


def test_cds2015_convention() -> None:
    rule = DateGeneration.CDS2015
    tenor = years(5)

    # From 20 September 2016 to 19 March 2017 the end date of a five-year contract is 20 December 2021.
    trade_date = date(12, DEC, 2016)
    maturity = cds_maturity(trade_date, tenor, rule)
    expected_start = date(20, SEP, 2016)
    expected_maturity = date(20, DEC, 2021)
    assert maturity == expected_maturity
    s = _make_cds_schedule(trade_date, maturity, rule)
    assert s.start_date == expected_start
    assert s.end_date == expected_maturity

    # 12 December 2016 + 5Y = 12 December 2021 as the termination date gives the same: the constructor of a
    # schedule takes the next one of the allowed dates, 20 March, June, September or December.
    s = _make_cds_schedule(trade_date, trade_date + tenor, rule)
    assert s.start_date == expected_start
    assert s.end_date == expected_maturity

    # The same with 1 March 2017 as the trade date.
    trade_date = date(1, MAR, 2017)
    maturity = cds_maturity(trade_date, tenor, rule)
    assert maturity == expected_maturity
    s = _make_cds_schedule(trade_date, maturity, rule)
    expected_start = date(20, DEC, 2016)
    assert s.start_date == expected_start
    assert s.end_date == expected_maturity

    # The next allowed date after 1 March 2017 + 5Y = 1 March 2022 is 20 March 2022.
    s = _make_cds_schedule(trade_date, trade_date + tenor, rule)
    assert s.start_date == expected_start
    assert s.end_date == date(20, MAR, 2022)

    # From 20 March 2017 to 19 September 2017 the end date of a five-year contract is 20 June 2022.
    trade_date = date(20, MAR, 2017)
    maturity = cds_maturity(trade_date, tenor, rule)
    expected_maturity = date(20, JUN, 2022)
    assert maturity == expected_maturity
    s = _make_cds_schedule(trade_date, maturity, rule)
    assert s.start_date == date(20, MAR, 2017)
    assert s.end_date == expected_maturity


# Trade date, tenor, start date and end date, from section 11 of the ISDA document "FAQs Amending when Single Name CDS
# roll to new on-the-run contracts, December 20, 2015 Go-Live". The trade dates are those where something changes, the
# 20th of March, June, September and December 2016, and a day before and after them.
_CDS2015_ROWS = [
    (date(19, MAR, 2016), months(3), date(21, DEC, 2015), date(20, MAR, 2016)),
    (date(20, MAR, 2016), months(3), date(21, DEC, 2015), date(20, SEP, 2016)),
    (date(21, MAR, 2016), months(3), date(21, MAR, 2016), date(20, SEP, 2016)),
    (date(19, JUN, 2016), months(3), date(21, MAR, 2016), date(20, SEP, 2016)),
    (date(20, JUN, 2016), months(3), date(20, JUN, 2016), date(20, SEP, 2016)),
    (date(21, JUN, 2016), months(3), date(20, JUN, 2016), date(20, SEP, 2016)),
    (date(19, SEP, 2016), months(3), date(20, JUN, 2016), date(20, SEP, 2016)),
    (date(20, SEP, 2016), months(3), date(20, SEP, 2016), date(20, MAR, 2017)),
    (date(21, SEP, 2016), months(3), date(20, SEP, 2016), date(20, MAR, 2017)),
    (date(19, DEC, 2016), months(3), date(20, SEP, 2016), date(20, MAR, 2017)),
    (date(20, DEC, 2016), months(3), date(20, DEC, 2016), date(20, MAR, 2017)),
    (date(21, DEC, 2016), months(3), date(20, DEC, 2016), date(20, MAR, 2017)),
    (date(19, MAR, 2016), months(6), date(21, DEC, 2015), date(20, JUN, 2016)),
    (date(20, MAR, 2016), months(6), date(21, DEC, 2015), date(20, DEC, 2016)),
    (date(21, MAR, 2016), months(6), date(21, MAR, 2016), date(20, DEC, 2016)),
    (date(19, JUN, 2016), months(6), date(21, MAR, 2016), date(20, DEC, 2016)),
    (date(20, JUN, 2016), months(6), date(20, JUN, 2016), date(20, DEC, 2016)),
    (date(21, JUN, 2016), months(6), date(20, JUN, 2016), date(20, DEC, 2016)),
    (date(19, SEP, 2016), months(6), date(20, JUN, 2016), date(20, DEC, 2016)),
    (date(20, SEP, 2016), months(6), date(20, SEP, 2016), date(20, JUN, 2017)),
    (date(21, SEP, 2016), months(6), date(20, SEP, 2016), date(20, JUN, 2017)),
    (date(19, DEC, 2016), months(6), date(20, SEP, 2016), date(20, JUN, 2017)),
    (date(20, DEC, 2016), months(6), date(20, DEC, 2016), date(20, JUN, 2017)),
    (date(21, DEC, 2016), months(6), date(20, DEC, 2016), date(20, JUN, 2017)),
    (date(19, MAR, 2016), months(9), date(21, DEC, 2015), date(20, SEP, 2016)),
    (date(20, MAR, 2016), months(9), date(21, DEC, 2015), date(20, MAR, 2017)),
    (date(21, MAR, 2016), months(9), date(21, MAR, 2016), date(20, MAR, 2017)),
    (date(19, JUN, 2016), months(9), date(21, MAR, 2016), date(20, MAR, 2017)),
    (date(20, JUN, 2016), months(9), date(20, JUN, 2016), date(20, MAR, 2017)),
    (date(21, JUN, 2016), months(9), date(20, JUN, 2016), date(20, MAR, 2017)),
    (date(19, SEP, 2016), months(9), date(20, JUN, 2016), date(20, MAR, 2017)),
    (date(20, SEP, 2016), months(9), date(20, SEP, 2016), date(20, SEP, 2017)),
    (date(21, SEP, 2016), months(9), date(20, SEP, 2016), date(20, SEP, 2017)),
    (date(19, DEC, 2016), months(9), date(20, SEP, 2016), date(20, SEP, 2017)),
    (date(20, DEC, 2016), months(9), date(20, DEC, 2016), date(20, SEP, 2017)),
    (date(21, DEC, 2016), months(9), date(20, DEC, 2016), date(20, SEP, 2017)),
    (date(19, MAR, 2016), years(1), date(21, DEC, 2015), date(20, DEC, 2016)),
    (date(20, MAR, 2016), years(1), date(21, DEC, 2015), date(20, JUN, 2017)),
    (date(21, MAR, 2016), years(1), date(21, MAR, 2016), date(20, JUN, 2017)),
    (date(19, JUN, 2016), years(1), date(21, MAR, 2016), date(20, JUN, 2017)),
    (date(20, JUN, 2016), years(1), date(20, JUN, 2016), date(20, JUN, 2017)),
    (date(21, JUN, 2016), years(1), date(20, JUN, 2016), date(20, JUN, 2017)),
    (date(19, SEP, 2016), years(1), date(20, JUN, 2016), date(20, JUN, 2017)),
    (date(20, SEP, 2016), years(1), date(20, SEP, 2016), date(20, DEC, 2017)),
    (date(21, SEP, 2016), years(1), date(20, SEP, 2016), date(20, DEC, 2017)),
    (date(19, DEC, 2016), years(1), date(20, SEP, 2016), date(20, DEC, 2017)),
    (date(20, DEC, 2016), years(1), date(20, DEC, 2016), date(20, DEC, 2017)),
    (date(21, DEC, 2016), years(1), date(20, DEC, 2016), date(20, DEC, 2017)),
    (date(19, MAR, 2016), years(5), date(21, DEC, 2015), date(20, DEC, 2020)),
    (date(20, MAR, 2016), years(5), date(21, DEC, 2015), date(20, JUN, 2021)),
    (date(21, MAR, 2016), years(5), date(21, MAR, 2016), date(20, JUN, 2021)),
    (date(19, JUN, 2016), years(5), date(21, MAR, 2016), date(20, JUN, 2021)),
    (date(20, JUN, 2016), years(5), date(20, JUN, 2016), date(20, JUN, 2021)),
    (date(21, JUN, 2016), years(5), date(20, JUN, 2016), date(20, JUN, 2021)),
    (date(19, SEP, 2016), years(5), date(20, JUN, 2016), date(20, JUN, 2021)),
    (date(20, SEP, 2016), years(5), date(20, SEP, 2016), date(20, DEC, 2021)),
    (date(21, SEP, 2016), years(5), date(20, SEP, 2016), date(20, DEC, 2021)),
    (date(19, DEC, 2016), years(5), date(20, SEP, 2016), date(20, DEC, 2021)),
    (date(20, DEC, 2016), years(5), date(20, DEC, 2016), date(20, DEC, 2021)),
    (date(21, DEC, 2016), years(5), date(20, DEC, 2016), date(20, DEC, 2021)),
    (date(20, MAR, 2016), months(0), date(21, DEC, 2015), date(20, JUN, 2016)),
    (date(21, MAR, 2016), months(0), date(21, MAR, 2016), date(20, JUN, 2016)),
    (date(19, JUN, 2016), months(0), date(21, MAR, 2016), date(20, JUN, 2016)),
    (date(20, SEP, 2016), months(0), date(20, SEP, 2016), date(20, DEC, 2016)),
    (date(21, SEP, 2016), months(0), date(20, SEP, 2016), date(20, DEC, 2016)),
    (date(19, DEC, 2016), months(0), date(20, SEP, 2016), date(20, DEC, 2016)),
]

# The same with the end dates from before 2015.
_CDS_ROWS = [
    (date(19, MAR, 2016), months(3), date(21, DEC, 2015), date(20, JUN, 2016)),
    (date(20, MAR, 2016), months(3), date(21, DEC, 2015), date(20, SEP, 2016)),
    (date(21, MAR, 2016), months(3), date(21, MAR, 2016), date(20, SEP, 2016)),
    (date(19, JUN, 2016), months(3), date(21, MAR, 2016), date(20, SEP, 2016)),
    (date(20, JUN, 2016), months(3), date(20, JUN, 2016), date(20, DEC, 2016)),
    (date(21, JUN, 2016), months(3), date(20, JUN, 2016), date(20, DEC, 2016)),
    (date(19, SEP, 2016), months(3), date(20, JUN, 2016), date(20, DEC, 2016)),
    (date(20, SEP, 2016), months(3), date(20, SEP, 2016), date(20, MAR, 2017)),
    (date(21, SEP, 2016), months(3), date(20, SEP, 2016), date(20, MAR, 2017)),
    (date(19, DEC, 2016), months(3), date(20, SEP, 2016), date(20, MAR, 2017)),
    (date(20, DEC, 2016), months(3), date(20, DEC, 2016), date(20, JUN, 2017)),
    (date(21, DEC, 2016), months(3), date(20, DEC, 2016), date(20, JUN, 2017)),
    (date(19, MAR, 2016), months(6), date(21, DEC, 2015), date(20, SEP, 2016)),
    (date(20, MAR, 2016), months(6), date(21, DEC, 2015), date(20, DEC, 2016)),
    (date(21, MAR, 2016), months(6), date(21, MAR, 2016), date(20, DEC, 2016)),
    (date(19, JUN, 2016), months(6), date(21, MAR, 2016), date(20, DEC, 2016)),
    (date(20, JUN, 2016), months(6), date(20, JUN, 2016), date(20, MAR, 2017)),
    (date(21, JUN, 2016), months(6), date(20, JUN, 2016), date(20, MAR, 2017)),
    (date(19, SEP, 2016), months(6), date(20, JUN, 2016), date(20, MAR, 2017)),
    (date(20, SEP, 2016), months(6), date(20, SEP, 2016), date(20, JUN, 2017)),
    (date(21, SEP, 2016), months(6), date(20, SEP, 2016), date(20, JUN, 2017)),
    (date(19, DEC, 2016), months(6), date(20, SEP, 2016), date(20, JUN, 2017)),
    (date(20, DEC, 2016), months(6), date(20, DEC, 2016), date(20, SEP, 2017)),
    (date(21, DEC, 2016), months(6), date(20, DEC, 2016), date(20, SEP, 2017)),
    (date(19, MAR, 2016), months(9), date(21, DEC, 2015), date(20, DEC, 2016)),
    (date(20, MAR, 2016), months(9), date(21, DEC, 2015), date(20, MAR, 2017)),
    (date(21, MAR, 2016), months(9), date(21, MAR, 2016), date(20, MAR, 2017)),
    (date(19, JUN, 2016), months(9), date(21, MAR, 2016), date(20, MAR, 2017)),
    (date(20, JUN, 2016), months(9), date(20, JUN, 2016), date(20, JUN, 2017)),
    (date(21, JUN, 2016), months(9), date(20, JUN, 2016), date(20, JUN, 2017)),
    (date(19, SEP, 2016), months(9), date(20, JUN, 2016), date(20, JUN, 2017)),
    (date(20, SEP, 2016), months(9), date(20, SEP, 2016), date(20, SEP, 2017)),
    (date(21, SEP, 2016), months(9), date(20, SEP, 2016), date(20, SEP, 2017)),
    (date(19, DEC, 2016), months(9), date(20, SEP, 2016), date(20, SEP, 2017)),
    (date(20, DEC, 2016), months(9), date(20, DEC, 2016), date(20, DEC, 2017)),
    (date(21, DEC, 2016), months(9), date(20, DEC, 2016), date(20, DEC, 2017)),
    (date(19, MAR, 2016), years(1), date(21, DEC, 2015), date(20, MAR, 2017)),
    (date(20, MAR, 2016), years(1), date(21, DEC, 2015), date(20, JUN, 2017)),
    (date(21, MAR, 2016), years(1), date(21, MAR, 2016), date(20, JUN, 2017)),
    (date(19, JUN, 2016), years(1), date(21, MAR, 2016), date(20, JUN, 2017)),
    (date(20, JUN, 2016), years(1), date(20, JUN, 2016), date(20, SEP, 2017)),
    (date(21, JUN, 2016), years(1), date(20, JUN, 2016), date(20, SEP, 2017)),
    (date(19, SEP, 2016), years(1), date(20, JUN, 2016), date(20, SEP, 2017)),
    (date(20, SEP, 2016), years(1), date(20, SEP, 2016), date(20, DEC, 2017)),
    (date(21, SEP, 2016), years(1), date(20, SEP, 2016), date(20, DEC, 2017)),
    (date(19, DEC, 2016), years(1), date(20, SEP, 2016), date(20, DEC, 2017)),
    (date(20, DEC, 2016), years(1), date(20, DEC, 2016), date(20, MAR, 2018)),
    (date(21, DEC, 2016), years(1), date(20, DEC, 2016), date(20, MAR, 2018)),
    (date(19, MAR, 2016), years(5), date(21, DEC, 2015), date(20, MAR, 2021)),
    (date(20, MAR, 2016), years(5), date(21, DEC, 2015), date(20, JUN, 2021)),
    (date(21, MAR, 2016), years(5), date(21, MAR, 2016), date(20, JUN, 2021)),
    (date(19, JUN, 2016), years(5), date(21, MAR, 2016), date(20, JUN, 2021)),
    (date(20, JUN, 2016), years(5), date(20, JUN, 2016), date(20, SEP, 2021)),
    (date(21, JUN, 2016), years(5), date(20, JUN, 2016), date(20, SEP, 2021)),
    (date(19, SEP, 2016), years(5), date(20, JUN, 2016), date(20, SEP, 2021)),
    (date(20, SEP, 2016), years(5), date(20, SEP, 2016), date(20, DEC, 2021)),
    (date(21, SEP, 2016), years(5), date(20, SEP, 2016), date(20, DEC, 2021)),
    (date(19, DEC, 2016), years(5), date(20, SEP, 2016), date(20, DEC, 2021)),
    (date(20, DEC, 2016), years(5), date(20, DEC, 2016), date(20, MAR, 2022)),
    (date(21, DEC, 2016), years(5), date(20, DEC, 2016), date(20, MAR, 2022)),
    (date(19, MAR, 2016), months(0), date(21, DEC, 2015), date(20, MAR, 2016)),
    (date(20, MAR, 2016), months(0), date(21, DEC, 2015), date(20, JUN, 2016)),
    (date(21, MAR, 2016), months(0), date(21, MAR, 2016), date(20, JUN, 2016)),
    (date(19, JUN, 2016), months(0), date(21, MAR, 2016), date(20, JUN, 2016)),
    (date(20, JUN, 2016), months(0), date(20, JUN, 2016), date(20, SEP, 2016)),
    (date(21, JUN, 2016), months(0), date(20, JUN, 2016), date(20, SEP, 2016)),
    (date(19, SEP, 2016), months(0), date(20, JUN, 2016), date(20, SEP, 2016)),
    (date(20, SEP, 2016), months(0), date(20, SEP, 2016), date(20, DEC, 2016)),
    (date(21, SEP, 2016), months(0), date(20, SEP, 2016), date(20, DEC, 2016)),
    (date(19, DEC, 2016), months(0), date(20, SEP, 2016), date(20, DEC, 2016)),
    (date(20, DEC, 2016), months(0), date(20, DEC, 2016), date(20, MAR, 2017)),
    (date(21, DEC, 2016), months(0), date(20, DEC, 2016), date(20, MAR, 2017)),
]

# The same with the start and end dates from before 2009.
_OLD_CDS_ROWS = [
    (date(19, MAR, 2016), months(3), date(19, MAR, 2016), date(20, JUN, 2016)),
    (date(20, MAR, 2016), months(3), date(20, MAR, 2016), date(20, SEP, 2016)),
    (date(21, MAR, 2016), months(3), date(21, MAR, 2016), date(20, SEP, 2016)),
    (date(19, JUN, 2016), months(3), date(19, JUN, 2016), date(20, SEP, 2016)),
    (date(20, JUN, 2016), months(3), date(20, JUN, 2016), date(20, DEC, 2016)),
    (date(21, JUN, 2016), months(3), date(21, JUN, 2016), date(20, DEC, 2016)),
    (date(19, SEP, 2016), months(3), date(19, SEP, 2016), date(20, DEC, 2016)),
    (date(20, SEP, 2016), months(3), date(20, SEP, 2016), date(20, MAR, 2017)),
    (date(21, SEP, 2016), months(3), date(21, SEP, 2016), date(20, MAR, 2017)),
    (date(19, DEC, 2016), months(3), date(19, DEC, 2016), date(20, MAR, 2017)),
    (date(20, DEC, 2016), months(3), date(20, DEC, 2016), date(20, JUN, 2017)),
    (date(21, DEC, 2016), months(3), date(21, DEC, 2016), date(20, JUN, 2017)),
    (date(19, MAR, 2016), months(6), date(19, MAR, 2016), date(20, SEP, 2016)),
    (date(20, MAR, 2016), months(6), date(20, MAR, 2016), date(20, DEC, 2016)),
    (date(21, MAR, 2016), months(6), date(21, MAR, 2016), date(20, DEC, 2016)),
    (date(19, JUN, 2016), months(6), date(19, JUN, 2016), date(20, DEC, 2016)),
    (date(20, JUN, 2016), months(6), date(20, JUN, 2016), date(20, MAR, 2017)),
    (date(21, JUN, 2016), months(6), date(21, JUN, 2016), date(20, MAR, 2017)),
    (date(19, SEP, 2016), months(6), date(19, SEP, 2016), date(20, MAR, 2017)),
    (date(20, SEP, 2016), months(6), date(20, SEP, 2016), date(20, JUN, 2017)),
    (date(21, SEP, 2016), months(6), date(21, SEP, 2016), date(20, JUN, 2017)),
    (date(19, DEC, 2016), months(6), date(19, DEC, 2016), date(20, JUN, 2017)),
    (date(20, DEC, 2016), months(6), date(20, DEC, 2016), date(20, SEP, 2017)),
    (date(21, DEC, 2016), months(6), date(21, DEC, 2016), date(20, SEP, 2017)),
    (date(19, MAR, 2016), months(9), date(19, MAR, 2016), date(20, DEC, 2016)),
    (date(20, MAR, 2016), months(9), date(20, MAR, 2016), date(20, MAR, 2017)),
    (date(21, MAR, 2016), months(9), date(21, MAR, 2016), date(20, MAR, 2017)),
    (date(19, JUN, 2016), months(9), date(19, JUN, 2016), date(20, MAR, 2017)),
    (date(20, JUN, 2016), months(9), date(20, JUN, 2016), date(20, JUN, 2017)),
    (date(21, JUN, 2016), months(9), date(21, JUN, 2016), date(20, JUN, 2017)),
    (date(19, SEP, 2016), months(9), date(19, SEP, 2016), date(20, JUN, 2017)),
    (date(20, SEP, 2016), months(9), date(20, SEP, 2016), date(20, SEP, 2017)),
    (date(21, SEP, 2016), months(9), date(21, SEP, 2016), date(20, SEP, 2017)),
    (date(19, DEC, 2016), months(9), date(19, DEC, 2016), date(20, SEP, 2017)),
    (date(20, DEC, 2016), months(9), date(20, DEC, 2016), date(20, DEC, 2017)),
    (date(21, DEC, 2016), months(9), date(21, DEC, 2016), date(20, DEC, 2017)),
    (date(19, MAR, 2016), years(1), date(19, MAR, 2016), date(20, MAR, 2017)),
    (date(20, MAR, 2016), years(1), date(20, MAR, 2016), date(20, JUN, 2017)),
    (date(21, MAR, 2016), years(1), date(21, MAR, 2016), date(20, JUN, 2017)),
    (date(19, JUN, 2016), years(1), date(19, JUN, 2016), date(20, JUN, 2017)),
    (date(20, JUN, 2016), years(1), date(20, JUN, 2016), date(20, SEP, 2017)),
    (date(21, JUN, 2016), years(1), date(21, JUN, 2016), date(20, SEP, 2017)),
    (date(19, SEP, 2016), years(1), date(19, SEP, 2016), date(20, SEP, 2017)),
    (date(20, SEP, 2016), years(1), date(20, SEP, 2016), date(20, DEC, 2017)),
    (date(21, SEP, 2016), years(1), date(21, SEP, 2016), date(20, DEC, 2017)),
    (date(19, DEC, 2016), years(1), date(19, DEC, 2016), date(20, DEC, 2017)),
    (date(20, DEC, 2016), years(1), date(20, DEC, 2016), date(20, MAR, 2018)),
    (date(21, DEC, 2016), years(1), date(21, DEC, 2016), date(20, MAR, 2018)),
    (date(19, MAR, 2016), years(5), date(19, MAR, 2016), date(20, MAR, 2021)),
    (date(20, MAR, 2016), years(5), date(20, MAR, 2016), date(20, JUN, 2021)),
    (date(21, MAR, 2016), years(5), date(21, MAR, 2016), date(20, JUN, 2021)),
    (date(19, JUN, 2016), years(5), date(19, JUN, 2016), date(20, JUN, 2021)),
    (date(20, JUN, 2016), years(5), date(20, JUN, 2016), date(20, SEP, 2021)),
    (date(21, JUN, 2016), years(5), date(21, JUN, 2016), date(20, SEP, 2021)),
    (date(19, SEP, 2016), years(5), date(19, SEP, 2016), date(20, SEP, 2021)),
    (date(20, SEP, 2016), years(5), date(20, SEP, 2016), date(20, DEC, 2021)),
    (date(21, SEP, 2016), years(5), date(21, SEP, 2016), date(20, DEC, 2021)),
    (date(19, DEC, 2016), years(5), date(19, DEC, 2016), date(20, DEC, 2021)),
    (date(20, DEC, 2016), years(5), date(20, DEC, 2016), date(20, MAR, 2022)),
    (date(21, DEC, 2016), years(5), date(21, DEC, 2016), date(20, MAR, 2022)),
]


def test_cds2015_convention_grid() -> None:
    _check_cds_conventions(_CDS2015_ROWS, DateGeneration.CDS2015)


def test_cds_convention_grid() -> None:
    _check_cds_conventions(_CDS_ROWS, DateGeneration.CDS)


def test_old_cds_convention_grid() -> None:
    _check_cds_conventions(_OLD_CDS_ROWS, DateGeneration.OldCDS)


def _check_sample_dates(rule: DateGeneration, last_before_roll: Sequence[Date], added: Sequence[Date]) -> None:
    """What ``testCDS2015ConventionSampleDates`` and ``testCDSConventionSampleDates`` have in common."""
    tenor = years(1)

    def check(trade_date: Date, expected: Sequence[Date]) -> None:
        maturity = cds_maturity(trade_date, tenor, rule)
        _check_dates(_make_cds_schedule(trade_date, maturity, rule), expected)

    # Friday 18 September 2015
    expected = [
        date(22, JUN, 2015),
        date(21, SEP, 2015),
        date(21, DEC, 2015),
        date(21, MAR, 2016),
        date(20, JUN, 2016),
        *last_before_roll,
    ]
    check(date(18, SEP, 2015), expected)
    # Saturday 19 September 2015: no change
    check(date(19, SEP, 2015), expected)
    # Sunday 20 September 2015: a new maturity. The trade date is still before the coupon payment on Monday
    # 21 September 2015, so the first period stays.
    expected += added
    check(date(20, SEP, 2015), expected)
    # Monday 21 September 2015: the first period is gone
    check(date(21, SEP, 2015), expected[1:])

    # Saturday 20 June 2009, Sunday 21 June 2009 and Monday 22 June 2009
    maturity = date(20, DEC, 2009)
    expected = [date(20, MAR, 2009), date(22, JUN, 2009), date(21, SEP, 2009), date(20, DEC, 2009)]
    _check_dates(_make_cds_schedule(date(20, JUN, 2009), maturity, rule), expected)
    _check_dates(_make_cds_schedule(date(21, JUN, 2009), maturity, rule), expected)
    _check_dates(_make_cds_schedule(date(22, JUN, 2009), maturity, rule), expected[1:])


def test_cds2015_convention_sample_dates() -> None:
    _check_sample_dates(DateGeneration.CDS2015, [], [date(20, SEP, 2016), date(20, DEC, 2016)])


def test_cds_convention_sample_dates() -> None:
    _check_sample_dates(DateGeneration.CDS, [date(20, SEP, 2016)], [date(20, DEC, 2016)])


def test_old_cds_convention_sample_dates() -> None:
    rule = DateGeneration.OldCDS
    tenor = years(1)

    # The start date is the trade date plus one day, and it is not adjusted.
    # Friday 18 September 2015
    start = date(18, SEP, 2015)
    maturity = cds_maturity(start, tenor, rule)
    coupons = [date(21, DEC, 2015), date(21, MAR, 2016), date(20, JUN, 2016), date(20, SEP, 2016)]
    _check_dates(_make_cds_schedule(start, maturity, rule), [start, *coupons])

    # Saturday 19 September 2015: no change
    start = date(19, SEP, 2015)
    maturity = cds_maturity(start, tenor, rule)
    _check_dates(_make_cds_schedule(start, maturity, rule), [start, *coupons])

    # Sunday 20 September 2015: a new maturity
    start = date(20, SEP, 2015)
    maturity = cds_maturity(start, tenor, rule)
    coupons.append(date(20, DEC, 2016))
    _check_dates(_make_cds_schedule(start, maturity, rule), [start, *coupons])

    # Monday 21 September 2015: no change
    start = date(21, SEP, 2015)
    maturity = cds_maturity(start, tenor, rule)
    _check_dates(_make_cds_schedule(start, maturity, rule), [start, *coupons])

    # The first period is short unless the start date plus 30 days is past the next 20th, before that is adjusted.
    # 19 November 2015 + 30D = 19 December 2015 and 20 November 2015 + 30D = 20 December 2015: short.
    for start in (date(19, NOV, 2015), date(20, NOV, 2015)):
        _check_dates(_make_cds_schedule(start, maturity, rule), [start, *coupons])

    # 21 November 2015 + 30D = 21 December 2015: long, although the coupon is paid on that day.
    start = date(21, NOV, 2015)
    _check_dates(_make_cds_schedule(start, maturity, rule), [start, *coupons[1:]])


def test_cds2015_zero_months_matured() -> None:
    """With a tenor of 0M the contract has matured on these trade dates."""
    for trade_date in (
        date(20, DEC, 2015),
        date(15, FEB, 2016),
        date(19, MAR, 2016),
        date(20, JUN, 2016),
        date(15, AUG, 2016),
        date(19, SEP, 2016),
        date(20, DEC, 2016),
    ):
        assert cds_maturity(trade_date, months(0), DateGeneration.CDS2015) == Date()


# --- other schedules ---


def test_date_constructor() -> None:
    dates = [date(16, MAY, 2015), date(18, MAY, 2015), date(18, MAY, 2016), date(31, DEC, 2017)]

    # nothing but the dates
    s = Schedule(dates)
    assert s.size() == len(dates)
    assert [s[i] for i in range(len(dates))] == dates
    assert s.calendar == NullCalendar()
    assert s.business_day_convention == _Unadjusted

    # with all that a schedule may know
    regular = [False, True, False]
    s = Schedule(
        dates,
        calendar=TARGET(),
        convention=_Following,
        termination_date_convention=BusinessDayConvention.ModifiedPreceding,
        tenor=years(1),
        rule=DateGeneration.Backward,
        end_of_month=True,
        is_regular=regular,
    )
    assert [s.is_regular_at(i) for i in range(1, len(dates))] == regular
    assert s.calendar == TARGET()
    assert s.business_day_convention == _Following
    assert s.termination_date_business_day_convention == BusinessDayConvention.ModifiedPreceding
    assert s.tenor == years(1)
    assert s.rule == DateGeneration.Backward
    assert s.end_of_month


def test_four_weeks_tenor() -> None:
    """A tenor of four weeks is not refused."""
    (
        MakeSchedule()
        .from_date(date(13, JAN, 2016))
        .to(date(4, MAY, 2016))
        .with_calendar(TARGET())
        .with_tenor(weeks(4))
        .with_convention(_Following)
        .forwards()
        .build()
    )


def test_once_frequency() -> None:
    s = (
        MakeSchedule()
        .from_date(date(13, JAN, 2016))
        .to(date(13, JAN, 2019))
        .with_frequency(Frequency.Once)
        .forwards()
        .build()
    )
    _check_dates(s, [date(13, JAN, 2016), date(13, JAN, 2019)])


def test_schedule_always_has_a_start_date() -> None:
    def make(start: Date) -> MakeSchedule:
        return (
            MakeSchedule()
            .from_date(start)
            .to(date(28, FEB, 2026))
            .with_frequency(Frequency.Semiannual)
            .with_calendar(_government_bond())
            .with_convention(_Unadjusted)
            .backwards()
            .with_end_of_month(False)
        )

    s = make(date(10, JAN, 2017)).with_first_date(date(31, AUG, 2017)).build()
    assert s.date(0) == date(10, JAN, 2017)
    s = make(date(10, JAN, 2017)).build()
    assert s.date(0) == date(10, JAN, 2017)
    s = make(date(31, AUG, 2017)).build()
    assert s.date(0) == date(31, AUG, 2017)


def test_short_eom_schedule() -> None:
    s = (
        MakeSchedule()
        .from_date(date(21, FEB, 2019))
        .to(date(28, FEB, 2019))
        .with_calendar(TARGET())
        .with_tenor(years(1))
        .with_convention(_ModifiedFollowing)
        .with_termination_date_convention(_ModifiedFollowing)
        .backwards()
        .with_end_of_month(True)
        .build()
    )
    _check_dates(s, [date(21, FEB, 2019), date(28, FEB, 2019)])


def _one_quarter() -> MakeSchedule:
    return (
        MakeSchedule()
        .from_date(date(20, SEP, 2016))
        .to(date(20, DEC, 2016))
        .with_frequency(Frequency.Quarterly)
        .with_calendar(_government_bond())
        .with_convention(_Unadjusted)
    )


def test_first_date_on_maturity() -> None:
    expected = [date(20, SEP, 2016), date(20, DEC, 2016)]
    _check_dates(_one_quarter().with_first_date(date(20, DEC, 2016)).backwards().build(), expected)
    _check_dates(_one_quarter().with_first_date(date(20, DEC, 2016)).forwards().build(), expected)


def test_next_to_last_date_on_start() -> None:
    # C++ builds this schedule twice, both times backwards.
    expected = [date(20, SEP, 2016), date(20, DEC, 2016)]
    _check_dates(_one_quarter().with_next_to_last_date(date(20, SEP, 2016)).backwards().build(), expected)


def test_truncation() -> None:
    s = (
        MakeSchedule()
        .from_date(date(30, SEP, 2009))
        .to(date(15, JUN, 2020))
        .with_calendar(Japan())
        .with_tenor(months(6))
        .with_convention(_ModifiedFollowing)
        .with_termination_date_convention(_ModifiedFollowing)
        .forwards()
        .with_end_of_month()
        .build()
    )

    # until a date
    until = [
        date(30, SEP, 2009),
        date(31, MAR, 2010),
        date(30, SEP, 2010),
        date(31, MAR, 2011),
        date(30, SEP, 2011),
        date(30, MAR, 2012),
        date(28, SEP, 2012),
        date(29, MAR, 2013),
        date(30, SEP, 2013),
    ]
    t = s.until(date(1, JAN, 2014))
    _check_dates(t, [*until, date(1, JAN, 2014)])
    assert t.is_regular[-1] is False

    # until a date of the schedule
    t = s.until(date(30, SEP, 2013))
    _check_dates(t, until)
    assert t.is_regular[-1] is True

    # after a date
    t = s.after(date(1, JAN, 2014))
    _check_dates(
        t,
        [
            date(1, JAN, 2014),
            date(31, MAR, 2014),
            date(30, SEP, 2014),
            date(31, MAR, 2015),
            date(30, SEP, 2015),
            date(31, MAR, 2016),
            date(30, SEP, 2016),
            date(31, MAR, 2017),
            date(29, SEP, 2017),
            date(30, MAR, 2018),
            date(28, SEP, 2018),
            date(29, MAR, 2019),
            date(30, SEP, 2019),
            date(31, MAR, 2020),
            date(15, JUN, 2020),
        ],
    )
    assert t.is_regular[0] is False

    # after a date of the schedule
    t = s.after(date(28, SEP, 2018))
    _check_dates(
        t,
        [
            date(28, SEP, 2018),
            date(29, MAR, 2019),
            date(30, SEP, 2019),
            date(31, MAR, 2020),
            date(15, JUN, 2020),
        ],
    )
    assert t.is_regular[0] is True


def test_backward_regular_first_period_with_first_date() -> None:
    def schedule(
        effective: Date,
        rule: DateGeneration,
        first: Date = Date(),  # noqa: B008
        next_to_last: Date = Date(),  # noqa: B008
    ) -> Schedule:
        return Schedule.from_rule(
            effective,
            date(30, SEP, 2024),
            Period.from_frequency(Frequency.Semiannual),
            NullCalendar(),
            _Unadjusted,
            _Unadjusted,
            rule,
            True,
            first,
            next_to_last,
        )

    # 30 September + 6M = 31 March at the end of the month: the first period is regular in both directions.
    first = date(31, MAR, 2018)
    assert schedule(date(30, SEP, 2017), DateGeneration.Backward, first).is_regular_at(1)
    assert schedule(date(30, SEP, 2017), DateGeneration.Forward, first).is_regular_at(1)

    # The effective date is not one tenor before the first date.
    assert not schedule(date(3, SEP, 2017), DateGeneration.Backward, first).is_regular_at(1)

    # A next-to-last date off the grid is inserted, and its period is irregular.
    s = schedule(date(30, SEP, 2017), DateGeneration.Forward, next_to_last=date(15, MAR, 2024))
    assert not s.is_regular_at(s.size() - 2)
