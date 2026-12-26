"""The business day conventions, in the calendar of South Africa.

# C++ parity: test-suite/businessdayconventions.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.south_africa import SouthAfrica

from ._tools import APR, FEB, JAN, MAR, MAY, date, days, months, weeks

# convention, start date, period, end of month, expected date
_CASES = [
    (BusinessDayConvention.Following, date(3, FEB, 2015), months(1), False, date(3, MAR, 2015)),
    (BusinessDayConvention.Following, date(3, FEB, 2015), days(4), False, date(9, FEB, 2015)),
    (BusinessDayConvention.Following, date(31, JAN, 2015), months(1), True, date(27, FEB, 2015)),
    (BusinessDayConvention.Following, date(31, JAN, 2015), months(1), False, date(2, MAR, 2015)),
    (BusinessDayConvention.ModifiedFollowing, date(3, FEB, 2015), months(1), False, date(3, MAR, 2015)),
    (BusinessDayConvention.ModifiedFollowing, date(3, FEB, 2015), days(4), False, date(9, FEB, 2015)),
    (BusinessDayConvention.ModifiedFollowing, date(31, JAN, 2015), months(1), True, date(27, FEB, 2015)),
    (BusinessDayConvention.ModifiedFollowing, date(31, JAN, 2015), months(1), False, date(27, FEB, 2015)),
    (BusinessDayConvention.ModifiedFollowing, date(25, MAR, 2015), months(1), False, date(28, APR, 2015)),
    (BusinessDayConvention.ModifiedFollowing, date(7, FEB, 2015), months(1), False, date(9, MAR, 2015)),
    (BusinessDayConvention.Preceding, date(3, MAR, 2015), months(-1), False, date(3, FEB, 2015)),
    (BusinessDayConvention.Preceding, date(3, FEB, 2015), days(-2), False, date(30, JAN, 2015)),
    (BusinessDayConvention.Preceding, date(1, MAR, 2015), months(-1), True, date(30, JAN, 2015)),
    (BusinessDayConvention.Preceding, date(1, MAR, 2015), months(-1), False, date(30, JAN, 2015)),
    (BusinessDayConvention.ModifiedPreceding, date(3, MAR, 2015), months(-1), False, date(3, FEB, 2015)),
    (BusinessDayConvention.ModifiedPreceding, date(3, FEB, 2015), days(-2), False, date(30, JAN, 2015)),
    (BusinessDayConvention.ModifiedPreceding, date(1, MAR, 2015), months(-1), True, date(2, FEB, 2015)),
    (BusinessDayConvention.ModifiedPreceding, date(1, MAR, 2015), months(-1), False, date(2, FEB, 2015)),
    (BusinessDayConvention.Unadjusted, date(3, FEB, 2015), months(1), False, date(3, MAR, 2015)),
    (BusinessDayConvention.Unadjusted, date(3, FEB, 2015), days(4), False, date(9, FEB, 2015)),
    (BusinessDayConvention.Unadjusted, date(31, JAN, 2015), months(1), True, date(28, FEB, 2015)),
    (BusinessDayConvention.Unadjusted, date(30, JAN, 2015), months(1), True, date(28, FEB, 2015)),
    (BusinessDayConvention.Unadjusted, date(27, FEB, 2015), months(1), True, date(27, MAR, 2015)),
    (BusinessDayConvention.Unadjusted, date(31, JAN, 2015), months(1), False, date(28, FEB, 2015)),
    (BusinessDayConvention.HalfMonthModifiedFollowing, date(3, FEB, 2015), months(1), False, date(3, MAR, 2015)),
    (BusinessDayConvention.HalfMonthModifiedFollowing, date(3, FEB, 2015), days(4), False, date(9, FEB, 2015)),
    (BusinessDayConvention.HalfMonthModifiedFollowing, date(31, JAN, 2015), months(1), True, date(27, FEB, 2015)),
    (BusinessDayConvention.HalfMonthModifiedFollowing, date(31, JAN, 2015), months(1), False, date(27, FEB, 2015)),
    (BusinessDayConvention.HalfMonthModifiedFollowing, date(3, JAN, 2015), weeks(1), False, date(12, JAN, 2015)),
    (BusinessDayConvention.HalfMonthModifiedFollowing, date(21, MAR, 2015), weeks(1), False, date(30, MAR, 2015)),
    (BusinessDayConvention.HalfMonthModifiedFollowing, date(7, FEB, 2015), months(1), False, date(9, MAR, 2015)),
    (BusinessDayConvention.Nearest, date(3, FEB, 2015), months(1), False, date(3, MAR, 2015)),
    (BusinessDayConvention.Nearest, date(3, FEB, 2015), days(4), False, date(9, FEB, 2015)),
    (BusinessDayConvention.Nearest, date(16, APR, 2015), months(1), False, date(15, MAY, 2015)),
    (BusinessDayConvention.Nearest, date(17, APR, 2015), months(1), False, date(18, MAY, 2015)),
    (BusinessDayConvention.Nearest, date(4, MAR, 2015), months(1), False, date(2, APR, 2015)),
    (BusinessDayConvention.Nearest, date(2, APR, 2015), months(1), False, date(4, MAY, 2015)),
]


def test_conventions() -> None:
    calendar = SouthAfrica()
    wrong: list[str] = []
    for i, (convention, start, period, end_of_month, expected) in enumerate(_CASES):
        result = calendar.advance_period(start, period, convention, end_of_month)
        if result != expected:
            wrong.append(
                f"case {i}: {start} + {period}, {convention}, end of month {end_of_month}: "
                f"expected {expected}, got {result}"
            )
    assert not wrong, "\n".join(wrong)
