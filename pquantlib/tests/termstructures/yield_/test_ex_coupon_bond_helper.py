"""Fixed-rate bond helpers with an ex-coupon period.

Reference: ``migration-harness/cpp/probes/java/termstructures/yield/ex_coupon_bond_helper_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.bond import BondPriceType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.bond_helper import FixedRateBondHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar, EmptyCalendar
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/termstructures/yield/ex/coupon/bond/helper")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_FOLLOWING, _PRECEDING = BusinessDayConvention.Following, BusinessDayConvention.Preceding
_UNADJUSTED = BusinessDayConvention.Unadjusted
_CLEAN, _DIRTY = BondPriceType.Clean, BondPriceType.Dirty
_WEEK = Period(7, TimeUnit.Days)
_TWO_WEEKS = Period(2, TimeUnit.Weeks)
_MONTH = Period(1, TimeUnit.Months)


def _schedule(first: Date, last: Date, end_of_month: bool) -> Schedule:
    return Schedule.from_rule(
        first, last, Period(6, TimeUnit.Months), TARGET(), _UNADJUSTED, _UNADJUSTED, DateGeneration.Backward,
        end_of_month,
    )


_SOON = _schedule(Date.from_ymd(21, Month.September, 2014), Date.from_ymd(21, Month.September, 2017), False)
_MONTH_END = _schedule(Date.from_ymd(30, Month.November, 2014), Date.from_ymd(30, Month.November, 2017), True)


def _with(
    schedule: Schedule,
    period: Period,
    calendar: Calendar,
    convention: BusinessDayConvention = _UNADJUSTED,
    end_of_month: bool = False,
    price_type: BondPriceType = _CLEAN,
) -> Callable[[], FixedRateBondHelper]:
    return lambda: FixedRateBondHelper(
        100.0, 0, 100.0, schedule, [0.03], Actual365Fixed(), _FOLLOWING, 100.0, None, None, period, calendar,
        convention, end_of_month, price_type,
    )


_HELPERS: dict[str, Callable[[], FixedRateBondHelper]] = {
    "defaults": lambda: FixedRateBondHelper(100.0, 0, 100.0, _SOON, [0.03], Actual365Fixed()),
    "default convention": lambda: FixedRateBondHelper(
        100.0, 0, 100.0, _SOON, [0.03], Actual365Fixed(), ex_coupon_period=_TWO_WEEKS, ex_coupon_calendar=TARGET()
    ),
    "no calendar": _with(_SOON, _WEEK, EmptyCalendar()),
    "no days": _with(_SOON, Period(0, TimeUnit.Days), TARGET()),
    "no days, no calendar": _with(_SOON, Period(0, TimeUnit.Days), EmptyCalendar()),
    "no months": _with(_SOON, Period(0, TimeUnit.Months), TARGET()),
    "days": _with(_SOON, _WEEK, NullCalendar()),
    "days, dirty": _with(_SOON, _WEEK, NullCalendar(), price_type=_DIRTY),
    "business days": _with(_SOON, _WEEK, TARGET()),
    "weeks": _with(_SOON, _TWO_WEEKS, TARGET()),
    "weeks, preceding": _with(_SOON, _TWO_WEEKS, TARGET(), _PRECEDING),
    "month": _with(_MONTH_END, _MONTH, TARGET()),
    "month, end of month": _with(_MONTH_END, _MONTH, TARGET(), end_of_month=True),
    "month, preceding, end of month": _with(_MONTH_END, _MONTH, TARGET(), _PRECEDING, True, _DIRTY),
}


@pytest.mark.parametrize("name", _CASES)
def test_helper(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    expected = _CASES[name]
    if "throws" in expected:
        with pytest.raises(LibraryException) as e:
            _HELPERS[name]()
        assert str(e.value) == expected["throws"]
        return
    helper = _HELPERS[name]()
    helper.set_term_structure(FlatForward.from_rate(_TODAY, 0.02, Actual365Fixed()))
    assert [c.ex_coupon_date().serial_number() for c in helper.bond().cashflows()] == expected["exCouponDates"]
    tolerance.tight(helper.implied_quote(), expected["impliedQuote"])
