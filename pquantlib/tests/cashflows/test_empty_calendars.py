"""Legs whose payment or ex-coupon calendar has no implementation, and ex-coupon periods of no length.

Reference: ``migration-harness/cpp/probes/java/cashflows/empty_calendars_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cms_coupon import CmsLeg
from pquantlib.cashflows.cpi_coupon import CPILeg
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.multiple_resets_coupon import MultipleResetsLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightLeg
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor3M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar, EmptyCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/cashflows/empty/calendars")["cases"]}
_ACT365 = Actual365Fixed()
_UNADJUSTED = BusinessDayConvention.Unadjusted
_NONE = EmptyCalendar()
_THREE_MONTHS = Period(3, TimeUnit.Months)
_SCHEDULE = Schedule.from_rule(
    Date.from_ymd(19, Month.March, 2015), Date.from_ymd(19, Month.March, 2016), _THREE_MONTHS, TARGET(), _UNADJUSTED,
    _UNADJUSTED, DateGeneration.Backward, False,
)
_DATES = Schedule(
    [Date.from_ymd(19, Month.March, 2015), Date.from_ymd(19, Month.June, 2015), Date.from_ymd(2, Month.October, 2015)],
    calendar=_NONE,
)

_Leg = Sequence[CashFlow]


def _ibor(schedule: Schedule = _SCHEDULE) -> IborLeg:
    return IborLeg(schedule, Euribor3M()).with_notionals(1.0).with_payment_day_counter(_ACT365)


def _overnight(schedule: Schedule, calendar: Calendar, lag: int) -> _Leg:
    leg = OvernightLeg(schedule, Sofr()).with_notionals(1.0).with_payment_day_counter(_ACT365)
    return leg.with_payment_calendar(calendar).with_payment_lag(lag).build()


def _resets() -> MultipleResetsLeg:
    return MultipleResetsLeg(_SCHEDULE, Euribor3M(), 2).with_notionals(1.0).with_payment_day_counter(_ACT365)


def _fixed() -> FixedRateLeg:
    return FixedRateLeg(_SCHEDULE).with_notionals(1.0).with_coupon_rates(0.03, _ACT365)


def _cpi() -> CPILeg:
    leg = CPILeg(_SCHEDULE, UKRPI(), 250.0, _THREE_MONTHS).with_notionals(1.0).with_fixed_rates(0.03)
    return leg.with_payment_day_counter(_ACT365)


def _cms() -> CmsLeg:
    leg = CmsLeg(_SCHEDULE, EuriborSwapIsdaFixA(Period(10, TimeUnit.Years))).with_notionals(1.0)
    return leg.with_payment_day_counter(_ACT365)


_WITHOUT_PAYMENT_CALENDAR: dict[str, Callable[[], _Leg]] = {
    "Ibor leg": lambda: _ibor().with_payment_calendar(_NONE).with_payment_lag(2).build(),
    "overnight leg": lambda: _overnight(_SCHEDULE, _NONE, 2),
    "multiple resets leg": lambda: _resets().with_payment_calendar(_NONE).with_payment_lag(2).build(),
    "fixed-rate leg": lambda: _fixed().with_payment_calendar(_NONE).with_payment_lag(2).build(),
    "CPI leg": lambda: _cpi().with_payment_calendar(_NONE).build(),
}
_WITH_EX_COUPON: dict[str, Callable[[Period, Calendar], _Leg]] = {
    "Ibor leg": lambda p, c: _ibor().with_ex_coupon_period(p, c, _UNADJUSTED).build(),
    "CMS leg": lambda p, c: _cms().with_ex_coupon_period(p, c, _UNADJUSTED, False).build(),
    "multiple resets leg": lambda p, c: _resets().with_ex_coupon_period(p, c, _UNADJUSTED).build(),
    "fixed-rate leg": lambda p, c: _fixed().with_ex_coupon_period(p, c, _UNADJUSTED).build(),
    "CPI leg": lambda p, c: _cpi().with_ex_coupon_period(p, c, _UNADJUSTED).build(),
}
_EX_COUPON: dict[str, tuple[Period, Calendar]] = {
    "ex-coupon calendar": (Period(5, TimeUnit.Days), TARGET()),
    "no ex-coupon calendar": (Period(5, TimeUnit.Days), _NONE),
    "ex-coupon period of no days": (Period(0, TimeUnit.Days), _NONE),
    "ex-coupon period of no months": (Period(0, TimeUnit.Months), _NONE),
}
_LEGS: dict[str, Callable[[], _Leg]] = {
    "overnight leg without a calendar in the schedule": lambda: _overnight(_DATES, TARGET(), 200),
    "overnight leg without any calendar": lambda: _overnight(_DATES, _NONE, 200),
    "Ibor leg without a calendar in the schedule": lambda: _ibor(_DATES).with_payment_calendar(TARGET()).build(),
    "Ibor leg without any calendar": lambda: _ibor(_DATES).build(),
}


def _make(name: str) -> _Leg:
    if name in _LEGS:
        return _LEGS[name]()
    leg, change = name.split(": ")
    if change == "no payment calendar":
        return _WITHOUT_PAYMENT_CALENDAR[leg]()
    return _WITH_EX_COUPON[leg](*_EX_COUPON[change])


@pytest.mark.parametrize("name", _CASES)
def test_leg(name: str) -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(16, Month.September, 2015)
    expected = _CASES[name]
    if "throws" in expected:
        with pytest.raises(LibraryException) as e:
            _make(name)
        assert str(e.value) == expected["throws"]
        return
    leg = _make(name)
    assert [c.date().serial_number() for c in leg] == expected["paymentDates"]
    assert [c.ex_coupon_date().serial_number() for c in leg] == expected["exCouponDates"]
