"""Every argument of the leg of year-on-year inflation coupons, and those that it refuses.

Reference: ``migration-harness/cpp/probes/java/cashflows/yoy_inflation_leg_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.capflored_inflation_coupon import CappedFlooredYoYInflationCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon
from pquantlib.cashflows.yoy_inflation_coupon_pricer import BlackYoYInflationCouponPricer
from pquantlib.cashflows.yoy_inflation_leg import YoYInflationLeg
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.inflation.constant_yoy_optionlet_volatility import (
    ConstantYoYOptionletVolatility,
)
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar, EmptyCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/cashflows/yoy/inflation/leg")["cases"]}
_ACT365 = Actual365Fixed()
_LAG = Period(3, TimeUnit.Months)
_YEAR = Period(1, TimeUnit.Years)
_FLAT = InterpolationType.Flat
_UNADJUSTED = BusinessDayConvention.Unadjusted
_REGULAR = Schedule.from_rule(
    Date.from_ymd(16, Month.March, 2012), Date.from_ymd(16, Month.March, 2015), _YEAR, TARGET(), _UNADJUSTED,
    _UNADJUSTED, DateGeneration.Forward, False,
)
_IRREGULAR = Schedule(
    [
        Date.from_ymd(20, Month.June, 2011), Date.from_ymd(16, Month.March, 2012),
        Date.from_ymd(16, Month.March, 2013), Date.from_ymd(15, Month.May, 2014),
    ],
    calendar=TARGET(), convention=BusinessDayConvention.ModifiedFollowing, termination_date_convention=_UNADJUSTED,
    tenor=_YEAR, rule=DateGeneration.Forward, end_of_month=False, is_regular=[False, True, False],
)
_FOUR = [0.02] * 4


def _index() -> YoYInflationIndex:
    rpi = UKRPI()
    fixing = 230.0
    d = Date.from_ymd(1, Month.January, 2010)
    while d < Date.from_ymd(1, Month.August, 2015):
        rpi.add_fixing(d, fixing)
        fixing += 1.7 if int(d.month()) % 3 == 0 else 0.4
        d = d + Period(1, TimeUnit.Months)
    return YoYInflationIndex.from_underlying(rpi)


def _pricer() -> BlackYoYInflationCouponPricer:
    return BlackYoYInflationCouponPricer(None, ConstantYoYOptionletVolatility(
        vol=0.1, settlement_days=0, calendar=TARGET(), business_day_convention=BusinessDayConvention.ModifiedFollowing,
        day_counter=_ACT365, observation_lag=_LAG, frequency=Frequency.Monthly, index_is_interpolated=False,
    ))


def _bare(calendar: Calendar | None = None) -> YoYInflationLeg:
    return YoYInflationLeg(_REGULAR, calendar or TARGET(), _index(), _LAG, _FLAT)


def _leg(schedule: Schedule = _REGULAR, interpolation: InterpolationType = _FLAT) -> YoYInflationLeg:
    leg = YoYInflationLeg(schedule, TARGET(), _index(), _LAG, interpolation)
    return leg.with_notionals(100.0).with_payment_day_counter(_ACT365)


_LEGS: dict[str, Callable[[], YoYInflationLeg]] = {
    "plain": _leg,
    "irregular periods": lambda: _leg(_IRREGULAR),
    "linear interpolation": lambda: _leg(_REGULAR, InterpolationType.Linear),
    "payment adjustment": lambda: _leg().with_payment_adjustment(BusinessDayConvention.Preceding),
    "one of each": lambda: (
        _leg().with_gearings(0.5).with_spreads(0.01).with_fixing_days(2).with_caps(0.03).with_floors(0.01)
    ),
    "several notionals": lambda: _leg().with_notionals([100.0, 80.0]),
    "several gearings, spreads and fixing days": lambda: (
        _leg().with_gearings([1.0, 0.0, 2.0]).with_spreads([0.001, 0.002]).with_fixing_days([1, 2, 3])
    ),
    "cap": lambda: _leg().with_caps(0.03),
    "floor": lambda: _leg().with_floors(0.035),
    "caps of some coupons": lambda: _leg().with_caps([0.03, None]).with_floors([None, None, 0.01]),
    "negative gearing": lambda: _leg().with_gearings(-1.0).with_spreads(0.05).with_caps(0.03).with_floors(0.01),
    "no gearing": lambda: (
        _leg(_IRREGULAR).with_gearings(0.0).with_spreads([0.005, 0.02, 0.05]).with_caps(0.03).with_floors(0.01)
    ),
    "no gearing, no spread": lambda: _leg().with_gearings(0.0),
    "no arguments": _bare,
    "no day counter": lambda: _bare().with_notionals(100.0),
    "no notional": lambda: _bare().with_payment_day_counter(_ACT365),
    "too many notionals": lambda: _leg().with_notionals(_FOUR),
    "too many gearings": lambda: _leg().with_gearings(_FOUR),
    "too many spreads": lambda: _leg().with_spreads(_FOUR),
    "too many caps": lambda: _leg().with_caps(_FOUR),
    "too many floors": lambda: _leg().with_floors(_FOUR),
    "too many fixing days": lambda: _leg().with_fixing_days([0, 1, 2, 3]),
    "cap below the floor": lambda: _leg().with_caps(0.01).with_floors(0.0234567),
    "no payment calendar": lambda: _bare(EmptyCalendar()).with_notionals(100.0).with_payment_day_counter(_ACT365),
}


def _rate(coupon: Coupon) -> float | str:
    try:
        return coupon.rate()
    except LibraryException as e:
        return str(e)


def _describe(flow: CashFlow) -> dict[str, Any]:
    assert isinstance(flow, Coupon)
    result: dict[str, Any] = {
        "date": flow.date().serial_number(),
        "nominal": flow.nominal(),
        "start": flow.accrual_start_date().serial_number(),
        "end": flow.accrual_end_date().serial_number(),
        "referenceStart": flow.reference_period_start().serial_number(),
        "referenceEnd": flow.reference_period_end().serial_number(),
        "rate": _rate(flow),
    }
    if isinstance(flow, YoYInflationCoupon):
        result |= {
            "fixingDays": flow.fixing_days(),
            "gearing": flow.gearing(),
            "spread": flow.spread(),
            "interpolation": int(flow.interpolation()),
        }
    if isinstance(flow, CappedFlooredYoYInflationCoupon):
        flow.set_pricer(_pricer())
        result |= {"type": "capped", "cap": flow.cap(), "floor": flow.floor(), "rate with a pricer": _rate(flow)}
    else:
        result["type"] = "fixed" if isinstance(flow, FixedRateCoupon) else "plain"
    return result


@pytest.mark.parametrize("name", _CASES)
def test_leg(name: str) -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(16, Month.September, 2015)
    expected = _CASES[name]
    if "throws" in expected:
        with pytest.raises(LibraryException) as e:
            _LEGS[name]().build()
        assert str(e.value) == expected["throws"]
        return
    for flow, coupon in zip(_LEGS[name]().build(), expected["coupons"], strict=True):
        actual = _describe(flow)
        assert actual.keys() == coupon.keys()
        for key, value in coupon.items():
            if key.startswith("rate") and isinstance(value, float):
                tolerance.tight(actual[key], value, reason=key)
            else:
                assert actual[key] == value, key
