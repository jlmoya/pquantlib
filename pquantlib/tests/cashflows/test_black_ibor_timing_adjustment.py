"""Rates and prices of ``BlackIborCouponPricer`` for each time of payment, against C++.

Reference: ``migration-harness/cpp/probes/java/cashflows/black_ibor_timing_adjustment_probe.cpp``.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, IborCouponPricer, TimingAdjustment
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/cashflows/black/ibor/timing/adjustment")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_START = Date.from_ymd(18, Month.September, 2017)
_END = Date.from_ymd(19, Month.March, 2018)
_LATE = Date.from_ymd(18, Month.June, 2018)
_PAYMENTS: dict[str, tuple[Date, bool]] = {
    "on_time": (_END, False),
    "late": (_LATE, False),
    "within": (Date.from_ymd(18, Month.December, 2017), False),
    "at_start": (_START, False),
    "early": (Date.from_ymd(18, Month.July, 2017), False),
    "arrears": (_END, True),
    "arrears_late": (_LATE, True),
    "arrears_very_late": (Date.from_ymd(19, Month.December, 2018), True),
}
_BLACK, _BIVARIATE = TimingAdjustment.Black76, TimingAdjustment.BivariateLognormal


def _volatility(vol: float, kind: VolatilityType, shift: float = 0.0) -> ConstantOptionletVolatility:
    return ConstantOptionletVolatility(
        volatility=vol,
        business_day_convention=BusinessDayConvention.Following,
        day_counter=Actual365Fixed(),
        reference_date=_TODAY,
        calendar=TARGET(),
        volatility_type=kind,
        displacement=shift,
    )


def _euribor(*, curve: bool = True) -> Euribor:
    return Euribor(Period(6, TimeUnit.Months), FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed()) if curve else None)


def _coupon(payment: Date, in_arrears: bool, index: Euribor, start: Date = _START, end: Date = _END) -> IborCoupon:
    return IborCoupon(
        payment, 1000.0, start, end, 2, index, 1.5, 0.002, day_counter=Actual360(), is_in_arrears=in_arrears
    )


def _case(name: str) -> tuple[IborCoupon, BlackIborCouponPricer]:
    lognormal = _volatility(0.3, VolatilityType.ShiftedLognormal)
    if name == "no_volatility_in_advance":
        return _coupon(_END, False, _euribor()), BlackIborCouponPricer()
    if name == "no_volatility_in_arrears":
        return _coupon(_END, True, _euribor()), BlackIborCouponPricer()
    if name == "no_correlation":
        return _coupon(_LATE, False, _euribor()), BlackIborCouponPricer(lognormal, _BIVARIATE, None)
    if name == "no_correlation_black":
        return _coupon(_END, True, _euribor()), BlackIborCouponPricer(lognormal, _BLACK, None)
    if name == "no_curve":
        return _coupon(_END, True, _euribor(curve=False)), BlackIborCouponPricer(lognormal)
    if name == "fixed_in_arrears":
        index, end = _euribor(), Date.from_ymd(14, Month.September, 2015)
        index.add_fixing(Date.from_ymd(10, Month.September, 2015), 0.031)
        coupon = _coupon(end, True, index, Date.from_ymd(16, Month.March, 2015), end)
        return coupon, BlackIborCouponPricer(lognormal)
    payment, kind = name.rsplit("_", 1)
    pricer = {
        "black": lambda: BlackIborCouponPricer(lognormal),
        "bivariate": lambda: BlackIborCouponPricer(lognormal, _BIVARIATE),
        "correlation": lambda: BlackIborCouponPricer(
            _volatility(0.2, VolatilityType.ShiftedLognormal, 0.01), _BIVARIATE, SimpleQuote(0.6)
        ),
        "normal": lambda: BlackIborCouponPricer(_volatility(0.008, VolatilityType.Normal), _BIVARIATE, 0.6),
    }[kind]()
    return _coupon(*_PAYMENTS[payment], _euribor()), pricer


@pytest.mark.parametrize("name", sorted(_CASES))
def test_against_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    coupon, pricer = _case(name)
    coupon.set_pricer(pricer)
    pricer.initialize(coupon)
    calculations = {
        "swapletRate": pricer.swaplet_rate,
        "swapletPrice": pricer.swaplet_price,
        "capletRate": lambda: pricer.caplet_rate(0.035),
        "capletPrice": lambda: pricer.caplet_price(0.035),
        "floorletRate": lambda: pricer.floorlet_rate(0.028),
        "floorletPrice": lambda: pricer.floorlet_price(0.028),
    }
    assert set(calculations) == set(_CASES[name])
    for what, calculate in calculations.items():
        expected = _CASES[name][what]
        if isinstance(expected, str):
            with pytest.raises(LibraryException) as refusal:
                calculate()
            assert str(refusal.value) == expected, what
        else:
            tolerance.tight(calculate(), expected)


def test_the_correlation_notifies() -> None:
    class Flag:
        up = False

        def update(self) -> None:
            self.up = True

    correlation, flag = SimpleQuote(0.6), Flag()
    pricer = BlackIborCouponPricer(None, _BIVARIATE, correlation)
    pricer.register_with(flag)
    correlation.set_value(0.7)
    assert flag.up


def test_the_base_class_is_abstract() -> None:
    assert inspect.isabstract(IborCouponPricer)
