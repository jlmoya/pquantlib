"""What coupons and their pricers refuse, and which pricer decides about the period of an Ibor fixing.

Reference: ``migration-harness/cpp/probes/java/cashflows/coupon_messages_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.black_overnight_indexed_coupon_pricer import (
    BlackAveragingOvernightIndexedCouponPricer,
    BlackCompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/cashflows/coupon/messages")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_END = Date.from_ymd(30, Month.October, 2015)
_PAST = Date.from_ymd(30, Month.July, 2015)


def _names(kind: str) -> list[str]:
    return [name.removeprefix(kind) for name in _CASES if name.startswith(kind)]


def _curve() -> FlatForward:
    ObservableSettings().evaluation_date = _TODAY
    return FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())


def _overnight() -> IborIndex:
    """The 30th and the 31st are the same day for its day counter."""
    return IborIndex(
        "Bond", Period(1, TimeUnit.Days), 0, EURCurrency(), NullCalendar(), BusinessDayConvention.Following, False,
        Thirty360(Convention.BondBasis), _curve(),
    )


def _one_day(start: Date) -> IborCoupon:
    coupon = IborCoupon(
        start + 1, 100.0, start, start + 1, 0, _overnight(), day_counter=Actual365Fixed()
    )
    coupon.set_pricer(BlackIborCouponPricer())
    return coupon


def _on_coupon(averaging: RateAveraging = RateAveraging.Compound) -> OvernightIndexedCoupon:
    return OvernightIndexedCoupon(
        Date.from_ymd(18, Month.December, 2015), 100.0, Date.from_ymd(16, Month.October, 2015),
        Date.from_ymd(16, Month.December, 2015), Eonia(_curve()), averaging_method=averaging,
    )


def _caplet(averaging: RateAveraging, volatility: bool, effective: bool, daily: bool) -> float:
    coupon = _on_coupon(averaging)
    vol = ConstantOptionletVolatility(
        volatility=0.2, reference_date=_TODAY, calendar=TARGET(), business_day_convention=BusinessDayConvention.Following,
        day_counter=Actual365Fixed(),
    )
    kind = (
        BlackCompoundingOvernightIndexedCouponPricer
        if averaging == RateAveraging.Compound
        else BlackAveragingOvernightIndexedCouponPricer
    )
    pricer = kind(vol if volatility else None, effective)
    pricer.initialize(coupon)
    return pricer.caplet_rate(0.02, daily)


_REFUSE: dict[str, Callable[[], object]] = {
    "cash flow without date": lambda: SimpleCashFlow(100.0, Date()),
    "forecast over no time": lambda: _overnight().fixing(_END),
    "coupon over no time": lambda: _one_day(_END).rate(),
    "fixing of a coupon over no time": lambda: _one_day(_END).index_fixing(),
    "value date of a coupon over no time": lambda: _one_day(_END).fixing_value_date(),
    "maturity date of a coupon over no time": lambda: _one_day(_END).fixing_maturity_date(),
    "fixed coupon over no time": lambda: _one_day(_PAST).index_fixing(),
    "missing fixing": lambda: _one_day(_PAST - 1).index_fixing(),
    "coupon without pricer": lambda: IborCoupon(
        _END + 1, 100.0, _END, _END + 1, 0, _overnight()
    ).fixing_value_date(),
    "pricer of another coupon": lambda: BlackIborCouponPricer().initialize(_on_coupon()),
}
for _name, _averaging in (("compounded ", RateAveraging.Compound), ("averaged ", RateAveraging.Simple)):
    for _case, _arguments in {
        "caplet without volatility": (False, False, False),
        "daily caplet without volatility": (False, False, True),
        "daily caplet of an effective volatility": (True, True, True),
        "caplet": (True, False, True),
    }.items():
        _REFUSE[_name + _case] = lambda a=_averaging, x=_arguments: _caplet(a, *x)


@pytest.mark.parametrize("name", _names("refused: "))
def test_refusals_match_cpp(name: str) -> None:
    message = "none"
    try:
        _REFUSE[name]()
    except LibraryException as e:
        message = str(e)
    assert message == _CASES[f"refused: {name}"]


def _pricer(indexed: bool) -> BlackIborCouponPricer:
    return BlackIborCouponPricer(use_indexed_coupons=indexed)


def _another_later(coupon: IborCoupon) -> None:
    coupon.fixing_end_date()
    _pricer(True).initialize(coupon)


def _another_given(coupon: IborCoupon) -> None:
    coupon.fixing_end_date()
    coupon.set_pricer(_pricer(True))


_CHANGES: dict[str, Callable[[IborCoupon], object]] = {
    "own pricer": lambda _: None,
    "another pricer first": lambda c: _pricer(True).initialize(c),
    "another pricer later": _another_later,
    "given another pricer": _another_given,
}


@pytest.mark.parametrize("name", _names("period: "))
def test_period_of_the_fixing_matches_cpp(name: str) -> None:
    """A coupon keeps the dates that it got from the first pricer that asked, until it is given one."""
    coupon = IborCoupon(
        Date.from_ymd(16, Month.March, 2016), 100.0, Date.from_ymd(16, Month.December, 2015),
        Date.from_ymd(16, Month.March, 2016), 2, Euribor(Period(6, TimeUnit.Months), _curve()),
    )
    coupon.set_pricer(_pricer(False))
    _CHANGES[name](coupon)
    expected = _CASES[f"period: {name}"]
    assert coupon.fixing_end_date().serial_number() == expected["end"]
    assert coupon.fixing_maturity_date().serial_number() == expected["maturity"]
    tolerance.tight(coupon.spanning_time(), expected["time"])
    tolerance.tight(coupon.spanning_time_index_maturity(), expected["index time"])
    tolerance.tight(coupon.index_fixing(), expected["fixing"])
