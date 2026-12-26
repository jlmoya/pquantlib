"""Past fixings that are stored, missing or asked for a holiday, and what indexes and coupons make of them.

An index may also have its own source of past fixings, which can be out of order.

Reference: ``migration-harness/cpp/probes/java/indexes/past_fixings_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib import qassert
from pquantlib.cashflows.black_overnight_indexed_coupon_pricer import (
    BlackAveragingOvernightIndexedCouponPricer,
    BlackCompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.capped_floored_coupon import CappedFlooredOvernightIndexedCoupon
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, FloatingRateCouponPricer
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.index import Index
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import (
    ConstantOptionletVolatility,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/indexes/past/fixings")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DAYS = {
    "stored": _TODAY - 2,
    "missing": _TODAY - 1,
    "saturday": _TODAY - 4,
    "today": _TODAY,
    "later": _TODAY + 2,
}
_CURVE = FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())
_HALF_YEAR = Period(6, TimeUnit.Months)


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


class _OwnSource(Index):
    """An index with its own source of past fixings; ``None`` is a source that is out of order."""

    value: float | None

    def past_fixing(self, fixing_date: Date) -> float | None:
        qassert.require(self.value is not None, "out of order")
        return self.value


class _OwnEuribor(_OwnSource, Euribor):
    def __init__(self, value: float | None) -> None:
        super().__init__(_HALF_YEAR, _CURVE)
        self.value = value


class _OwnEquity(_OwnSource, EquityIndex):
    def __init__(self, value: float | None, spot: SimpleQuote | None = None) -> None:
        super().__init__("equity", TARGET(), EURCurrency(), _CURVE, None, spot)
        self.value = value


class _OwnSofr(_OwnSource, Sofr):
    def __init__(self, value: float | None) -> None:
        super().__init__(_CURVE)
        self.value = value


def _attempt(f: Callable[[], float | None]) -> object:
    try:
        x = f()
    except LibraryException as e:
        return {"error": str(e)}
    return "null" if x is None else x


def _check(actual: dict[str, object], name: str) -> None:
    expected = _CASES[name]
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        result = actual[key]
        if isinstance(value, float) and isinstance(result, float):
            tolerance.tight(result, value, reason=f"{name}: {key}")
        else:
            assert result == value, f"{name}: {key}"


def _euribor() -> Euribor:
    index = Euribor(_HALF_YEAR, _CURVE)
    index.add_fixing(_DAYS["stored"], 0.011)
    return index


def _swap_spread() -> SwapSpreadIndex:
    ten = EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), _CURVE)
    two = EuriborSwapIsdaFixA(Period(2, TimeUnit.Years), _CURVE)
    ten.add_fixing(_DAYS["stored"], 0.02)
    ten.add_fixing(_DAYS["missing"], 0.021)
    two.add_fixing(_DAYS["stored"], 0.012)
    return SwapSpreadIndex("spread", ten, two, 1.5, -0.5)


def _equity(spot: SimpleQuote | None = None) -> EquityIndex:
    index = EquityIndex("equity", TARGET(), EURCurrency(), _CURVE, None, spot)
    index.add_fixing(_DAYS["stored"], 100.0)
    return index


_INDEXES: dict[str, Callable[[], Index]] = {
    "ibor": _euribor,
    "ibor with its own source": lambda: _OwnEuribor(0.07),
    "ibor with its own source out of order": lambda: _OwnEuribor(None),
    "swap spread": _swap_spread,
    "equity": _equity,
    "equity with spot": lambda: _equity(SimpleQuote(105.0)),
    "equity with its own source": lambda: _OwnEquity(50.0),
    "equity with its own source out of order": lambda: _OwnEquity(None, SimpleQuote(105.0)),
}


@pytest.mark.parametrize("day", _DAYS)
@pytest.mark.parametrize("name", _INDEXES)
def test_index(name: str, day: str) -> None:
    index, d, settings = _INDEXES[name](), _DAYS[day], ObservableSettings()
    actual = {
        "past": _attempt(lambda: index.past_fixing(d)),
        "fixing": _attempt(lambda: index.fixing(d)),
        "forecast": _attempt(lambda: index.fixing(d, True)),
    }
    settings.enforces_todays_historic_fixings = True
    actual["enforced"] = _attempt(lambda: index.fixing(d))
    _check(actual, f"{name}/{day}")


@pytest.mark.parametrize(
    ("day", "month"), [("stored", Month.May), ("missing", Month.June), ("later", Month.September)]
)
def test_inflation_index(day: str, month: Month) -> None:
    index = UKRPI()
    index.add_fixing(Date.from_ymd(1, Month.May, 2015), 258.5)
    d = Date.from_ymd(15, month, 2015)
    actual = {
        "past": _attempt(lambda: index.past_fixing(d)),
        "fixing": _attempt(lambda: index.fixing(d)),
        "past of the yearly rate": _attempt(lambda: YoYInflationIndex.from_underlying(index).past_fixing(d)),
    }
    _check(actual, f"inflation/{day}")


def _rate(coupon: FloatingRateCoupon, pricer: FloatingRateCouponPricer) -> object:
    coupon.set_pricer(pricer)
    return _attempt(coupon.rate)


@pytest.mark.parametrize(
    ("name", "index"),
    [
        ("missing", lambda: Euribor(_HALF_YEAR, _CURVE)),
        ("own source", lambda: _OwnEuribor(0.07)),
        ("own source out of order", lambda: _OwnEuribor(None)),
    ],
)
def test_ibor_coupon(name: str, index: Callable[[], Euribor]) -> None:
    end = Date.from_ymd(16, Month.March, 2016)
    actual = {
        when: _rate(IborCoupon(end, 100.0, _TODAY, end, days, index()), BlackIborCouponPricer())
        for when, days in (("before today", 1), ("today", 0))
    }
    _check(actual, f"ibor coupon/{name}")


@pytest.mark.parametrize("source", ["stored", "own source", "own source out of order"])
@pytest.mark.parametrize("fixings", ["no fixings", "fixings before today", "fixings until today"])
def test_overnight_coupon(fixings: str, source: str) -> None:
    start, end = Date.from_ymd(1, Month.September, 2015), Date.from_ymd(8, Month.September, 2015)
    sofr = Sofr(_CURVE)
    if fixings != "no fixings":
        for d in (start - 7 + i for i in range(_TODAY - (start - 7))):
            if sofr.is_valid_fixing_date(d):
                sofr.add_fixing(d, 0.01)
    if fixings == "fixings until today":
        sofr.add_fixing(_TODAY, 0.012)
    index = sofr if source == "stored" else _OwnSofr(0.07 if source == "own source" else None)
    vol = ConstantOptionletVolatility(
        reference_date=_TODAY, calendar=TARGET(), business_day_convention=BusinessDayConvention.Following,
        volatility=0.2, day_counter=Actual365Fixed(),
    )
    actual: dict[str, object] = {}
    for averaging in (RateAveraging.Compound, RateAveraging.Simple):
        compound = averaging == RateAveraging.Compound
        for to in (end, _TODAY + 7):
            key = f"{'compounded' if compound else 'averaged'} {'in the past' if to == end else 'over today'}"
            coupon = OvernightIndexedCoupon(to, 100.0, start, to, index, averaging_method=averaging)
            pricer = (
                BlackCompoundingOvernightIndexedCouponPricer(vol)
                if compound
                else BlackAveragingOvernightIndexedCouponPricer(vol)
            )
            actual[key] = _rate(coupon, pricer)
            capped = CappedFlooredOvernightIndexedCoupon(coupon, 0.008, None, False, True)
            actual[key + ", capped each day"] = _rate(capped, pricer)
    _check(actual, f"overnight coupon/{fixings}/{source}")
