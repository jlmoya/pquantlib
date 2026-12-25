"""Which fixing an interest-rate index and an Ibor coupon use, and whom a new fixing reaches.

C++ probe: migration-harness/cpp/probes/v143_indexes_fixings/probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCoupon
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.cashflows.digital_ibor_coupon import DigitalIborCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.stripped_capped_floored_coupon import StrippedCappedFlooredCoupon
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.indexes.ibor.euribor import Euribor3M, Euribor6M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.indexes.inflation.eu_hicp import EUHICP
from pquantlib.instruments.make_vanilla_swap import make_vanilla_swap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.position import PositionType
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

_REFERENCE: dict[str, Any] = load("v143/indexes/fixings")
_TODAY = Date.from_ymd(17, Month.January, 2024)
_SIX_MONTHS = Period(6, TimeUnit.Months)


def _coupon(index: IborIndex, fixing_date: Date) -> IborCoupon:
    start = index.fixing_calendar().advance(fixing_date, index.fixing_days(), TimeUnit.Days)
    coupon = IborCoupon(start + _SIX_MONTHS, 100.0, start, start + _SIX_MONTHS, index.fixing_days(), index)
    coupon.set_pricer(BlackIborCouponPricer())
    return coupon


@pytest.mark.parametrize("name", ["Euribor6M", "Sofr"])
@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize("stored", [False, True])
def test_fixing_follows_the_evaluation_date(name: str, enforce: bool, stored: bool) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    curve = FlatForward.from_rate(Date.from_ymd(10, Month.January, 2024), 0.005, Actual365Fixed())
    index: IborIndex = Euribor6M(curve) if name == "Euribor6M" else Sofr(curve)
    rows = [
        r
        for r in _REFERENCE["fixings"]
        if (r["index"], r["enforce_todays_fixing"], r["stored"]) == (name, enforce, stored)
    ]
    assert len(rows) == 6
    index.clear_fixings()
    if stored:
        for row in rows:
            d = Date(row["date"])
            if index.is_valid_fixing_date(d):
                index.add_fixing(d, 0.01 + 0.001 * d.day_of_month())
    settings.enforces_todays_historic_fixings = enforce
    for row in rows:
        d = Date(row["date"])
        _check(row, "fixing", lambda d=d: index.fixing(d))
        _check(row, "fixing_forecast_today", lambda d=d: index.fixing(d, True))
        _check(row, "coupon_fixing", lambda d=d: _coupon(index, d).index_fixing())


@pytest.mark.parametrize("row", _REFERENCE["digital"])
def test_digital_coupon_fixing_today(row: dict[str, Any]) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    index = Euribor6M(FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed()))
    if row["stored"]:
        index.add_fixing(_TODAY, 0.035)
    settings.enforces_todays_historic_fixings = row["enforce_todays_fixing"]
    underlying = _coupon(index, _TODAY)
    coupon = DigitalIborCoupon(underlying, 0.03, PositionType.Long, False, 0.01)
    volatility = ConstantOptionletVolatility(
        reference_date=_TODAY - 1,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        volatility=0.2,
        day_counter=Actual365Fixed(),
    )
    coupon.set_pricer(BlackIborCouponPricer(volatility))
    _check(row, "rate", coupon.rate)


def test_a_coupon_follows_the_one_it_wraps() -> None:
    ObservableSettings().evaluation_date = _TODAY
    index = Euribor6M(FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed()))
    underlying = _coupon(index, _TODAY + 1)
    capped = CappedFlooredCoupon(underlying, 0.03)
    wrappers = [capped, StrippedCappedFlooredCoupon(capped), DigitalIborCoupon(underlying, 0.03)]
    counters = [_Counter(c) for c in wrappers]
    underlying.set_pricer(BlackIborCouponPricer())
    assert all(c.take() > 0 for c in counters)


def _check(row: dict[str, Any], key: str, actual: Callable[[], float]) -> None:
    if row[key] == "error":
        with pytest.raises(LibraryException):
            actual()
    else:
        tolerance.tight(actual(), row[key], reason=f"{key} of {row}")


class _Counter:
    def __init__(self, observable: Observable) -> None:
        self.count = 0
        observable.register_with(self)

    def update(self) -> None:
        self.count += 1

    def take(self) -> int:
        result, self.count = self.count, 0
        return result


def test_changes_reach_the_observers() -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    rate = SimpleQuote(0.03)
    curve = FlatForward(_TODAY, rate, Actual365Fixed())
    index = Euribor6M(curve)
    twin = Euribor6M()
    pricer = BlackIborCouponPricer()
    start = Date.from_ymd(19, Month.January, 2024)
    coupon = IborCoupon(start + _SIX_MONTHS, 100.0, start, start + _SIX_MONTHS, 2, index)
    coupon.set_pricer(pricer)
    swap = make_vanilla_swap(Period(5, TimeUnit.Years), index, 0.03)
    other = Euribor3M(curve)
    subjects: dict[str, Observable] = {
        "index": index, "twin": twin, "other": other, "coupon": coupon, "swap": swap,
    }
    counters = {key: _Counter(subject) for key, subject in subjects.items()}

    def invalid_fixing() -> None:
        with pytest.raises(LibraryException, match="At least one invalid fixing provided"):
            twin.add_fixing(Date.from_ymd(13, Month.January, 2024), 0.031)

    def next_day() -> None:
        settings.evaluation_date = _TODAY + 1

    changes: dict[str, Callable[[], object]] = {
        "add_fixing": lambda: index.add_fixing(Date.from_ymd(16, Month.January, 2024), 0.031),
        "add_fixings": lambda: twin.add_fixings(
            [Date.from_ymd(11, Month.January, 2024), Date.from_ymd(12, Month.January, 2024)], [0.032, 0.033]
        ),
        "add_invalid_fixing": invalid_fixing,
        "clear_fixings": index.clear_fixings,
        "clear_histories": IndexManager().clear_histories,
        "set_quote": lambda: rate.set_value(0.04),
        "update_pricer": pricer.update,
        "set_evaluation_date": next_day,
    }
    assert changes.keys() == _REFERENCE["notifications"].keys()
    for name, change in changes.items():
        coupon.amount()
        swap.npv()
        for counter in counters.values():
            counter.take()
        change()
        # how often C++ notifies depends on what the lazy objects had calculated: compare whether it does
        actual = {key: counter.take() > 0 for key, counter in counters.items()}
        assert actual == {k: bool(v) for k, v in _REFERENCE["notifications"][name].items()}, name


def test_a_stored_fixing_changes_the_value_of_a_swap() -> None:
    """The swap is recalculated: before, it kept the value it had without the fixing."""
    ObservableSettings().evaluation_date = _TODAY
    index = Euribor6M(FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed()))
    swap = make_vanilla_swap(Period(5, TimeUnit.Years), index, 0.03, effective_date=_TODAY + 2)
    before = swap.npv()
    index.add_fixing(_TODAY, 0.05)
    after = swap.npv()
    fresh = make_vanilla_swap(Period(5, TimeUnit.Years), index, 0.03, effective_date=_TODAY + 2)
    assert after != before
    assert after == fresh.npv()


def test_equity_and_inflation_indexes_pass_on_a_new_fixing() -> None:
    """# C++ parity: equityindex.cpp:47-48, inflationindex.cpp:132-133."""
    equity = EquityIndex("eq", TARGET(), EURCurrency())
    inflation = EUHICP()
    counters = [_Counter(equity), _Counter(inflation)]
    equity.add_fixing(_TODAY, 100.0)
    inflation.add_fixing(Date.from_ymd(1, Month.December, 2023), 120.0)
    assert [c.take() for c in counters] == [1, 1]
    ObservableSettings().evaluation_date = _TODAY
    assert [c.take() for c in counters] == [1, 1]
