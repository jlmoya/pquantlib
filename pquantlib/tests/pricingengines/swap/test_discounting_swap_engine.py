"""DiscountingSwapEngine for every choice of settlement date, NPV date and settlement-date flows, against C++.

C++ probes: migration-harness/cpp/probes/java/pricingengines/swap/discounting_swap_engine_probe.cpp and
migration-harness/cpp/probes/v143_inst_swapengine/probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.swap import Swap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.cpp_text import with_iso_dates
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/pricingengines/swap/discounting/swap/engine")["cases"]
_OWN: dict[str, Any] = load("v143/inst/swapengine")
_START = Date.from_ymd(15, Month.March, 2025)
_NONE = 9999
_INCLUDE = {-1: None, 0: False, 1: True}
_UNADJUSTED = BusinessDayConvention.Unadjusted


def _legs() -> list[list[CashFlow]]:
    end = _START + Period(2, TimeUnit.Years)
    semiannual, quarterly = (
        Schedule.from_rule(
            _START,
            end,
            Period(months, TimeUnit.Months),
            NullCalendar(),
            _UNADJUSTED,
            _UNADJUSTED,
            DateGeneration.Backward,
            False,
        )
        for months in (6, 3)
    )
    first = (
        FixedRateLeg(semiannual)
        .with_notionals(1000.0)
        .with_coupon_rates(0.05, Thirty360(Convention.BondBasis))
        .with_ex_coupon_period(Period(10, TimeUnit.Days), NullCalendar(), _UNADJUSTED)
        .build()
    )
    second = FixedRateLeg(quarterly).with_notionals(1200.0).with_coupon_rates(0.03, Actual365Fixed()).build()
    return [first, [*second, SimpleCashFlow(7.5, end)]]


def _curve(today: Date) -> FlatForward:
    return FlatForward.from_rate(today, 0.04, Actual365Fixed())


def _swap(reference: Date, inputs: dict[str, Any]) -> Swap:
    def shifted(days: int) -> Date | None:
        return None if days == _NONE else reference + days

    swap = Swap.from_multi(_legs(), [True, False])
    swap.set_pricing_engine(
        DiscountingSwapEngine(
            _curve(reference),
            _INCLUDE[inputs["include"]],
            shifted(inputs["settlement"]),
            shifted(inputs["npv"]),
        )
    )
    return swap


def _check(actual: Callable[[], float], expected: float | str) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException, match=r"not (available|provided)"):
            actual()
    else:
        tolerance.tight(actual(), expected)


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_results(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]
    ObservableSettings().evaluation_date = Date(inputs["evaluation"])
    swap = _swap(Date(inputs["reference"]), inputs)
    if "error" in expected:
        with pytest.raises(LibraryException) as error:
            swap.npv()
        assert str(error.value) == with_iso_dates(expected["error"])
        return
    _check(swap.npv, expected["npv"])
    _check(swap.error_estimate, expected["error_estimate"])
    assert swap.valuation_date().serial_number() == expected["valuation_date"]
    _check(swap.npv_date_discount, expected["npv_date_discount"])
    for i, leg in enumerate(expected["legs"]):
        _check(lambda i=i: swap.leg_npv(i), leg["npv"])
        _check(lambda i=i: swap.leg_bps(i), leg["bps"])
        _check(lambda i=i: swap.start_discounts(i), leg["start_discount"])
        _check(lambda i=i: swap.end_discounts(i), leg["end_discount"])


@pytest.fixture
def today() -> Date:
    today = Date.from_ymd(17, Month.January, 2024)
    ObservableSettings().evaluation_date = today
    return today


def test_an_empty_leg(today: Date) -> None:
    swap = Swap.from_multi([[], [SimpleCashFlow(5.0, today + Period(1, TimeUnit.Years))]], [True, False])
    swap.set_pricing_engine(DiscountingSwapEngine(_curve(today)))
    expected = _OWN["empty_leg"]
    tolerance.tight(swap.npv(), expected["npv"])
    for i in range(2):
        results = [swap.leg_npv, swap.leg_bps, swap.start_discounts, swap.end_discounts]
        for result, value in zip(results, expected[f"leg_{i}"], strict=True):
            _check(lambda result=result, i=i: result(i), value)


def test_the_error_names_the_leg(today: Date) -> None:
    curve = _curve(today)
    start, end = today - Period(1, TimeUnit.Months), today + Period(5, TimeUnit.Months)
    coupon = IborCoupon(end, 100.0, start, end, 2, Euribor6M(curve))
    coupon.set_pricer(BlackIborCouponPricer())
    swap = Swap.from_legs([SimpleCashFlow(5.0, today + Period(1, TimeUnit.Years))], [coupon])
    swap.set_pricing_engine(DiscountingSwapEngine(curve))
    with pytest.raises(LibraryException) as error:
        swap.npv()
    assert str(error.value) == with_iso_dates(_OWN["failing_leg"])


def test_flows_on_the_settlement_date_follow_the_settings_unless_given(today: Date) -> None:
    for name, include in (("left_out", False), ("included", True)):
        ObservableSettings().include_reference_date_events = include
        swap = Swap.from_legs(
            [SimpleCashFlow(5.0, today)], [SimpleCashFlow(7.0, today + Period(1, TimeUnit.Years))]
        )
        swap.set_pricing_engine(DiscountingSwapEngine(_curve(today)))
        tolerance.tight(swap.npv(), _OWN["flow_today"][name])
