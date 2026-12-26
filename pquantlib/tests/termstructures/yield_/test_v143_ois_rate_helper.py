"""OISRateHelper: dates, pillars, implied quotes and bootstrapped curves.

Probe source: migration-harness/cpp/probes/v143_ts_oishelper/probe.cpp
Reference:    migration-harness/references/v143/ts/oishelper.json
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, FloatingRateCouponPricer
from pquantlib.cashflows.overnight_indexed_coupon_pricer import (
    ArithmeticAveragedOvernightIndexedCouponPricer,
    CompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.sonia import Sonia
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import PillarChoice
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.ois_rate_helper import OISRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.testing import reference_reader
from pquantlib.testing.tolerance import custom, tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/ts/oishelper")
_TODAY = Date.from_ymd(23, Month.November, 2021)
_CASES = {**_REF["helpers"], **_REF["pillars"]}


@pytest.fixture(autouse=True)
def stored_fixings() -> Iterator[None]:
    ObservableSettings().evaluation_date = _TODAY
    index = Sofr()
    index.clear_fixings()
    for serial, value in _REF["fixings"]:
        index.add_fixing(Date(serial), value)
    yield
    index.clear_fixings()
    ObservableSettings().evaluation_date = None


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual360())


def _date(serial: int | None) -> Date | None:
    return None if serial is None else Date(serial)


def _period(value: list[int]) -> Period:
    return Period(value[0], TimeUnit(value[1]))


def _calendar(name: str | None) -> Calendar | None:
    calendars: list[Calendar] = [TARGET(), UnitedKingdom()]
    return None if name is None else next(c for c in calendars if c.name() == name)


def _pricer(name: str | None) -> FloatingRateCouponPricer | None:
    match name:
        case "takada":
            return ArithmeticAveragedOvernightIndexedCouponPricer(0.02, 0.15, True)
        case "convexity":
            return ArithmeticAveragedOvernightIndexedCouponPricer(0.02, 0.15, False)
        case "compounding":
            return CompoundingOvernightIndexedCouponPricer()
        case "ibor":
            return BlackIborCouponPricer()
        case _:
            return None


def _fixed_day_count(name: str | None) -> DayCounter | None:
    if name is None:
        return None
    day_counter = Thirty360(Convention.BondBasis)
    assert day_counter.name() == name
    return day_counter


def _helper(inputs: dict[str, Any], spread: Quote | None = None) -> OISRateHelper:
    """Pass the arguments in the order of the C++ constructors."""
    index: OvernightIndex = Sonia() if inputs["index"] == "Sonia" else Sofr()
    fixed_frequency = inputs["fixed_frequency"]
    first = (
        inputs["rate"],
        index,
        _flat(0.0350) if inputs["discount"] else None,
        inputs["telescopic"],
        inputs["lag"],
        BusinessDayConvention(inputs["payment_convention"]),
        Frequency(inputs["frequency"]),
        _calendar(inputs["payment_calendar"]),
    )
    last = (
        spread if spread is not None else inputs["spread"],
        PillarChoice(inputs["pillar"]),
        _date(inputs["custom_pillar"]),
        RateAveraging.Simple if inputs["simple"] else RateAveraging.Compound,
        inputs["end_of_month"],
        None if fixed_frequency is None else Frequency(fixed_frequency),
        _calendar(inputs["fixed_calendar"]),
        inputs["lookback"],
        inputs["lockout"],
        inputs["shift"],
        _pricer(inputs["pricer"]),
        DateGeneration(inputs["rule"]),
        _calendar(inputs["overnight_calendar"]),
        BusinessDayConvention(inputs["convention"]),
        _fixed_day_count(inputs["fixed_day_count"]),
    )
    if inputs["start"] is not None:
        return OISRateHelper.from_dates(Date(inputs["start"]), Date(inputs["end"]), *first, *last)
    return OISRateHelper(
        inputs["settlement_days"],
        _period(inputs["tenor"]),
        *first,
        _period(inputs["forward_start"]),
        *last,
    )


def _dates(helper: OISRateHelper) -> list[int]:
    dates = [
        helper.earliest_date(),
        helper.maturity_date(),
        helper.latest_relevant_date(),
        helper.latest_date(),
        helper.pillar_date(),
    ]
    return [d.serial_number() for d in dates]


@pytest.mark.parametrize("key", [k for k, ref in _CASES.items() if "error" not in ref])
def test_dates_and_implied_quote(key: str) -> None:
    ref = _CASES[key]
    helper = _helper(ref["inputs"])
    assert _dates(helper) == ref["dates"]
    helper.set_term_structure(_flat(0.0200))
    swap = helper.swap()
    assert [cf.date().serial_number() for cf in swap.fixed_leg()] == ref["fixed_payments"]
    assert [cf.date().serial_number() for cf in swap.overnight_leg()] == ref["overnight_payments"]
    tight(helper.implied_quote(), ref["implied"])


@pytest.mark.parametrize("key", [k for k, ref in _CASES.items() if "error" in ref])
def test_errors(key: str) -> None:
    ref = _CASES[key]
    with pytest.raises(LibraryException) as error:
        _helper(ref["inputs"]).implied_quote()
    assert str(error.value) == ref["error"]


def test_custom_pillar_needs_a_date() -> None:
    inputs = {**_CASES["custom"]["inputs"], "custom_pillar": None}
    with pytest.raises(LibraryException, match="pillar date"):
        _helper(inputs)


def test_spread_quote_is_read_when_pricing() -> None:
    spread = SimpleQuote(0.0)
    helper = _helper(_CASES["default"]["inputs"], spread)
    notified: list[bool] = []

    class _Watcher:
        def update(self) -> None:
            notified.append(True)

    watcher = _Watcher()
    helper.register_with(watcher)
    helper.set_term_structure(_flat(0.0200))
    before, after = _REF["quotes"]
    tight(helper.implied_quote(), before)
    spread.set_value(0.0025)
    assert notified
    tight(helper.implied_quote(), after)


def test_only_a_helper_given_a_tenor_follows_the_evaluation_date() -> None:
    ref = _REF["moved"]
    inputs = _CASES["default"]["inputs"]
    relative = _helper(inputs)
    dated = _helper({**inputs, "start": 44526, "end": 45256})
    assert _dates(dated)[0] == ref["dated"]["dates"][0]
    ObservableSettings().evaluation_date = Date(ref["today"])
    assert _dates(relative) == ref["relative"]["dates"]
    assert _dates(dated) == ref["dated"]["dates"]


@pytest.mark.parametrize("key", list(_REF["bootstrap"]))
def test_bootstrap(key: str) -> None:
    ref = _REF["bootstrap"][key]
    helpers = [
        _helper({**ref["inputs"], "tenor": tenor, "end": end, "rate": rate})
        for tenor, end, rate in ref["quotes"]
    ]
    curve = PiecewiseYieldCurve(Discount, _TODAY, helpers, Actual360())
    assert [d.serial_number() for d in curve.dates()] == [node[0] for node in ref["nodes"]]
    for serial, discount in ref["nodes"]:
        tight(curve.discount(Date(serial)), discount)
    for helper, (_, _, rate) in zip(helpers, ref["quotes"], strict=True):
        custom(
            helper.implied_quote(), rate, abs_tol=1e-12, rel_tol=0.0,
            reason="the solver stops at 1e-12 on the discount: C++ is off by up to 9.8e-13",
        )
