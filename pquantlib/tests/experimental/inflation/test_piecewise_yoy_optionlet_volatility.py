"""PiecewiseYoYOptionletVolatilityCurve against C++: the nodes, and that they follow the quotes and the evaluation date.

Reference: ``migration-harness/cpp/probes/java/experimental/inflation/piecewise_yoy_optionlet_volatility_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any

import pytest

from pquantlib.currencies.europe import GBPCurrency
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.inflation.piecewise_yoy_optionlet_volatility import (
    PiecewiseYoYOptionletVolatilityCurve,
)
from pquantlib.experimental.inflation.yoy_optionlet_helpers import YoYOptionletHelper
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.inflation.region import UKRegion
from pquantlib.instruments.yoy_inflation_capfloor import YoYInflationCapFloorType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.inflation.yoy_inflation_capfloor_engine import YoYInflationBlackCapFloorEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap.iterative_bootstrap import IterativeBootstrap
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.volatility.inflation.constant_yoy_optionlet_volatility import (
    ConstantYoYOptionletVolatility,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in load("java/experimental/inflation/piecewise/yoy/optionlet/volatility")["cases"]
}
_PRICES: list[float] = _CASES["changes"]["inputs"]["prices"]
_TODAY = Date.from_ymd(13, Month.August, 2007)
_LAG = Period(3, TimeUnit.Months)
_CONVENTION = BusinessDayConvention.ModifiedFollowing
_DAY_COUNTER = ActualActual(Convention.ISDA)


class _Market:
    def __init__(self) -> None:
        ObservableSettings().evaluation_date = _TODAY
        nodes = [
            (Date.from_ymd(1, Month.May, 2007), 0.025),
            (Date.from_ymd(13, Month.August, 2008), 0.027),
            (Date.from_ymd(13, Month.August, 2009), 0.029),
            (Date.from_ymd(13, Month.August, 2010), 0.031),
            (Date.from_ymd(13, Month.August, 2012), 0.034),
            (Date.from_ymd(13, Month.August, 2017), 0.036),
        ]
        inflation = InterpolatedYoYInflationCurve(
            _TODAY, [d for d, _ in nodes], [r for _, r in nodes], Frequency.Monthly, _DAY_COUNTER
        )
        inflation.enable_extrapolation()
        self._index = YoYInflationIndex(
            "YY_RPI", UKRegion(), False, False, Frequency.Monthly, Period(2, TimeUnit.Months), GBPCurrency(), inflation
        )
        for months in range(31):
            fixing = Date.from_ymd(1, Month.January, 2005) + Period(months, TimeUnit.Months)
            self._index.add_fixing(fixing, 0.025, force_overwrite=True)
        volatility = ConstantYoYOptionletVolatility(
            vol=0.2,
            settlement_days=0,
            calendar=UnitedKingdom(),
            business_day_convention=_CONVENTION,
            day_counter=_DAY_COUNTER,
            observation_lag=_LAG,
            frequency=Frequency.Monthly,
            index_is_interpolated=False,
        )
        discount = FlatForward.from_rate(_TODAY, 0.05, _DAY_COUNTER, Compounding.Compounded, Frequency.Annual)
        self._engine = YoYInflationBlackCapFloorEngine(self._index, volatility, discount)
        self.quotes: list[SimpleQuote] = []
        self.helpers = [self.helper(n + 1, price) for n, price in enumerate(_PRICES)]

    def helper(self, years: int, price: float) -> YoYOptionletHelper:
        self.quotes.append(SimpleQuote(price))
        return YoYOptionletHelper(
            self.quotes[-1],
            10000.0,
            YoYInflationCapFloorType.Cap,
            _LAG,
            _DAY_COUNTER,
            UnitedKingdom(),
            0,
            self._index,
            InterpolationType.Flat,
            0.03,
            years,
            self._engine,
        )


def _curve(helpers: Sequence[YoYOptionletHelper], **arguments: Any) -> PiecewiseYoYOptionletVolatilityCurve:
    return PiecewiseYoYOptionletVolatilityCurve(
        0,
        UnitedKingdom(),
        _CONVENTION,
        _DAY_COUNTER,
        _LAG,
        Frequency.Monthly,
        False,
        0.0,
        0.1,
        0.19,
        helpers,
        **arguments,
    )


def _compare(what: str, expected: dict[str, Any], curve: PiecewiseYoYOptionletVolatilityCurve) -> None:
    assert [d.serial for d in curve.dates()] == expected["dates"], what
    for i, (actual, cpp) in enumerate(zip(curve.data(), expected["data"], strict=True)):
        tolerance.tight(actual, cpp, reason=f"{what}, node {i}")
    assert curve.nodes() == list(zip(curve.dates(), curve.data(), strict=True))
    for i, cpp in enumerate(expected["volatilities"]):
        tenor = Period(6 + 9 * i, TimeUnit.Months)
        date = curve.option_date_from_tenor(tenor)
        tolerance.tight(curve.volatility(date, 0.03, _LAG, True), cpp, reason=f"{what}, volatility over {tenor}")


def _refused(name: str, curve: PiecewiseYoYOptionletVolatilityCurve) -> None:
    with pytest.raises(LibraryException) as refused:
        curve.data()
    assert str(refused.value) == _CASES[name]["expected"][0]["throws"]


def test_follows_its_quotes_and_the_evaluation_date() -> None:
    market = _Market()
    curve = _curve(market.helpers)
    steps = _CASES["changes"]["expected"]
    _compare("at first", steps[0], curve)
    market.quotes[2].set_value(_PRICES[2] * 1.004)
    _compare("another quote", steps[1], curve)
    ObservableSettings().evaluation_date = _TODAY + 1
    _compare("the next day", steps[2], curve)
    ObservableSettings().evaluation_date = _TODAY
    market.quotes[2].set_value(_PRICES[2])
    _compare("back again", steps[3], curve)


def test_refuses_a_price_it_cannot_reach() -> None:
    market = _Market()
    market.quotes[2].set_value(_PRICES[2] * 1.5)
    _refused("price too high", _curve(market.helpers))
    # with wider bounds there is a volatility for it, but then none for the next price
    wider = _curve(market.helpers, bootstrap=partial(IterativeBootstrap, max_attempts=8))
    with pytest.raises(LibraryException, match="1st iteration: failed at 4th alive instrument"):
        wider.data()


def test_refuses_two_helpers_with_the_same_maturity() -> None:
    market = _Market()
    _refused("same maturity", _curve([*market.helpers, market.helper(2, 1.0)]))


def test_needs_helpers() -> None:
    _Market()
    with pytest.raises(LibraryException) as refused:
        _curve([])
    assert str(refused.value) == _CASES["no helpers"]["expected"][0]["throws"]
