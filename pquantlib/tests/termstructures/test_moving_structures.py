"""Structures that start some settlement days after the evaluation date, or ask another one for their start.

Reference: ``migration-harness/cpp/probes/java/termstructures/moving_structures_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.inflation.seasonality import MultiplicativePriceSeasonality
from pquantlib.termstructures.term_structure import TermStructure
from pquantlib.termstructures.volatility.equity_fx.local_constant_vol import LocalConstantVol
from pquantlib.termstructures.volatility.equity_fx.local_vol_term_structure import LocalVolTermStructure
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.optionlet.spreaded_optionlet_vol import SpreadedOptionletVolatility
from pquantlib.termstructures.yield_.zero_yield_structure import ZeroYieldStructure
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: list[dict[str, Any]] = load("java/termstructures/moving/structures")["cases"]
_FIRST = Date.from_ymd(17, Month.September, 2015)
_END = Date.from_ymd(17, Month.September, 2025)


class RisingZeroYield(ZeroYieldStructure):
    def __init__(self, days: int, jumps: list[Quote] | None = None, jump_dates: list[Date] | None = None) -> None:
        super().__init__(
            settlement_days=days, calendar=TARGET(), day_counter=Actual360(), jumps=jumps, jump_dates=jump_dates
        )

    def max_date(self) -> Date:
        return _END

    def _zero_yield_impl(self, t: float) -> float:
        return 0.02 + 0.001 * t


class SlopingLocalVol(LocalVolTermStructure):
    def __init__(self, days: int) -> None:
        super().__init__(
            settlement_days=days,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.ModifiedFollowing,
            day_counter=Actual365Fixed(),
        )

    def max_date(self) -> Date:
        return _END

    def min_strike(self) -> float:
        return 0.0

    def max_strike(self) -> float:
        return 1000.0

    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        return 0.2 + 0.01 * t - 0.0001 * underlying_level


def _jumping() -> RisingZeroYield:
    return RisingZeroYield(2, [SimpleQuote(0.99)], [Date.from_ymd(31, Month.December, 2015)])


def _discount(ts: Any, day: Date) -> float:
    return ts.discount(day)


def _local_vol(ts: Any, day: Date) -> float:
    return ts.local_vol(day, 100.0)


_STRUCTURES: dict[str, tuple[Callable[[], TermStructure], Callable[[Any, Date], float]]] = {
    "LocalConstantVol, rate": (
        lambda: LocalConstantVol(
            settlement_days=2, calendar=TARGET(), volatility=0.2, day_counter=Actual365Fixed()
        ),
        _local_vol,
    ),
    "LocalConstantVol, quote": (
        lambda: LocalConstantVol(
            settlement_days=3, calendar=TARGET(), volatility=SimpleQuote(0.25), day_counter=Actual360()
        ),
        _local_vol,
    ),
    "LocalConstantVol, date": (
        lambda: LocalConstantVol(reference_date=_FIRST, volatility=0.2, day_counter=Actual360()),
        _local_vol,
    ),
    "LocalVolTermStructure": (lambda: SlopingLocalVol(2), _local_vol),
    "ZeroYieldStructure": (lambda: RisingZeroYield(2), _discount),
    "ZeroYieldStructure with a jump": (_jumping, _discount),
    "FlatHazardRate": (
        lambda: FlatHazardRate.with_settlement_days(2, TARGET(), 0.02, Actual365Fixed()),
        lambda ts, day: ts.survival_probability(day),
    ),
}


def _place(ts: TermStructure) -> dict[str, Any]:
    return {
        "reference date": ts.reference_date().serial_number(),
        "calendar": "" if ts.calendar().empty() else ts.calendar().name(),
        "day counter": ts.day_counter().name(),
        "max time": ts.max_time(),
        "settlement days": outcome(ts.settlement_days),
    }


@pytest.mark.parametrize("name", list(_STRUCTURES))
def test_the_start_moves_with_the_evaluation_date(name: str) -> None:
    make, value = _STRUCTURES[name]
    ObservableSettings().evaluation_date = _FIRST
    ts = make()
    cases = [c for c in _CASES if c["name"] == name]
    assert len(cases) == 2
    for case in cases:
        ObservableSettings().evaluation_date = Date(case["inputs"]["today"])
        day = Date(case["inputs"]["day"])
        actual = {**_place(ts), "value": value(ts, day)}
        if isinstance(ts, SlopingLocalVol):
            actual["option date"] = ts.option_date_from_tenor(Period(1, TimeUnit.Months)).serial_number()
        if name == "ZeroYieldStructure":
            assert isinstance(ts, ZeroYieldStructure)
            actual["zero rate"] = ts.zero_rate(day, Compounding.Continuous).rate()
        check(actual, case["expected"], name)


@pytest.mark.parametrize("case", [c for c in _CASES if c["name"] == "SpreadedOptionletVolatility"])
def test_a_spreaded_optionlet_volatility_asks_the_base(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _FIRST
    if case["inputs"]["settlement days"] is None:
        base = ConstantOptionletVolatility(
            reference_date=_FIRST,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.Preceding,
            volatility=0.2,
            day_counter=Actual365Fixed(),
        )
    else:
        base = ConstantOptionletVolatility(
            settlement_days=2,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.ModifiedFollowing,
            volatility=0.2,
            day_counter=Actual360(),
        )
    spreaded = SpreadedOptionletVolatility(base, SimpleQuote(0.01))
    actual = {
        **_place(spreaded),
        "convention": int(spreaded.business_day_convention()),
        "value": spreaded.volatility(Date.from_ymd(20, Month.March, 2018), 0.03),
    }
    check(actual, case["expected"])


def test_a_seasonality_can_be_set_later() -> None:
    seasonality = MultiplicativePriceSeasonality()
    days = [Date.from_ymd(15, Month.April, 2010), Date.from_ymd(1, Month.December, 2012), Date.from_ymd(20, Month.June, 2008)]
    cases = [c for c in _CASES if c["name"].startswith("seasonality")]
    assert len(cases) == 3
    for case in cases:
        inputs = case["inputs"]

        def factors(inputs: dict[str, Any] = inputs) -> dict[str, Any]:
            seasonality.set(Date(inputs["base date"]), Frequency(inputs["frequency"]), inputs["factors"])
            return {
                "base date": seasonality.seasonality_base_date().serial_number(),
                "frequency": int(seasonality.frequency()),
                "factors": seasonality.seasonality_factors(),
                "at": [seasonality.seasonality_factor(d) for d in days],
            }

        check(outcome(factors), case["expected"], case["name"])
