"""Perpetual futures for every payoff, funding type and unit of the funding period, compared with C++.

C++ probe: migration-harness/cpp/probes/java/instruments/perpetual_futures_probe.cpp. The curves and the funding rates
change over time.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.instruments.perpetual_futures import (
    PerpetualFutures,
    PerpetualFuturesFundingType,
    PerpetualFuturesPayoffType,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.futures.discounting_perpetual_futures_engine import (
    DiscountingPerpetualFuturesEngine,
    FundingInterpolationType,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/instruments/perpetual/futures")["cases"]
_TODAY = Date.from_ymd(15, Month.January, 2027)


def _curve(first: float, last: float) -> InterpolatedZeroCurve:
    return InterpolatedZeroCurve([_TODAY, _TODAY + Period(80, TimeUnit.Years)], [first, last], Actual365Fixed())


def _engine(times: list[float], rates: list[float], diffs: list[float], max_t: float) -> Any:
    return DiscountingPerpetualFuturesEngine(
        _curve(0.03, 0.04),
        _curve(0.01, 0.02),
        SimpleQuote(10000.0),
        times,
        rates,
        diffs,
        FundingInterpolationType.PiecewiseConstant,
        max_t,
    )


def _trade(inputs: dict[str, Any]) -> PerpetualFutures:
    if not inputs:
        # the defaults: funding every 8 hours with the current spot
        trade = PerpetualFutures(PerpetualFuturesPayoffType.Linear)
        trade.set_pricing_engine(_engine([0.0], [0.001], [0.0001], 1.0))
        return trade
    rate, max_t = inputs["rate"], inputs["max_t"]
    times, rates, diffs = [0.0], [rate], [0.1 * rate]
    if inputs["length"] > 0:
        times = [0.0, max_t / 3.0, max_t / 2.0]
        rates = [rate, 1.2 * rate, 0.9 * rate]
        diffs = [0.1 * rate, 0.2 * rate, 0.15 * rate]
    trade = PerpetualFutures(
        PerpetualFuturesPayoffType[inputs["payoff"]],
        PerpetualFuturesFundingType[inputs["funding"]],
        Period(inputs["length"], TimeUnit(inputs["unit"])),
        TARGET() if inputs["target"] else NullCalendar(),
        ActualActual(Convention.ISDA),
    )
    trade.set_pricing_engine(_engine(times, rates, diffs, max_t))
    return trade


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_npv(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    assert set(case["expected"]) == {"npv"}
    tolerance.tight(_trade(case["inputs"]).npv(), case["expected"]["npv"])
