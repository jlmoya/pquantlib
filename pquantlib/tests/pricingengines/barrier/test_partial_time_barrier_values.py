"""The partial-time barrier engine against C++, for calls and puts of every kind.

Reference: ``migration-harness/cpp/probes/java/pricingengines/engine_messages_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.barrieroption.partial_time_barrier_option import (
    PartialBarrierRange,
    PartialTimeBarrierOption,
)
from pquantlib.instruments.barrier_option import BarrierType
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_partial_time_barrier_option_engine import (
    AnalyticPartialTimeBarrierOptionEngine,
)
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, Any] = {
    c["name"]: c["expected"]
    for c in load("java/pricingengines/engine/messages")["cases"]
    if c["name"].startswith("partial ")
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DC = Actual365Fixed()


def _process() -> GeneralizedBlackScholesProcess:
    return GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward.from_rate(_TODAY, 0.02, _DC),
        risk_free_ts=FlatForward.from_rate(_TODAY, 0.05, _DC),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), volatility=0.25, day_counter=_DC
        ),
    )


_BARRIERS: dict[str, Any] = {
    "down-in": BarrierType.DownIn,
    "up-in": BarrierType.UpIn,
    "down-out": BarrierType.DownOut,
    "up-out": BarrierType.UpOut,
    "without a type": None,
}
_RANGES = {
    "start": PartialBarrierRange.Start,
    "end B1": PartialBarrierRange.EndB1,
    "end B2": PartialBarrierRange.EndB2,
}


@pytest.mark.parametrize("name", list(_CASES))
def test_partial_time_barrier(name: str) -> None:
    kind, span, payoff, level = name.removeprefix("partial ").split(", ")
    side, strike = payoff.split()
    option = PartialTimeBarrierOption(
        _BARRIERS[kind],
        _RANGES[span],
        float(level.split()[1]),
        0.0,
        _TODAY + 180,
        PlainVanillaPayoff(OptionType[side.title()], float(strike)),
        EuropeanExercise(_TODAY + 365),
    )
    option.set_pricing_engine(AnalyticPartialTimeBarrierOptionEngine(_process()))
    expected = _CASES[name]
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refusal:
            option.npv()
        assert str(refusal.value) == expected
    else:
        tight(option.npv(), expected)
