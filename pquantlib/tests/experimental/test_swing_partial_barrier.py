"""What swing options and partial-time and soft barrier options refuse, and corner cases that they take, against C++.

Reference: ``migration-harness/cpp/probes/java/instruments/swing_partial_barrier_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.barrieroption.partial_time_barrier_option import (
    PartialBarrierRange,
    PartialTimeBarrierOption,
)
from pquantlib.experimental.barrieroption.soft_barrier_option import SoftBarrierOption
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_swing_option import VanillaSwingOption
from pquantlib.instruments.barrier_option import BarrierType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import (
    CashOrNothingPayoff,
    FloatingTypePayoff,
    OptionType,
    PlainVanillaPayoff,
    StrikedTypePayoff,
)
from pquantlib.pricingengines.barrier.analytic_partial_time_barrier_option_engine import (
    AnalyticPartialTimeBarrierOptionEngine,
)
from pquantlib.pricingengines.barrier.analytic_soft_barrier_engine import AnalyticSoftBarrierEngine
from pquantlib.pricingengines.vanilla.fd_simple_bs_swing_engine import FdSimpleBSSwingEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/instruments/swing/partial/barrier")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_MIDDLE = Date.from_ymd(16, Month.March, 2016)
_END = Date.from_ymd(16, Month.September, 2016)
_DATES = (Date.from_ymd(16, Month.December, 2015), _MIDDLE, Date.from_ymd(16, Month.June, 2016))
_START, _END_B1, _END_B2 = PartialBarrierRange.Start, PartialBarrierRange.EndB1, PartialBarrierRange.EndB2
_PUT = PlainVanillaPayoff(OptionType.Put, 100.0)


def _process(dividend: float = 0.02) -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward.from_rate(_TODAY, dividend, Actual365Fixed()),
        risk_free_ts=FlatForward.from_rate(_TODAY, 0.05, Actual365Fixed()),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), day_counter=Actual365Fixed(), volatility=0.25
        ),
    )


def _partial(
    range_: PartialBarrierRange,
    barrier: float | None,
    rebate: float | None,
    cover: Date,
    type_: BarrierType = BarrierType.DownOut,
    side: OptionType = OptionType.Call,
) -> float:
    option = PartialTimeBarrierOption(
        type_,
        range_,
        cast(float, barrier),
        cast(float, rebate),
        cover,
        PlainVanillaPayoff(side, 100.0),
        EuropeanExercise(_END),
    )
    option.set_pricing_engine(AnalyticPartialTimeBarrierOptionEngine(_process()))
    return option.npv()


def _soft(
    low: float | None,
    high: float | None,
    type_: BarrierType = BarrierType.DownOut,
    dividend: float = 0.02,
    payoff: StrikedTypePayoff | None = None,
) -> float:
    option = SoftBarrierOption(
        type_,
        cast(float, low),
        cast(float, high),
        payoff or PlainVanillaPayoff(OptionType.Call, 100.0),
        EuropeanExercise(_END),
    )
    option.set_pricing_engine(AnalyticSoftBarrierEngine(_process(dividend)))
    return option.npv()


def _swing(
    dates: list[Date], least: int, most: int, seconds: list[int] | None = None, payoff: Any = "put"
) -> float:
    option = VanillaSwingOption(
        PlainVanillaPayoff(OptionType.Put, 105.0) if payoff == "put" else payoff,
        SwingExercise(dates, seconds),
        least,
        most,
    )
    option.set_pricing_engine(FdSimpleBSSwingEngine(_process(), 20, 40))
    return option.npv()


def _range(first: Date, last: Date, step: int) -> list[list[int]]:
    exercise = SwingExercise.from_range(first, last, step)
    return [[d.serial, s] for d, s in zip(exercise.dates(), exercise.seconds(), strict=True)]


_D0, _D1, _D2 = _DATES
_CALLS: dict[str, Callable[[], float | list[float] | list[list[int]]]] = {
    "partial, start": lambda: _partial(_START, 90.0, 0.0, _MIDDLE),
    "partial, no barrier": lambda: _partial(_START, None, 0.0, _MIDDLE),
    "partial, no rebate": lambda: _partial(_START, 90.0, None, _MIDDLE),
    "partial, no cover event": lambda: _partial(_START, 90.0, 0.0, Date()),
    "partial, cover event at the end": lambda: _partial(_START, 90.0, 0.0, _END),
    "partial, cover event after the end": lambda: _partial(_END_B1, 90.0, 0.0, _END + 1),
    "partial, cover event a day before the end": lambda: _partial(_END_B1, 90.0, 0.0, _END - 1),
    "partial, negative barrier": lambda: _partial(_START, -1.0, 0.0, _MIDDLE),
    "partial, negative rebate": lambda: _partial(_START, 90.0, -2.0, _MIDDLE),
    "partial, rebate": lambda: _partial(_START, 90.0, 2.0, _MIDDLE),
    "partial, barrier of zero, start": lambda: _partial(_START, 0.0, 0.0, _MIDDLE),
    "partial, barrier of zero, end B1": lambda: _partial(_END_B1, 0.0, 0.0, _MIDDLE),
    "partial, barrier of zero, end B2": lambda: _partial(_END_B2, 0.0, 0.0, _MIDDLE),
    "partial, barrier of zero, up and out, end B1": lambda: _partial(
        _END_B1, 0.0, 0.0, _MIDDLE, BarrierType.UpOut
    ),
    "partial, barrier of zero, up and out put, start": lambda: _partial(
        _START, 0.0, 0.0, _MIDDLE, BarrierType.UpOut, OptionType.Put
    ),
    "partial, barrier of zero, up and out put, end B1": lambda: _partial(
        _END_B1, 0.0, 0.0, _MIDDLE, BarrierType.UpOut, OptionType.Put
    ),
    "soft, two barriers": lambda: _soft(80.0, 90.0),
    "soft, low barrier of zero": lambda: _soft(0.0, 90.0),
    "soft, negative high barrier": lambda: _soft(80.0, -90.0),
    "soft, barriers the other way round": lambda: _soft(90.0, 80.0),
    "soft, no low barrier": lambda: _soft(None, 90.0),
    "soft, no high barrier": lambda: _soft(80.0, None),
    "soft, one barrier, down and out": lambda: _soft(90.0, 90.0),
    "soft, one barrier, down and in": lambda: _soft(90.0, 90.0, BarrierType.DownIn),
    "soft, one barrier, up and out put": lambda: _soft(110.0, 110.0, BarrierType.UpOut, payoff=_PUT),
    "soft, rates alike, down and out": lambda: _soft(80.0, 90.0, dividend=0.05),
    "soft, rates alike, down and in": lambda: _soft(80.0, 90.0, BarrierType.DownIn, 0.05),
    "soft, rates alike, up and in put": lambda: _soft(110.0, 120.0, BarrierType.UpIn, 0.05, _PUT),
    "soft, other payoff": lambda: _soft(80.0, 90.0, payoff=CashOrNothingPayoff(OptionType.Call, 100.0, 1.0)),
    "swing, one to two": lambda: _swing([*_DATES], 1, 2),
    "swing, minimum above maximum": lambda: _swing([*_DATES], 2, 1),
    "swing, too many rights": lambda: _swing([*_DATES], 0, 4),
    "swing, no payoff": lambda: _swing([*_DATES], 0, 1, payoff=None),
    "swing, other payoff": lambda: _swing([*_DATES], 0, 1, payoff=FloatingTypePayoff(OptionType.Put)),
    "swing, unsorted dates": lambda: _swing([_D1, _D0, _D2], 0, 1),
    "swing, no dates": lambda: _swing([], 0, 0),
    "swing, other number of seconds": lambda: _swing([*_DATES], 0, 1, [0, 3600]),
    "swing, too many seconds": lambda: _swing([*_DATES], 0, 1, [0, 86400, 0]),
    "swing, same date twice": lambda: _swing([_D0, _D0], 0, 1),
    "swing, same date with later seconds": lambda: _swing([_D0, _D0], 0, 2, [0, 7200]),
    "swing, same date with earlier seconds": lambda: _swing([_D0, _D0], 0, 2, [7200, 3600]),
    "swing, past date": lambda: _swing([_TODAY - 10, _D0], 0, 1),
    "range, 8 hours": lambda: _range(_TODAY, _TODAY + 1, 8 * 3600),
    "range, 7 hours": lambda: _range(_TODAY, _TODAY + 1, 7 * 3600),
    "range, a day": lambda: _range(_TODAY, _TODAY + 2, 24 * 3600),
    "range, backwards": lambda: _range(_TODAY + 1, _TODAY, 24 * 3600),
    "times": lambda: SwingExercise([*_DATES], [0, 3600, 86399]).exercise_times(Actual365Fixed(), _TODAY),
    "times with a past date": lambda: SwingExercise([_TODAY - 1, _TODAY + 1]).exercise_times(
        Actual365Fixed(), _TODAY
    ),
}


@pytest.mark.parametrize("name", _CASES)
def test_matches_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    expected = _CASES[name]
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            _CALLS[name]()
        assert str(refused.value) == expected
        return
    actual = _CALLS[name]()
    if expected is None:
        assert isinstance(actual, float)
        assert not math.isfinite(actual)
    elif name.startswith("range"):
        assert actual == expected
    elif isinstance(actual, list):
        for a, e in zip(cast(list[float], actual), expected, strict=True):
            tolerance.tight(a, e)
    else:
        tolerance.tight(actual, expected)
