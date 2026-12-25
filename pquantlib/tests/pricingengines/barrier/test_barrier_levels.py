"""Barriers and rebates that make no sense are taken as they are, as in C++.

Reference: ``migration-harness/cpp/probes/java/pricingengines/barrier/barrier_levels_probe.cpp``.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_barrier_engine import AnalyticBarrierEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: list[dict[str, Any]] = load("java/pricingengines/barrier/barrier/levels")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_level(case: dict[str, Any]) -> None:
    given = case["inputs"]
    expected = case["expected"]
    barrier_type, side = BarrierType(given["type"]), OptionType(given["side"])
    assert f"{barrier_type} {side} {given['barrier']:g} {given['rebate']:g}" == case["name"]
    dc = Actual365Fixed()
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    try:
        process = BlackScholesMertonProcess(
            x0=SimpleQuote(100.0),
            dividend_ts=FlatForward.from_rate(_TODAY, 0.02, dc),
            risk_free_ts=FlatForward.from_rate(_TODAY, 0.05, dc),
            black_vol_ts=BlackConstantVol(
                volatility=0.25, day_counter=dc, reference_date=_TODAY, calendar=TARGET()
            ),
        )
        option = BarrierOption(
            barrier_type,
            given["barrier"],
            given["rebate"],
            PlainVanillaPayoff(side, 105.0),
            EuropeanExercise(_TODAY + 365),
        )
        option.set_pricing_engine(AnalyticBarrierEngine(process))
        if isinstance(expected, str):
            with pytest.raises(LibraryException) as error:
                option.npv()
            assert str(error.value) == expected
        elif expected is None:
            assert math.isnan(option.npv())
        else:
            tight(option.npv(), expected)
    finally:
        settings.evaluation_date = before
