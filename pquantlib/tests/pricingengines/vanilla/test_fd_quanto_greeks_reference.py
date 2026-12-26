"""Value and greeks of quanto options by finite differences against C++, to the last digit.

Reference: migration-harness/cpp/probes/java/pricingengines/vanilla/fd_quanto_greeks_probe.cpp
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.finitedifferences.utilities.fdm_quanto_helper import FdmQuantoHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: list[dict[str, Any]] = reference_reader.load("java/pricingengines/vanilla/fd/quanto/greeks")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_value_and_greeks_match_cpp(case: dict[str, Any]) -> None:
    today = Date.from_ymd(21, Month.April, 2019)
    ObservableSettings().evaluation_date = today
    dc = Actual360()
    inputs = case["inputs"]

    def vol(value: float) -> BlackConstantVol:
        return BlackConstantVol(
            reference_date=today, calendar=NullCalendar(), day_counter=dc, volatility=value
        )

    risk_free_curve = FlatForward.from_rate(today, inputs["r"], dc)
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(inputs["spot"]),
        dividend_ts=FlatForward.from_rate(today, inputs["q"], dc),
        risk_free_ts=risk_free_curve,
        black_vol_ts=vol(inputs["vol"]),
    )
    helper = FdmQuantoHelper(
        risk_free_curve,
        FlatForward.from_rate(today, inputs["fx_rate"], dc),
        vol(inputs["fx_vol"]),
        inputs["correlation"],
        1.0,
    )
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Call if inputs["call"] else OptionType.Put, inputs["strike"]),
        EuropeanExercise(today + inputs["days"]),
    )
    option.set_pricing_engine(
        FdBlackScholesVanillaEngine(process, inputs["steps"], 500, 1, quanto_helper=helper)
    )
    assert {
        "npv": option.npv(),
        "delta": option.delta(),
        "gamma": option.gamma(),
        "theta": option.theta(),
    } == case["expected"]
