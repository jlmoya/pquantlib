"""The Turnbull-Wakeman engine with a fixing at the reference date against C++, to the last digit.

Reference: migration-harness/cpp/probes/java/pricingengines/asian/turnbull_wakeman_probe.cpp
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.asian_option import DiscreteAveragingAsianOption
from pquantlib.instruments.average_type import AverageType
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.asian.turnbull_wakeman_asian_engine import TurnbullWakemanAsianEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.testing import reference_reader
from pquantlib.time.date import Date
from pquantlib.time.month import Month

from ...cpp_suite.utilities import flat_rate, flat_vol

_CASES: list[dict[str, Any]] = reference_reader.load("java/pricingengines/asian/turnbull/wakeman")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case["name"])
def test_fixing_at_the_reference_date(case: dict[str, Any]) -> None:
    today = Date.from_ymd(16, Month.September, 2015)
    dc = Actual360()
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(90.0),
        dividend_ts=flat_rate(0.06, dc, today),
        risk_free_ts=flat_rate(0.025, dc, today),
        black_vol_ts=flat_vol(0.13, dc, today),
    )
    dates = [today + d for d in case["inputs"]["days"]]
    option_type = OptionType.Call if case["name"].startswith("call") else OptionType.Put
    option = DiscreteAveragingAsianOption(
        AverageType.Arithmetic,
        case["inputs"]["sum"],
        case["inputs"]["past"],
        dates,
        PlainVanillaPayoff(option_type, 87.0),
        EuropeanExercise(dates[-1]),
    )
    option.set_pricing_engine(TurnbullWakemanAsianEngine(process))
    vols = option.result("spotVols")
    expected = case["expected"]
    assert math.isnan(vols[0])
    assert expected["first_vol_is_nan"]
    assert {
        "npv": option.npv(),
        "delta": option.delta(),
        "gamma": option.gamma(),
        "sigma": option.result("sigma"),
        "other_vols": vols[1:],
    } == {name: value for name, value in expected.items() if name != "first_vol_is_nan"}
