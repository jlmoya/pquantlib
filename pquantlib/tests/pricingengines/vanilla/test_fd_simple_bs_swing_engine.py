"""FdSimpleBSSwingEngine for several numbers of exercise rights against C++.

Reference: migration-harness/references/java/pricingengines/vanilla/fd/simple/bs/swing/engine.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_swing_option import VanillaSwingOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.fd_simple_bs_swing_engine import FdSimpleBSSwingEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from tests.pricingengines.vanilla._heston_family import TODAY, flat


@pytest.mark.parametrize(
    "case",
    reference_reader.load("java/pricingengines/vanilla/fd/simple/bs/swing/engine")["cases"],
    ids=lambda c: c["name"],
)
def test_swing_options_match_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = TODAY
    inputs = case["inputs"]
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(30.0),
        dividend_ts=flat(0.02),
        risk_free_ts=flat(0.14),
        black_vol_ts=BlackConstantVol(
            reference_date=TODAY, calendar=NullCalendar(), day_counter=Actual365Fixed(), volatility=0.4
        ),
    )
    option = VanillaSwingOption(
        PlainVanillaPayoff(OptionType.Call if inputs["call"] else OptionType.Put, inputs["strike"]),
        SwingExercise([TODAY + 30 * i for i in range(1, 7)]),
        inputs["min_rights"],
        inputs["max_rights"],
    )
    option.set_pricing_engine(FdSimpleBSSwingEngine(process, 50, 60))
    expected = case["expected"]
    tolerance.tight(option.npv(), expected["npv"])
    tolerance.tight(option.delta(), expected["delta"])
    tolerance.tight(option.gamma(), expected["gamma"])
    tolerance.tight(option.theta(), expected["theta"])
