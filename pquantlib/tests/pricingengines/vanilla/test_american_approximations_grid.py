"""Every result of the quadratic approximations on a grid, with a risk-free rate of zero and close to zero."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exercise import AmericanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.barone_adesi_whaley_engine import (
    BaroneAdesiWhaleyApproximationEngine,
)
from pquantlib.pricingengines.vanilla.ju_quadratic_engine import JuQuadraticApproximationEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

from ._option_results import check_option

_ENGINES = {
    "barone/adesi/whaley": BaroneAdesiWhaleyApproximationEngine,
    "ju/quadratic": JuQuadraticApproximationEngine,
}
_TODAY = Date.from_ymd(15, Month.June, 2026)


def _process(inputs: dict[str, Any]) -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=SimpleQuote(inputs["spot"]),
        dividend_ts=FlatForward.from_rate(
            reference_date=_TODAY,
            forward_rate=inputs["q"],
            day_counter=ActualActual(Convention.ISDA),
        ),
        risk_free_ts=FlatForward.from_rate(
            reference_date=_TODAY, forward_rate=inputs["r"], day_counter=Actual360()
        ),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY,
            calendar=NullCalendar(),
            day_counter=Actual365Fixed(),
            volatility=inputs["vol"],
        ),
    )


@pytest.mark.parametrize("key", _ENGINES)
def test_matches_cpp(key: str, subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    for case in load(f"java/pricingengines/vanilla/{key}/engine")["cases"]:
        with subtests.test(case["name"]):
            inputs = case["inputs"]
            option = VanillaOption(
                PlainVanillaPayoff(OptionType.Call if inputs["call"] else OptionType.Put, 100.0),
                AmericanExercise(_TODAY, _TODAY + inputs["days"]),
            )
            option.set_pricing_engine(_ENGINES[key](_process(inputs)))
            check_option(option, case["expected"], case["name"])
