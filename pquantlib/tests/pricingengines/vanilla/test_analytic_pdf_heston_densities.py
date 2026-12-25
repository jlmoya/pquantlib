"""The density, the distribution and the prices of AnalyticPDFHestonEngine against C++.

Reference: migration-harness/references/v143/pe/analyticpdfheston.json

The curves are not flat, and each case runs with a coarse and a fine tolerance. The integrals stop at that tolerance,
so equal digits show that both sides integrate in the same way.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_pdf_heston_engine import AnalyticPDFHestonEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from tests.pricingengines.vanilla._heston_family import TODAY

_REFERENCE: dict[str, Any] = reference_reader.load("v143/pe/analyticpdfheston")

_PAYOFFS = {
    "call_105": PlainVanillaPayoff(OptionType.Call, 105.0),
    "put_90": PlainVanillaPayoff(OptionType.Put, 90.0),
    "cash_call_105": CashOrNothingPayoff(OptionType.Call, 105.0, 10.0),
}


def _model(parameters: list[float]) -> HestonModel:
    dates = [TODAY, TODAY + 365, TODAY + 1095]
    v0, kappa, theta, sigma, rho = parameters
    return HestonModel(
        HestonProcess(
            risk_free_rate=InterpolatedZeroCurve(dates, [0.02, 0.04, 0.05], Actual365Fixed()),
            dividend_yield=InterpolatedZeroCurve(dates, [0.01, 0.02, 0.01], Actual365Fixed()),
            s0=SimpleQuote(100.0),
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
    )


@pytest.mark.parametrize("case", _REFERENCE["cases"], ids=lambda c: c["name"])
def test_density_distribution_and_prices_match_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = TODAY
    engine = AnalyticPDFHestonEngine(_model(case["parameters"]), case["eps"], 100000)
    for point in case["points"]:
        tolerance.tight(engine.pv(math.log(point["s"]), point["t"]), point["pv"])
        tolerance.tight(engine.cdf(point["s"], point["t"]), point["cdf"])
    for expected in case["options"]:
        option = VanillaOption(_PAYOFFS[expected["payoff"]], EuropeanExercise(TODAY + expected["days"]))
        option.set_pricing_engine(engine)
        tolerance.tight(option.npv(), expected["npv"])


def test_too_few_iterations_are_refused() -> None:
    ObservableSettings().evaluation_date = TODAY
    (expected,) = _REFERENCE["few_iterations"]
    option = VanillaOption(_PAYOFFS[expected["payoff"]], EuropeanExercise(TODAY + expected["days"]))
    option.set_pricing_engine(AnalyticPDFHestonEngine(_model([0.04, 1.2, 0.05, 0.3, -0.6]), 1e-9, 100))
    with pytest.raises(LibraryException, match=expected["error"]):
        option.npv()
