"""AnalyticHestonEngine with the BranchCorrection formula against C++.

Reference: migration-harness/references/v143/pe/hestonbranch.json

The formula counts the branches of the logarithm from one node to the next. With few nodes it misses some, and then
C++ gives another price than with Gatheral. So these cases show that the counter is the same.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_heston_engine import (
    AnalyticHestonEngine,
    ComplexLogFormula,
    Integration,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.testing import reference_reader, tolerance
from tests.pricingengines.vanilla._heston_family import TODAY, flat

_RULES = {
    "laguerre": Integration.gauss_laguerre,
    "legendre": Integration.gauss_legendre,
    "chebyshev": Integration.gauss_chebyshev,
    "discrete_trapezoid": Integration.discrete_trapezoid,
    "discrete_simpson": Integration.discrete_simpson,
}


@pytest.mark.parametrize(
    "case", reference_reader.load("v143/pe/hestonbranch")["cases"], ids=lambda c: c["name"]
)
def test_prices_match_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = TODAY
    v0, kappa, theta, sigma, rho = case["parameters"]
    model = HestonModel(
        HestonProcess(
            risk_free_rate=flat(0.05),
            dividend_yield=flat(0.02),
            s0=SimpleQuote(100.0),
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
    )
    rule, order = case["name"].split("/")[1].rsplit("_", 1)
    integration = _RULES[rule](int(order))
    engines = {
        "branch": AnalyticHestonEngine.with_integration(
            model, ComplexLogFormula.BranchCorrection, integration
        ),
        "gatheral": AnalyticHestonEngine.with_integration(model, ComplexLogFormula.Gatheral, integration),
    }
    for expected in case["options"]:
        option = VanillaOption(
            PlainVanillaPayoff(OptionType.Call, expected["strike"]),
            EuropeanExercise(TODAY + 365 * expected["years"]),
        )
        for name, engine in engines.items():
            option.set_pricing_engine(engine)
            if expected[name] is None:  # NaN in C++, whose formula is 0/0 at the end of the range
                assert math.isnan(option.npv())
            else:
                low_sigma = case["name"].startswith("low_sigma")
                tolerance.custom(
                    option.npv(),
                    expected[name],
                    abs_tol=5e-13 if low_sigma else 7e-14,
                    rel_tol=1e-12,
                    reason="C++ on Linux is up to 4.3e-13 away from C++ on macOS"
                    if low_sigma
                    else "C++ moves by 6.9e-14 when an input changes in the last bit",
                )
            assert engine.number_of_evaluations() == expected[f"{name}_evaluations"]
