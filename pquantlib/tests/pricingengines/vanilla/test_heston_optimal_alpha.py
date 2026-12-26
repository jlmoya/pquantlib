"""AnalyticHestonEngine.OptimalAlpha against C++.

Reference: migration-harness/references/java/pricingengines/vanilla/heston/optimal/alpha.json, and the two tests of
the C++ test suite (test-suite/hestonmodel.cpp, testOptimalAlphaKmin and testOptimalAlphaKmax).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine, Integration
from pquantlib.pricingengines.vanilla.exponential_fitting_heston_engine import (
    ExponentialFittingHestonEngine,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.testing import reference_reader, tolerance
from tests.pricingengines.vanilla._heston_family import TODAY, flat


def _model(spot: float, r: float, q: float, parameters: Sequence[float]) -> HestonModel:
    v0, kappa, theta, sigma, rho = parameters
    return HestonModel(
        HestonProcess(
            risk_free_rate=flat(r),
            dividend_yield=flat(q),
            s0=SimpleQuote(spot),
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
    )


@pytest.mark.parametrize(
    "case",
    reference_reader.load("java/pricingengines/vanilla/heston/optimal/alpha")["cases"],
    ids=lambda c: c["name"],
)
def test_alphas_and_evaluations_match_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = TODAY
    strike = case["inputs"]["strike"]
    engine = AnalyticHestonEngine(_model(100.0, 0.05, 0.02, case["inputs"]["parameters"]))
    alpha = AnalyticHestonEngine.OptimalAlpha(case["inputs"]["t"], engine)

    expected = case["expected"]
    tolerance.tight(alpha.alpha_max(strike), expected["alphaMax"])
    tolerance.tight(alpha.alpha_min(strike), expected["alphaMin"])
    greater_zero = alpha.alpha_greater_zero(strike)
    smaller_minus_one = alpha.alpha_smaller_minus_one(strike)
    for name, minimum in (("greaterZero", greater_zero), ("smallerMinusOne", smaller_minus_one)):
        # The search stops at a relative step of 2**-25, where the function is flat. So rounding decides on the
        # position: a change of the last bit of the spot moves C++'s own by up to 3.2e-8. One case is that sensitive.
        if (case["name"], name) != ("1", "smallerMinusOne"):
            tolerance.loose(minimum[0], expected[name][0])
        tolerance.tight(minimum[1], expected[name][1])
    best = greater_zero if expected["alpha"] > 0.0 else smaller_minus_one
    tolerance.exact(alpha(strike), best[0])
    assert alpha.number_of_evaluations() == expected["evaluations"]


def test_figure_3_of_andersen_and_lake() -> None:
    ObservableSettings().evaluation_date = TODAY
    model = _model(150.0, 0.0, 0.0, (0.01, 0.1, 0.01, 2.0, 0.8))
    strike = 100.0
    gatheral = AnalyticHestonEngine.with_integration(
        model, AnalyticHestonEngine.Gatheral, Integration.gauss_lobatto(None, 1e-12, 100000)
    )
    alpha, _ = AnalyticHestonEngine.OptimalAlpha(1.0, gatheral).alpha_smaller_minus_one(strike)
    assert abs(alpha + 3.71) < 0.0051

    option = VanillaOption(PlainVanillaPayoff(OptionType.Call, strike), EuropeanExercise(TODAY + 455))
    option.set_pricing_engine(gatheral)
    expected = option.npv()
    option.set_pricing_engine(
        AnalyticHestonEngine.with_integration(
            model, AnalyticHestonEngine.AngledContour, Integration.gauss_lobatto(None, 1e-12, 5000)
        )
    )
    assert abs(option.npv() - expected) / expected < 1e-10
    option.set_pricing_engine(ExponentialFittingHestonEngine(model))
    assert abs(option.npv() - expected) / expected < 1e-8


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        pytest.param((0.1, 1.2, 0.2, 0.2, -0.8), 3.22615, id="kappa above sigma*rho"),
        pytest.param((0.1, 1.2, 0.2, 1.5, 0.9), 0.31137, id="kappa below sigma*rho, before the cut"),
        pytest.param((0.1, 1.2, 0.2, 2.25, 0.9), 0.11940, id="kappa below sigma*rho, after the cut"),
        pytest.param((0.1, 1.0, 0.2, 2.0, 0.5), 0.28006, id="kappa equal to sigma*rho"),
    ],
)
def test_each_case_of_the_largest_moment(parameters: Sequence[float], expected: float) -> None:
    ObservableSettings().evaluation_date = TODAY
    engine = AnalyticHestonEngine(_model(75.0, 0.0, 0.0, parameters))
    alpha, _ = AnalyticHestonEngine.OptimalAlpha(2.0, engine).alpha_greater_zero(100.0)
    assert __import__('tolspy3').under((alpha), (expected), (1e-4), True, 'pquantlib/tests/pricingengines/vanilla/test_heston_optimal_alpha.py:108')
