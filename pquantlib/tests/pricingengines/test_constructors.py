"""The shorter constructors: no curve, an option type and a strike in place of a payoff, a number in place of a quote.

Reference: ``migration-harness/cpp/probes/java/pricingengines/constructors_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.instruments.cat_risk import EventSet
from pquantlib.math import ieee
from pquantlib.math.integrals.kronrod import GaussKronrodAdaptive
from pquantlib.models.calibration_helper import CalibrationErrorType
from pquantlib.models.equity.heston_model_helper import HestonModelHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import AssetOrNothingPayoff, OptionType
from pquantlib.pricingengines.black_scholes_calculator import BlackScholesCalculator
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.monte_carlo_cat_bond_engine import MonteCarloCatBondEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: list[dict[str, Any]] = load("java/pricingengines/constructors")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)


def _with(name: str) -> list[dict[str, Any]]:
    return [c for c in _CASES if c["name"] == name]


def _sensitivities(c: BlackScholesCalculator) -> dict[str, Any]:
    return {
        "value": c.value(),
        "delta": [c.delta(), c.delta(95.0)],
        "elasticity": [c.elasticity(), c.elasticity(95.0)],
        "gamma": [c.gamma(), c.gamma(95.0)],
        "theta": [c.theta(1.5), c.theta(95.0, 1.5)],
        "theta per day": [c.theta_per_day(1.5), c.theta_per_day(95.0, 1.5)],
        "vega": c.vega(1.5),
        "strike sensitivity": c.strike_sensitivity(),
    }


@pytest.mark.parametrize("case", _with("Black-Scholes, type and strike"))
def test_calculator_from_type_and_strike(case: dict[str, Any]) -> None:
    option_type = OptionType(case["inputs"]["type"])
    calculator = BlackScholesCalculator.from_type_strike(option_type, case["inputs"]["strike"], 100.0, 0.98, 0.25, 0.95)
    check(_sensitivities(calculator), case["expected"])


@pytest.mark.parametrize("case", _with("Black-Scholes, payoff"))
def test_calculator_from_a_payoff(case: dict[str, Any]) -> None:
    payoff = AssetOrNothingPayoff(OptionType(case["inputs"]["type"]), case["inputs"]["strike"])
    check(_sensitivities(BlackScholesCalculator(payoff, 100.0, 0.98, 0.25, 0.95)), case["expected"])


def test_calculator_refuses() -> None:
    inputs = [(100.0, -1.5, 0.98), (100.0, 100.0, 0.0), (-100.0, 100.0, 0.98)]
    actual = [
        outcome(lambda i=i: BlackScholesCalculator.from_type_strike(OptionType.Call, *i, 0.25, 0.95)) for i in inputs
    ]
    check(actual, _with("Black-Scholes, refused")[0]["expected"])


def test_engines_without_a_curve() -> None:
    no_risk = EventSet([], Date.from_ymd(1, Month.January, 2000), Date.from_ymd(31, Month.December, 2010))
    engines = [DiscountingBondEngine(), DiscountingSwapEngine(), MonteCarloCatBondEngine(no_risk)]
    actual = {type(engine).__name__: outcome(engine.calculate) for engine in engines}
    check(actual, _with("no curve")[0]["expected"])


@pytest.mark.parametrize("case", _with("Heston helper"))
def test_heston_helper_with_a_number_as_spot(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    helper = HestonModelHelper(
        maturity=Period(18, TimeUnit.Months),
        calendar=TARGET(),
        s0=100.0,
        strike_price=case["inputs"]["strike"],
        volatility=SimpleQuote(0.22),
        risk_free_rate=FlatForward(_TODAY, 0.03, Actual365Fixed()),
        dividend_yield=FlatForward(_TODAY, 0.01, Actual365Fixed()),
        calibration_error_type=CalibrationErrorType.PriceError,
    )
    actual = {
        "maturity": helper.maturity(),
        "market value": helper.market_value(),
        "black price": helper.black_price(0.3),
    }
    check(actual, case["expected"])


def test_adaptive_integral_without_a_limit() -> None:
    integral = GaussKronrodAdaptive(1e-10)(lambda x: ieee.exp(-x * x) * ieee.cos(3.0 * x), -2.0, 5.0)
    check(integral, _with("adaptive integral")[0]["expected"])
