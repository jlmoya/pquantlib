"""AnalyticHestonForwardEuropeanEngine against C++.

Reference: migration-harness/references/v143/pe/hestonforward.json
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.forward_vanilla_option import ForwardVanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff, StrikedTypePayoff
from pquantlib.pricingengines.forward.analytic_heston_forward_european_engine import (
    AnalyticHestonForwardEuropeanEngine,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(15, Month.January, 2026)
_REF: dict[str, Any] = reference_reader.load("v143/pe/hestonforward")
_PARAMETERS: dict[str, list[float]] = _REF["parameters"]


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _engine(parameters: list[float]) -> AnalyticHestonForwardEuropeanEngine:
    v0, kappa, theta, sigma, rho = parameters
    return AnalyticHestonForwardEuropeanEngine(
        HestonProcess(
            risk_free_rate=FlatForward.from_rate(_TODAY, 0.05, Actual365Fixed()),
            dividend_yield=FlatForward.from_rate(_TODAY, 0.02, Actual365Fixed()),
            s0=SimpleQuote(100.0),
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
    )


def _check(calculated: float, expected: float | None, where: str) -> None:
    if expected is None:
        assert math.isnan(calculated), where
    else:
        tolerance.tight(calculated, expected, reason=where)


@pytest.mark.parametrize("name", sorted(_PARAMETERS))
@pytest.mark.parametrize("reset", [0, 4, 30, 365])
def test_prices_and_additional_results_match_cpp(name: str, reset: int) -> None:
    engine = _engine(_PARAMETERS[name])
    cases = [c for c in _REF["prices"] if c["parameters"] == name and c["reset"] == reset]
    assert len(cases) == 6
    for case in cases:
        option = ForwardVanillaOption(
            case["moneyness"],
            _TODAY + reset,
            PlainVanillaPayoff(OptionType[case["type"]], 0.0),
            EuropeanExercise(_TODAY + reset + case["tenor"]),
        )
        option.set_pricing_engine(engine)
        where = f"{case['tenor']} days, moneyness {case['moneyness']}, {case['type']}"
        if case["npv"] is None:
            assert math.isnan(option.npv()), where
        else:
            # The difference of two terms of the size of the spot, 100. The smallest price, 0.0094, moves by 1.7e-14 in C++
            # when an input changes in the last bit.
            tolerance.custom(option.npv(), case["npv"], abs_tol=2e-14, rel_tol=1e-12, reason=where)
        results = option.additional_results()
        for key, expected in case["results"].items():
            _check(results[key], expected, f"{where}, {key}")


@pytest.mark.parametrize("case", _REF["propagator"], ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}")
def test_propagator_matches_cpp(case: list[Any]) -> None:
    name, t, v, expected = case
    calculated = _engine(_PARAMETERS[name]).propagator(t, v)
    if expected is None:
        assert math.isnan(calculated)
    else:
        tolerance.custom(calculated, expected, abs_tol=0.0, rel_tol=1e-12, reason="density over 200 orders")


@pytest.mark.parametrize("case", _REF["forwardChF"], ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}")
def test_forward_characteristic_function_matches_cpp(case: list[Any]) -> None:
    name, v, re, im, expected_re, expected_im = case
    engine = _engine(_PARAMETERS[name]).forward_ch_f(SimpleQuote(1.0), v)
    calculated = engine.ch_f(complex(re, im), 0.75)
    tolerance.tight(calculated.real, expected_re)
    tolerance.tight(calculated.imag, expected_im)


def test_low_volatility_of_the_variance_is_refused() -> None:
    with pytest.raises(LibraryException) as error:
        _engine([0.04, 2.0, 0.05, 0.1, -0.7])
    assert str(error.value) == _REF["errors"]["low_sigma"]


@pytest.mark.parametrize("name", ["american", "digital"])
def test_other_options_are_refused(name: str) -> None:
    payoff: StrikedTypePayoff = PlainVanillaPayoff(OptionType.Call, 0.0)
    exercise: Exercise = EuropeanExercise(_TODAY + 90)
    if name == "american":
        exercise = AmericanExercise(_TODAY, _TODAY + 90)
    else:
        payoff = CashOrNothingPayoff(OptionType.Call, 0.0, 1.0)
    option = ForwardVanillaOption(1.0, _TODAY + 30, payoff, exercise)
    option.set_pricing_engine(_engine(_PARAMETERS["calm"]))
    with pytest.raises(LibraryException) as error:
        option.npv()
    assert str(error.value) == _REF["errors"][name]
