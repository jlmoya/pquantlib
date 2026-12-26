"""Heston processes without a dividend curve, and the engine for variance options that wants none.

Reference: ``migration-harness/cpp/probes/java/experimental/varianceoption/empty_dividend_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.varianceoption.variance_option import VarianceOption
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.models.equity.bates_model import BatesModel
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.pricingengines.vanilla.integral_heston_variance_option_engine import (
    IntegralHestonVarianceOptionEngine,
)
from pquantlib.processes.bates_process import BatesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/experimental/varianceoption/empty/dividend")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_CURVES: dict[str, tuple[int, float | None]] = {
    "engine, no dividend curve": (0, None),
    "engine, no dividend curve, rates from another date": (90, None),
    "engine, dividends of zero": (0, 0.0),
    "engine, dividends": (0, 0.03),
}


def _flat(rate: float, days_before: int = 0) -> FlatForward:
    return FlatForward.from_rate(_TODAY - days_before, rate, Actual360())


def _check(actual: Callable[[], object], expected: Any) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as e:
            actual()
        assert str(e.value) == expected
    elif isinstance(expected, bool):
        assert actual() is expected
    else:
        value = actual()
        assert isinstance(value, float)
        tolerance.tight(value, expected)


@pytest.mark.parametrize("name", list(_CURVES))
def test_engine_matches_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    days_before, dividend = _CURVES[name]

    def value(option_type: OptionType, strike: float, v0: float) -> float:
        option = VarianceOption(PlainVanillaPayoff(option_type, strike), 100.0, _TODAY, _TODAY + 360)
        process = HestonProcess(
            risk_free_rate=_flat(0.02, days_before),
            dividend_yield=None if dividend is None else _flat(dividend),
            s0=SimpleQuote(1.0),
            v0=v0,
            kappa=2.0,
            theta=0.01,
            sigma=0.1,
            rho=-0.5,
        )
        option.set_pricing_engine(IntegralHestonVarianceOptionEngine(process))
        return option.npv()

    call, put = _CASES[name]
    _check(lambda: value(OptionType.Call, 0.05, 2.0), call)
    # the integral in two dimensions takes many seconds
    if days_before == 0:
        _check(lambda: value(OptionType.Put, 0.7, 1.5), put)


def _processes() -> tuple[HestonProcess, BatesProcess]:
    ObservableSettings().evaluation_date = _TODAY
    curve, s0 = _flat(0.02), SimpleQuote(1.0)
    process = HestonProcess(
        risk_free_rate=curve, dividend_yield=None, s0=s0, v0=0.04, kappa=2.0, theta=0.05, sigma=0.3, rho=-0.5
    )
    bates = BatesProcess(
        risk_free_rate=curve,
        dividend_yield=None,
        s0=s0,
        v0=0.04,
        kappa=2.0,
        theta=0.05,
        sigma=0.3,
        rho=-0.5,
        lambda_=0.1,
        nu=-0.05,
        delta=0.1,
    )
    return process, bates


def test_process_matches_cpp() -> None:
    process, bates = _processes()
    x, dw = process.initial_values(), np.array([0.1, 0.2])
    actual: dict[str, Callable[[], object]] = {
        "drift": lambda: float(process.drift(0.0, x)[0]),
        "evolve": lambda: float(process.evolve(0.0, x, 0.1, dw)[0]),
        "pdf": lambda: process.pdf(0.1, 0.04, 1.0, 1e-3),
        "diffusion": lambda: float(process.diffusion(0.0, x)[0][0]),
        "time": lambda: process.time(_TODAY + 90),
        "Bates evolve": lambda: float(bates.evolve(0.0, x, 0.1, np.array([0.1, 0.2, 0.3, 0.4]))[0]),
    }
    assert actual.keys() == _CASES["process"].keys()
    for name, expected in _CASES["process"].items():
        _check(actual[name], expected)


def test_models_match_cpp() -> None:
    process, bates = _processes()
    model, bates_model = HestonModel(process), BatesModel(bates)
    option = EuropeanOption(PlainVanillaPayoff(OptionType.Call, 1.0), EuropeanExercise(_TODAY + 360))
    option.set_pricing_engine(AnalyticHestonEngine(model))
    actual: dict[str, Callable[[], object]] = {
        "theta": model.theta,
        "v0": lambda: model.process().v0,
        "empty": lambda: not model.process().has_dividend_yield(),
        "Bates lambda": bates_model.lambda_,
        "Bates empty": lambda: not bates_model.process().has_dividend_yield(),
        "option": option.npv,
    }
    assert actual.keys() == _CASES["model"].keys()
    for name, expected in _CASES["model"].items():
        _check(actual[name], expected)
