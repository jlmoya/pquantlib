"""How many samples McSimulation takes for each way of asking, and what it refuses.

Reference: ``migration-harness/cpp/probes/java/pricingengines/mc_simulation_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, override

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.math.constants import (
    QL_EPSILON,
    QL_MAX_INTEGER,
    QL_MAX_REAL,
    QL_MIN_INTEGER,
    QL_MIN_POSITIVE_REAL,
    QL_MIN_REAL,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.mc_european_engine import MCEuropeanEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check

_CASES: list[dict[str, Any]] = load("java/pricingengines/mc/simulation")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)


def _of(kind: str) -> list[Any]:
    return [pytest.param(c, id=c["name"]) for c in _CASES if c["inputs"]["kind"] == kind]


def _process() -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward(_TODAY, 0.01, Actual365Fixed()),
        risk_free_ts=FlatForward(_TODAY, 0.03, Actual365Fixed()),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), volatility=0.2, day_counter=Actual365Fixed()
        ),
    )


def _priced(engine: MCEuropeanEngine) -> dict[str, Any]:
    ObservableSettings().evaluation_date = _TODAY
    option = EuropeanOption(PlainVanillaPayoff(OptionType.Call, 105.0), EuropeanExercise(_TODAY + 365))
    option.set_pricing_engine(engine)
    try:
        return {"value": option.npv(), "error estimate": option.error_estimate()}
    except LibraryException as e:
        return {"message": e.args[0]}


def _state(engine: MCEuropeanEngine) -> dict[str, Any]:
    samples = engine.sample_accumulator().samples()
    state: dict[str, Any] = {"samples": samples}
    if samples > 0:
        state["mean"] = engine.sample_accumulator().mean()
    if samples > 1:
        state["error"] = engine.error_estimate()
    return state


@pytest.mark.parametrize("case", _of("limits"))
def test_samples_and_tolerance(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    engine = MCEuropeanEngine(
        _process(),
        time_steps=1,
        antithetic_variate=inputs["antithetic"],
        required_samples=inputs["samples"],
        required_tolerance=math.inf if inputs["tolerance"] == "infinity" else inputs["tolerance"],
        max_samples=inputs["maximum"],
        seed=42,
    )
    actual = _priced(engine)
    if "state" in case["expected"]:
        actual["state"] = _state(engine)
    assert actual.keys() == case["expected"].keys()
    check(actual, case["expected"])


@pytest.mark.parametrize("case", _of("steps"))
def test_a_simulation_goes_on_from_where_it_is(case: dict[str, Any]) -> None:
    engine = MCEuropeanEngine(_process(), time_steps=1, required_samples=100, seed=42)
    _priced(engine)
    actual = [_state(engine)]
    steps: list[Callable[[], float]] = [
        lambda: engine.value_with_samples(250),
        lambda: engine.value_with_samples(250),
        lambda: engine.value_with_samples(249),
        lambda: engine.value(1.0, 600, 300),
        lambda: engine.value(0.5, 400, 200),
        lambda: engine.value(0.5, 280, 200),
        lambda: engine.value(0.5, 5000, 1),
        lambda: engine.value(0.3),
    ]
    for step in steps:
        try:
            outcome = {"value": step()}
        except LibraryException as e:
            outcome = {"message": e.args[0]}
        actual.append({**_state(engine), **outcome})
    assert [a.keys() for a in actual] == [e.keys() for e in case["expected"]]
    check(actual, case["expected"])


class _WithControl(MCEuropeanEngine):
    """A control variate, and of its parts only those that are given."""

    def __init__(self, control: str) -> None:
        super().__init__(_process(), time_steps=1, required_samples=10, seed=42)
        self._control_variate = True
        self._control: str = control

    @override
    def control_variate_value(self) -> float | None:
        if self._control == "no engine":
            return super().control_variate_value()
        return 5.0 if self._control == "no path pricer" else None


@pytest.mark.parametrize("case", _of("control"))
def test_a_control_variate_without_its_parts(case: dict[str, Any]) -> None:
    check(_priced(_WithControl(case["inputs"]["control"])), case["expected"])


def test_the_largest_number_of_samples() -> None:
    """Without a maximum it is ``QL_MAX_INTEGER``."""
    numbers = [QL_MIN_INTEGER, QL_MAX_INTEGER, QL_MIN_REAL, QL_MAX_REAL, QL_MIN_POSITIVE_REAL, QL_EPSILON]
    assert numbers == next(c["expected"] for c in _CASES if c["inputs"]["kind"] == "numbers")
