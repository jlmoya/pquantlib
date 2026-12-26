"""What a GlobalBootstrap hands to the optimizer, the first time and after its inputs have changed, and what it finds.

C++ probe: migration-harness/cpp/probes/java/termstructures/yield/global_bootstrap_guess_probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.math.array import Array
from pquantlib.math.ieee import exp
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.global_bootstrap import AdditionalBootstrapVariables, GlobalBootstrap
from pquantlib.termstructures.global_bootstrap_vars import SimpleQuoteVariables
from pquantlib.termstructures.multi_curve import MultiCurve
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.futures_rate_helper import FuturesRateHelper
from pquantlib.termstructures.yield_.piecewise_spread_yield_curve import (
    PiecewiseSpreadYieldCurve,
    SpreadTraits,
)
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount, ForwardRate, SimpleZeroYield, ZeroYield
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/termstructures/yield/global/bootstrap/guess")["cases"]
_TODAY = Date.from_ymd(15, Month.January, 2026)
_ACCURACY = 1.0e-12
_TRAITS: dict[str, Any] = {
    "discount": (Discount, None),
    "zero": (ZeroYield, None),
    "forward": (ForwardRate, BackwardFlatInterpolation),
    "simple_zero": (SimpleZeroYield, None),
}


class _Recorder(OptimizationMethod):
    """Levenberg-Marquardt that keeps the point each minimization starts from."""

    def __init__(self) -> None:
        self.guesses: list[Array] = []
        self._lm = LevenbergMarquardt(_ACCURACY, _ACCURACY, _ACCURACY)

    def minimize(self, problem: Problem, end_criteria: EndCriteria) -> Type:
        self.guesses.append(np.array(problem.current_value))
        return self._lm.minimize(problem, end_criteria)


class _Variables(AdditionalBootstrapVariables):
    """SimpleQuoteVariables that keeps what it is told about the curve."""

    def __init__(self, quotes: list[SimpleQuote]) -> None:
        self._variables = SimpleQuoteVariables(quotes, [0.01, 0.02], [None, 0.0])
        self.valid: list[bool] = []

    def initialize(self, valid_data: bool) -> Array:
        self.valid.append(valid_data)
        return self._variables.initialize(valid_data)

    def update(self, x: Array) -> None:
        self._variables.update(x)


class _Guess:
    """A guess of the caller, that keeps what it is told about the curve."""

    def __init__(self, discounts: bool) -> None:
        self._discounts = discounts
        self.given: list[tuple[list[float], list[float]]] = []

    def __call__(self, times: list[float], data: list[float]) -> Array:
        self.given.append((times, data))
        if self._discounts:
            return np.array([exp(-0.03 * t) for t in times[1:]])
        return np.array([0.03 + 0.001 * i for i in range(len(times) - 1)])


class _Market:
    def __init__(self, shift: float, discount: YieldTermStructure | None = None) -> None:
        convention = BusinessDayConvention.ModifiedFollowing
        self.quotes = [SimpleQuote(0.02 + shift + 0.001 * months) for months in (1, 3)]
        self.quotes.append(SimpleQuote(100.0 - 100.0 * (0.027 + shift)))
        self.quotes += [SimpleQuote(0.028 + shift + 0.001 * years) for years in (2, 5)]
        self.helpers: list[BootstrapHelper[Any]] = [
            DepositRateHelper(q, Period(months, TimeUnit.Months), 2, TARGET(), convention, True, Actual360())
            for q, months in zip(self.quotes[:2], (1, 3), strict=True)
        ]
        # expires on June 18th, whatever the evaluation date
        self.helpers.append(
            FuturesRateHelper(
                self.quotes[2],
                Date.from_ymd(18, Month.March, 2026),
                3,
                calendar=TARGET(),
                convention=convention,
                end_of_month=True,
                day_counter=Actual360(),
            )
        )
        self.helpers += [
            SwapRateHelper(
                q,
                Period(years, TimeUnit.Years),
                TARGET(),
                Frequency.Annual,
                BusinessDayConvention.Unadjusted,
                Thirty360(Convention.BondBasis),
                Euribor(Period(6, TimeUnit.Months)),
                discount_curve=discount,
            )
            for q, years in zip(self.quotes[3:], (2, 5), strict=True)
        ]

    def move(self, shift: float) -> None:
        for i, q in enumerate(self.quotes):
            q.set_value(q.value() + (-100.0 * shift if i == 2 else shift))


def _same(actual: Any, expected: list[float], what: str) -> None:
    for a, e in zip(actual, expected, strict=True):
        tolerance.tight(float(a), e, reason=what)


def _check_state(curve: PiecewiseYieldCurve, expected: dict[str, Any], what: str) -> None:
    assert [d.serial_number() for d in curve.dates()] == expected["dates"], what
    assert curve.max_date().serial_number() == expected["max_date"], what
    _same(curve.data(), expected["data"], what)


def _go_to(d: Date) -> None:
    ObservableSettings().evaluation_date = d


def _changes(market: _Market) -> dict[str, Callable[[], None]]:
    return {
        "first": lambda: None,
        "quotes_moved": lambda: market.move(0.0025),
        "next_day": lambda: _go_to(_TODAY + 1),
        "future_expired": lambda: _go_to(Date.from_ymd(1, Month.July, 2026)),
        "quotes_moved_again": lambda: market.move(-0.005),
    }


def _single_cases() -> list[Any]:
    return [pytest.param(c, id=c["name"]) for c in _CASES if not c["inputs"]["multi"]]


@pytest.mark.parametrize("case", _single_cases())
def test_single_curve(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    kind, moving = case["inputs"]["traits"], case["inputs"]["moving"]
    market, recorder = _Market(0.0), _Recorder()
    settlement = TARGET().advance(_TODAY, 2, TimeUnit.Days)
    variables: _Variables | None = None
    guess = _Guess(kind == "discount") if case["inputs"]["guess"] else None
    if case["inputs"]["variables"]:
        quotes = [SimpleQuote(0.5), SimpleQuote(0.5)]
        variables = _Variables(quotes)

        def penalties(_times: list[float], data: list[float]) -> Array:
            return np.array([quotes[0].value() - 0.1 * data[-1], quotes[1].value() - 0.05])

        bootstrap = GlobalBootstrap(
            Discount, _ACCURACY, recorder, additional_penalties=penalties, additional_variables=variables
        )
    else:
        traits = SpreadTraits if kind == "spread" else _TRAITS[kind][0]
        bootstrap = GlobalBootstrap(traits, _ACCURACY, recorder, initial_guess_fn=guess)
    if kind == "spread":
        base = FlatForward.from_rate(settlement, 0.025, Actual365Fixed())
        curve: PiecewiseYieldCurve = PiecewiseSpreadYieldCurve(base, market.helpers, bootstrap=bootstrap)
    else:
        traits, interpolator = _TRAITS[kind]
        curve = PiecewiseYieldCurve(
            traits,
            None if moving else settlement,
            market.helpers,
            Actual365Fixed(),
            TARGET() if moving else None,
            interpolator,
            settlement_days=2 if moving else None,
            bootstrap=bootstrap,
        )
    curve.enable_extrapolation()

    changes = _changes(market)
    for n, step in enumerate(case["expected"], start=1):
        changes[step["step"]]()
        _check_state(curve, step, step["step"])
        assert len(recorder.guesses) == n
        _same(recorder.guesses[-1], step["guess"], step["step"])
        if variables is not None:
            assert variables.valid[-1] is step["valid"]
        if guess is not None:
            assert len(guess.given) == n
            times, data = guess.given[-1]
            _same(times, step["given"]["times"], step["step"])
            _same(data, step["given"]["data"], step["step"])


def test_two_curves_at_once() -> None:
    (case,) = [c for c in _CASES if c["inputs"]["multi"]]
    ObservableSettings().evaluation_date = _TODAY
    discount_link = RelinkableYieldTermStructure()
    discount_market, forecast_market = _Market(-0.005), _Market(0.0, discount_link)
    recorder = _Recorder()

    def curve(traits: Any, market: _Market) -> PiecewiseYieldCurve:
        return PiecewiseYieldCurve(
            traits,
            None,
            market.helpers,
            Actual365Fixed(),
            TARGET(),
            settlement_days=2,
            bootstrap=GlobalBootstrap(traits, _ACCURACY),
        )

    curves = MultiCurve(
        optimizer=recorder, end_criteria=EndCriteria(1000, 10, _ACCURACY, _ACCURACY, _ACCURACY)
    )
    discount = curves.add_bootstrapped_curve(discount_link, curve(Discount, discount_market))
    forecast = curves.add_bootstrapped_curve(None, curve(ZeroYield, forecast_market))

    changes = _changes(discount_market)
    for n, step in enumerate(case["expected"], start=1):
        changes[step["step"]]()
        _check_state(discount, step["discount"], step["step"])
        _check_state(forecast, step["forecast"], step["step"])
        assert len(recorder.guesses) == n
        _same(recorder.guesses[-1], step["guess"], step["step"])


def test_the_reference_is_complete() -> None:
    assert len(_CASES) == len(_single_cases()) + 1 == 13
    assert [len(c["expected"]) for c in _CASES] == [5, 5, 5, 5, 3, 3, 3, 3, 5, 5, 5, 3, 4]
