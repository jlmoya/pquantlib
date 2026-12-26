"""Engines that add many numbers one after the other: another order of the additions changes the last digits.

Reference: ``migration-harness/cpp/probes/java/pricingengines/sequential_sums_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.asian_option import AverageType, DiscreteAveragingAsianOption
from pquantlib.instruments.basket_option import AverageBasketPayoff, BasketOption
from pquantlib.instruments.float_float_swap import FloatFloatSwap
from pquantlib.instruments.float_float_swaption import FloatFloatSwaption
from pquantlib.instruments.swap import SwapType
from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.asian.analytic_discrete_geometric_average_price_engine import (
    AnalyticDiscreteGeometricAveragePriceAsianEngine,
)
from pquantlib.pricingengines.asian.analytic_discrete_geometric_average_strike_engine import (
    AnalyticDiscreteGeometricAverageStrikeAsianEngine,
)
from pquantlib.pricingengines.basket.choi_basket_engine import ChoiBasketEngine
from pquantlib.pricingengines.basket.deng_li_zhou_basket_engine import DengLiZhouBasketEngine
from pquantlib.pricingengines.basket.single_factor_bsm_basket_engine import SingleFactorBsmBasketEngine
from pquantlib.pricingengines.swaption.gaussian1d_floatfloat_swaption_engine import (
    Gaussian1dFloatFloatSwaptionEngine,
)
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/pricingengines/sequential/sums")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_ACT365 = Actual365Fixed()


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, _ACT365)


_RATE = _flat(0.031)


def _process(spot: float, dividend: float, volatility: float) -> GeneralizedBlackScholesProcess:
    return BlackScholesMertonProcess(
        x0=SimpleQuote(spot),
        dividend_ts=_flat(dividend),
        risk_free_ts=_RATE,
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=TARGET(), volatility=SimpleQuote(volatility), day_counter=_ACT365
        ),
    )


@pytest.mark.parametrize("fixings", [1, 7, 12, 52, 101, 250])
def test_geometric_average_of_many_fixings(fixings: int) -> None:
    stock = _process(100.0, 0.012, 0.23)
    dates = [_TODAY + i * 3 for i in range(1, fixings + 1)]
    exercise = EuropeanExercise(dates[-1])
    actual: list[float] = []
    for strike in (90.0, 101.3, 110.0):
        option = DiscreteAveragingAsianOption(
            AverageType.Geometric, 1.0, 0, dates, PlainVanillaPayoff(OptionType.Call, strike), exercise
        )
        option.set_pricing_engine(AnalyticDiscreteGeometricAveragePriceAsianEngine(stock))
        actual.append(option.npv())
        option.set_pricing_engine(AnalyticDiscreteGeometricAverageStrikeAsianEngine(stock))
        actual.append(option.npv())
    for value, expected in zip(actual, _CASES[f"geometric average/{fixings}"], strict=True):
        if expected is None:
            assert math.isnan(value)
        else:
            tolerance.exact(value, expected)


def _assets(n: int, constant: bool) -> list[GeneralizedBlackScholesProcess]:
    return [
        _process(50.0 + 7.3 * i, 0.01 + 0.0017 * i, 0.0 if constant else 0.15 + 0.013 * i) for i in range(n)
    ]


def _correlation(n: int) -> Matrix:
    return np.array(
        [[1.0 if i == j else 0.2 + 0.03 * ((i + j) % 5) for j in range(n)] for i in range(n)], dtype=np.float64
    )


def _weights(n: int, positive: int) -> Sequence[float]:
    return [0.31 + 0.07 * i if i < positive else -(0.05 + 0.013 * i) for i in range(n)]


_MATURITY = Date.from_ymd(16, Month.March, 2017)

type _BasketEngine = ChoiBasketEngine | DengLiZhouBasketEngine | SingleFactorBsmBasketEngine


def _basket(kind: OptionType, strike: float, weights: Sequence[float], engine: _BasketEngine) -> dict[str, float]:
    payoff = AverageBasketPayoff(PlainVanillaPayoff(kind, strike), weights)
    option = BasketOption(payoff, EuropeanExercise(_MATURITY))
    option.set_pricing_engine(engine)
    deltas = {k: v for k, v in option.additional_results().items() if k.startswith("forwardDelta")}
    return {"NPV": option.npv(), **deltas}


def _check(name: str, kind: OptionType, actual: dict[str, float]) -> None:
    expected = _CASES[f"{name}/{'call' if kind == OptionType.Call else 'put'}"]
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        tolerance.exact(actual[key], value)


_KINDS = pytest.mark.parametrize("kind", [OptionType.Call, OptionType.Put])


@_KINDS
@pytest.mark.parametrize("n", [3, 10, 14])
def test_deng_li_zhou(kind: OptionType, n: int) -> None:
    engine = DengLiZhouBasketEngine(_assets(n, False), _correlation(n))
    _check(f"Deng Li Zhou/{n}", kind, _basket(kind, 7.0, _weights(n, 1 if n == 3 else 4), engine))


@_KINDS
@pytest.mark.parametrize("n", [3, 10, 14])
def test_one_factor(kind: OptionType, n: int) -> None:
    weights = _weights(n, n)
    engine = SingleFactorBsmBasketEngine(_assets(n, False))
    _check(f"one factor/{n}", kind, _basket(kind, 60.0 * n / 3, weights, engine))
    engine = SingleFactorBsmBasketEngine(_assets(n, True))
    strike = 50.0 if kind == OptionType.Call else 1000.0
    _check(f"one factor, no volatility/{n}", kind, _basket(kind, strike, weights, engine))


@_KINDS
@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("control", [False, True])
def test_choi(kind: OptionType, n: int, control: bool) -> None:
    engine = ChoiBasketEngine(_assets(n, False), _correlation(n), 4.0, 2000, True, control)
    name = f"Choi/{n}/{'control variate' if control else 'plain'}"
    _check(name, kind, _basket(kind, 20.0, _weights(n, n // 2), engine))


class _FloatEngine(Gaussian1dFloatFloatSwaptionEngine):
    def guesses(self, option: FloatFloatSwaption, dates: Sequence[Date]) -> list[Array]:
        option.setup_arguments(self._arguments)
        return [self.initial_guess(d) for d in dates]


def test_initial_guess_of_a_calibration_basket() -> None:
    modified = BusinessDayConvention.ModifiedFollowing
    quarterly = Schedule.from_rule(
        _TODAY, Date.from_ymd(16, Month.September, 2025), Period(3, TimeUnit.Months), TARGET(), modified, modified,
        DateGeneration.Forward, False,
    )
    nominals = [100.1 - 1.37 * i for i in range(len(quarterly) - 1)]
    euribor = Euribor(Period(3, TimeUnit.Months), _RATE)
    swap = FloatFloatSwap(
        SwapType.Payer, nominals, nominals, quarterly, euribor, Actual360(), quarterly, euribor, Actual360()
    )
    first = Date.from_ymd(16, Month.September, 2016)
    engine = _FloatEngine(Gsr(_RATE, [], [0.01], [0.01]))
    option = FloatFloatSwaption(swap, EuropeanExercise(first))
    guesses = engine.guesses(option, [first + Period(y, TimeUnit.Years) for y in (0, 1, 2, 5)])
    for actual, expected in zip(np.concatenate(guesses).tolist(), _CASES["initial guess"], strict=True):
        tolerance.exact(actual, expected)
