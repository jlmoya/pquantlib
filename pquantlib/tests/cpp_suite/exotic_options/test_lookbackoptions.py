"""Lookback options with continuous observation, in closed form and by Monte Carlo.

# C++ parity: test-suite/lookbackoptions.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Callable

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise, Exercise
from pquantlib.instruments.lookback_option import (
    ContinuousFixedLookbackOption,
    ContinuousFloatingLookbackOption,
    ContinuousPartialFixedLookbackOption,
    ContinuousPartialFloatingLookbackOption,
)
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.payoffs import FloatingTypePayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.lookback.analytic_continuous_fixed_lookback_engine import (
    AnalyticContinuousFixedLookbackEngine,
)
from pquantlib.pricingengines.lookback.analytic_continuous_floating_lookback_engine import (
    AnalyticContinuousFloatingLookbackEngine,
)
from pquantlib.pricingengines.lookback.analytic_continuous_partial_fixed_lookback_engine import (
    AnalyticContinuousPartialFixedLookbackEngine,
)
from pquantlib.pricingengines.lookback.analytic_continuous_partial_floating_lookback_engine import (
    AnalyticContinuousPartialFloatingLookbackEngine,
)
from pquantlib.pricingengines.lookback.mc_lookback_engine import MakeMCLookbackEngine

from ..utilities import time_to_days
from ._tools import Checks, Market, evaluation_date

_Option = (
    ContinuousFixedLookbackOption
    | ContinuousFloatingLookbackOption
    | ContinuousPartialFixedLookbackOption
    | ContinuousPartialFloatingLookbackOption
)
_Engine = (
    AnalyticContinuousFixedLookbackEngine
    | AnalyticContinuousFloatingLookbackEngine
    | AnalyticContinuousPartialFixedLookbackEngine
    | AnalyticContinuousPartialFloatingLookbackEngine
)
_Row = tuple[OptionType, float, float, float, float, float, float, float, float, float, float, float]


def _check(
    values: list[_Row],
    option_of: Callable[[OptionType, float, float, float, float, Exercise], _Option],
    engine_type: type[_Engine],
) -> None:
    today = evaluation_date()
    market = Market(Actual360(), today)
    checks = Checks()
    for option_type, strike, minmax, s, q, r, t, v, level, t1, result, tol in values:
        market.set(s, q, r, v)
        option = option_of(option_type, strike, minmax, level, t1, EuropeanExercise(today + time_to_days(t)))
        option.set_pricing_engine(engine_type(market.process))
        checks.close(option.npv(), result, tol, option_type.name, strike, minmax, s, q, r, t, v, level, t1)
    checks.done()


def test_analytic_continuous_floating_lookback() -> None:
    values: list[_Row] = [
        # data from "Option Pricing Formulas", Haug, 1998, pg.61-62

        # type,             strike, minmax, s,     q,    r,    t,    v,    l, t1, result,  tol
        (OptionType.Call, 0, 100, 120.0, 0.06, 0.10, 0.50, 0.30, 0, 0, 25.3533, 1.0e-4),

        # data from "Connecting discrete and continuous path-dependent options",
        # Broadie, Glasserman & Kou, 1999, pg.70-74

        # type,             strike, minmax, s,     q,    r,    t,    v,    l, t1, result,  tol
        (OptionType.Call, 0, 100, 100.0, 0.00, 0.05, 1.00, 0.30, 0, 0, 23.7884, 1.0e-4),
        (OptionType.Call, 0, 100, 100.0, 0.00, 0.05, 0.20, 0.30, 0, 0, 10.7190, 1.0e-4),
        (OptionType.Call, 0, 100, 110.0, 0.00, 0.05, 0.20, 0.30, 0, 0, 14.4597, 1.0e-4),
        (OptionType.Put, 0, 100, 100.0, 0.00, 0.10, 0.50, 0.30, 0, 0, 15.3526, 1.0e-4),
        (OptionType.Put, 0, 110, 100.0, 0.00, 0.10, 0.50, 0.30, 0, 0, 16.8468, 1.0e-4),
        (OptionType.Put, 0, 120, 100.0, 0.00, 0.10, 0.50, 0.30, 0, 0, 21.0645, 1.0e-4),
    ]
    _check(
        values,
        lambda kind, _strike, minmax, _level, _t1, exercise: ContinuousFloatingLookbackOption(
            minmax, FloatingTypePayoff(kind), exercise
        ),
        AnalyticContinuousFloatingLookbackEngine,
    )


def test_analytic_continuous_fixed_lookback() -> None:
    values: list[_Row] = [
        # data from "Option Pricing Formulas", Haug, 1998, pg.63-64
        # type,            strike, minmax,  s,     q,    r,    t,    v,    l, t1, result,  tol
        (OptionType.Call, 95, 100, 100.0, 0.00, 0.10, 0.50, 0.10, 0, 0, 13.2687, 1.0e-4),
        (OptionType.Call, 95, 100, 100.0, 0.00, 0.10, 0.50, 0.20, 0, 0, 18.9263, 1.0e-4),
        (OptionType.Call, 95, 100, 100.0, 0.00, 0.10, 0.50, 0.30, 0, 0, 24.9857, 1.0e-4),
        (OptionType.Call, 100, 100, 100.0, 0.00, 0.10, 0.50, 0.10, 0, 0, 8.5126, 1.0e-4),
        (OptionType.Call, 100, 100, 100.0, 0.00, 0.10, 0.50, 0.20, 0, 0, 14.1702, 1.0e-4),
        (OptionType.Call, 100, 100, 100.0, 0.00, 0.10, 0.50, 0.30, 0, 0, 20.2296, 1.0e-4),
        (OptionType.Call, 105, 100, 100.0, 0.00, 0.10, 0.50, 0.10, 0, 0, 4.3908, 1.0e-4),
        (OptionType.Call, 105, 100, 100.0, 0.00, 0.10, 0.50, 0.20, 0, 0, 9.8905, 1.0e-4),
        (OptionType.Call, 105, 100, 100.0, 0.00, 0.10, 0.50, 0.30, 0, 0, 15.8512, 1.0e-4),
        (OptionType.Call, 95, 100, 100.0, 0.00, 0.10, 1.00, 0.10, 0, 0, 18.3241, 1.0e-4),
        (OptionType.Call, 95, 100, 100.0, 0.00, 0.10, 1.00, 0.20, 0, 0, 26.0731, 1.0e-4),
        (OptionType.Call, 95, 100, 100.0, 0.00, 0.10, 1.00, 0.30, 0, 0, 34.7116, 1.0e-4),
        (OptionType.Call, 100, 100, 100.0, 0.00, 0.10, 1.00, 0.10, 0, 0, 13.8000, 1.0e-4),
        (OptionType.Call, 100, 100, 100.0, 0.00, 0.10, 1.00, 0.20, 0, 0, 21.5489, 1.0e-4),
        (OptionType.Call, 100, 100, 100.0, 0.00, 0.10, 1.00, 0.30, 0, 0, 30.1874, 1.0e-4),
        (OptionType.Call, 105, 100, 100.0, 0.00, 0.10, 1.00, 0.10, 0, 0, 9.5445, 1.0e-4),
        (OptionType.Call, 105, 100, 100.0, 0.00, 0.10, 1.00, 0.20, 0, 0, 17.2965, 1.0e-4),
        (OptionType.Call, 105, 100, 100.0, 0.00, 0.10, 1.00, 0.30, 0, 0, 25.9002, 1.0e-4),

        (OptionType.Put, 95, 100, 100.0, 0.00, 0.10, 0.50, 0.10, 0, 0, 0.6899, 1.0e-4),
        (OptionType.Put, 95, 100, 100.0, 0.00, 0.10, 0.50, 0.20, 0, 0, 4.4448, 1.0e-4),
        (OptionType.Put, 95, 100, 100.0, 0.00, 0.10, 0.50, 0.30, 0, 0, 8.9213, 1.0e-4),
        (OptionType.Put, 100, 100, 100.0, 0.00, 0.10, 0.50, 0.10, 0, 0, 3.3917, 1.0e-4),
        (OptionType.Put, 100, 100, 100.0, 0.00, 0.10, 0.50, 0.20, 0, 0, 8.3177, 1.0e-4),
        (OptionType.Put, 100, 100, 100.0, 0.00, 0.10, 0.50, 0.30, 0, 0, 13.1579, 1.0e-4),
        (OptionType.Put, 105, 100, 100.0, 0.00, 0.10, 0.50, 0.10, 0, 0, 8.1478, 1.0e-4),
        (OptionType.Put, 105, 100, 100.0, 0.00, 0.10, 0.50, 0.20, 0, 0, 13.0739, 1.0e-4),
        (OptionType.Put, 105, 100, 100.0, 0.00, 0.10, 0.50, 0.30, 0, 0, 17.9140, 1.0e-4),
        (OptionType.Put, 95, 100, 100.0, 0.00, 0.10, 1.00, 0.10, 0, 0, 1.0534, 1.0e-4),
        (OptionType.Put, 95, 100, 100.0, 0.00, 0.10, 1.00, 0.20, 0, 0, 6.2813, 1.0e-4),
        (OptionType.Put, 95, 100, 100.0, 0.00, 0.10, 1.00, 0.30, 0, 0, 12.2376, 1.0e-4),
        (OptionType.Put, 100, 100, 100.0, 0.00, 0.10, 1.00, 0.10, 0, 0, 3.8079, 1.0e-4),
        (OptionType.Put, 100, 100, 100.0, 0.00, 0.10, 1.00, 0.20, 0, 0, 10.1294, 1.0e-4),
        (OptionType.Put, 100, 100, 100.0, 0.00, 0.10, 1.00, 0.30, 0, 0, 16.3889, 1.0e-4),
        (OptionType.Put, 105, 100, 100.0, 0.00, 0.10, 1.00, 0.10, 0, 0, 8.3321, 1.0e-4),
        (OptionType.Put, 105, 100, 100.0, 0.00, 0.10, 1.00, 0.20, 0, 0, 14.6536, 1.0e-4),
        (OptionType.Put, 105, 100, 100.0, 0.00, 0.10, 1.00, 0.30, 0, 0, 20.9130, 1.0e-4),
    ]
    _check(
        values,
        lambda kind, strike, minmax, _level, _t1, exercise: ContinuousFixedLookbackOption(
            minmax, PlainVanillaPayoff(kind, strike), exercise
        ),
        AnalyticContinuousFixedLookbackEngine,
    )


def test_analytic_continuous_partial_floating_lookback() -> None:
    values: list[_Row] = [
        # data from "Option Pricing Formulas, Second Edition", Haug, 2006, pg.146

        # type,         strike, minmax, s,    q,    r,    t,    v,    l,  t1,     result,   tol
        (OptionType.Call, 0, 90, 90, 0, 0.06, 1, 0.1, 1, 0.25, 8.6524, 1.0e-4),
        (OptionType.Call, 0, 90, 90, 0, 0.06, 1, 0.1, 1, 0.5, 9.2128, 1.0e-4),
        (OptionType.Call, 0, 90, 90, 0, 0.06, 1, 0.1, 1, 0.75, 9.5567, 1.0e-4),

        (OptionType.Call, 0, 110, 110, 0, 0.06, 1, 0.1, 1, 0.25, 10.5751, 1.0e-4),
        (OptionType.Call, 0, 110, 110, 0, 0.06, 1, 0.1, 1, 0.5, 11.2601, 1.0e-4),
        (OptionType.Call, 0, 110, 110, 0, 0.06, 1, 0.1, 1, 0.75, 11.6804, 1.0e-4),

        (OptionType.Call, 0, 90, 90, 0, 0.06, 1, 0.2, 1, 0.25, 13.3402, 1.0e-4),
        (OptionType.Call, 0, 90, 90, 0, 0.06, 1, 0.2, 1, 0.5, 14.5121, 1.0e-4),
        (OptionType.Call, 0, 90, 90, 0, 0.06, 1, 0.2, 1, 0.75, 15.314, 1.0e-4),

        (OptionType.Call, 0, 110, 110, 0, 0.06, 1, 0.2, 1, 0.25, 16.3047, 1.0e-4),
        (OptionType.Call, 0, 110, 110, 0, 0.06, 1, 0.2, 1, 0.5, 17.737, 1.0e-4),
        (OptionType.Call, 0, 110, 110, 0, 0.06, 1, 0.2, 1, 0.75, 18.7171, 1.0e-4),

        (OptionType.Call, 0, 90, 90, 0, 0.06, 1, 0.3, 1, 0.25, 17.9831, 1.0e-4),
        (OptionType.Call, 0, 90, 90, 0, 0.06, 1, 0.3, 1, 0.5, 19.6618, 1.0e-4),
        (OptionType.Call, 0, 90, 90, 0, 0.06, 1, 0.3, 1, 0.75, 20.8493, 1.0e-4),

        (OptionType.Call, 0, 110, 110, 0, 0.06, 1, 0.3, 1, 0.25, 21.9793, 1.0e-4),
        (OptionType.Call, 0, 110, 110, 0, 0.06, 1, 0.3, 1, 0.5, 24.0311, 1.0e-4),
        (OptionType.Call, 0, 110, 110, 0, 0.06, 1, 0.3, 1, 0.75, 25.4825, 1.0e-4),

        (OptionType.Put, 0, 90, 90, 0, 0.06, 1, 0.1, 1, 0.25, 2.7189, 1.0e-4),
        (OptionType.Put, 0, 90, 90, 0, 0.06, 1, 0.1, 1, 0.5, 3.4639, 1.0e-4),
        (OptionType.Put, 0, 90, 90, 0, 0.06, 1, 0.1, 1, 0.75, 4.1912, 1.0e-4),

        (OptionType.Put, 0, 110, 110, 0, 0.06, 1, 0.1, 1, 0.25, 3.3231, 1.0e-4),
        (OptionType.Put, 0, 110, 110, 0, 0.06, 1, 0.1, 1, 0.5, 4.2336, 1.0e-4),
        (OptionType.Put, 0, 110, 110, 0, 0.06, 1, 0.1, 1, 0.75, 5.1226, 1.0e-4),

        (OptionType.Put, 0, 90, 90, 0, 0.06, 1, 0.2, 1, 0.25, 7.9153, 1.0e-4),
        (OptionType.Put, 0, 90, 90, 0, 0.06, 1, 0.2, 1, 0.5, 9.5825, 1.0e-4),
        (OptionType.Put, 0, 90, 90, 0, 0.06, 1, 0.2, 1, 0.75, 11.0362, 1.0e-4),

        (OptionType.Put, 0, 110, 110, 0, 0.06, 1, 0.2, 1, 0.25, 9.6743, 1.0e-4),
        (OptionType.Put, 0, 110, 110, 0, 0.06, 1, 0.2, 1, 0.5, 11.7119, 1.0e-4),
        (OptionType.Put, 0, 110, 110, 0, 0.06, 1, 0.2, 1, 0.75, 13.4887, 1.0e-4),

        (OptionType.Put, 0, 90, 90, 0, 0.06, 1, 0.3, 1, 0.25, 13.4719, 1.0e-4),
        (OptionType.Put, 0, 90, 90, 0, 0.06, 1, 0.3, 1, 0.5, 16.1495, 1.0e-4),
        (OptionType.Put, 0, 90, 90, 0, 0.06, 1, 0.3, 1, 0.75, 18.4071, 1.0e-4),

        (OptionType.Put, 0, 110, 110, 0, 0.06, 1, 0.3, 1, 0.25, 16.4657, 1.0e-4),
        (OptionType.Put, 0, 110, 110, 0, 0.06, 1, 0.3, 1, 0.5, 19.7383, 1.0e-4),
        (OptionType.Put, 0, 110, 110, 0, 0.06, 1, 0.3, 1, 0.75, 22.4976, 1.0e-4),
    ]
    _check(
        values,
        lambda kind, _strike, minmax, level, t1, exercise: ContinuousPartialFloatingLookbackOption(
            minmax, level, evaluation_date() + time_to_days(t1), FloatingTypePayoff(kind), exercise
        ),
        AnalyticContinuousPartialFloatingLookbackEngine,
    )


def test_analytic_continuous_partial_fixed_lookback() -> None:
    values: list[_Row] = [
        # data from "Option Pricing Formulas, Second Edition", Haug, 2006, pg.148
        # type,         strike, minmax, s,    q,    r,    t,    v, l,   t1,  result,   tol
        (OptionType.Call, 90, 0, 100, 0, 0.06, 1, 0.1, 0, 0.25, 20.2845, 1.0e-4),
        (OptionType.Call, 90, 0, 100, 0, 0.06, 1, 0.1, 0, 0.5, 19.6239, 1.0e-4),
        (OptionType.Call, 90, 0, 100, 0, 0.06, 1, 0.1, 0, 0.75, 18.6244, 1.0e-4),

        (OptionType.Call, 110, 0, 100, 0, 0.06, 1, 0.1, 0, 0.25, 4.0432, 1.0e-4),
        (OptionType.Call, 110, 0, 100, 0, 0.06, 1, 0.1, 0, 0.5, 3.958, 1.0e-4),
        (OptionType.Call, 110, 0, 100, 0, 0.06, 1, 0.1, 0, 0.75, 3.7015, 1.0e-4),

        (OptionType.Call, 90, 0, 100, 0, 0.06, 1, 0.2, 0, 0.25, 27.5385, 1.0e-4),
        (OptionType.Call, 90, 0, 100, 0, 0.06, 1, 0.2, 0, 0.5, 25.8126, 1.0e-4),
        (OptionType.Call, 90, 0, 100, 0, 0.06, 1, 0.2, 0, 0.75, 23.4957, 1.0e-4),

        (OptionType.Call, 110, 0, 100, 0, 0.06, 1, 0.2, 0, 0.25, 11.4895, 1.0e-4),
        (OptionType.Call, 110, 0, 100, 0, 0.06, 1, 0.2, 0, 0.5, 10.8995, 1.0e-4),
        (OptionType.Call, 110, 0, 100, 0, 0.06, 1, 0.2, 0, 0.75, 9.8244, 1.0e-4),

        (OptionType.Call, 90, 0, 100, 0, 0.06, 1, 0.3, 0, 0.25, 35.4578, 1.0e-4),
        (OptionType.Call, 90, 0, 100, 0, 0.06, 1, 0.3, 0, 0.5, 32.7172, 1.0e-4),
        (OptionType.Call, 90, 0, 100, 0, 0.06, 1, 0.3, 0, 0.75, 29.1473, 1.0e-4),

        (OptionType.Call, 110, 0, 100, 0, 0.06, 1, 0.3, 0, 0.25, 19.725, 1.0e-4),
        (OptionType.Call, 110, 0, 100, 0, 0.06, 1, 0.3, 0, 0.5, 18.4025, 1.0e-4),
        (OptionType.Call, 110, 0, 100, 0, 0.06, 1, 0.3, 0, 0.75, 16.2976, 1.0e-4),

        (OptionType.Put, 90, 0, 100, 0, 0.06, 1, 0.1, 0, 0.25, 0.4973, 1.0e-4),
        (OptionType.Put, 90, 0, 100, 0, 0.06, 1, 0.1, 0, 0.5, 0.4632, 1.0e-4),
        (OptionType.Put, 90, 0, 100, 0, 0.06, 1, 0.1, 0, 0.75, 0.3863, 1.0e-4),

        (OptionType.Put, 110, 0, 100, 0, 0.06, 1, 0.1, 0, 0.25, 12.6978, 1.0e-4),
        (OptionType.Put, 110, 0, 100, 0, 0.06, 1, 0.1, 0, 0.5, 10.9492, 1.0e-4),
        (OptionType.Put, 110, 0, 100, 0, 0.06, 1, 0.1, 0, 0.75, 9.1555, 1.0e-4),

        (OptionType.Put, 90, 0, 100, 0, 0.06, 1, 0.2, 0, 0.25, 4.5863, 1.0e-4),
        (OptionType.Put, 90, 0, 100, 0, 0.06, 1, 0.2, 0, 0.5, 4.1925, 1.0e-4),
        (OptionType.Put, 90, 0, 100, 0, 0.06, 1, 0.2, 0, 0.75, 3.5831, 1.0e-4),

        (OptionType.Put, 110, 0, 100, 0, 0.06, 1, 0.2, 0, 0.25, 19.0255, 1.0e-4),
        (OptionType.Put, 110, 0, 100, 0, 0.06, 1, 0.2, 0, 0.5, 16.9433, 1.0e-4),
        (OptionType.Put, 110, 0, 100, 0, 0.06, 1, 0.2, 0, 0.75, 14.6505, 1.0e-4),

        (OptionType.Put, 90, 0, 100, 0, 0.06, 1, 0.3, 0, 0.25, 9.9348, 1.0e-4),
        (OptionType.Put, 90, 0, 100, 0, 0.06, 1, 0.3, 0, 0.5, 9.1111, 1.0e-4),
        (OptionType.Put, 90, 0, 100, 0, 0.06, 1, 0.3, 0, 0.75, 7.9267, 1.0e-4),

        (OptionType.Put, 110, 0, 100, 0, 0.06, 1, 0.3, 0, 0.25, 25.2112, 1.0e-4),
        (OptionType.Put, 110, 0, 100, 0, 0.06, 1, 0.3, 0, 0.5, 22.8217, 1.0e-4),
        (OptionType.Put, 110, 0, 100, 0, 0.06, 1, 0.3, 0, 0.75, 20.0566, 1.0e-4),
    ]
    _check(
        values,
        lambda kind, strike, _minmax, _level, t1, exercise: ContinuousPartialFixedLookbackOption(
            evaluation_date() + time_to_days(t1), PlainVanillaPayoff(kind, strike), exercise
        ),
        AnalyticContinuousPartialFixedLookbackEngine,
    )


def test_monte_carlo_lookback() -> None:
    tolerance = 0.1
    strike = 90
    t = 1
    t1 = 0.25
    min_max = 100
    lambda_ = 1
    today = evaluation_date()
    exercise = EuropeanExercise(today + time_to_days(t))
    process = Market(Actual360(), today, spot=100, q=0, r=0.06, vol=0.1).process
    lookback_date = today + time_to_days(t1)
    checks = Checks()
    for option_type in (OptionType.Call, OptionType.Put):
        payoff = PlainVanillaPayoff(option_type, strike)
        floating_payoff = FloatingTypePayoff(option_type)
        options: list[tuple[str, _Option, _Engine]] = [
            (
                "Partial Fixed",
                ContinuousPartialFixedLookbackOption(lookback_date, payoff, exercise),
                AnalyticContinuousPartialFixedLookbackEngine(process),
            ),
            (
                "Fixed",
                ContinuousFixedLookbackOption(min_max, payoff, exercise),
                AnalyticContinuousFixedLookbackEngine(process),
            ),
            (
                "Partial Floating",
                ContinuousPartialFloatingLookbackOption(
                    min_max, lambda_, lookback_date, floating_payoff, exercise
                ),
                AnalyticContinuousPartialFloatingLookbackEngine(process),
            ),
            (
                "Floating",
                ContinuousFloatingLookbackOption(min_max, floating_payoff, exercise),
                AnalyticContinuousFloatingLookbackEngine(process),
            ),
        ]
        for name, option, analytic_engine in options:
            option.set_pricing_engine(analytic_engine)
            analytical = option.npv()
            option.set_pricing_engine(
                MakeMCLookbackEngine(process, type(option), PseudoRandom)
                .with_steps(2000)
                .with_antithetic_variate()
                .with_seed(1)
                .with_absolute_tolerance(tolerance)
                .engine()
            )
            checks.close(option.npv(), analytical, tolerance, name, option_type.name)
    checks.done()
