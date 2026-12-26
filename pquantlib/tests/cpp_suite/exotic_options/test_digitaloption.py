"""Digital options with European and American exercise.

# C++ parity: test-suite/digitaloption.cpp (v1.44.1). ``testCashAtHitOrNothingAmericanLowVolatility`` is in
# tests/pricingengines/test_low_volatility_binaries.py.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import AmericanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy
from pquantlib.payoffs import (
    AssetOrNothingPayoff,
    CashOrNothingPayoff,
    GapPayoff,
    OptionType,
    StrikedTypePayoff,
)
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_digital_american_engine import (
    AnalyticDigitalAmericanEngine,
    AnalyticDigitalAmericanKOEngine,
)
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.mc_digital_engine import MakeMCDigitalEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.time.date import Date

from ..utilities import time_to_days
from ._tools import Checks, Market, analytic_greeks, evaluation_date, numerical_greeks

_Row = tuple[OptionType, float, float, float, float, float, float, float, float, bool]


def _check(
    values: list[_Row],
    payoff_of: Callable[[OptionType, float], StrikedTypePayoff],
    exercise_of: Callable[[Date], Exercise],
    engine_of: Callable[[BlackScholesMertonProcess, bool], PricingEngine],
) -> None:
    today = evaluation_date()
    market = Market(Actual360(), today)
    checks = Checks()
    for option_type, strike, s, q, r, t, v, result, tol, knock_in in values:
        market.set(s, q, r, v)
        option = VanillaOption(payoff_of(option_type, strike), exercise_of(today + time_to_days(t)))
        option.set_pricing_engine(engine_of(market.process, knock_in))
        checks.close(option.npv(), result, tol, option_type.name, strike, s, q, r, t, v, knock_in)
    checks.done()


def _european(process: BlackScholesMertonProcess, _knock_in: bool) -> PricingEngine:
    return AnalyticEuropeanEngine(process)


def _american(process: BlackScholesMertonProcess, knock_in: bool) -> PricingEngine:
    return AnalyticDigitalAmericanEngine(process) if knock_in else AnalyticDigitalAmericanKOEngine(process)


def _at_hit(ex_date: Date) -> Exercise:
    return AmericanExercise(evaluation_date(), ex_date)


def _at_expiry(ex_date: Date) -> Exercise:
    return AmericanExercise(evaluation_date(), ex_date, payoff_at_expiry=True)


def test_cash_or_nothing_european_values() -> None:
    values: list[_Row] = [
        # "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 88
        # type, strike,  spot,    q,    r,    t,  vol,  value, tol
        (OptionType.Put, 80.00, 100.0, 0.06, 0.06, 0.75, 0.35, 2.6710, 1e-4, True),
    ]
    _check(values, lambda kind, strike: CashOrNothingPayoff(kind, strike, 10.0), EuropeanExercise, _european)


def test_asset_or_nothing_european_values() -> None:
    values: list[_Row] = [
        # "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 90
        # type, strike, spot,    q,    r,    t,  vol,   value, tol
        (OptionType.Put, 65.00, 70.0, 0.05, 0.07, 0.50, 0.27, 20.2069, 1e-4, True),
    ]
    _check(values, AssetOrNothingPayoff, EuropeanExercise, _european)


def test_gap_european_values() -> None:
    values: list[_Row] = [
        # "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 88
        # type, strike, spot,    q,    r,    t,  vol,   value, tol
        (OptionType.Call, 50.00, 50.0, 0.00, 0.09, 0.50, 0.20, -0.0053, 1e-4, True),
    ]
    _check(values, lambda kind, strike: GapPayoff(kind, strike, 57.00), EuropeanExercise, _european)


def test_cash_at_hit_or_nothing_american_values() -> None:
    values: list[_Row] = [
        # type, strike,   spot,    q,    r,   t,  vol,   value, tol
        # "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 95, case 1,2
        (OptionType.Put, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 9.7264, 1e-4, True),
        (OptionType.Call, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 11.6553, 1e-4, True),

        # the following cases are not taken from a reference paper or book
        # in the money options (guaranteed immediate payoff)
        (OptionType.Call, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 15.0000, 1e-16, True),
        (OptionType.Put, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 15.0000, 1e-16, True),
        # non null dividend (cross-tested with MC simulation)
        (OptionType.Put, 100.00, 105.00, 0.20, 0.10, 0.5, 0.20, 12.2715, 1e-4, True),
        (OptionType.Call, 100.00, 95.00, 0.20, 0.10, 0.5, 0.20, 8.9109, 1e-4, True),
        (OptionType.Call, 100.00, 105.00, 0.20, 0.10, 0.5, 0.20, 15.0000, 1e-16, True),
        (OptionType.Put, 100.00, 95.00, 0.20, 0.10, 0.5, 0.20, 15.0000, 1e-16, True),
    ]
    _check(values, lambda kind, strike: CashOrNothingPayoff(kind, strike, 15.00), _at_hit, _american)


def test_asset_at_hit_or_nothing_american_values() -> None:
    values: list[_Row] = [
        # type, strike,   spot,    q,    r,   t,  vol,   value, tol
        # "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 95, case 3,4
        (OptionType.Put, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 64.8426, 1e-04, True),
          # Haug value is wrong here, Haug VBA code is right
        (OptionType.Call, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 77.7017, 1e-04, True),
          # Haug value is wrong here, Haug VBA code is right
        # data from Haug VBA code results
        (OptionType.Put, 100.00, 105.00, 0.01, 0.10, 0.5, 0.20, 65.7811, 1e-04, True),
        (OptionType.Call, 100.00, 95.00, 0.01, 0.10, 0.5, 0.20, 76.8858, 1e-04, True),
        # in the money options  (guaranteed immediate payoff = spot)
        (OptionType.Call, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 105.0000, 1e-16, True),
        (OptionType.Put, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 95.0000, 1e-16, True),
        (OptionType.Call, 100.00, 105.00, 0.01, 0.10, 0.5, 0.20, 105.0000, 1e-16, True),
        (OptionType.Put, 100.00, 95.00, 0.01, 0.10, 0.5, 0.20, 95.0000, 1e-16, True),
    ]
    _check(values, AssetOrNothingPayoff, _at_hit, _american)


def test_cash_at_expiry_or_nothing_american_values() -> None:
    values: list[_Row] = [
        # type, strike,   spot,    q,    r,   t,  vol,   value, tol
        # "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 95, case 5,6,9,10
        (OptionType.Put, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 9.3604, 1e-4, True),
        (OptionType.Call, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 11.2223, 1e-4, True),
        (OptionType.Put, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 4.9081, 1e-4, False),
        (OptionType.Call, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 3.0461, 1e-4, False),
        # in the money options (guaranteed discounted payoff)
        (OptionType.Call, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 15.0000 * math.exp(-0.05), 1e-12, True),
        (OptionType.Put, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 15.0000 * math.exp(-0.05), 1e-12, True),
        # out of bonds case
        (OptionType.Call, 2.37, 2.33, 0.07, 0.43, 0.19, 0.005, 0.0000, 1e-4, False),
    ]
    _check(values, lambda kind, strike: CashOrNothingPayoff(kind, strike, 15.0), _at_expiry, _american)


def test_asset_at_expiry_or_nothing_american_values() -> None:
    values: list[_Row] = [
        # type, strike,   spot,    q,    r,   t,  vol,   value, tol
        # "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 - pag 95, case 7,8,11,12
        (OptionType.Put, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 64.8426, 1e-04, True),
        (OptionType.Call, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 77.7017, 1e-04, True),
        (OptionType.Put, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 40.1574, 1e-04, False),
        (OptionType.Call, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 17.2983, 1e-04, False),
        # data from Haug VBA code results
        (OptionType.Put, 100.00, 105.00, 0.01, 0.10, 0.5, 0.20, 65.5291, 1e-04, True),
        (OptionType.Call, 100.00, 95.00, 0.01, 0.10, 0.5, 0.20, 76.5951, 1e-04, True),
        # in the money options (guaranteed discounted payoff = forward * riskFreeDiscount
        # = spot * dividendDiscount)
        (OptionType.Call, 100.00, 105.00, 0.00, 0.10, 0.5, 0.20, 105.0000, 1e-12, True),
        (OptionType.Put, 100.00, 95.00, 0.00, 0.10, 0.5, 0.20, 95.0000, 1e-12, True),
        (OptionType.Call, 100.00, 105.00, 0.01, 0.10, 0.5, 0.20, 105.0000 * math.exp(-0.005), 1e-12, True),
        (OptionType.Put, 100.00, 95.00, 0.01, 0.10, 0.5, 0.20, 95.0000 * math.exp(-0.005), 1e-12, True),
    ]
    _check(values, AssetOrNothingPayoff, _at_expiry, _american)


def test_cash_at_hit_or_nothing_american_greeks() -> None:
    # Theta, dividend rho and vega are not available for digital options with American exercise.
    greeks = ("delta", "gamma", "rho")
    cash_payoff = 100.0
    today = evaluation_date()
    market = Market(Actual360())
    ex_date = today + 360
    kinds: list[tuple[Exercise, PricingEngine]] = [
        (EuropeanExercise(ex_date), AnalyticEuropeanEngine(market.process)),
        (AmericanExercise(today, ex_date, False), AnalyticDigitalAmericanEngine(market.process)),
    ]
    markets = [
        (100.0, q, r, v) for q in (0.04, 0.05, 0.06) for r in (0.01, 0.05, 0.15) for v in (0.11, 0.5, 1.2)
    ]
    checks = Checks()
    for (exercise, engine), option_type, strike in (
        (kind, option_type, strike)
        for kind in kinds
        for option_type in (OptionType.Call, OptionType.Put)
        for strike in (50.0, 99.5, 100.5, 150.0)
    ):
        option = VanillaOption(CashOrNothingPayoff(option_type, strike, cash_payoff), exercise)
        option.set_pricing_engine(engine)
        for quotes in markets:
            market.set(*quotes)
            value = option.npv()
            calculated = analytic_greeks(option, greeks)
            if value > 1.0e-6:
                expected = numerical_greeks(option, market, greeks)
                context = (type(exercise).__name__, option_type.name, strike, *quotes)
                checks.greeks(calculated, expected, *context, reference=value, tolerance=5.0e-5)
    checks.done()


def test_mc_cash_at_hit() -> None:
    values: list[_Row] = [
        # type, strike,   spot,    q,    r,   t,  vol,   value, tol
        (OptionType.Put, 100.00, 105.00, 0.20, 0.10, 0.5, 0.20, 12.2715, 1e-2, True),
        (OptionType.Call, 100.00, 95.00, 0.20, 0.10, 0.5, 0.20, 8.9109, 1e-2, True),
    ]
    time_steps_per_year = 90
    max_samples = 1000000
    required_samples = 2**14 - 1
    seed = 1

    def engine(process: BlackScholesMertonProcess, _knock_in: bool) -> PricingEngine:
        return (
            MakeMCDigitalEngine(process, LowDiscrepancy)
            .with_steps_per_year(time_steps_per_year)
            .with_brownian_bridge()
            .with_samples(required_samples)
            .with_max_samples(max_samples)
            .with_seed(seed)
            .engine()
        )

    _check(values, lambda kind, strike: CashOrNothingPayoff(kind, strike, 15.0), _at_hit, engine)
