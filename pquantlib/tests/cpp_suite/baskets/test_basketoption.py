"""Basket and spread options.

# C++ parity: test-suite/basketoption.cpp (v1.44.1).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from typing import NamedTuple, cast

import numpy as np
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.year_fraction_to_date import round_to_day_start, year_fraction_to_date
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.experimental.volatility.svi_smile_section import SviSmileSection
from pquantlib.instruments.basket_option import (
    AverageBasketPayoff,
    BasketOption,
    MaxBasketPayoff,
    MinBasketPayoff,
    SpreadBasketPayoff,
)
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.array import dot_product, inner_product
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.matrix import Matrix
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy
from pquantlib.math.randomnumbers.sobol_brownian_bridge_rsg import Ordering, SobolBrownianBridgeRsg
from pquantlib.math.randomnumbers.sobol_rsg import DirectionIntegers, SobolRsg
from pquantlib.math.statistics.incremental_statistics import IncrementalStatistics
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.basket.bjerksund_stensland_spread_engine import BjerksundStenslandSpreadEngine
from pquantlib.pricingengines.basket.choi_basket_engine import ChoiBasketEngine
from pquantlib.pricingengines.basket.deng_li_zhou_basket_engine import DengLiZhouBasketEngine
from pquantlib.pricingengines.basket.fd_2d_black_scholes_vanilla_engine import Fd2dBlackScholesVanillaEngine
from pquantlib.pricingengines.basket.fd_ndim_black_scholes_vanilla_engine import (
    FdndimBlackScholesVanillaEngine,
)
from pquantlib.pricingengines.basket.gaussian_copula_spread_engine import GaussianCopulaSpreadEngine
from pquantlib.pricingengines.basket.kirk_engine import KirkEngine
from pquantlib.pricingengines.basket.mc_american_basket_engine import MakeMCAmericanBasketEngine
from pquantlib.pricingengines.basket.mc_european_basket_engine import MakeMCEuropeanBasketEngine
from pquantlib.pricingengines.basket.operator_splitting_spread_engine import OperatorSplittingSpreadEngine
from pquantlib.pricingengines.basket.pearson_spread_engine import PearsonSpreadEngine
from pquantlib.pricingengines.basket.single_factor_bsm_basket_engine import (
    SingleFactorBsmBasketEngine,
    SumExponentialsRootSolver,
)
from pquantlib.pricingengines.basket.spread_black_scholes_vanilla_engine import (
    SpreadBlackScholesVanillaEngine,
)
from pquantlib.pricingengines.basket.stulz_engine import StulzEngine
from pquantlib.pricingengines.mc_rng_traits import RngTraits
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.processes.black_process import BlackProcess
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.black_scholes_process import BlackScholesProcess
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.heston_black_vol_surface import HestonBlackVolSurface
from pquantlib.termstructures.volatility.equity_fx.piecewise_black_variance_surface import (
    PiecewiseBlackVarianceSurface,
)
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate, flat_vol, relative_error, time_to_days


def _correlation(n: int, rho: float) -> Matrix:
    matrix = np.full((n, n), rho, dtype=np.float64)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def test_euro_two_values() -> None:
    # Firth's spreadsheet and Haug, Option Pricing Formulas, pp. 56-60.
    # Basket, type, strike, spots, dividends, rate, years, vols, rho, value, absolute tolerance.
    # fmt: off
    values = [
        (MinBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.90, 10.898, 1.0e-3),
        (MinBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.70, 8.483, 1.0e-3),
        (MinBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.50, 6.844, 1.0e-3),
        (MinBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 5.531, 1.0e-3),
        (MinBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.10, 4.413, 1.0e-3),
        (MinBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.50, 0.70, 0.00, 4.981, 1.0e-3),
        (MinBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.50, 0.30, 0.00, 4.159, 1.0e-3),
        (MinBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.50, 0.10, 0.00, 2.597, 1.0e-3),
        (MinBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.50, 0.10, 0.50, 4.030, 1.0e-3),
        (MaxBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.90, 17.565, 1.0e-3),
        (MaxBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.70, 19.980, 1.0e-3),
        (MaxBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.50, 21.619, 1.0e-3),
        (MaxBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 22.932, 1.0e-3),
        (MaxBasketPayoff, OptionType.Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.10, 24.049, 1.1e-3),
        (MaxBasketPayoff, OptionType.Call, 100.0, 80.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 16.508, 1.0e-3),
        (MaxBasketPayoff, OptionType.Call, 100.0, 80.0, 80.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 8.049, 1.0e-3),
        (MaxBasketPayoff, OptionType.Call, 100.0, 80.0, 120.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 30.141, 1.0e-3),
        (MaxBasketPayoff, OptionType.Call, 100.0, 120.0, 120.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 42.889, 1.0e-3),
        (MinBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.90, 11.369, 1.0e-3),
        (MinBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.70, 12.856, 1.0e-3),
        (MinBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.50, 13.890, 1.0e-3),
        (MinBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 14.741, 1.0e-3),
        (MinBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.10, 15.485, 1.0e-3),
        (MinBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 0.50, 0.30, 0.30, 0.10, 11.893, 1.0e-3),
        (MinBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 0.25, 0.30, 0.30, 0.10, 8.881, 1.0e-3),
        (MinBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 2.00, 0.30, 0.30, 0.10, 19.268, 1.0e-3),
        (MaxBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.90, 7.339, 1.0e-3),
        (MaxBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.70, 5.853, 1.0e-3),
        (MaxBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.50, 4.818, 1.0e-3),
        (MaxBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 3.967, 1.1e-3),
        (MaxBasketPayoff, OptionType.Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.10, 3.223, 1.0e-3),
        (MinBasketPayoff, OptionType.Call, 98.0, 100.0, 105.0, 0.00, 0.00, 0.05, 0.50, 0.11, 0.16, 0.63, 4.8177, 1.0e-4),
        (MaxBasketPayoff, OptionType.Call, 98.0, 100.0, 105.0, 0.00, 0.00, 0.05, 0.50, 0.11, 0.16, 0.63, 11.6323, 1.0e-4),
        (MinBasketPayoff, OptionType.Put, 98.0, 100.0, 105.0, 0.00, 0.00, 0.05, 0.50, 0.11, 0.16, 0.63, 2.0376, 1.0e-4),
        (MaxBasketPayoff, OptionType.Put, 98.0, 100.0, 105.0, 0.00, 0.00, 0.05, 0.50, 0.11, 0.16, 0.63, 0.5731, 1.0e-4),
        (MinBasketPayoff, OptionType.Call, 98.0, 100.0, 105.0, 0.06, 0.09, 0.05, 0.50, 0.11, 0.16, 0.63, 2.9340, 1.0e-4),
        (MinBasketPayoff, OptionType.Put, 98.0, 100.0, 105.0, 0.06, 0.09, 0.05, 0.50, 0.11, 0.16, 0.63, 3.5224, 1.0e-4),
        (MaxBasketPayoff, OptionType.Call, 98.0, 100.0, 105.0, 0.06, 0.09, 0.05, 0.50, 0.11, 0.16, 0.63, 8.0701, 1.0e-4),
        (MaxBasketPayoff, OptionType.Put, 98.0, 100.0, 105.0, 0.06, 0.09, 0.05, 0.50, 0.11, 0.16, 0.63, 1.2181, 1.0e-4),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.20, -0.5, 4.7530, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.20, 0.0, 3.7970, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.20, 0.5, 2.5537, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.25, 0.20, -0.5, 5.4275, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.25, 0.20, 0.0, 4.3712, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.25, 0.20, 0.5, 3.0086, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.25, -0.5, 5.4061, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.25, 0.0, 4.3451, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.25, 0.5, 2.9723, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.20, -0.5, 10.7517, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.20, 0.0, 8.7020, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.20, 0.5, 6.0257, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.25, 0.20, -0.5, 12.1941, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.25, 0.20, 0.0, 9.9340, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.25, 0.20, 0.5, 7.0067, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.25, -0.5, 12.1483, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.25, 0.0, 9.8780, 1.0e-3),
        (SpreadBasketPayoff, OptionType.Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.25, 0.5, 6.9284, 1.0e-3),
    ]
    # fmt: on
    dc, today = Actual360(), Date.todays_date()
    s1, s2, q1, q2, r, v1, v2 = (SimpleQuote(0.0) for _ in range(7))
    div1, div2, rate = (flat_rate(quote, dc, today) for quote in (q1, q2, r))
    vol1, vol2 = (flat_vol(quote, dc, today) for quote in (v1, v2))
    failures: list[str] = []
    for row in values:
        basket, kind, strike, x, y, d1, d2, risk_free, t, sigma1, sigma2, rho, expected, tol = row
        s1.set_value(x)
        s2.set_value(y)
        q1.set_value(d1)
        q2.set_value(d2)
        r.set_value(risk_free)
        v1.set_value(sigma1)
        v2.set_value(sigma2)
        if basket is SpreadBasketPayoff:
            p1 = BlackProcess(x0=s1, risk_free_ts=rate, black_vol_ts=vol1)
            p2 = BlackProcess(x0=s2, risk_free_ts=rate, black_vol_ts=vol2)
            analytic = KirkEngine(p1, p2, rho)
        else:
            p1 = BlackScholesMertonProcess(x0=s1, dividend_ts=div1, risk_free_ts=rate, black_vol_ts=vol1)
            p2 = BlackScholesMertonProcess(x0=s2, dividend_ts=div2, risk_free_ts=rate, black_vol_ts=vol2)
            analytic = StulzEngine(p1, p2, rho)
        process = StochasticProcessArray([p1, p2], _correlation(2, rho))
        mc = (
            MakeMCEuropeanBasketEngine(process)
            .with_steps_per_year(1)
            .with_samples(10000)
            .with_seed(42)
            .engine()
        )
        fd = Fd2dBlackScholesVanillaEngine(p1, p2, rho, 50, 50, 15)
        option = BasketOption(
            basket(PlainVanillaPayoff(kind, strike)), EuropeanExercise(today + time_to_days(t))
        )
        for engine, scale, limit in ((analytic, 1.0, tol), (fd, expected, 0.01), (mc, x, 0.01)):
            option.set_pricing_engine(engine)
            value = option.npv()
            error = relative_error(value, expected, scale)
            if not error <= limit:
                failures.append(f"{row} {type(engine).__name__} {value=}, {error=} > {limit}")
    assert not failures, "\n".join(failures)


def _longstaff_schwartz(
    process: StochasticProcessArray, steps: int, samples: int, seed: int
) -> PricingEngine:
    return (
        MakeMCAmericanBasketEngine(process)
        .with_steps(steps)
        .with_antithetic_variate()
        .with_samples(samples)
        .with_calibration_samples(samples // 4)
        .with_seed(seed)
        .engine()
    )


def _three_assets(
    today: Date, spot: float, dividend: float, vols: tuple[float, float, float], correlation: Matrix
) -> StochasticProcessArray:
    dc = Actual360()
    q, r = flat_rate(dividend, dc, today), flat_rate(0.05, dc, today)
    return StochasticProcessArray(
        [
            BlackScholesMertonProcess(
                x0=SimpleQuote(spot), dividend_ts=q, risk_free_ts=r, black_vol_ts=flat_vol(v, dc, today)
            )
            for v in vols
        ],
        correlation,
    )


def test_barraquand_three_values() -> None:
    # Barraquand and Martineau (1995), table 3. Strike, months, correlation, European and American values.
    values = [
        (35.0, 1.00, 0.0, 0.00, 0.00),
        (40.0, 1.00, 0.0, 0.13, 0.23),
        (45.0, 1.00, 0.0, 2.26, 5.00),
        (40.0, 4.00, 0.0, 0.25, 0.44),
        (45.0, 4.00, 0.0, 1.55, 5.00),
        (45.0, 7.00, 0.0, 1.41, 5.00),
        (40.0, 7.00, 0.5, 0.91, 1.19),
    ]
    today = Date.todays_date()
    failures: list[str] = []
    for strike, months, rho, euro, american in values:
        process = _three_assets(today, 40.0, 0.0, (0.20, 0.30, 0.50), _correlation(3, rho))
        maturity = today + int(months) * 30
        quasi = (
            MakeMCEuropeanBasketEngine(process, LowDiscrepancy)
            .with_steps_per_year(1)
            .with_samples(8091)
            .with_seed(42)
            .engine()
        )
        lsm = _longstaff_schwartz(process, 500, 1000, 1)
        for exercise, engine, expected in (
            (EuropeanExercise(maturity), quasi, euro),
            (AmericanExercise(today, maturity), lsm, american),
        ):
            option = BasketOption(MaxBasketPayoff(PlainVanillaPayoff(OptionType.Put, strike)), exercise)
            option.set_pricing_engine(engine)
            value = option.npv()
            if not relative_error(value, expected, 40.0) <= 0.01:
                failures.append(
                    f"{strike=}, {months=}, {rho=}, {type(engine).__name__}, {value=}, {expected=}"
                )
    assert not failures, "\n".join(failures)


def test_tavella_values() -> None:
    today = Date.todays_date()
    correlation = np.array([[1.0, -0.25, 0.25], [-0.25, 1.0, 0.3], [0.25, 0.3, 1.0]])
    process = _three_assets(today, 100.0, 0.1, (0.2, 0.2, 0.2), correlation)
    # Tavella's maturity goes through timeToDays, unlike the 30-day months of Barraquand.
    option = BasketOption(
        MaxBasketPayoff(PlainVanillaPayoff(OptionType.Call, 100.0)),
        AmericanExercise(today, today + time_to_days(3.0)),
    )
    option.set_pricing_engine(_longstaff_schwartz(process, 20, 10000, 0))
    value = option.npv()
    estimate = option.error_estimate()
    assert relative_error(value, 18.082, 100.0) <= 0.01, (value, estimate)


# Type, strike, spot, dividend, rate, years, volatility, value, tolerance.
_ONE_ASSET = [
    (OptionType.Put, 100.00, 80.00, 0.0, 0.06, 0.5, 0.4, 21.6059, 1e-2),
    (OptionType.Put, 100.00, 85.00, 0.0, 0.06, 0.5, 0.4, 18.0374, 1e-2),
    (OptionType.Put, 100.00, 90.00, 0.0, 0.06, 0.5, 0.4, 14.9187, 1e-2),
    (OptionType.Put, 100.00, 95.00, 0.0, 0.06, 0.5, 0.4, 12.2314, 1e-2),
    (OptionType.Put, 100.00, 100.00, 0.0, 0.06, 0.5, 0.4, 9.9458, 1e-2),
    (OptionType.Put, 100.00, 105.00, 0.0, 0.06, 0.5, 0.4, 8.0281, 1e-2),
    (OptionType.Put, 100.00, 110.00, 0.0, 0.06, 0.5, 0.4, 6.4352, 1e-2),
    (OptionType.Put, 100.00, 115.00, 0.0, 0.06, 0.5, 0.4, 5.1265, 1e-2),
    (OptionType.Put, 100.00, 120.00, 0.0, 0.06, 0.5, 0.4, 4.0611, 1e-2),
    # Longstaff-Schwartz one-dimensional example.
    (OptionType.Put, 40.00, 36.00, 0.0, 0.06, 1.0, 0.2, 4.478, 1e-2),
    (OptionType.Put, 40.00, 36.00, 0.0, 0.06, 2.0, 0.2, 4.840, 1e-2),
    (OptionType.Put, 40.00, 36.00, 0.0, 0.06, 1.0, 0.4, 7.101, 1e-2),
    (OptionType.Put, 40.00, 36.00, 0.0, 0.06, 2.0, 0.4, 8.508, 1e-2),
    (OptionType.Put, 40.00, 38.00, 0.0, 0.06, 1.0, 0.2, 3.250, 1e-2),
    (OptionType.Put, 40.00, 38.00, 0.0, 0.06, 2.0, 0.2, 3.745, 1e-2),
    (OptionType.Put, 40.00, 38.00, 0.0, 0.06, 1.0, 0.4, 6.148, 1e-2),
    (OptionType.Put, 40.00, 38.00, 0.0, 0.06, 2.0, 0.4, 7.670, 1e-2),
    (OptionType.Put, 40.00, 40.00, 0.0, 0.06, 1.0, 0.2, 2.314, 1e-2),
    (OptionType.Put, 40.00, 40.00, 0.0, 0.06, 2.0, 0.2, 2.885, 1e-2),
    (OptionType.Put, 40.00, 40.00, 0.0, 0.06, 1.0, 0.4, 5.312, 1e-2),
    (OptionType.Put, 40.00, 40.00, 0.0, 0.06, 2.0, 0.4, 6.920, 1e-2),
    (OptionType.Put, 40.00, 42.00, 0.0, 0.06, 1.0, 0.2, 1.617, 1e-2),
    (OptionType.Put, 40.00, 42.00, 0.0, 0.06, 2.0, 0.2, 2.212, 1e-2),
    (OptionType.Put, 40.00, 42.00, 0.0, 0.06, 1.0, 0.4, 4.582, 1e-2),
    (OptionType.Put, 40.00, 42.00, 0.0, 0.06, 2.0, 0.4, 6.248, 1e-2),
    (OptionType.Put, 40.00, 44.00, 0.0, 0.06, 1.0, 0.2, 1.110, 1e-2),
    (OptionType.Put, 40.00, 44.00, 0.0, 0.06, 2.0, 0.2, 1.690, 1e-2),
    (OptionType.Put, 40.00, 44.00, 0.0, 0.06, 1.0, 0.4, 3.948, 1e-2),
    (OptionType.Put, 40.00, 44.00, 0.0, 0.06, 2.0, 0.4, 5.647, 1e-2),
]


def _check_one_asset(start: int, stop: int, steps: int, samples: int) -> None:
    dc, today = Actual360(), Date.todays_date()
    spot, dividend, rate, vol = SimpleQuote(0.0), SimpleQuote(0.0), SimpleQuote(0.05), SimpleQuote(0.0)
    process = BlackScholesMertonProcess(
        x0=spot,
        dividend_ts=flat_rate(dividend, dc, today),
        risk_free_ts=flat_rate(rate, dc, today),
        black_vol_ts=flat_vol(vol, dc, today),
    )
    engine = _longstaff_schwartz(StochasticProcessArray([process], [[1.0]]), steps, samples, 0)
    failures: list[str] = []
    for row in _ONE_ASSET[start:stop]:
        kind, strike, s, q, r, t, v, expected, tol = row
        spot.set_value(s)
        vol.set_value(v)
        rate.set_value(r)
        dividend.set_value(q)
        option = BasketOption(
            MaxBasketPayoff(PlainVanillaPayoff(kind, strike)),
            AmericanExercise(today, today + time_to_days(t)),
        )
        option.set_pricing_engine(engine)
        value = option.npv()
        if not relative_error(value, expected, s) <= tol:
            failures.append(f"{row}, {value=}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize(("start", "stop"), [(0, 5), (5, 11), (11, 17), (17, 23), (23, 29)])
def test_one_d_american_values(start: int, stop: int) -> None:
    _check_one_asset(start, stop, 52, 10000)


def test_odd_samples() -> None:
    # An odd sample count used to overrun the antithetic sample array.
    _check_one_asset(0, 1, 53, 10001)


def _spread_option(kind: OptionType, strike: float, exercise: EuropeanExercise) -> BasketOption:
    return BasketOption(SpreadBasketPayoff(PlainVanillaPayoff(kind, strike)), exercise)


def _spread_check(errors: list[str], label: str, actual: float, expected: float, tol: float) -> None:
    if not abs(actual - expected) <= tol:
        errors.append(f"{label}: {actual=}, {expected=}, {tol=}")


def test_local_volatility_spread_option() -> None:
    dc = Actual360()
    today = Date.from_ymd(21, Month.September, 2017)
    maturity = today + Period(3, TimeUnit.Months)
    r = flat_rate(0.07, dc, today)
    q = flat_rate(0.03, dc, today)
    s1, s2 = SimpleQuote(100), SimpleQuote(110)
    hm1 = HestonModel(
        HestonProcess(
            risk_free_rate=r,
            dividend_yield=q,
            s0=s1,
            v0=0.09,
            kappa=1.0,
            theta=0.06,
            sigma=0.6,
            rho=-0.75,
        )
    )
    hm2 = HestonModel(
        HestonProcess(
            risk_free_rate=r,
            dividend_yield=q,
            s0=s2,
            v0=0.1,
            kappa=2.0,
            theta=0.07,
            sigma=0.8,
            rho=0.85,
        )
    )
    bs1 = GeneralizedBlackScholesProcess(
        x0=s1, dividend_ts=q, risk_free_ts=r, black_vol_ts=HestonBlackVolSurface(hm1)
    )
    bs2 = GeneralizedBlackScholesProcess(
        x0=s2, dividend_ts=q, risk_free_ts=r, black_vol_ts=HestonBlackVolSurface(hm2)
    )
    option = _spread_option(OptionType.Call, s2.value() - s1.value(), EuropeanExercise(maturity))
    option.set_pricing_engine(
        Fd2dBlackScholesVanillaEngine(bs1, bs2, -0.6, 11, 11, 6, 0, FdmSchemeDesc.hundsdorfer(), True, 0.25)
    )
    assert abs(option.npv() - 2.561) <= 0.01


def test_2d_pde_greeks() -> None:
    today = Date.todays_date()
    dc = Actual365Fixed()
    s1 = s2 = 100.0
    spot1, spot2 = SimpleQuote(s1), SimpleQuote(s2)
    r = flat_rate(0.013, dc, today)
    vol = flat_vol(0.2, dc, today)
    p1 = BlackProcess(x0=spot1, risk_free_ts=r, black_vol_ts=vol)
    p2 = BlackProcess(x0=spot2, risk_free_ts=r, black_vol_ts=vol)
    option = _spread_option(OptionType.Call, s1 - s2, EuropeanExercise(today + 1095))
    option.set_pricing_engine(Fd2dBlackScholesVanillaEngine(p1, p2, 0.5))
    delta, gamma = option.delta(), option.gamma()

    option.set_pricing_engine(KirkEngine(p1, p2, 0.5))
    eps = 1.0
    npv = option.npv()
    spot1.set_value(s1 + eps)
    spot2.set_value(s2 + eps)
    up = option.npv()
    spot1.set_value(s1 - eps)
    spot2.set_value(s2 - eps)
    down = option.npv()
    errors: list[str] = []
    _spread_check(errors, "delta", delta, (up - down) / (2 * eps), 0.0005)
    _spread_check(errors, "gamma", gamma, (up + down - 2 * npv) / (eps * eps), 0.0005)
    assert not errors, "\n".join(errors)


def test_bjerksund_stensland_spread_engine() -> None:
    today = Date.from_ymd(1, Month.March, 2024)
    dc = Actual365Fixed()
    maturity = today + Period(12, TimeUnit.Months)
    exercise = EuropeanExercise(maturity)
    f1, f2, strike = 100.0, 110.0, 5.0
    r = flat_rate(0.05, dc, today)
    p1 = BlackProcess(x0=SimpleQuote(f1), risk_free_ts=r, black_vol_ts=flat_vol(0.25, dc, today))
    p2 = BlackProcess(x0=SimpleQuote(f2), risk_free_ts=r, black_vol_ts=flat_vol(0.35, dc, today))
    engine = BjerksundStenslandSpreadEngine(p1, p2, 0.75)
    call = _spread_option(OptionType.Call, strike, exercise)
    call.set_pricing_engine(engine)
    call_npv = call.npv()
    put = _spread_option(OptionType.Put, strike, exercise)
    put.set_pricing_engine(engine)
    put_npv = put.npv()
    errors: list[str] = []
    tol = sys.float_info.epsilon * 100
    # Reference put value from PyFENG 0.2.6.
    _spread_check(errors, "put", put_npv, 17.850835947276213, tol)
    forward = (call_npv - put_npv) / r.discount(maturity)
    _spread_check(errors, "call-put parity", forward, f1 - f2 - strike, tol)
    assert not errors, "\n".join(errors)


def test_operator_splitting_spread_engine() -> None:
    today = Date.from_ymd(1, Month.March, 2025)
    dc = Actual365Fixed()
    maturity = round_to_day_start(year_fraction_to_date(dc, today, 1.0))
    r = flat_rate(0.05, dc, today)
    df = r.discount(maturity)
    f1 = 110 * flat_rate(0.03, dc, today).discount(maturity) / df
    f2 = 90 * flat_rate(0.02, dc, today).discount(maturity) / df
    p1 = BlackProcess(x0=SimpleQuote(f1), risk_free_ts=r, black_vol_ts=flat_vol(0.3, dc, today))
    p2 = BlackProcess(x0=SimpleQuote(f2), risk_free_ts=r, black_vol_ts=flat_vol(0.2, dc, today))
    option = _spread_option(OptionType.Call, 20.0, EuropeanExercise(maturity))
    # Chi-Fai Lo, Pricing Spread Options by the Operator Splitting Method.
    cases = (
        (-0.9, 18.9323, 18.9361),
        (-0.7, 18.0092, 18.012),
        (-0.5, 17.0325, 17.0344),
        (-0.4, 16.5211, 16.5227),
        (-0.3, 15.9925, 15.9937),
        (-0.2, 15.4449, 15.4458),
        (-0.1, 14.8762, 14.8768),
        (0.0, 14.284, 14.2843),
        (0.1, 13.6651, 13.6654),
        (0.2, 13.016, 13.0161),
        (0.3, 12.3319, 12.3319),
        (0.4, 11.6067, 11.6067),
        (0.5, 10.8323, 10.8323),
        (0.7, 9.0863, 9.0862),
        (0.9, 6.9148, 6.9134),
    )
    errors: list[str] = []
    for rho, first, second in cases:
        for order, expected, tol in (
            (OperatorSplittingSpreadEngine.Order.First, first, 0.0001),
            (OperatorSplittingSpreadEngine.Order.Second, second, 0.0005),
        ):
            option.set_pricing_engine(OperatorSplittingSpreadEngine(p1, p2, rho, order))
            _spread_check(errors, f"{rho=} {order.name}", option.npv(), expected, tol)
    assert not errors, "\n".join(errors)


def test_strang_splitting_spread_engine_vs_mathematica() -> None:
    today = Date.from_ymd(27, Month.May, 2024)
    dc = Actual365Fixed()
    r = flat_rate(0.05, dc, today)
    vol2 = flat_vol(0.2, dc, today)
    # Mathematica results for Chi-Fai Lo's example.
    cases = (
        (5.0, 20, 0.1, 0.6, 15.39520956886349, 15.39641179190707, 15.41992212706643),
        (10.0, 20, 0.1, 0.6, 22.91537136258191, 22.89480115264337, 22.95919510928365),
        (20.0, 20, 0.1, 0.6, 33.69859018569740, 33.59697949481467, 33.73582501903848),
        (1.0, 20, 0.3, 0.6, 10.9751711157804, 10.97662152028116, 10.97661321814579),
        (2.0, 20, 0.3, 0.6, 15.68896063758723, 15.69277461480688, 15.69275497617036),
        (3.0, 20, 0.3, 0.6, 19.33110275816226, 19.33760645637910, 19.33758123861756),
        (4.0, 20, 0.3, 0.6, 22.40185479100672, 22.41113452093983, 22.41111679131122),
        (5.0, 20, 0.3, 0.6, 25.09737848235137, 25.10937922536118, 25.10938819057636),
        (1.0, 10, 0.3, 0.6, 16.10447007803242, 16.10494344785443, 16.10494658134660),
        (1.0, 40, 0.3, 0.6, 4.657519189575983, 4.657079657030094, 4.656973008981588),
        (1.0, 60, 0.3, 0.6, 1.837359067901817, 1.831230481909945, 1.831241843743509),
        (1.0, 20, 0.5, 0.6, 18.79838447214884, 18.79674735337080, 18.79654551825391),
        (1.0, 20, 0.3, -0.9, 20.17112122874686, 20.14780367419582, 20.15151348149147),
        (1.0, 20, 0.3, 0.0, 15.38036208157481, 15.37697052349819, 15.37728179978961),
        (2.0, 20, 0.3, -0.5, 25.80847626931109, 25.77323435009942, 25.77810550213640),
    )
    errors: list[str] = []
    tol = 100 * sys.float_info.epsilon
    for t, strike, vol1, rho, kirk, first, second in cases:
        maturity = round_to_day_start(year_fraction_to_date(dc, today, t))
        option = _spread_option(OptionType.Call, strike, EuropeanExercise(maturity))
        dr = r.discount(maturity)
        p1 = BlackProcess(x0=SimpleQuote(110 / dr), risk_free_ts=r, black_vol_ts=flat_vol(vol1, dc, today))
        p2 = BlackProcess(x0=SimpleQuote(90 / dr), risk_free_ts=r, black_vol_ts=vol2)
        for label, engine, expected in (
            ("Kirk", KirkEngine(p1, p2, rho), kirk),
            (
                "First",
                OperatorSplittingSpreadEngine(p1, p2, rho, OperatorSplittingSpreadEngine.Order.First),
                first,
            ),
            (
                "Second",
                OperatorSplittingSpreadEngine(p1, p2, rho, OperatorSplittingSpreadEngine.Order.Second),
                second,
            ),
        ):
            option.set_pricing_engine(engine)
            context = f"{label} {t=} {strike=} {vol1=} {rho=}"
            _spread_check(errors, context, option.npv(), expected, tol * expected)
    assert not errors, "\n".join(errors)


def test_pde_vs_approximations() -> None:
    today = Date.from_ymd(5, Month.February, 2024)
    dc = Actual365Fixed()
    maturity = today + Period(6, TimeUnit.Months)
    s1, s2 = SimpleQuote(100), SimpleQuote(100)
    rate = SimpleQuote(0.05)
    v1, v2 = SimpleQuote(0.25), SimpleQuote(0.4)
    r = flat_rate(rate, dc, today)
    p1 = BlackProcess(x0=s1, risk_free_ts=r, black_vol_ts=flat_vol(v1, dc, today))
    p2 = BlackProcess(x0=s2, risk_free_ts=r, black_vol_ts=flat_vol(v2, dc, today))
    limits = (
        ("Kirk", 0.03),
        ("Bjerksund-Stensland", 0.02),
        ("First", 0.02),
        ("Second", 0.02),
        ("Pearson", 0.02),
        ("Gaussian copula", 0.02),
    )
    stats = [IncrementalStatistics() for _ in limits]
    for kind in (OptionType.Call, OptionType.Put):
        option = _spread_option(kind, 5.0, EuropeanExercise(maturity))
        for rho in (-0.75, 0.0, 0.9):
            engines = (
                KirkEngine(p1, p2, rho),
                BjerksundStenslandSpreadEngine(p1, p2, rho),
                OperatorSplittingSpreadEngine(p1, p2, rho, OperatorSplittingSpreadEngine.Order.First),
                OperatorSplittingSpreadEngine(p1, p2, rho, OperatorSplittingSpreadEngine.Order.Second),
                PearsonSpreadEngine(p1, p2, rho),
                GaussianCopulaSpreadEngine(p1, p2, rho),
            )
            fd = Fd2dBlackScholesVanillaEngine(p1, p2, rho, 50, 50, 15)
            for value in (0.0, 0.05, 0.2):
                rate.set_value(value)
                for spot in (75, 90, 100, 105, 175):
                    s2.set_value(spot)
                    option.set_pricing_engine(fd)
                    fd_npv = option.npv()
                    for stat, engine in zip(stats, engines, strict=True):
                        option.set_pricing_engine(engine)
                        stat.add(option.npv() - fd_npv)
    errors: list[str] = []
    for stat, (label, tol) in zip(stats, limits, strict=True):
        _spread_check(errors, label, stat.standard_deviation(), 0.0, tol)
    assert not errors, "\n".join(errors)


def _bsm_processes(
    today: Date, rate: float, spots: Sequence[float], vols: Sequence[float], yields: Sequence[float]
) -> list[GeneralizedBlackScholesProcess]:
    dc = Actual365Fixed()
    risk_free = flat_rate(rate, dc, today)
    return [
        BlackScholesMertonProcess(
            x0=SimpleQuote(spot),
            dividend_ts=flat_rate(q, dc, today),
            risk_free_ts=risk_free,
            black_vol_ts=flat_vol(vol, dc, today),
        )
        for spot, vol, q in zip(spots, vols, yields, strict=True)
    ]


def test_ndim_pde_vs_2dim_pde() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(25, Month.February, 2024)
    maturity = today + Period(6, TimeUnit.Months)
    risk_free = flat_rate(0.1, dc, today)
    p1 = BlackProcess(
        x0=SimpleQuote(110), risk_free_ts=risk_free, black_vol_ts=flat_vol(SimpleQuote(0.5), dc, today)
    )
    p2 = GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100),
        dividend_ts=flat_rate(0.075, dc, today),
        risk_free_ts=risk_free,
        black_vol_ts=flat_vol(SimpleQuote(0.3), dc, today),
    )
    rho = 0.75
    two_dim = Fd2dBlackScholesVanillaEngine(p1, p2, rho, 25, 25, 100)
    n_dim = FdndimBlackScholesVanillaEngine([p1, p2], np.array([[1.0, rho], [rho, 1.0]]), [25, 25], 100)
    failures: list[str] = []
    for exercise in (EuropeanExercise(maturity), AmericanExercise(today, maturity)):
        for kind in (OptionType.Call, OptionType.Put):
            for payoff in (
                SpreadBasketPayoff(PlainVanillaPayoff(kind, 5)),
                AverageBasketPayoff(PlainVanillaPayoff(kind, 200), [1.5, 0.5]),
            ):
                option = BasketOption(payoff, exercise)
                option.set_pricing_engine(two_dim)
                expected = option.npv()
                option.set_pricing_engine(n_dim)
                actual = option.npv()
                if not abs(actual - expected) <= 0.2:
                    failures.append(
                        f"{type(exercise).__name__} {kind.name} {type(payoff).__name__} "
                        f"ndim={actual}, 2d={expected}"
                    )
    assert not failures, "\n".join(failures)


def test_ndim_pde_in_different_dims() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(25, Month.February, 2024)
    exercise = EuropeanExercise(today + Period(6, TimeUnit.Months))
    risk_free = flat_rate(0.05, dc, today)
    spots = (100, 50, 75, 120)
    vols = (0.3, 0.2, 0.6, 0.4)
    strike = 5.0
    processes: list[GeneralizedBlackScholesProcess] = []
    failures: list[str] = []
    for d, (spot, vol) in enumerate(zip(spots, vols, strict=True), start=1):
        processes.append(
            BlackScholesProcess(
                x0=SimpleQuote(spot), risk_free_ts=risk_free, black_vol_ts=flat_vol(vol, dc, today)
            )
        )
        strike += spot
        rho = np.array([[math.exp(-0.5 * abs(i - j)) for j in range(d)] for i in range(d)])
        option = BasketOption(
            AverageBasketPayoff(PlainVanillaPayoff(OptionType.Call, strike), [1.0] * d), exercise
        )
        option.set_pricing_engine(
            ChoiBasketEngine(processes, rho, 15) if d > 1 else SingleFactorBsmBasketEngine(processes)
        )
        expected = option.npv()
        option.set_pricing_engine(FdndimBlackScholesVanillaEngine(processes, rho, 30, 7))
        actual = option.npv()
        if not abs(actual - expected) <= 0.05:
            failures.append(f"{d} dimensions, PDE={actual}, expected={expected}")
    assert not failures, "\n".join(failures)


def test_deng_li_zhou_vs_pde() -> None:
    today = Date.from_ymd(25, Month.March, 2024)
    processes = _bsm_processes(
        today, 0.05, [50, 11, 55, 200], [0.2, 0.6, 0.4, 0.3], [0.075, 0.05, 0.08, 0.04]
    )
    rho = np.eye(4)
    for i in range(4):
        for j in range(i + 1, 4):
            rho[i, j] = rho[j, i] = math.exp(-0.5 * abs(i - j) - 0.02 * (i + j))
    option = BasketOption(
        AverageBasketPayoff(PlainVanillaPayoff(OptionType.Put, 5), [-1.0, -5.0, -2.0, 1.0]),
        EuropeanExercise(today + Period(6, TimeUnit.Months)),
    )
    option.set_pricing_engine(DengLiZhouBasketEngine(processes, rho))
    actual = option.npv()
    option.set_pricing_engine(FdndimBlackScholesVanillaEngine(processes, rho, 20, 10))
    assert abs(actual - option.npv()) <= 0.05


def test_deng_li_zhou_with_negative_strike() -> None:
    today = Date.from_ymd(27, Month.May, 2024)
    processes = _bsm_processes(
        today, 0.03, [220, 105, 45, 1e-12], [0.4, 0.25, 0.3, 0.25], [0.04, 0.075, 0.05, 0.1]
    )
    rho = np.array(
        [
            [1.0, 0.8, -0.2, 0.0],
            [0.8, 1.0, 0.3, 0.3],
            [-0.2, 0.3, 1.0, 0.0],
            [0.0, 0.3, 0.0, 1.0],
        ]
    )
    option = BasketOption(
        AverageBasketPayoff(PlainVanillaPayoff(OptionType.Call, -2), [0.5, -2.0, 2.0, -0.75]),
        EuropeanExercise(today + Period(6, TimeUnit.Months)),
    )
    option.set_pricing_engine(DengLiZhouBasketEngine(processes, rho))
    assert abs(option.npv() - 3.34412) <= 1e-5


def test_root_of_sum_exponentials() -> None:
    with pytest.raises(LibraryException):
        SumExponentialsRootSolver([2.0, 3.0, 4.0], [0.2, 0.4, -0.1], 0.0).get_root()
    with pytest.raises(LibraryException):
        SumExponentialsRootSolver([2.0, -3.0, 4.0], [0.2, -0.4, -0.1], 0.0).get_root()

    mt = MersenneTwisterUniformRng(42)
    samples = 10000
    tol = 1e8 * sys.float_info.epsilon
    strategies = SumExponentialsRootSolver.Strategy
    failures: list[str] = []
    for strategy in (strategies.Brent, strategies.Newton, strategies.Ridder, strategies.Halley):
        calls = 0
        stats = IncrementalStatistics()
        for _ in range(samples):
            n = mt.next_int32() % 10 + 1
            offset = -1.0 if mt.next_real() < 0.3 else 0.0
            a: list[float] = []
            sig: list[float] = []
            for _j in range(n):
                a.append(mt.next_real() + offset)
                sig.append(math.copysign(1.0, a[-1]) * mt.next_real())
            k_min = SumExponentialsRootSolver(a, sig, 0.0)(-10.0)
            k_max = SumExponentialsRootSolver(a, sig, 0.0)(10.0)
            k = (k_max - k_min) * mt.next_real() + k_min
            expected = SumExponentialsRootSolver(a, sig, k).get_root(1e-4 * tol, strategies.Brent)
            solver = SumExponentialsRootSolver(a, sig, k)
            stats.add(expected - solver.get_root(tol, strategy))
            calls += solver.get_f_ctr() + solver.get_derivative_ctr() + solver.get_second_derivative_ctr()
        if calls > 15 * samples:
            failures.append(f"{strategy.name} needed {calls} calls for {samples} samples")
        deviation = stats.standard_deviation()
        if not deviation <= 10 * tol:
            failures.append(f"{strategy.name} standard deviation {deviation} exceeds {10 * tol}")
    assert not failures, "\n".join(failures)


def test_single_factor_bsm_basket_engine() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(3, Month.July, 2024)
    maturity = today + Period(18, TimeUnit.Months)
    sqrt_dt = math.sqrt(dc.year_fraction(today, maturity))
    call, put = OptionType.Call, OptionType.Put
    cases: list[tuple[list[float], list[float], list[float], float, list[float], OptionType]] = [
        ([200, 50, -125], [0.4, 0.3, -0.5], [0.03, 0.075, 0.04], 0.05, [0.5, 0.25, 1.0], call),
        ([200, 50, -125], [0.4, 0.3, -0.5], [0.03, 0.075, 0.04], 0.05, [0.5, 0.25, 1.0], put),
        ([100, 50], [0.4, -0.3], [0.03, 0.075], 0.025, [1.0, -2.0], put),
        ([100, 50], [0.4, -0.3], [0.03, 0.075], 0.025, [1.0, -2.0], call),
        ([100], [0.4], [0.03], 0.045, [1.0], call),
        ([100, 50, 100, 150], [0.4, 0.0, 0.2, 0.1], [0.03, 0.05, 0.02, 0], 0.045, [1.0, 2.0, 1.0, 1.0], call),
        ([100, 50], [0.0, 0.0], [0.03, 0.05], 0.055, [1.0, 1.95], call),
    ]
    failures: list[str] = []
    for spots, vols, yields, rate, weights, kind in cases:
        processes = _bsm_processes(today, rate, spots, vols, yields)
        strike = inner_product(weights, spots)
        payoff = PlainVanillaPayoff(kind, strike)
        option = BasketOption(AverageBasketPayoff(payoff, weights), EuropeanExercise(maturity))
        option.set_pricing_engine(SingleFactorBsmBasketEngine(processes))
        actual = option.npv()

        df = processes[0].risk_free_rate().discount(maturity)
        forwards = [
            w
            * p.state_variable().value()
            * p.dividend_yield().discount(maturity)
            / df
            * math.exp(-0.5 * p.black_volatility().black_variance(maturity, 0.0))
            for w, p in zip(weights, processes, strict=True)
        ]
        sobol = SobolRsg(1)
        inverse = InverseCumulativeNormal()
        stats = IncrementalStatistics()
        for _ in range(10000):
            z = sqrt_dt * inverse(float(sobol.next_sequence()[0]))
            basket = 0.0
            for f, vol in zip(forwards, vols, strict=True):
                basket += f * math.exp(vol * z)
            stats.add(df * payoff(basket))
        expected = stats.mean()
        tol = max(1e-10, 0.1 * stats.error_estimate())
        if not abs(actual - expected) <= tol:
            failures.append(f"{kind.name} {spots=} {vols=} {actual=} {expected=} {tol=}")
    assert not failures, "\n".join(failures)


def test_golden_choi_basket_engine_example() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(26, Month.September, 2024)
    maturity = today + Period(18, TimeUnit.Months)
    risk_free = flat_rate(0.05, dc, today)
    spots = [SimpleQuote(s) for s in (100, 50, 75, 25)]
    processes = [
        GeneralizedBlackScholesProcess(
            x0=spot,
            dividend_ts=flat_rate(q, dc, today),
            risk_free_ts=risk_free,
            black_vol_ts=flat_vol(vol, dc, today),
        )
        for spot, q, vol in zip(spots, [0.075, 0.035, 0.08, 0.02], [0.45, 0.4, 0.35, 0.2], strict=True)
    ]
    rho = np.array(
        [
            [1.0, 0.2, 0.3, 0.0],
            [0.2, 1.0, -0.3, 0.1],
            [0.3, -0.3, 1.0, 0.7],
            [0.0, 0.1, 0.7, 1.0],
        ]
    )
    engine = ChoiBasketEngine(processes, rho, 7.0, 10000, True, True)
    failures: list[str] = []
    for kind, expected in ((OptionType.Put, 15.92008513388834), (OptionType.Call, 22.36122704630282)):
        option = BasketOption(
            AverageBasketPayoff(PlainVanillaPayoff(kind, 20), [1.0, -2.0, -1.0, 4.0]),
            EuropeanExercise(maturity),
        )
        option.set_pricing_engine(engine)
        actual = option.npv()
        if not abs(actual - expected) <= 1e-5:
            failures.append(f"{kind.name} {actual=} {expected=}")
        for k, spot in enumerate(spots):
            base = spot.value()
            spot.set_value(base * 1.001)
            up = option.npv()
            spot.set_value(base * 0.999)
            down = option.npv()
            spot.set_value(base)
            spot_delta = (up - down) / (0.002 * base)
            expected_delta = (
                spot_delta / processes[k].dividend_yield().discount(maturity) * risk_free.discount(maturity)
            )
            delta = float(option.additional_results()[f"forwardDelta {k}"])
            if not abs(delta - expected_delta) <= 5e-5:
                failures.append(f"{kind.name} underlying {k} {delta=} {expected_delta=}")
    assert not failures, "\n".join(failures)


class _Benchmark(NamedTuple):
    spots: list[float]
    vols: list[float]
    dividends: list[float]
    rate: float
    correlations: list[list[list[float]]]
    weights: list[float]
    maturities: list[float]
    strikes: list[float]
    kind: OptionType
    reference: list[float]


# Choi (2018), Sum of All Black-Scholes-Merton Models.
_BENCHMARKS = [
    # Dempster and Hong [2002], Hurd and Zhou [2010]
    _Benchmark(
        [100.0, 96.0],
        [0.2, 0.1],
        [0.05, 0.05],
        0.1,
        [[[0.5]]],
        [1.0, -1.0],
        [1.0],
        [0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0],
        OptionType.Put,
        [
            4.86947800209290982,
            5.03394599708595702,
            5.20170697959426764,
            5.37275466121791023,
            5.54708103391874285,
            5.72467640414054557,
            5.90552942907314105,
            6.08962715491644957,
            6.27695505699956779,
            6.46749708160964865,
        ],
    ),
    _Benchmark(
        [100, 96],
        [0.2, 0.1],
        [0.05, 0.05],
        0.1,
        [[[0.5]]],
        [1.0, -1.0],
        [1.0],
        [0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0],
        OptionType.Call,
        [
            8.312460732881519,
            8.114993760660171,
            7.920819775954081,
            7.729932490363331,
            7.542323895849758,
            7.35798429885716,
            7.176902356575362,
            6.999065115204262,
            6.824458050072985,
            6.653065107468672,
        ],
    ),
    # Choi [2018]
    _Benchmark(
        [200, 100],
        [0.15, 0.3],
        [0.0, 0.0],
        0.0,
        [[[-0.9]], [[-0.7]], [[-0.5]], [[-0.3]], [[-0.1]], [[0.1]], [[0.3]], [[0.5]], [[0.7]], [[0.9]]],
        [1.0, -1.0],
        [1.0],
        [100],
        OptionType.Call,
        [
            23.1398673777858619,
            21.9077989170003313,
            20.5982705317786383,
            19.1954201364940467,
            17.6770248596142956,
            16.0102190445729207,
            14.1425869461427691,
            11.9804918293938165,
            9.32094392217566181,
            5.47927202785675949,
        ],
    ),
    # Chi-Fai Lo [2016]
    _Benchmark(
        [110, 90],
        [0.3, 0.2],
        [0.0, 0.0],
        0.05,
        [[[0.6]]],
        [1.0, -1.0],
        [1, 2, 3, 4, 5],
        [10, 20, 60],
        OptionType.Call,
        [
            16.1049476565509657,
            10.9766115516406035,
            1.83123363415313212,
            20.2228932552954817,
            15.6927477228442918,
            5.41564349607575757,
            23.4547216033491992,
            19.3375645886881351,
            8.93714184429789604,
            26.1938805393685357,
            22.4110876517984252,
            12.2205433053952373,
            28.6052191202546133,
            25.1093443516670014,
            15.2670988551783733,
        ],
    ),
    _Benchmark(
        [110, 90],
        [0.3, 0.2],
        [0.03, 0.02],
        0.05,
        [[[0.9]], [[0.7]], [[0.5]], [[0.3]], [[0.1]], [[-0.1]], [[-0.3]], [[-0.5]], [[-0.7]], [[-0.9]]],
        [1.0, -1.0],
        [1],
        [20],
        OptionType.Put,
        [
            7.40655995328727013,
            9.57965665828979596,
            11.3257533225283407,
            12.8253504634935833,
            14.1588257209597579,
            15.3703653131104065,
            16.4873731315140475,
            17.5282444792535337,
            18.5060419239761167,
            19.4304406116564437,
        ],
    ),
    # Krekel et al [2004], Caldana et al. [2016]
    _Benchmark(
        [100, 100, 100, 100],
        [0.4, 0.4, 0.4, 0.4, 0.4],
        [0, 0, 0, 0, 0],
        0,
        [[[0.5]]],
        [0.25, 0.25, 0.25, 0.25],
        [5],
        [50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150],
        OptionType.Call,
        [
            54.3101760503818554,
            47.4811264983728805,
            41.5225192321721579,
            36.3517843455707421,
            31.8768031971830865,
            28.0073695445039341,
            24.6605295130931736,
            21.7625788671709337,
            19.2493294434234272,
            17.0655419939919533,
            15.1640102889333352,
        ],
    ),
    _Benchmark(
        [100, 100, 100, 100],
        [0.4, 0.4, 0.4, 0.4],
        [0, 0, 0, 0],
        0,
        [[[-0.1]], [[0.1]], [[0.3]], [[0.5]], [[0.8]], [[0.95]]],
        [0.25, 0.25, 0.25, 0.25],
        [5],
        [100],
        OptionType.Call,
        [
            17.756916333753729,
            21.6920964834602223,
            25.029299237118412,
            28.0073695445038631,
            32.0412264523680363,
            33.9186874338078042,
        ],
    ),
    _Benchmark(
        [100, 100, 100, 100],
        [0.05, 0.05, 0.05, 1.0],
        [0, 0, 0, 0],
        0,
        [[[0.5]]],
        [0.25, 0.25, 0.25, 0.25],
        [5],
        [100],
        OptionType.Call,
        [19.4590949762084549],
    ),
    _Benchmark(
        [100, 100, 100, 100],
        [0.4, 0.4, 0.4, 1.0],
        [0, 0, 0, 0],
        0,
        [[[0.5]]],
        [0.25, 0.25, 0.25, 0.25],
        [5],
        [100],
        OptionType.Call,
        [36.048540687480191],
    ),
    _Benchmark(
        [100, 100, 100, 100],
        [0.8, 0.8, 0.8, 1.0],
        [0, 0, 0, 0],
        0,
        [[[0.5]]],
        [0.25, 0.25, 0.25, 0.25],
        [5],
        [100],
        OptionType.Put,
        [56.7772198387342684],
    ),
    # Milevsky and Posner [1998], Zhou and Wang [2008]
    _Benchmark(
        [100, 100, 100, 100, 100, 100, 100],
        [0.1155, 0.2068, 0.1453, 0.1799, 0.1559, 0.1462, 0.1568],
        [0.0169, 0.0239, 0.0136, 0.0192, 0.0081, 0.0362, 0.0166],
        0.063,
        [
            [
                [1.00, 0.35, 0.10, 0.27, 0.04, 0.17, 0.71],
                [0.35, 1.00, 0.39, 0.27, 0.50, -0.08, 0.15],
                [0.10, 0.39, 1.00, 0.53, 0.70, -0.23, 0.09],
                [0.27, 0.27, 0.53, 1.00, 0.46, -0.22, 0.32],
                [0.04, 0.50, 0.70, 0.46, 1.00, -0.29, 0.13],
                [0.17, -0.08, -0.23, -0.22, -0.29, 1.00, -0.03],
                [0.71, 0.15, 0.09, 0.32, 0.13, -0.03, 1.00],
            ]
        ],
        [0.10, 0.15, 0.15, 0.05, 0.20, 0.10, 0.25],
        [0.5, 1, 2, 3],
        [80, 100, 120],
        OptionType.Call,
        [
            21.6065524428379092,
            3.88986167789384707,
            0.0238386363683683114,
            23.1411626921050093,
            6.2216810431377656,
            0.353558402011174056,
            26.0424328294544232,
            10.2156011934593263,
            2.05700439027528237,
            28.6992602369071967,
            13.7425580125613358,
            4.45783894060629216,
        ],
    ),
    # Deng, Li and Zhou [2008]
    _Benchmark(
        [150, 60, 50],
        [0.3, 0.3, 0.3],
        [0, 0, 0],
        0.05,
        [[[1.0, 0.2, 0.8], [0.2, 1.0, 0.4], [0.8, 0.4, 1.0]]],
        [1, -1, -1],
        [0.25],
        [30, 35, 40, 45, 50],
        OptionType.Call,
        [
            13.5670355467464869,
            10.3469714924350296,
            7.65022045034505815,
            5.48080150445291903,
            3.80525160380840344,
        ],
    ),
    _Benchmark(
        [150, 60, 50],
        [0.6, 0.6, 0.6],
        [0, 0, 0],
        0.05,
        [[[1.0, 0.2, 0.8], [0.2, 1.0, 0.4], [0.8, 0.4, 1.0]]],
        [1, -1, -1],
        [0.25],
        [30, 35, 40, 45, 50],
        OptionType.Call,
        [
            20.187167856927644,
            17.4567855185085179,
            15.0073026904179034,
            12.8307539528848373,
            10.9140154840369128,
        ],
    ),
    _Benchmark(
        [10.0] * 11,
        [0.3] * 11,
        [0.0] * 11,
        0.05,
        [[[0.4]]],
        [11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0.25],
        [0, 5, 10, 15, 20],
        OptionType.Call,
        [
            11.5795246248372834,
            8.11486124233140238,
            5.36890684802773066,
            3.35146299782513601,
            1.97711593318812251,
        ],
    ),
    # Mixed weights and negative strikes
    _Benchmark(
        [80, 120, 100, 100],
        [0.3, 0.4, 0.2, 0.35],
        [0.01, 0.03, 0.07, 0.04],
        0.03,
        [[[1.0, 0.5, 0.35, 0.35], [0.5, 1.0, 0.5, 0.6], [0.35, 0.5, 1.0, -0.1], [0.35, 0.6, -0.1, 1.0]]],
        [2, 1, -1, -1.5],
        [1.5],
        [-10, -5, 5, 10, 15, 20, 25, 30, 35, 40, 45],
        OptionType.Put,
        [
            8.261706095014931,
            9.48942603546257,
            12.36147376566713,
            14.01364513745725,
            15.81293112893055,
            17.75999586876829,
            19.85432452565376,
            22.09433488973327,
            24.47750315548787,
            27.00049629189819,
            29.65930486322155,
        ],
    ),
]


class _SobolBridge:
    allows_error_estimate = False

    @staticmethod
    def make_sequence_generator(dimension: int, seed: int) -> SobolBrownianBridgeRsg:
        return SobolBrownianBridgeRsg(dimension, 1, Ordering.DIAGONAL, seed, DirectionIntegers.JoeKuoD7)


def _quasi_monte_carlo(processes: list[GeneralizedBlackScholesProcess], rho: Matrix) -> PricingEngine:
    # RngTraits names only the two built-in families. This policy supplies the same factory and flag.
    return (
        MakeMCEuropeanBasketEngine(StochasticProcessArray(processes, rho), cast(RngTraits, _SobolBridge))
        .with_steps(1)
        .with_samples(4096 - 1)
        .with_seed(12345)
        .engine()
    )


type _Factory = Callable[[list[GeneralizedBlackScholesProcess], Matrix], PricingEngine]


def _benchmark_errors(today: Date, b: _Benchmark, factory: _Factory) -> list[float]:
    dc = Actual365Fixed()
    n = len(b.spots)
    # One four-asset benchmark supplies a fifth, unused volatility and dividend.
    processes = _bsm_processes(today, b.rate, b.spots, b.vols[:n], b.dividends[:n])
    values: list[float] = []
    for cor in b.correlations:
        rho = np.array(cor) if len(cor) == n else _correlation(n, cor[0][0])
        for t in b.maturities:
            exercise = EuropeanExercise(round_to_day_start(year_fraction_to_date(dc, today, t)))
            engine = factory(processes, rho)
            spread = isinstance(engine, SpreadBlackScholesVanillaEngine)
            if spread and b.weights != [1, -1]:
                continue
            if isinstance(engine, DengLiZhouBasketEngine) and not min(b.weights) < 0 < max(b.weights):
                continue
            for strike in b.strikes:
                payoff = PlainVanillaPayoff(b.kind, strike)
                basket = SpreadBasketPayoff(payoff) if spread else AverageBasketPayoff(payoff, b.weights)
                option = BasketOption(basket, exercise)
                option.set_pricing_engine(engine)
                values.append(option.npv())
    return [ref - v for ref, v in zip(b.reference, values, strict=True)] if values else []


def test_spread_and_basket_benchmarks() -> None:
    today = Date.from_ymd(26, Month.September, 2024)
    order = OperatorSplittingSpreadEngine.Order
    engines: list[tuple[str, _Factory, float]] = [
        ("Choi", lambda p, rho: ChoiBasketEngine(p, rho, 20, 2 << 12), 0.000182177),
        (
            "Choi Control Variate",
            lambda p, rho: ChoiBasketEngine(p, rho, 20, 2 << 12, True, True),
            0.000228738,
        ),
        ("Deng-Li-Zhou", DengLiZhouBasketEngine, 0.0629703),
        ("Pearson", lambda p, rho: PearsonSpreadEngine(p[0], p[1], float(rho[0, 1])), 0.0005),
        ("Kirk", lambda p, rho: KirkEngine(p[0], p[1], float(rho[0, 1])), 0.030673),
        ("Quasi-Monte-Carlo", _quasi_monte_carlo, 0.28862),
        (
            "Bjerksund-Stensland",
            lambda p, rho: BjerksundStenslandSpreadEngine(p[0], p[1], float(rho[0, 1])),
            0.0222423,
        ),
        (
            "Operator Splitting first order",
            lambda p, rho: OperatorSplittingSpreadEngine(p[0], p[1], float(rho[0, 1]), order.First),
            0.00406318,
        ),
        (
            "Operator Splitting second order",
            lambda p, rho: OperatorSplittingSpreadEngine(p[0], p[1], float(rho[0, 1]), order.Second),
            0.000317259,
        ),
    ]
    failures: list[str] = []
    for name, factory, expected in engines:
        diff = np.array([error for b in _BENCHMARKS for error in _benchmark_errors(today, b, factory)])
        rmse = math.sqrt(dot_product(diff, diff) / len(diff))
        if not rmse / expected <= 5:
            failures.append(f"{name}: {rmse=}, expected at most 5 times {expected}")
    assert not failures, "\n".join(failures)


def test_fdm_american_basket_options() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(28, Month.October, 2024)
    maturity = today + Period(9, TimeUnit.Months)
    rate = flat_rate(0.1, dc, today)
    processes = [
        GeneralizedBlackScholesProcess(
            x0=SimpleQuote(s),
            dividend_ts=flat_rate(q, dc, today),
            risk_free_ts=rate,
            black_vol_ts=flat_vol(v, dc, today),
        )
        for s, q, v in ((100, 0.02, 0.4), (25, 0.035, 0.5), (90, 0.08, 0.25))
    ]
    rho = np.array([[1.0, 0.2, 0.6], [0.2, 1.0, -0.3], [0.6, -0.3, 1.0]])
    option = BasketOption(
        AverageBasketPayoff(PlainVanillaPayoff(OptionType.Put, -30), [1, -2, -1]),
        AmericanExercise(today, maturity),
    )
    option.set_pricing_engine(ChoiBasketEngine(processes, rho, 40))
    option.set_pricing_engine(FdndimBlackScholesVanillaEngine(processes, rho, [20] * 3, 15))
    assert abs(option.npv() - 15.1858) <= 0.01


def test_accurate_american_basket_options() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(28, Month.October, 2024)
    maturity = today + Period(18, TimeUnit.Months)
    end = today + Period(2, TimeUnit.Years)
    p = GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100),
        dividend_ts=ZeroCurve([today, today + Period(1, TimeUnit.Months), end], [0.05, 0.075, 0.02], dc),
        risk_free_ts=ZeroCurve([today, today + Period(3, TimeUnit.Months), end], [0.15, 0.1, 0.2], dc),
        black_vol_ts=flat_vol(0.25, dc, today),
    )
    payoff = PlainVanillaPayoff(OptionType.Put, 120)
    exercise = AmericanExercise(today, maturity)
    vanilla = VanillaOption(payoff, exercise)
    vanilla.set_pricing_engine(FdBlackScholesVanillaEngine(p, 200, 800))
    basket = BasketOption(AverageBasketPayoff(payoff, [1.0]), exercise)
    basket.set_pricing_engine(FdndimBlackScholesVanillaEngine([p], np.eye(1), 200, 800))
    assert abs(vanilla.npv() - basket.npv()) <= 0.02


def test_no_div_by_zero_operator_splitting() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(5, Month.December, 2024)
    maturity = today + Period(18, TimeUnit.Months)
    zero = flat_rate(0.0, dc, today)
    option = _spread_option(OptionType.Put, 50.0, EuropeanExercise(maturity))

    def process(spot: float, vol: float) -> GeneralizedBlackScholesProcess:
        return GeneralizedBlackScholesProcess(
            x0=SimpleQuote(spot),
            dividend_ts=zero,
            risk_free_ts=zero,
            black_vol_ts=flat_vol(vol, dc, today),
        )

    def npv(vol: float) -> float:
        option.set_pricing_engine(
            OperatorSplittingSpreadEngine(
                process(160.0, 0.25 * 3),
                process(100.0, vol * 150.0 / 100.0),
                1.0 / 3.0,
                OperatorSplittingSpreadEngine.Order.Second,
            )
        )
        return option.npv()

    eps = 1e-5
    left = npv(0.25 - eps)
    right = npv(0.25 + eps)
    expected = 0.5 * (right + left)
    calculated = npv(0.25)
    assert abs(calculated - expected) <= 5e-8


def _check_flat_vol_spread(
    engine_type: type[PearsonSpreadEngine] | type[GaussianCopulaSpreadEngine],
    f1: float,
    f2: float,
    vol1: float,
    vol2: float,
    rho: float,
    strike: float,
    reference: float,
    parity_tol: float,
    exchange_tol: float,
) -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(1, Month.March, 2025)
    maturity = today + Period(12, TimeUnit.Months)
    exercise = EuropeanExercise(maturity)
    r = flat_rate(0.05, dc, today)
    p1 = BlackProcess(x0=SimpleQuote(f1), risk_free_ts=r, black_vol_ts=flat_vol(vol1, dc, today))
    p2 = BlackProcess(x0=SimpleQuote(f2), risk_free_ts=r, black_vol_ts=flat_vol(vol2, dc, today))
    engine = engine_type(p1, p2, rho)
    failures: list[str] = []

    call = _spread_option(OptionType.Call, strike, exercise)
    call.set_pricing_engine(engine)
    call_npv = call.npv()
    put = _spread_option(OptionType.Put, strike, exercise)
    put.set_pricing_engine(engine)
    forward = (call_npv - put.npv()) / r.discount(maturity)
    expected = f1 - f2 - strike
    if not relative_error(forward, expected, reference) <= parity_tol:
        failures.append(f"put-call parity: {forward=}, {expected=}, {parity_tol=}")

    exchange = _spread_option(OptionType.Call, 0.0, exercise)
    exchange.set_pricing_engine(engine)
    calculated = exchange.npv()
    exchange.set_pricing_engine(BjerksundStenslandSpreadEngine(p1, p2, rho))
    bs = exchange.npv()
    if not relative_error(calculated, bs, reference) <= exchange_tol:
        failures.append(f"exchange option: {calculated=}, {bs=}, {exchange_tol=}")
    assert not failures, "\n".join(failures)


def test_pearson_spread_engine() -> None:
    _check_flat_vol_spread(
        PearsonSpreadEngine,
        100.0,
        110.0,
        0.25,
        0.35,
        0.75,
        5.0,
        reference=1.0,
        parity_tol=1e-10,
        exchange_tol=1e-6,
    )


def test_gaussian_copula_spread_engine_flat_vol() -> None:
    _check_flat_vol_spread(
        GaussianCopulaSpreadEngine,
        100.0,
        96.0,
        0.20,
        0.25,
        0.5,
        3.0,
        reference=100.0,
        parity_tol=1e-3,
        exchange_tol=1e-3,
    )


def test_gaussian_copula_spread_engine_svi() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(1, Month.March, 2025)
    maturity = today + Period(12, TimeUnit.Months)
    exercise = EuropeanExercise(maturity)
    r = flat_rate(0.05, dc, today)
    df = r.discount(maturity)
    t = dc.year_fraction(today, maturity)

    def process(spot: float, params: tuple[float, ...]) -> BlackProcess:
        smile = SviSmileSection(exercise_time=t, forward=spot / df, svi_params=params)
        surface = PiecewiseBlackVarianceSurface.single_tenor(
            reference_date=today,
            date=maturity,
            smile_section=smile,
            day_counter=dc,
        )
        return BlackProcess(x0=SimpleQuote(spot), risk_free_ts=r, black_vol_ts=surface)

    spot1 = 100.0
    p1 = process(spot1, (0.04, 0.10, 0.30, -0.40, 0.0))
    p2 = process(96.0, (0.02, 0.08, 0.25, -0.30, 0.0))
    copula = GaussianCopulaSpreadEngine(p1, p2, 0.5)
    pde = Fd2dBlackScholesVanillaEngine(
        p1,
        p2,
        0.5,
        100,
        100,
        50,
        0,
        FdmSchemeDesc.hundsdorfer(),
        local_vol=True,
    )
    failures: list[str] = []
    for strike in (-2.0, 0.0, 4.0, 8.0):
        option = _spread_option(OptionType.Call, strike, exercise)
        option.set_pricing_engine(copula)
        copula_npv = option.npv()
        option.set_pricing_engine(pde)
        pde_npv = option.npv()
        error = relative_error(copula_npv, pde_npv, spot1 / df)
        if not error <= 5e-3:
            failures.append(f"{strike=}, {copula_npv=}, {pde_npv=}, {error=}, tolerance=0.005")
    assert not failures, "\n".join(failures)
