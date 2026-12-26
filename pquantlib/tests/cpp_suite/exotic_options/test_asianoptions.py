"""Asian options: closed formulas, Monte Carlo, finite differences and approximations against published prices.

# C++ parity: test-suite/asianoptions.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise, Exercise
from pquantlib.instruments.asian_option import ContinuousAveragingAsianOption, DiscreteAveragingAsianOption
from pquantlib.instruments.average_type import AverageType
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.math.closeness import close
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.asian.analytic_cont_geom_av_price_heston_engine import (
    AnalyticContinuousGeometricAveragePriceAsianHestonEngine,
)
from pquantlib.pricingengines.asian.analytic_continuous_geometric_average_price_engine import (
    AnalyticContinuousGeometricAveragePriceAsianEngine,
)
from pquantlib.pricingengines.asian.analytic_discr_geom_av_price_heston_engine import (
    AnalyticDiscreteGeometricAveragePriceAsianHestonEngine,
)
from pquantlib.pricingengines.asian.analytic_discrete_geometric_average_price_engine import (
    AnalyticDiscreteGeometricAveragePriceAsianEngine,
)
from pquantlib.pricingengines.asian.analytic_discrete_geometric_average_strike_engine import (
    AnalyticDiscreteGeometricAverageStrikeAsianEngine,
)
from pquantlib.pricingengines.asian.choi_asian_engine import ChoiAsianEngine
from pquantlib.pricingengines.asian.continuous_arithmetic_asian_levy_engine import (
    ContinuousArithmeticAsianLevyEngine,
)
from pquantlib.pricingengines.asian.continuous_arithmetic_asian_vecer_engine import (
    ContinuousArithmeticAsianVecerEngine,
)
from pquantlib.pricingengines.asian.fd_black_scholes_asian_engine import FdBlackScholesAsianEngine
from pquantlib.pricingengines.asian.mc_discr_arith_av_price import MakeMCDiscreteArithmeticAPEngine
from pquantlib.pricingengines.asian.mc_discr_arith_av_price_heston import (
    MakeMCDiscreteArithmeticAPHestonEngine,
)
from pquantlib.pricingengines.asian.mc_discr_arith_av_strike import MakeMCDiscreteArithmeticASEngine
from pquantlib.pricingengines.asian.mc_discr_geom_av_price import MakeMCDiscreteGeometricAPEngine
from pquantlib.pricingengines.asian.mc_discr_geom_av_price_heston import (
    MakeMCDiscreteGeometricAPHestonEngine,
    MCDiscreteGeometricAPHestonEngine,
)
from pquantlib.pricingengines.asian.mc_discrete_asian_engine_base import PastFixingsOnly
from pquantlib.pricingengines.asian.turnbull_wakeman_asian_engine import TurnbullWakemanAsianEngine
from pquantlib.pricingengines.black_formula import black_formula
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import BlackVolTermStructure
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate, flat_vol, time_to_days
from ._tools import Checks, Market, analytic_greeks, evaluation_date, numerical_greeks, set_evaluation_date

_CALL, _PUT = OptionType.Call, OptionType.Put
_ARITHMETIC, _GEOMETRIC = AverageType.Arithmetic, AverageType.Geometric
_GREEKS = ("delta", "gamma", "theta", "rho", "dividend_rho", "vega")


class _DiscreteAverageData(NamedTuple):
    type: OptionType
    underlying: float
    strike: float
    dividend_yield: float
    risk_free_rate: float
    first: float
    length: float
    fixings: int
    volatility: float
    control_variate: bool
    result: float


def _clewlow_strickland(today: Date) -> tuple[Market, DiscreteAveragingAsianOption]:
    """"Implementing Derivatives Model", Clewlow, Strickland, p.118-123."""
    future_fixings = 10
    dt = round(360.0 / future_fixings)
    option = DiscreteAveragingAsianOption(
        _GEOMETRIC,
        1.0,
        0,
        [today + (j + 1) * dt for j in range(future_fixings)],
        PlainVanillaPayoff(_CALL, 100.0),
        EuropeanExercise(today + 360),
    )
    return Market(Actual360(), today, spot=100.0, q=0.03, r=0.06, vol=0.20), option


def _heston_process(
    day_counter: DayCounter,
    r: float,
    q: float,
    spot: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
) -> HestonProcess:
    today = evaluation_date()
    return HestonProcess(
        risk_free_rate=flat_rate(r, day_counter, today),
        dividend_yield=flat_rate(q, day_counter, today),
        s0=SimpleQuote(spot),
        v0=v0,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
    )


def _check_greeks_on_grid(option: OneAssetOption, market: Market, checks: Checks, *context: object) -> None:
    u = 100.0
    for q in (0.04, 0.05, 0.06):
        for r in (0.01, 0.05, 0.15):
            for v in (0.11, 0.50, 1.20):
                market.set(u, q, r, v)
                value = option.npv()
                calculated = analytic_greeks(option, _GREEKS)
                if value > u * 1.0e-5:
                    expected = numerical_greeks(option, market, _GREEKS)
                    checks.greeks(calculated, expected, *context, q, r, v, reference=u, tolerance=1.0e-5)


def test_analytic_continuous_geometric_average_price() -> None:
    """Data from "Option Pricing Formulas", Haug, pag.96-97."""
    today = evaluation_date()
    process = Market(Actual360(), today, spot=80.0, q=-0.03, r=0.05, vol=0.20).process
    payoff = PlainVanillaPayoff(_PUT, 85.0)
    exercise_date = today + 90
    exercise = EuropeanExercise(exercise_date)
    checks = Checks()

    option = ContinuousAveragingAsianOption(_GEOMETRIC, payoff, exercise)
    option.set_pricing_engine(AnalyticContinuousGeometricAveragePriceAsianEngine(process))
    expected = 4.6922
    checks.close(option.npv(), expected, 1.0e-4, "continuous")

    # trying to approximate the continuous version with the discrete version
    fixing_dates = [today + i for i in range(exercise_date - today + 1)]
    option2 = DiscreteAveragingAsianOption(_GEOMETRIC, 1.0, 0, fixing_dates, payoff, exercise)
    option2.set_pricing_engine(AnalyticDiscreteGeometricAveragePriceAsianEngine(process))
    checks.close(option2.npv(), expected, 3.0e-3, "discrete")
    checks.done()


def test_analytic_continuous_geometric_average_price_greeks() -> None:
    today = evaluation_date()
    set_evaluation_date(today)
    market = Market(Actual360())
    checks = Checks()
    for option_type in (_CALL, _PUT):
        for strike in (90.0, 100.0, 110.0):
            for length in (1, 2):
                option = ContinuousAveragingAsianOption(
                    _GEOMETRIC,
                    PlainVanillaPayoff(option_type, strike),
                    EuropeanExercise(today + Period(length, TimeUnit.Years)),
                )
                option.set_pricing_engine(AnalyticContinuousGeometricAveragePriceAsianEngine(market.process))
                _check_greeks_on_grid(option, market, checks, option_type, strike, length)
    checks.done()


def test_analytic_discrete_geometric_average_price() -> None:
    market, option = _clewlow_strickland(evaluation_date())
    option.set_pricing_engine(AnalyticDiscreteGeometricAveragePriceAsianEngine(market.process))
    checks = Checks()
    checks.close(option.npv(), 5.3425606635, 1e-10)
    checks.done()


def test_analytic_discrete_geometric_average_strike() -> None:
    market, option = _clewlow_strickland(evaluation_date())
    option.set_pricing_engine(AnalyticDiscreteGeometricAverageStrikeAsianEngine(market.process))
    checks = Checks()
    checks.close(option.npv(), 4.97109, 1e-5)
    checks.done()


def test_mc_discrete_geometric_average_price() -> None:
    market, option = _clewlow_strickland(evaluation_date())
    option.set_pricing_engine(
        MakeMCDiscreteGeometricAPEngine(market.process, LowDiscrepancy).with_samples(8191).engine()
    )
    calculated = option.npv()
    option.set_pricing_engine(AnalyticDiscreteGeometricAveragePriceAsianEngine(market.process))
    checks = Checks()
    checks.close(calculated, option.npv(), 4.0e-3)
    checks.done()


# "A Recursive Method for Discretely Monitored Geometric Asian Option Prices", Kim, Kim, Kim & Wee,
# Bull. Korean Math. Soc. 53, 733-749, 2016: the days and strikes of tables 1, 2 and 3
_KIM_DAYS = (30, 91, 182, 365, 730, 1095) * 3
_KIM_STRIKES = (90.0,) * 6 + (100.0,) * 6 + (110.0,) * 6


def _check_discrete_geometric_average_price_heston(
    engine: AnalyticDiscreteGeometricAveragePriceAsianHestonEngine | MCDiscreteGeometricAPHestonEngine,
    tol: tuple[float, ...],
) -> None:
    prices = (
        *(10.2732, 10.9554, 11.9916, 13.6950, 16.1773, 18.0146),
        *(2.4389, 3.7881, 5.2132, 7.2243, 9.9948, 12.0639),
        *(0.1012, 0.5949, 1.4444, 2.9479, 5.3531, 7.3315),
    )
    today = evaluation_date()
    checks = Checks()
    for strike, days, expected, tolerance in zip(_KIM_STRIKES, _KIM_DAYS, prices, tol, strict=True):
        expiry_date = today + days
        # I suppose "weekly fixings" roughly means this?
        fixing_dates = [expiry_date - i * 7 for i in range(math.floor(days / 7.0))]
        option = DiscreteAveragingAsianOption(
            _GEOMETRIC,
            1.0,
            0,
            fixing_dates,
            PlainVanillaPayoff(_CALL, strike),
            EuropeanExercise(expiry_date),
        )
        option.set_pricing_engine(engine)
        checks.close(option.npv(), expected, tolerance, strike, days)
    checks.done()


def _kim_process() -> HestonProcess:
    return _heston_process(Actual365Fixed(), 0.05, 0.0, 100.0, 0.09, 1.15, 0.0348, 0.39, -0.64)


def test_mc_discrete_geometric_average_price_heston() -> None:
    # 30-day options need wider tolerance due to uncertainty around what "weekly
    # fixing" dates mean over a 30-day month!
    tol = (
        *(4.0e-2, 2.0e-2, 2.0e-2, 4.0e-2, 8.0e-2, 2.0e-1),
        *(1.0e-1, 4.0e-2, 3.0e-2, 2.0e-2, 9.0e-2, 2.0e-1),
        *(2.0e-2, 1.0e-2, 2.0e-2, 2.0e-2, 7.0e-2, 2.0e-1),
    )
    engine = (
        MakeMCDiscreteGeometricAPHestonEngine(_kim_process(), LowDiscrepancy)
        .with_samples(8191)
        .with_seed(43)
        .engine()
    )
    _check_discrete_geometric_average_price_heston(engine, tol)


def _fixing_dates(row: _DiscreteAverageData, today: Date) -> list[Date]:
    dt = row.length / (row.fixings - 1)
    return [today + time_to_days(row.first)] + [
        today + time_to_days(i * dt + row.first) for i in range(1, row.fixings)
    ]


def _arithmetic_option(row: _DiscreteAverageData, today: Date) -> DiscreteAveragingAsianOption:
    fixing_dates = _fixing_dates(row, today)
    return DiscreteAveragingAsianOption(
        _ARITHMETIC,
        0.0,
        0,
        fixing_dates,
        PlainVanillaPayoff(row.type, row.strike),
        EuropeanExercise(fixing_dates[-1]),
    )


def test_mc_discrete_arithmetic_average_price() -> None:
    """Data from "Asian Option", Levy, 1997.

    In "Exotic Options: The State of the Art", edited by Clewlow, Strickland.
    """
    rows = [
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 2,
        0.13, True, 1.3942835683),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 4,
        0.13, True, 1.5852442983),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 8,
        0.13, True, 1.66970673),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 12,
        0.13, True, 1.6980019214),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 26,
        0.13, True, 1.7255070456),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 52,
        0.13, True, 1.7401553533),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 100,
        0.13, True, 1.7478303712),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 250,
        0.13, True, 1.7490291943),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 500,
        0.13, True, 1.7515113291),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 1000,
        0.13, True, 1.7537344885),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 2,
        0.13, True, 1.8496053697),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 4,
        0.13, True, 2.0111495205),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 8,
        0.13, True, 2.0852138818),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 12,
        0.13, True, 2.1105094397),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 26,
        0.13, True, 2.1346526695),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 52,
        0.13, True, 2.147489651),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 100,
        0.13, True, 2.154728109),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 250,
        0.13, True, 2.1564276565),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 500,
        0.13, True, 2.1594238588),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 1000,
        0.13, True, 2.1595367326),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 2,
        0.13, True, 2.63315092584),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 4,
        0.13, True, 2.76723962361),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 8,
        0.13, True, 2.83124836881),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 12,
        0.13, True, 2.84290301412),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 26,
        0.13, True, 2.88179560417),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 52,
        0.13, True, 2.88447044543),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 100,
        0.13, True, 2.89985329603),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 250,
        0.13, True, 2.90047296063),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 500,
        0.13, True, 2.89813412160),
        (OptionType.Put, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 1000,
        0.13, True, 2.89703362437),
    ]
    today = evaluation_date()
    market = Market(Actual360(), today, spot=100.0, q=0.03, r=0.06, vol=0.20)
    fd_engine = FdBlackScholesAsianEngine(market.process, 100, 100, 100)
    tw_engine = TurnbullWakemanAsianEngine(market.process)
    choi_engine = ChoiAsianEngine(market.process, 10, 2 << 12)
    checks = Checks()
    for row in map(_DiscreteAverageData._make, rows):
        option = _arithmetic_option(row, today)
        market.set(row.underlying, row.dividend_yield, row.risk_free_rate, row.volatility)

        option.set_pricing_engine(
            MakeMCDiscreteArithmeticAPEngine(market.process, LowDiscrepancy)
            .with_samples(2047)
            .with_control_variate(row.control_variate)
            .engine()
        )
        checks.close(option.npv(), row.result, 2.0e-2, "Monte Carlo", row)

        if row.fixings < 100:
            option.set_pricing_engine(fd_engine)
            checks.close(option.npv(), row.result, 2.0e-2, "PDE", row)

        option.set_pricing_engine(tw_engine)
        checks.close(option.npv(), row.result, 3.0e-2, "analytic approximation", row)

        if row.fixings < 100:
            option.set_pricing_engine(choi_engine)
            checks.close(option.npv(), row.result, 3.0e-2, "Choi", row)
    checks.done()


def test_mc_discrete_arithmetic_average_price_heston() -> None:
    today = evaluation_date()
    checks = Checks()

    # data from "A numerical method to price exotic path-dependent options on an underlying described by
    # the Heston stochastic volatility model", Ballestra, Pacelli and Zirilli, Journal of Banking &
    # Finance, 2007 (section 4 - Numerical Results)
    strike, length, fixings, expected = 100.0, 11.0 / 12.0, 12, 22.50
    dt = length / (fixings - 1)
    fixing_dates = [today + int((i * dt + 1.0 / 12.0) * 365.25) for i in range(fixings)]
    option = DiscreteAveragingAsianOption(
        _ARITHMETIC,
        0.0,
        0,
        fixing_dates,
        PlainVanillaPayoff(_CALL, strike),
        EuropeanExercise(fixing_dates[-1]),
    )
    process = _heston_process(Actual360(), 0.05, 0.0, 120.0, 0.3 * 0.3, 11.35, 0.022, 0.618, -0.5)
    option.set_pricing_engine(
        MakeMCDiscreteArithmeticAPHestonEngine(process, LowDiscrepancy).with_seed(42).with_samples(4095).engine()
    )
    # Bounds given in paper, "22.48 to 22.52"
    checks.close(option.npv(), expected, 5.0e-2, "first data")

    # Also test the control variate version of the pricer
    option.set_pricing_engine(
        MakeMCDiscreteArithmeticAPHestonEngine(process, LowDiscrepancy)
        .with_seed(42)
        .with_steps(48)
        .with_samples(4095)
        .with_control_variate(True)
        .engine()
    )
    checks.close(option.npv(), expected, 3.0e-2, "first data, control variate")

    # An additional dataset using the Heston parameters coming from "General lower bounds for arithmetic
    # Asian option prices", Applied Mathematical Finance 15(2) 123-149 (2008), by Albrecher, H., Mayer, P.,
    # and Schoutens, W. The numerical accuracy of prices given in Table 6 is low, but higher accuracy
    # prices for the same parameters and options are reported by in "Pricing bounds and approximations for
    # discrete arithmetic Asian options under time-changed Levy processes" by Zeng, P.P., and Kwok Y.K.
    # (2013) in Table 4.
    process = _heston_process(Actual365Fixed(), 0.03, 0.0, 100.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711)
    plain, controlled = (
        MakeMCDiscreteArithmeticAPHestonEngine(process, LowDiscrepancy)
        .with_seed(42)
        .with_steps(180)
        .with_samples(8191)
        .with_control_variate(control_variate)
        .engine()
        for control_variate in (False, True)
    )
    fixing_dates = [today + Period(i, TimeUnit.Months) for i in range(1, 121)]
    exercise = EuropeanExercise(fixing_dates[119])
    for strike, expected in (
        (60.0, 42.5990),
        (80.0, 29.3698),
        (100.0, 18.2360),
        (120.0, 10.0565),
        (140.0, 4.9609),
    ):
        option = DiscreteAveragingAsianOption(
            _ARITHMETIC, 0.0, 0, fixing_dates, PlainVanillaPayoff(_CALL, strike), exercise
        )
        option.set_pricing_engine(plain)
        checks.close(option.npv(), expected, 9.0e-2, "second data", strike)
        option.set_pricing_engine(controlled)
        checks.close(option.npv(), expected, 3.0e-2, "second data, control variate", strike)
    checks.done()


def test_mc_discrete_arithmetic_average_strike() -> None:
    """Data from "Asian Option", Levy, 1997.

    In "Exotic Options: The State of the Art", edited by Clewlow, Strickland.
    """
    rows = [
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 2,
        0.13, True, 1.51917595129),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 4,
        0.13, True, 1.67940165674),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 8,
        0.13, True, 1.75371215251),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 12,
        0.13, True, 1.77595318693),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 26,
        0.13, True, 1.81430536630),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 52,
        0.13, True, 1.82269246898),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 100,
        0.13, True, 1.83822402464),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 250,
        0.13, True, 1.83875059026),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 500,
        0.13, True, 1.83750703638),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 0.0, 11.0 / 12.0, 1000,
        0.13, True, 1.83887181884),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 2,
        0.13, True, 1.51154400089),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 4,
        0.13, True, 1.67103508506),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 8,
        0.13, True, 1.74529684070),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 12,
        0.13, True, 1.76667074564),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 26,
        0.13, True, 1.80528400613),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 52,
        0.13, True, 1.81400883891),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 100,
        0.13, True, 1.82922901451),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 250,
        0.13, True, 1.82937111773),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 500,
        0.13, True, 1.82826193186),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 1.0 / 12.0, 11.0 / 12.0, 1000,
        0.13, True, 1.82967846654),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 2,
        0.13, True, 1.49648170891),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 4,
        0.13, True, 1.65443100462),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 8,
        0.13, True, 1.72817806731),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 12,
        0.13, True, 1.74877367895),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 26,
        0.13, True, 1.78733801988),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 52,
        0.13, True, 1.79624826757),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 100,
        0.13, True, 1.81114186876),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 250,
        0.13, True, 1.81101152587),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 500,
        0.13, True, 1.81002311939),
        (OptionType.Call, 90.0, 87.0, 0.06, 0.025, 3.0 / 12.0, 11.0 / 12.0, 1000,
        0.13, True, 1.81145760308),
    ]
    today = evaluation_date()
    market = Market(Actual360(), today, spot=100.0, q=0.03, r=0.06, vol=0.20)
    checks = Checks()
    for row in map(_DiscreteAverageData._make, rows):
        option = _arithmetic_option(row, today)
        market.set(row.underlying, row.dividend_yield, row.risk_free_rate, row.volatility)
        option.set_pricing_engine(
            MakeMCDiscreteArithmeticASEngine(market.process, LowDiscrepancy)
            .with_seed(3456789)
            .with_samples(1023)
            .engine()
        )
        checks.close(option.npv(), row.result, 2.0e-2, row)
    checks.done()


def test_mc_discrete_arithmetic_average_strike_exercise_date() -> None:
    """Issue #646: the engine was insensitive to exercise date because timeGrid() did not include it."""
    today = evaluation_date()
    process = Market(Actual360(), today, spot=90.0, q=0.0, r=0.0, vol=0.20).process
    # monthly fixings for 6 months
    fixing_dates = [today + Period(i, TimeUnit.Months) for i in range(7)]

    def price(exercise_date: Date) -> float:
        option = DiscreteAveragingAsianOption(
            _ARITHMETIC,
            0.0,
            0,
            fixing_dates,
            PlainVanillaPayoff(_CALL, 90.0),
            EuropeanExercise(exercise_date),
        )
        option.set_pricing_engine(
            MakeMCDiscreteArithmeticASEngine(process, LowDiscrepancy).with_seed(42).with_samples(8191).engine()
        )
        return option.npv()

    # with r=q=0 and vol>0, a later exercise date must give a higher price
    assert price(fixing_dates[-1] + Period(3, TimeUnit.Months)) > price(fixing_dates[-1])


def test_analytic_discrete_geometric_average_price_greeks() -> None:
    today = evaluation_date()
    set_evaluation_date(today)
    market = Market(Actual360())
    checks = Checks()
    for option_type in (_CALL, _PUT):
        for strike in (90.0, 100.0, 110.0):
            for length in (1, 2):
                maturity = EuropeanExercise(today + Period(length, TimeUnit.Years))
                fixing_dates: list[Date] = []
                date = today + Period(3, TimeUnit.Months)
                while date <= maturity.last_date():
                    fixing_dates.append(date)
                    date = date + Period(3, TimeUnit.Months)
                option = DiscreteAveragingAsianOption(
                    _GEOMETRIC, 120.0, 1, fixing_dates, PlainVanillaPayoff(option_type, strike), maturity
                )
                option.set_pricing_engine(AnalyticDiscreteGeometricAveragePriceAsianEngine(market.process))
                _check_greeks_on_grid(option, market, checks, option_type, strike, length)
    checks.done()


def test_past_fixings() -> None:
    today = evaluation_date()
    process = Market(Actual360(), today, spot=100.0, q=0.03, r=0.06, vol=0.20).process
    payoff = PlainVanillaPayoff(_PUT, 100.0)
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    spot = 100.0
    checks = Checks()

    fixing_dates1 = [today + Period(i, TimeUnit.Months) for i in range(13)]
    fixing_dates2 = [today + Period(i, TimeUnit.Months) for i in range(-2, 13)]

    # MC arithmetic average-price
    option1 = DiscreteAveragingAsianOption(_ARITHMETIC, 0.0, 0, fixing_dates1, payoff, exercise)
    option2 = DiscreteAveragingAsianOption(_ARITHMETIC, 2 * spot * 0.8, 2, fixing_dates2, payoff, exercise)
    engine = MakeMCDiscreteArithmeticAPEngine(process, LowDiscrepancy).with_samples(2047).engine()
    option1.set_pricing_engine(engine)
    option2.set_pricing_engine(engine)
    price1, price2 = option1.npv(), option2.npv()
    checks.that(not close(price1, price2), "past fixings had no effect on arithmetic average-price option")

    # Test past-fixings-as-a-vector interface
    with_fixings = DiscreteAveragingAsianOption.with_all_past_fixings
    option1a = with_fixings(_ARITHMETIC, fixing_dates1, payoff, exercise)
    option2a = with_fixings(_ARITHMETIC, fixing_dates2, payoff, exercise, [spot * 0.8, spot * 0.8])
    option1a.set_pricing_engine(engine)
    option2a.set_pricing_engine(engine)
    checks.close(option1a.npv(), price1, 1e-8, "unseasoned option, old and new interface")
    checks.close(option2a.npv(), price2, 1e-8, "seasoned option, old and new interface")

    # MC arithmetic average-strike
    strike_engine = MakeMCDiscreteArithmeticASEngine(process, LowDiscrepancy).with_samples(2047).engine()
    option1.set_pricing_engine(strike_engine)
    option2.set_pricing_engine(strike_engine)
    checks.that(
        not close(option1.npv(), option2.npv()), "past fixings had no effect on arithmetic average-strike option"
    )

    # analytic geometric average-price, then MC
    option3 = DiscreteAveragingAsianOption(_GEOMETRIC, 1.0, 0, fixing_dates1, payoff, exercise)
    option4 = DiscreteAveragingAsianOption(_GEOMETRIC, spot * spot, 2, fixing_dates2, payoff, exercise)
    for geometric_engine in (
        AnalyticDiscreteGeometricAveragePriceAsianEngine(process),
        MakeMCDiscreteGeometricAPEngine(process, LowDiscrepancy).with_samples(2047).engine(),
    ):
        option3.set_pricing_engine(geometric_engine)
        option4.set_pricing_engine(geometric_engine)
        checks.that(
            not close(option3.npv(), option4.npv()),
            "past fixings had no effect on geometric average-price option",
            type(geometric_engine).__name__,
        )
    checks.done()


def _npv_with_moved_spots(
    option: DiscreteAveragingAsianOption,
    process_of: Callable[[float], BlackScholesMertonProcess],
    spot: float,
    ds: float,
) -> tuple[float, float]:
    """The Turnbull-Wakeman prices with a spot above and a spot below."""
    prices: list[float] = []
    for s in (spot + ds, spot - ds):
        option.set_pricing_engine(TurnbullWakemanAsianEngine(process_of(s)))
        prices.append(option.npv())
    return prices[0], prices[1]


def test_past_fixings_model_dependency() -> None:
    today = evaluation_date()
    market = Market(Actual360(), today, spot=100.0, q=0.03, r=0.06, vol=0.20)
    q_ts, r_ts = market.dividend_curve, market.risk_free_curve
    fixing_dates = [today + Period(weeks, TimeUnit.Weeks) for weeks in (-6, -2, 2, 6)]
    exercise = EuropeanExercise(today + Period(6, TimeUnit.Weeks))
    call_option, put_option = (
        DiscreteAveragingAsianOption.with_all_past_fixings(
            _ARITHMETIC, fixing_dates, PlainVanillaPayoff(option_type, 20.0), exercise, [100.0, 100.0]
        )
        for option_type in (_CALL, _PUT)
    )
    # Test guaranteed exercise (calls) and permanent OTMness (puts), with the average price TW engine
    engine = TurnbullWakemanAsianEngine(market.process)
    call_option.set_pricing_engine(engine)
    put_option.set_pricing_engine(engine)

    # The expected call NPV is equal to that of an averaging forward over the same fixing dates,
    # since exercise is guaranteed
    expected_call_option_npv = r_ts.discount(exercise.last_date()) * (
        (
            100.0
            + 100.0
            + 100.0 * q_ts.discount(fixing_dates[2]) / r_ts.discount(fixing_dates[2])
            + 100.0 * q_ts.discount(fixing_dates[3]) / r_ts.discount(fixing_dates[3])
        )
        / len(fixing_dates)
        - 20.0
    )
    checks = Checks()
    checks.that(call_option.npv() == expected_call_option_npv, call_option.npv(), expected_call_option_npv)
    checks.that(put_option.npv() == 0.0, "put", put_option.npv())

    # Compare greeks to numerical greeks
    ds = 0.001
    for option in (call_option, put_option):
        price, delta, gamma = option.npv(), option.delta(), option.gamma()
        up, down = _npv_with_moved_spots(
            option, lambda s: Market(Actual360(), today, spot=s, q=0.03, r=0.06, vol=0.20).process, 100.0, ds
        )
        checks.close((up - down) / (2 * ds), delta, 1.0e-8, "delta")
        checks.close((up + down - 2 * price) / (ds * ds), gamma, 1.0e-8, "gamma")
    checks.done()


def test_all_fixings_in_the_past() -> None:
    today = evaluation_date()
    process = Market(Actual360(), spot=100.0, q=0.005, r=0.01, vol=0.20).process
    exercise_date = today + Period(2, TimeUnit.Weeks)
    start_date = exercise_date - Period(1, TimeUnit.Years)
    fixing_dates = [start_date + Period(i, TimeUnit.Months) for i in range(12)]
    past_fixings = 12
    payoff = PlainVanillaPayoff(_PUT, 100.0)
    exercise = EuropeanExercise(exercise_date)

    def option(average_type: AverageType, accumulator: float) -> DiscreteAveragingAsianOption:
        return DiscreteAveragingAsianOption(
            average_type, accumulator, past_fixings, fixing_dates, payoff, exercise
        )

    # MC arithmetic average-price, arithmetic average-strike and geometric average-price
    running_sum = past_fixings * 100.0
    option1, option2 = option(_ARITHMETIC, running_sum), option(_ARITHMETIC, running_sum)
    option1.set_pricing_engine(MakeMCDiscreteArithmeticAPEngine(process, LowDiscrepancy).with_samples(2047).engine())
    option2.set_pricing_engine(MakeMCDiscreteArithmeticASEngine(process, LowDiscrepancy).with_samples(2047).engine())
    option3 = option(_GEOMETRIC, 100.0**past_fixings)
    option3.set_pricing_engine(MakeMCDiscreteGeometricAPEngine(process, LowDiscrepancy).with_samples(2047).engine())
    option4 = option(_ARITHMETIC, running_sum)
    option4.set_pricing_engine(ChoiAsianEngine(process))

    # Check that NPV raises a specific exception instead of crashing. (It used to do that.)
    def check() -> None:
        for monte_carlo in (option1, option2, option3):
            with pytest.raises(PastFixingsOnly):
                monte_carlo.npv()
        with pytest.raises(LibraryException):
            option4.npv()

    check()
    # also check with the evaluation date on last fixing
    set_evaluation_date(fixing_dates[-1])
    check()


def _sloped_vol(slope: str, volatility: float, fixing_dates: list[Date], today: Date) -> BlackVolTermStructure:
    if slope == "flat":
        return flat_vol(volatility, Actual360(), today)
    n, vol_slope = len(fixing_dates), 0.005
    if slope == "up":
        # from 7.5 % to 20 %
        volatilities = [volatility - (n - 1) * vol_slope + i * vol_slope for i in range(n)]
    else:
        # from 32.5 % to 20 %
        volatilities = [volatility + (n - 1) * vol_slope - i * vol_slope for i in range(n)]
    return BlackVarianceCurve(
        reference_date=today,
        dates=fixing_dates,
        black_vol_curve=volatilities,
        day_counter=Actual360(),
        force_monotone_variance=slope == "up",
    )


def test_turnbull_wakeman_asian_engine() -> None:
    """Data from Haug, "Option Pricing Formulas", Table 4-28, p.201."""
    # Type, underlying, strike, b, rfRate, t1, expiry, fixings, base vol, slope, expected result
    rows: list[tuple[OptionType, float, float, float, float, float, float, int, float, str, float]] = [
        (OptionType.Call, 100, 80, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 19.5152),
        (OptionType.Call, 100, 80, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 19.5063),
        (OptionType.Call, 100, 80, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 19.5885),
        (OptionType.Put, 100, 80, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 0.0090),
        (OptionType.Put, 100, 80, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 0.0001),
        (OptionType.Put, 100, 80, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 0.0823),

        (OptionType.Call, 100, 90, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 10.1437),
        (OptionType.Call, 100, 90, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 9.8313),
        (OptionType.Call, 100, 90, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 10.7062),
        (OptionType.Put, 100, 90, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 0.3906),
        (OptionType.Put, 100, 90, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 0.0782),
        (OptionType.Put, 100, 90, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 0.9531),

        (OptionType.Call, 100, 100, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 3.2700),
        (OptionType.Call, 100, 100, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 2.2819),
        (OptionType.Call, 100, 100, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 4.3370),
        (OptionType.Put, 100, 100, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 3.2700),
        (OptionType.Put, 100, 100, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 2.2819),
        (OptionType.Put, 100, 100, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 4.3370),

        (OptionType.Call, 100, 110, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 0.5515),
        (OptionType.Call, 100, 110, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 0.1314),
        (OptionType.Call, 100, 110, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 1.2429),
        (OptionType.Put, 100, 110, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 10.3046),
        (OptionType.Put, 100, 110, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 9.8845),
        (OptionType.Put, 100, 110, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 10.9960),

        (OptionType.Call, 100, 120, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 0.0479),
        (OptionType.Call, 100, 120, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 0.0016),
        (OptionType.Call, 100, 120, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 0.2547),
        (OptionType.Put, 100, 120, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "flat", 19.5541),
        (OptionType.Put, 100, 120, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "up", 19.5078),
        (OptionType.Put, 100, 120, 0, 0.05, 1.0 / 52, 0.5, 26, 0.2, "down", 19.7609),
    ]
    dc = Actual360()
    today = evaluation_date()
    checks = Checks()
    for row in rows:
        option_type, underlying, strike, b, r, first, expiry, fixings, volatility, slope, expected = row
        dt = (expiry - first) / (fixings - 1)
        fixing_dates = [today + time_to_days(first, 360)] + [
            today + time_to_days(i * dt + first, 360) for i in range(1, fixings)
        ]
        q_ts, r_ts = flat_rate(b + r, dc, today), flat_rate(r, dc, today)
        vol_ts = _sloped_vol(slope, volatility, fixing_dates, today)

        def process_of(
            spot: float, q_ts: FlatForward = q_ts, r_ts: FlatForward = r_ts, vol_ts: BlackVolTermStructure = vol_ts
        ) -> BlackScholesMertonProcess:
            return BlackScholesMertonProcess(
                x0=SimpleQuote(spot), dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=vol_ts
            )

        option = DiscreteAveragingAsianOption(
            _ARITHMETIC,
            0,
            0,
            fixing_dates,
            PlainVanillaPayoff(option_type, strike),
            EuropeanExercise(today + time_to_days(expiry, 360)),
        )
        option.set_pricing_engine(TurnbullWakemanAsianEngine(process_of(underlying)))
        calculated = option.npv()
        checks.close(calculated, expected, 2.5e-3, row)

        # Compare greeks to numerical greeks
        ds = 0.001
        delta, gamma = option.delta(), option.gamma()
        up, down = _npv_with_moved_spots(option, process_of, underlying, ds)
        checks.close((up - down) / (2 * ds), delta, 1.0e-6, "delta", row)
        checks.close((up + down - 2 * calculated) / (ds * ds), gamma, 1.0e-6, "gamma", row)
    checks.done()


def test_levy_engine() -> None:
    """Data from Haug, "Option Pricing Formulas", p.99-100."""
    # type, spot, current average, strike, dividend yield, risk-free rate, volatility, length, elapsed, result
    rows = [
        (OptionType.Call, 6.80, 6.80, 6.90, 0.09, 0.07, 0.14, 180, 0, 0.0944),
        (OptionType.Put, 6.80, 6.80, 6.90, 0.09, 0.07, 0.14, 180, 0, 0.2237),
        (OptionType.Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.15, 270, 0, 7.0544),
        (OptionType.Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.15, 270, 90, 5.6731),
        (OptionType.Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.15, 270, 180, 5.0806),
        (OptionType.Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.35, 270, 0, 10.1213),
        (OptionType.Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.35, 270, 90, 6.9705),
        (OptionType.Call, 100.0, 100.0, 95.0, 0.05, 0.1, 0.35, 270, 180, 5.1411),
        (OptionType.Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.15, 270, 0, 3.7845),
        (OptionType.Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.15, 270, 90, 1.9964),
        (OptionType.Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.15, 270, 180, 0.6722),
        (OptionType.Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.35, 270, 0, 7.5038),
        (OptionType.Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.35, 270, 90, 4.0687),
        (OptionType.Call, 100.0, 100.0, 100.0, 0.05, 0.1, 0.35, 270, 180, 1.4222),
        (OptionType.Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.15, 270, 0, 1.6729),
        (OptionType.Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.15, 270, 90, 0.3565),
        (OptionType.Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.15, 270, 180, 0.0004),
        (OptionType.Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.35, 270, 0, 5.4071),
        (OptionType.Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.35, 270, 90, 2.1359),
        (OptionType.Call, 100.0, 100.0, 105.0, 0.05, 0.1, 0.35, 270, 180, 0.1552),
    ]
    dc = Actual360()
    today = evaluation_date()
    checks = Checks()
    for row in rows:
        option_type, spot, average, strike, q, r, vol, length, elapsed, expected = row
        process = Market(dc, today, spot=spot, q=q, r=r, vol=vol).process
        start_date = today - elapsed
        option = ContinuousAveragingAsianOption(
            _ARITHMETIC,
            PlainVanillaPayoff(option_type, strike),
            EuropeanExercise(start_date + length),
            start_date=start_date,
        )
        option.set_pricing_engine(ContinuousArithmeticAsianLevyEngine(process, SimpleQuote(average)))
        checks.close(option.npv(), expected, 1.0e-4, row)
    checks.done()


def test_vecer_engine() -> None:
    # spot, risk-free rate, volatility, strike, length, result, tolerance
    rows = [
        (1.9, 0.05, 0.5, 2.0, 1, 0.193174, 1.0e-5),
        (2.0, 0.05, 0.5, 2.0, 1, 0.246416, 1.0e-5),
        (2.1, 0.05, 0.5, 2.0, 1, 0.306220, 1.0e-4),
        (2.0, 0.02, 0.1, 2.0, 1, 0.055986, 2.0e-4),
        (2.0, 0.18, 0.3, 2.0, 1, 0.218388, 1.0e-4),
        (2.0, 0.0125, 0.25, 2.0, 2, 0.172269, 1.0e-4),
        (2.0, 0.05, 0.5, 2.0, 2, 0.350095, 2.0e-4),
    ]
    dc = Actual360()
    today = evaluation_date()
    time_steps = asset_steps = 200
    checks = Checks()
    for row in rows:
        spot, r, vol, strike, length, expected, tolerance = row
        process = Market(dc, today, spot=spot, q=0.0, r=r, vol=vol).process
        option = ContinuousAveragingAsianOption(
            _ARITHMETIC, PlainVanillaPayoff(_CALL, strike), EuropeanExercise(today + length * 360)
        )
        option.set_pricing_engine(
            ContinuousArithmeticAsianVecerEngine(
                process, SimpleQuote(0.0), today, time_steps, asset_steps, -1.0, 1.0
            )
        )
        checks.close(option.npv(), expected, tolerance, row)
    checks.done()


def test_analytic_continuous_geometric_average_price_heston() -> None:
    """Data from two papers.

    "Pricing of Geometric Asian Options under Heston's Stochastic Volatility Model", Kim & Wee,
    Quantitative Finance, 14:10, 1795-1809, 2011, and for the last set "A Recursive Method for Discretely
    Monitored Geometric Asian Option Prices", Kim, Kim, Kim & Wee, Bull. Korean Math. Soc. 53, 733-749, 2016.
    """
    # 73, 548 and 1095 are 0.2, 1.5 and 3.0 years respectively in Actual365Fixed
    days = (73,) * 5 + (548,) * 5 + (1095,) * 5
    strikes = (90.0, 95.0, 100.0, 105.0, 110.0) * 3
    # Prices from Table 1 (params obey Feller condition)
    prices = (
        *(10.6571, 6.5871, 3.4478, 1.4552, 0.4724),
        *(16.5030, 13.7625, 11.3374, 9.2245, 7.4122),
        *(20.5102, 18.3060, 16.2895, 14.4531, 12.7882),
    )
    # Prices from Table 4 (params do not obey Feller condition)
    prices_2 = (
        *(10.6425, 6.4362, 3.1578, 1.1936, 0.3609),
        *(14.9955, 11.6707, 8.7767, 6.3818, 4.5118),
        *(18.1219, 15.2009, 12.5707, 10.2539, 8.2611),
    )
    # Prices from Tables 1, 2 and 3 of the second paper
    prices_3 = (
        *(10.1513, 10.8175, 11.8664, 13.5931, 16.0988, 17.9475),
        *(2.0472, 3.5735, 5.0588, 7.1132, 9.9139, 11.9959),
        *(0.0350, 0.4869, 1.3376, 2.8569, 5.2804, 7.2682),
    )
    # 30-day options need wider tolerance due to the day-bracket issue discussed below
    tol_3 = (2.0e-2, 1.0e-2, 1.0e-2, 1.0e-2, 1.0e-2, 1.0e-2) * 3
    # 0.2 and 3.0 match to 1e-4. Unfortunatly 1.5 corresponds to 547.5 days, 547 and 548
    # bound the expected answer but are both out by ~5e-3
    tol = (1.0e-2,) * 15

    today = evaluation_date()
    dc = Actual365Fixed()
    checks = Checks()
    for process, table in (
        (
            _heston_process(dc, 0.05, 0.0, 100.0, 0.09, 1.15, 0.348, 0.39, -0.64),
            zip(strikes, days, prices, tol, strict=True),
        ),
        (
            _heston_process(dc, 0.05, 0.0, 100.0, 0.09, 2.0, 0.09, 1.0, -0.3),
            zip(strikes, days, prices_2, tol, strict=True),
        ),
        # Note that although these parameters look similar to the first set above, theta
        # is a factor of 10 smaller. I guess there is a mis-transcription somewhere!
        (_kim_process(), zip(_KIM_STRIKES, _KIM_DAYS, prices_3, tol_3, strict=True)),
    ):
        engine = AnalyticContinuousGeometricAveragePriceAsianHestonEngine(process)
        for strike, day, expected, tolerance in table:
            option = ContinuousAveragingAsianOption(
                _GEOMETRIC, PlainVanillaPayoff(_CALL, strike), EuropeanExercise(today + day)
            )
            option.set_pricing_engine(engine)
            checks.close(option.npv(), expected, tolerance, process.theta, strike, day)
    checks.done()


def test_analytic_discrete_geometric_average_price_heston() -> None:
    # 30-day options need wider tolerance due to uncertainty around what "weekly
    # fixing" dates mean over a 30-day month!
    tol = (
        *(3.0e-2, 2.0e-2, 2.0e-2, 2.0e-2, 3.0e-2, 4.0e-2),
        *(8.0e-2, 1.0e-2, 2.0e-2, 3.0e-2, 3.0e-2, 4.0e-2),
        *(2.0e-2, 1.0e-2, 1.0e-2, 2.0e-2, 3.0e-2, 4.0e-2),
    )
    engine = AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(_kim_process())
    _check_discrete_geometric_average_price_heston(engine, tol)


def test_discrete_geometric_average_price_heston_past_fixings() -> None:
    # by strike and days, with one past fixing and with three
    tol = {
        90.0: ((0.04, 0.04), (0.04, 0.04), (0.04, 0.04), (0.05, 0.04), (0.04, 0.04)),
        100.0: ((0.04, 0.04), (0.04, 0.04), (0.04, 0.04), (0.06, 0.06), (0.06, 0.05)),
        110.0: ((0.04, 0.04), (0.04, 0.04), (0.04, 0.04), (0.05, 0.04), (0.06, 0.05)),
    }
    today = evaluation_date()
    process = _kim_process()
    analytic_engine = AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(process)
    mc_engine = (
        MakeMCDiscreteGeometricAPHestonEngine(process, LowDiscrepancy).with_samples(8191).with_seed(43).engine()
    )
    past = ((100.0, 1), (95.0 * 100.0 * 105.0, 3))
    checks = Checks()
    for strike, by_days in tol.items():
        for days, tolerances in zip((30, 90, 180, 360, 720), by_days, strict=True):
            expiry_date = today + days
            fixing_dates = [expiry_date - i * 30 for i in range(math.floor(days / 30.0))]
            for (accumulator, count), tolerance in zip(past, tolerances, strict=True):
                option = DiscreteAveragingAsianOption(
                    _GEOMETRIC,
                    accumulator,
                    count,
                    fixing_dates,
                    PlainVanillaPayoff(_CALL, strike),
                    EuropeanExercise(expiry_date),
                )
                option.set_pricing_engine(analytic_engine)
                analytic_price = option.npv()
                option.set_pricing_engine(mc_engine)
                checks.close(option.npv(), analytic_price, tolerance, strike, days, count)
    checks.done()


def test_choi_asian_engine_vs_mc() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(5, Month.January, 2025)
    month = Period(1, TimeUnit.Months)
    maturity = today + Period(13, TimeUnit.Months)
    fixing_dates = [today + month]
    while fixing_dates[-1] < maturity - month:
        fixing_dates.append(fixing_dates[-1] + month)
    option = DiscreteAveragingAsianOption(
        _ARITHMETIC,
        2 * 97.0,
        2,
        fixing_dates,
        PlainVanillaPayoff(_CALL, 110.0),
        EuropeanExercise(maturity),
    )
    dates = [today, today + Period(3, TimeUnit.Months), today + Period(13, TimeUnit.Months)]
    checks = Checks()
    for name, process in (
        (
            "market data is constant in time",
            BlackScholesMertonProcess(
                x0=SimpleQuote(100.0),
                dividend_ts=flat_rate(0.035, dc, today),
                risk_free_ts=flat_rate(0.1, dc, today),
                black_vol_ts=flat_vol(0.5, dc, today),
            ),
        ),
        (
            "market data is not constant in time",
            BlackScholesMertonProcess(
                x0=SimpleQuote(100.0),
                dividend_ts=InterpolatedZeroCurve(dates, [0.1, 0.0, 0.15], dc),
                risk_free_ts=InterpolatedZeroCurve(dates, [0.1, 0.2, 0.05], dc),
                black_vol_ts=BlackVarianceCurve(
                    reference_date=today,
                    dates=[today + 1, today + 100, today + Period(13, TimeUnit.Months)],
                    black_vol_curve=[0.25, 0.5, 0.4],
                    day_counter=dc,
                ),
            ),
        ),
    ):
        option.set_pricing_engine(
            MakeMCDiscreteArithmeticAPEngine(process, LowDiscrepancy).with_samples(32000).with_seed(43).engine()
        )
        expected = option.npv()
        option.set_pricing_engine(ChoiAsianEngine(process, 20, 2 << 12))
        checks.close(option.npv(), expected, 0.01, name)
    checks.done()


def test_choi_asian_engine_special_cases() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(5, Month.January, 2025)
    maturity = today + Period(1, TimeUnit.Years)
    past_fixings, running_accumulator = 2, 2 * 97.0
    market = Market(dc, today, spot=100.0, q=0.075, r=0.2, vol=0.5)
    r_ts, q_ts = market.risk_free_curve, market.dividend_curve
    engine = ChoiAsianEngine(market.process)
    payoff = PlainVanillaPayoff(_PUT, 103.0)
    exercise = EuropeanExercise(maturity)

    def npv(fixing_dates: list[Date]) -> float:
        option = DiscreteAveragingAsianOption(
            _ARITHMETIC, running_accumulator, past_fixings, fixing_dates, payoff, exercise
        )
        option.set_pricing_engine(engine)
        return option.npv()

    tol = 1000 * QL_EPSILON
    checks = Checks()
    last = today + Period(3, TimeUnit.Weeks)
    expected = black_formula(
        payoff.option_type(),
        payoff.strike() - (running_accumulator + 100.0) / (past_fixings + 2),
        100.0 / (past_fixings + 2) * q_ts.discount(last) / r_ts.discount(last),
        math.sqrt(market.volatility.black_variance(last, payoff.strike())),
        r_ts.discount(maturity),
    )
    checks.close(npv([today, last]), expected, tol, "one fixing in the future")

    expected = r_ts.discount(maturity) * payoff((running_accumulator + 100.0) / (past_fixings + 1))
    checks.close(npv([today]), expected, tol, "a fixing today")

    expected = r_ts.discount(maturity) * payoff(running_accumulator / past_fixings)
    checks.close(npv([]), expected, tol, "no fixing left")
    checks.done()


def test_continuous_seasoned_asian_options() -> None:
    dc = Actual365Fixed()
    set_evaluation_date(Date.from_ymd(15, Month.November, 2025))
    settlement_date = Date.from_ymd(17, Month.November, 2025)
    start_date = Date.from_ymd(17, Month.August, 2025)  # Started 3 months ago
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=flat_rate(0.03, dc, settlement_date),
        risk_free_ts=flat_rate(0.06, dc, settlement_date),
        black_vol_ts=BlackConstantVol(
            reference_date=settlement_date, calendar=TARGET(), day_counter=dc, volatility=0.20
        ),
    )
    payoff = PlainVanillaPayoff(_PUT, 100.0)
    exercise: Exercise = EuropeanExercise(Date.from_ymd(17, Month.November, 2026))

    # startDate goes in the option (contract term), currentAverage goes in the engine (market data)
    def levy(start: Date, current_average: float) -> float:
        option = ContinuousAveragingAsianOption(_ARITHMETIC, payoff, exercise, start_date=start)
        option.set_pricing_engine(ContinuousArithmeticAsianLevyEngine(process, SimpleQuote(current_average)))
        return option.npv()

    checks = Checks()
    fresh, seasoned, seasoned_high = levy(settlement_date, 0.0), levy(start_date, 98.5), levy(start_date, 102.0)
    # Seasoned option should be worth less than fresh option for a put
    # when current average is below strike
    checks.that(seasoned < fresh, "seasoned", seasoned, "fresh", fresh)
    # Seasoned option with higher average should be worth even less
    checks.that(seasoned_high < seasoned, "higher average", seasoned_high, "seasoned", seasoned)
    checks.done()

    # Continuous geometric should fail for seasoned options (not yet implemented)
    geometric = ContinuousAveragingAsianOption(_GEOMETRIC, payoff, exercise, start_date=start_date)
    geometric.set_pricing_engine(AnalyticContinuousGeometricAveragePriceAsianEngine(process))
    with pytest.raises(LibraryException):
        geometric.npv()
