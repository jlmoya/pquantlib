"""Equity models with a Hull-White short rate: closed forms, Monte Carlo, finite differences and a calibration.

# C++ parity: test-suite/hybridhestonhullwhiteprocess.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Final, NamedTuple

import numpy as np

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.instruments.implied_volatility import ImpliedVolatilityHelper
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.optimization.constraint import Constraint
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.math.randomnumbers.sobol_brownian_bridge_rsg import SobolBrownianBridgeRsg
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.models.calibration_helper import CalibrationErrorType
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.equity.heston_model_helper import HestonModelHelper
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_bsm_hull_white_engine import AnalyticBSMHullWhiteEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_h1_hw_engine import AnalyticH1HWEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.pricingengines.vanilla.analytic_heston_hull_white_engine import AnalyticHestonHullWhiteEngine
from pquantlib.pricingengines.vanilla.fd_heston_hull_white_vanilla_engine import (
    FdHestonHullWhiteVanillaEngine,
)
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import FdHestonVanillaEngine
from pquantlib.pricingengines.vanilla.mc_heston_hull_white_engine import MakeMCHestonHullWhiteEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.hull_white_forward_process import HullWhiteForwardProcess
from pquantlib.processes.hull_white_process import HullWhiteProcess
from pquantlib.processes.hybrid_heston_hull_white_process import Discretization, HybridHestonHullWhiteProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_grid import TimeGrid

from ..basics._tools import DEC, JUL, MAR, date, days, evaluation_date, months, set_evaluation_date, years
from ..heston._tools import european, heston_process, value
from ..linear_algebra._tools import Failures
from ..utilities import flat_rate, flat_vol

_CALL, _PUT = OptionType.Call, OptionType.Put


def _bump(i: int, period: float) -> float:
    return math.exp(math.sin(i / period))


def _zero_curves(
    n: int, period: Callable[[int], Period], dc: DayCounter, *rates: Callable[[int], float]
) -> list[ZeroCurve]:
    """Curves on the dates from today to ``period(n)``, one for each function of the number of the date."""
    today = evaluation_date()
    dates = [today + period(i) for i in range(n + 1)]
    return [ZeroCurve(dates, [rate(i) for i in range(n + 1)], dc) for rate in rates]


def _hull_white_forward(ts: YieldTermStructure, a: float, sigma: float, t_forward: float) -> HullWhiteForwardProcess:
    process = HullWhiteForwardProcess(ts, a, sigma)
    process.set_forward_measure_time(t_forward)
    return process


def _black_scholes(
    s0: SimpleQuote, dividend_ts: YieldTermStructure, risk_free_ts: YieldTermStructure, vol: float, dc: DayCounter
) -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=s0,
        dividend_ts=dividend_ts,
        risk_free_ts=risk_free_ts,
        black_vol_ts=flat_vol(vol, dc, evaluation_date()),
    )


def test_bsm_hull_white_engine() -> None:
    dc = Actual365Fixed()
    today = evaluation_date()
    maturity = today + years(20)
    spot = SimpleQuote(100.0)
    dividend_ts = flat_rate(0.04, dc, today)
    risk_free_ts = flat_rate(0.0525, dc, today)
    process = _black_scholes(spot, dividend_ts, risk_free_ts, 0.25, dc)
    model = HullWhite(risk_free_ts, 0.00883, 0.00526)

    forward = spot.value() * dividend_ts.discount(maturity) / risk_free_ts.discount(maturity)
    payoff, exercise = PlainVanillaPayoff(_CALL, forward), EuropeanExercise(maturity)
    option = EuropeanOption(payoff, exercise)
    comparison = EuropeanOption(payoff, exercise)

    failures = Failures()
    tol = 1e-8
    correlations = (-0.75, -0.25, 0.0, 0.25, 0.75)
    volatilities = (0.217064577, 0.243995801, 0.256402830, 0.268236596, 0.290461343)
    for corr, expected_vol in zip(correlations, volatilities, strict=True):
        npv = value(option, AnalyticBSMHullWhiteEngine(corr, process, model))
        comparison_process = _black_scholes(spot, dividend_ts, risk_free_ts, expected_vol, dc)
        comparison.set_pricing_engine(AnalyticEuropeanEngine(comparison_process))

        implied = comparison.implied_volatility(npv, comparison_process, 1e-10, 100)
        failures.within(implied, expected_vol, tol, corr, "implied volatility")
        failures.expect(
            abs((comparison.npv() - npv) / npv) <= tol, corr, "value", npv, "expected", comparison.npv()
        )
        failures.within(option.delta(), comparison.delta(), tol, corr, "delta")
        for name, calculated, expected in (
            ("gamma", option.gamma(), comparison.gamma()),
            ("theta", option.theta(), comparison.theta()),
            ("vega", option.vega(), comparison.vega()),
        ):
            failures.expect(
                abs((expected - calculated) / npv) <= tol, corr, name, calculated, "expected", expected
            )
    failures.check()


def test_compare_bsm_hw_and_heston_hw() -> None:
    dc = Actual365Fixed()
    today = evaluation_date()
    spot = SimpleQuote(100.0)
    risk_free_ts, dividend_ts = _zero_curves(
        40, years, dc, lambda i: 0.01 + 0.0002 * _bump(i, 4.0), lambda i: 0.02 + 0.0001 * _bump(i, 5.0)
    )
    vol = 0.25
    process = _black_scholes(spot, dividend_ts, risk_free_ts, vol, dc)
    heston = HestonModel(
        heston_process(risk_free_ts, dividend_ts, 100.0, (vol * vol, 1.0, vol * vol, 1e-4, 0.0))
    )
    hull_white = HullWhite(risk_free_ts, 0.01, 0.01)
    black_scholes_engine = AnalyticBSMHullWhiteEngine(0.0, process, hull_white)
    heston_engine = AnalyticHestonHullWhiteEngine(heston, hull_white, 128)

    failures = Failures()
    tol = 1e-5
    for option_type in (_PUT, _CALL):
        for moneyness in (0.25, 0.5, 0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 4.0):
            for n in (1, 2, 3, 5, 10, 15, 20, 25, 30):
                maturity = today + years(n)
                forward = moneyness * spot.value() * dividend_ts.discount(maturity) / risk_free_ts.discount(maturity)
                option = european(option_type, forward, maturity)
                calculated = value(option, black_scholes_engine)
                expected = value(option, heston_engine)
                failures.within(calculated, expected, max(tol, calculated * tol), option_type, moneyness, n)
    failures.check()


def test_zero_bond_pricing() -> None:
    dc = Actual360()
    today = evaluation_date()
    # a strange yield curve to check the drifts and the discounting of the joint process
    dates = [today]
    rates = [0.02]
    for i in range(120, 240):
        dates.append(today + months(i))
        rates.append(0.02 + 0.0002 * _bump(i, 8.0))
    maturity = dates[-1] + years(10)
    dates.append(maturity)
    rates.append(0.04)
    times = [dc.year_fraction(today, d) for d in dates]
    times[0] = 0.0

    ts = ZeroCurve(dates, rates, dc)
    joint_process = HybridHestonHullWhiteProcess(
        heston_process(ts, flat_rate(0.0, dc, today), 100.0, (0.02, 1.0, 0.2, 0.5, -0.8)),
        _hull_white_forward(ts, 0.05, 0.05, dc.year_fraction(today, maturity)),
        -0.4,
    )
    model = HullWhite(ts, 0.05, 0.05)

    grid = TimeGrid.with_mandatory(times[:-1])
    factors, steps = joint_process.factors(), len(grid) - 1
    generator = MultiPathGenerator(joint_process, grid, SobolBrownianBridgeRsg(factors, steps), False)

    m = 90
    option_tenor = 24
    strike = 0.5
    zero_statistics = [GeneralStatistics() for _ in range(m)]
    option_statistics = [GeneralStatistics() for _ in range(m)]
    for _ in range(8191):
        path = generator.next().value
        states = np.array([path[k].values for k in range(joint_process.size())]).T
        rate = states[:, 2].tolist()
        for j in range(1, m):
            t, t_bond = grid[j], grid[j + option_tenor]  # end of the zero bond, and maturity of the option on another
            zero_bond = 1.0 / joint_process.numeraire(t, states[j])
            zero_statistics[j].add(zero_bond)
            option_statistics[j].add(
                zero_bond * max(0.0, model.discount_bond_scalar(t, t_bond, rate[j]) - strike)
            )

    failures = Failures()
    for j in range(1, m):
        t, t_bond = grid[j], grid[j + option_tenor]
        failures.within(zero_statistics[j].mean(), ts.discount(t), 0.03, "zero bond", t)
        failures.within(
            option_statistics[j].mean(),
            model.discount_bond_option(_CALL, strike, t, t_bond),
            0.0035,
            "option on a zero bond", t, t_bond,
        )  # fmt: skip
    failures.check()


def test_mc_vanilla_pricing() -> None:
    dc = Actual360()
    today = evaluation_date()
    risk_free_ts, dividend_ts = _zero_curves(
        40, years, dc, lambda i: 0.03 + 0.0003 * _bump(i, 4.0), lambda i: 0.02 + 0.0001 * _bump(i, 5.0)
    )
    maturity = today + years(20)
    bsm_process = _black_scholes(SimpleQuote(100.0), dividend_ts, risk_free_ts, 0.25, dc)
    heston = heston_process(risk_free_ts, dividend_ts, 100.0, (0.0625, 0.5, 0.0625, 1e-5, 0.3))
    hull_white = _hull_white_forward(risk_free_ts, 0.01, 0.01, dc.year_fraction(today, maturity))

    failures = Failures()
    option = european(_PUT, 100.0, maturity)
    for corr in (-0.9, -0.5, 0.0, 0.5, 0.9):
        engine = (
            MakeMCHestonHullWhiteEngine(HybridHestonHullWhiteProcess(heston, hull_white, corr), PseudoRandom)
            .with_steps(1)
            .with_antithetic_variate()
            .with_control_variate()
            .with_absolute_tolerance(0.05)
            .with_seed(42)
            .engine()
        )
        calculated = value(option, engine)
        error = option.error_estimate()
        model = HullWhite(risk_free_ts, hull_white.a(), hull_white.sigma())
        expected = value(option, AnalyticBSMHullWhiteEngine(corr, bsm_process, model))
        failures.within(calculated, expected, 3 * error if corr != 0.0 else 1e-4, corr, "error", error)
    failures.check()


def test_mc_pure_heston_pricing() -> None:
    dc = Actual360()
    today = evaluation_date()
    risk_free_ts, dividend_ts = _zero_curves(
        100, months, dc, lambda i: 0.02 + 0.0002 * _bump(i, 10.0), lambda i: 0.02 + 0.0001 * _bump(i, 20.0)
    )
    maturity = today + years(2)
    heston = heston_process(risk_free_ts, dividend_ts, 100.0, (0.08, 1.5, 0.0625, 0.5, -0.8))
    hull_white = _hull_white_forward(
        risk_free_ts, 0.1, 1e-8, dc.year_fraction(today, maturity + years(1))
    )

    failures = Failures()
    tol = 0.001
    for corr in (-0.45, 0.45, 0.25):
        for strike in (100.0, 75.0, 50.0, 150.0):
            option = european(_PUT, strike, maturity)
            expected = value(option, AnalyticHestonEngine(HestonModel(heston)))
            joint_process = HybridHestonHullWhiteProcess(heston, hull_white, corr, Discretization.Euler)
            engine = (
                MakeMCHestonHullWhiteEngine(joint_process, PseudoRandom)
                .with_steps(2)
                .with_antithetic_variate()
                .with_control_variate()
                .with_absolute_tolerance(tol)
                .with_seed(42)
                .engine()
            )
            calculated = value(option, engine)
            error = option.error_estimate()
            failures.within(calculated, expected, max(3 * error, tol), corr, strike, "error", error)
    failures.check()


def test_analytic_heston_hull_white_pricing() -> None:
    dc = Actual360()
    today = evaluation_date()
    risk_free_ts, dividend_ts = _zero_curves(
        40, years, dc, lambda i: 0.03 + 0.0001 * _bump(i, 4.0), lambda i: 0.02 + 0.0002 * _bump(i, 3.0)
    )
    maturity = today + years(5)
    heston = heston_process(risk_free_ts, dividend_ts, 100.0, (0.08, 1.5, 0.0625, 0.5, -0.8))
    hull_white = _hull_white_forward(risk_free_ts, 0.01, 0.01, dc.year_fraction(today, maturity))
    analytic_engine = AnalyticHestonHullWhiteEngine(
        HestonModel(heston), HullWhite(risk_free_ts, hull_white.a(), hull_white.sigma()), 128
    )
    joint_process = HybridHestonHullWhiteProcess(heston, hull_white, 0.0, Discretization.Euler)

    failures = Failures()
    tol = 0.002
    for option_type in (_PUT, _CALL):
        for strike in (80.0, 120.0):
            option = european(option_type, strike, maturity)
            engine = (
                MakeMCHestonHullWhiteEngine(joint_process, PseudoRandom)
                .with_steps(1)
                .with_antithetic_variate()
                .with_control_variate()
                .with_absolute_tolerance(tol)
                .with_seed(42)
                .engine()
            )
            calculated = value(option, engine)
            error = option.error_estimate()
            expected = value(option, analytic_engine)
            failures.within(calculated, expected, max(3 * error, tol), option_type, strike, "error", error)
    failures.check()


def test_callable_equity_pricing() -> None:
    """The example of Alexander Giese, "On the Pricing of Auto-Callable Equity Structures in the Presence of Stochastic
    Volatility and Stochastic Interest Rates", http://workshop.mathfinance.de/2006/papers/giese/slides.pdf.
    """
    maturity = 7
    dc = Actual365Fixed()
    today = evaluation_date()
    spot = 100.0
    risk_free_ts = flat_rate(0.04, dc, today)
    joint_process = HybridHestonHullWhiteProcess(
        heston_process(risk_free_ts, flat_rate(0.04, dc, today), spot, (0.0625, 1.0, 0.24 * 0.24, 1e-4, 0.0)),
        _hull_white_forward(risk_free_ts, 0.00883, 0.00526, dc.year_fraction(today, today + years(maturity + 1))),
        -0.4,
    )
    schedule = Schedule.from_rule(
        effective_date=today,
        termination_date=today + years(maturity),
        tenor=years(1),
        calendar=TARGET(),
        convention=BusinessDayConvention.Following,
        termination_date_convention=BusinessDayConvention.Following,
        rule=DateGeneration.Forward,
        end_of_month=False,
    )
    assert len(schedule) == maturity + 1
    grid = TimeGrid.with_mandatory([float(i) for i in range(maturity + 1)])
    redemption = [1.07 + 0.03 * i for i in range(maturity)]

    generator = MultiPathGenerator(
        joint_process, grid, PseudoRandom.make_sequence_generator(joint_process.factors() * (len(grid) - 1), 42), False
    )
    statistics = GeneralStatistics()
    first_payoff = 0.0
    for i in range(40000):
        antithetic = i % 2 != 0
        path = (generator.antithetic() if antithetic else generator.next()).value
        payoff = 0.0
        for j in range(1, maturity + 1):
            called = path[0].values[j] > spot
            if called or j == maturity:
                state = np.array([path[k].values[j] for k in range(3)])
                payoff = (redemption[j - 1] if called else 1.0) / joint_process.numeraire(grid[j], state)
                break
        if antithetic:
            statistics.add(0.5 * (first_payoff + payoff))
        else:
            first_payoff = payoff

    assert abs(statistics.mean() - 0.938) <= 3 * statistics.error_estimate()


def test_discretization_error() -> None:
    dc = Actual360()
    today = evaluation_date()
    risk_free_ts, dividend_ts = _zero_curves(
        31, years, dc, lambda i: 0.04 + 0.0001 * _bump(i, 1.0), lambda i: 0.04 + 0.0001 * _bump(i, 1.0)
    )
    maturity = today + years(10)
    v = 0.25
    bsm_process = _black_scholes(SimpleQuote(100.0), dividend_ts, risk_free_ts, v, dc)
    heston = heston_process(risk_free_ts, dividend_ts, 100.0, (v * v, 1, v * v, 1e-6, -0.4))
    hull_white = _hull_white_forward(risk_free_ts, 0.01, 0.01, 20.1472222222222222)
    model = HullWhite(risk_free_ts, hull_white.a(), hull_white.sigma())

    failures = Failures()
    for corr in (-0.85, 0.5):
        for strike in (50.0, 100.0, 125.0):
            option = european(_PUT, strike, maturity)
            expected = value(option, AnalyticBSMHullWhiteEngine(corr, bsm_process, model))
            engine = (
                MakeMCHestonHullWhiteEngine(HybridHestonHullWhiteProcess(heston, hull_white, corr), PseudoRandom)
                .with_steps(1)
                .with_antithetic_variate()
                .with_absolute_tolerance(0.05)
                .with_seed(42)
                .engine()
            )
            calculated = value(option, engine)
            error = option.error_estimate()
            failures.within(calculated, expected, max(3 * error, 1e-5), corr, strike, "error", error)
    failures.check()


def test_fdm_heston_hull_white_engine() -> None:
    set_evaluation_date(date(28, MAR, 2004))
    exercise_date = date(28, MAR, 2012)
    dc = Actual365Fixed()
    risk_free_ts = flat_rate(0.05, dc)
    dividend_ts = flat_rate(0.02, dc)
    vol = 0.30
    v0 = vol * vol
    heston = HestonModel(heston_process(risk_free_ts, dividend_ts, 100.0, (v0, 1.0, v0, 0.000001, 0.0)))
    bsm_process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0), dividend_ts=dividend_ts, risk_free_ts=risk_free_ts, black_vol_ts=flat_vol(vol, dc)
    )
    hull_white = HullWhiteProcess(risk_free_ts, 0.00883, 0.01)
    model = HullWhite(risk_free_ts, hull_white.a(), hull_white.sigma())

    failures = Failures()
    for corr in (-0.85, 0.5):
        for strike in (75.0, 120.0, 160.0):
            option = european(_CALL, strike, exercise_date)
            option.set_pricing_engine(
                FdHestonHullWhiteVanillaEngine(
                    heston, hull_white, corr, t_grid=50, x_grid=200, v_grid=10, r_grid=15
                )
            )
            calculated = option.npv(), option.delta(), option.gamma()
            option.set_pricing_engine(AnalyticBSMHullWhiteEngine(corr, bsm_process, model))
            expected = option.npv(), option.delta(), option.gamma()
            for name, a, b, tol in zip(
                ("value", "delta", "gamma"), calculated, expected, (0.01, 0.001, 0.001), strict=True
            ):
                failures.within(a, b, tol, corr, strike, name)
    failures.check()


class _HestonData(NamedTuple):
    name: str
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float
    r: float
    q: float


_HESTON_MODELS: Final = (
    # ADI finite difference schemes for option pricing in the Heston model with correlation,
    # K.J. in t'Hout and S. Foulon
    _HestonData("'t Hout case 1", 0.04, 1.5, 0.04, 0.3, -0.9, 0.025, 0.0),
    _HestonData("'t Hout case 2", 0.12, 3.0, 0.12, 0.04, 0.6, 0.01, 0.04),
    _HestonData("'t Hout case 3", 0.0707, 0.6067, 0.0707, 0.2928, -0.7571, 0.03, 0.0),
    _HestonData("'t Hout case 4", 0.06, 2.5, 0.06, 0.5, -0.1, 0.0507, 0.0469),
    # Efficient numerical methods for pricing American options under stochastic volatility,
    # Samuli Ikonen and Jari Toivanen
    _HestonData("Ikonen-Toivanen", 0.0625, 5, 0.16, 0.9, 0.1, 0.1, 0.0),
    # Not-so-complex logarithms in the Heston model, Christian Kahl and Peter Jaeckel
    _HestonData("Kahl-Jaeckel", 0.16, 1.0, 0.16, 2.0, -0.8, 0.0, 0.0),
    # self defined test cases
    _HestonData("Equity case", 0.07, 2.0, 0.04, 0.55, -0.8, 0.03, 0.035),
    _HestonData("high correlation", 0.07, 1.0, 0.04, 0.55, 0.995, 0.02, 0.04),
    _HestonData("low Vol-Of-Vol", 0.07, 1.0, 0.04, 0.001, -0.75, 0.04, 0.03),
    _HestonData("kappaEqSigRho", 0.07, 0.4, 0.04, 0.5, 0.8, 0.03, 0.03),
)

_SCHEMES: Final = (
    ("HV2", FdmSchemeDesc.hundsdorfer()),
    ("HV1", FdmSchemeDesc.modified_hundsdorfer()),
    ("CS", FdmSchemeDesc.craig_sneyd()),
    ("MCS", FdmSchemeDesc.modified_craig_sneyd()),
    ("DS", FdmSchemeDesc.douglas()),
)

_STRIKES: Final = (75.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 140.0, 150.0)


def _heston_process(data: _HestonData) -> HestonProcess:
    dc = Actual365Fixed()
    return heston_process(
        flat_rate(data.r, dc), flat_rate(data.q, dc), 100.0, (data.v0, data.kappa, data.theta, data.sigma, data.rho)
    )


def _calls(maturity: float) -> list[VanillaOption]:
    exercise_date = evaluation_date() + days(int(maturity * 365))
    return [european(_CALL, strike, exercise_date) for strike in _STRIKES]


def _average_difference(expected: Sequence[float], calculated: Sequence[float]) -> float:
    average = 0.0
    for a, b in zip(expected, calculated, strict=True):
        average += abs(a - b) / len(expected)
    return average


def test_bsm_hull_white_pricing() -> None:
    today = date(27, DEC, 2004)
    set_evaluation_date(today)
    maturity = 5.0
    corr = -0.4
    data = _HestonData("BSM-HW Model", 0.09, 1.0, 0.09, QL_EPSILON, 0.0, 0.04, 0.03)
    heston = _heston_process(data)
    model = HestonModel(heston)
    hull_white = HullWhiteProcess(heston.risk_free_rate(), 0.00883, 0.00631)
    bsm_process = BlackScholesMertonProcess(
        x0=heston.s0(),
        dividend_ts=heston.dividend_yield(),
        risk_free_ts=heston.risk_free_rate(),
        black_vol_ts=flat_vol(math.sqrt(data.theta), heston.risk_free_rate().day_counter(), today),
    )
    bsm_engine = AnalyticBSMHullWhiteEngine(
        corr, bsm_process, HullWhite(heston.risk_free_rate(), hull_white.a(), hull_white.sigma())
    )
    options = _calls(maturity)
    expected = [value(option, bsm_engine) for option in options]

    failures = Failures()
    with_control = (2e-4, 2e-4, 2e-4, 2e-4, 0.01)
    without_control = (5e-3, 5e-3, 5e-3, 5e-3, 0.02)
    for (scheme, description), tol_with, tol_without in zip(_SCHEMES, with_control, without_control, strict=True):
        for control_variate in (True, False):
            for steps_per_year in (20,):
                engine = FdHestonHullWhiteVanillaEngine(
                    model,
                    hull_white,
                    corr,
                    t_grid=int(maturity * steps_per_year),
                    x_grid=400,
                    v_grid=2,
                    r_grid=10,
                    damping_steps=0,
                    control_variate=control_variate,
                    scheme_desc=description,
                )
                engine.enable_multiple_strikes_caching(_STRIKES)
                average = _average_difference(expected, [value(option, engine) for option in options])
                tol = tol_with if control_variate else tol_without
                failures.expect(average <= tol, scheme, "control variate", control_variate, average, "limit", tol)
    failures.check()


def test_spatial_discretizatin_error() -> None:
    set_evaluation_date(date(27, DEC, 2004))
    maturity = 1.0
    options = _calls(maturity)
    failures = Failures()
    for steps_per_year in (40,):
        for data in _HESTON_MODELS:
            model = HestonModel(_heston_process(data))
            analytic_engine = AnalyticHestonEngine(model, 172)
            expected = [value(option, analytic_engine) for option in options]
            for (scheme, description), tol in zip(_SCHEMES, (0.02, 0.02, 0.02, 0.02, 0.05), strict=True):
                engine = FdHestonVanillaEngine(
                    model,
                    t_grid=int(maturity * steps_per_year),
                    x_grid=200,
                    v_grid=40,
                    damping_steps=0,
                    scheme_desc=description,
                )
                engine.enable_multiple_strikes_caching(_STRIKES)
                average = _average_difference(expected, [value(option, engine) for option in options])
                failures.expect(average <= tol, scheme, data.name, average, "limit", tol)
    failures.check()


class _CorrelationConstraint(Constraint):
    """``HestonHullWhiteCorrelationConstraint``: the correlation matrix stays positive."""

    def __init__(self, equity_short_rate_corr: float) -> None:
        super().__init__()
        self._equity_short_rate_corr = equity_short_rate_corr

    def test(self, params: Array) -> bool:
        rho = float(params[3])
        return rho * rho + self._equity_short_rate_corr * self._equity_short_rate_corr <= 1.0


# fmt: off
_CALIBRATION_VOLATILITIES: Final = (
    0.482627, 0.407617, 0.366682, 0.340110, 0.314266, 0.280241, 0.252471, 0.325552,
    0.464811, 0.393336, 0.354664, 0.329758, 0.305668, 0.273563, 0.244024, 0.244886,
    0.441864, 0.375618, 0.340464, 0.318249, 0.297127, 0.268839, 0.237972, 0.225553,
    0.407506, 0.351125, 0.322571, 0.305173, 0.289034, 0.267361, 0.239315, 0.213761,
    0.366761, 0.326166, 0.306764, 0.295279, 0.284765, 0.270592, 0.250702, 0.222928,
    0.345671, 0.314748, 0.300259, 0.291744, 0.283971, 0.273475, 0.258503, 0.235683,
    0.324512, 0.303631, 0.293981, 0.288338, 0.283193, 0.276248, 0.266271, 0.250506,
    0.311278, 0.296340, 0.289481, 0.285482, 0.281840, 0.276924, 0.269856, 0.258609,
    0.303219, 0.291534, 0.286187, 0.283073, 0.280239, 0.276414, 0.270926, 0.262173,
)
# fmt: on


def test_heston_hull_white_calibration() -> None:
    """The volatilities are of a Heston Hull-White model with a = 0.00883, sigma = 0.00631 for the rate, v0 = 0.12,
    kappa = 2, theta = 0.09, sigma = 0.5, rho = -0.75 for the equity, and a correlation of -0.5 between them.
    """
    dc = Actual365Fixed()
    calendar = TARGET()
    today = date(28, MAR, 2004)
    set_evaluation_date(today)
    risk_free_ts = flat_rate(0.05, dc)
    dividend_ts = flat_rate(0.02, dc)
    s0 = SimpleQuote(100.0)

    # The Hull-White process is calibrated already.
    hull_white = HullWhiteProcess(risk_free_ts, 0.00883, 0.00631)
    hull_white_model = HullWhite(risk_free_ts, hull_white.a(), hull_white.sigma())

    start = heston_process(risk_free_ts, dividend_ts, 100.0, (0.2 * 0.2, 0.5, 0.2 * 0.2, 0.25, -0.5))
    analytic_model = HestonModel(start)
    analytic_engine = AnalyticHestonEngine(analytic_model, 164)
    fdm_model = HestonModel(start)
    corr = -0.5

    strikes = (50.0, 75.0, 90.0, 100.0, 110.0, 125.0, 150.0, 200.0)
    maturities = (1 / 12.0, 3 / 12.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0)

    def helper(maturity: Period, strike: float, vol: SimpleQuote) -> HestonModelHelper:
        return HestonModelHelper(
            maturity=maturity,
            calendar=calendar,
            s0=s0,
            strike_price=strike,
            volatility=vol,
            risk_free_rate=risk_free_ts,
            dividend_yield=dividend_ts,
            calibration_error_type=CalibrationErrorType.PriceError,
        )

    options: list[HestonModelHelper] = []
    for i, t in enumerate(maturities):
        maturity = months(round(t * 12.0))
        exercise = EuropeanExercise(today + maturity)
        for j, strike in enumerate(strikes):
            call = strike * risk_free_ts.discount(t) >= s0.value() * dividend_ts.discount(t)
            payoff = PlainVanillaPayoff(_CALL if call else _PUT, strike)
            vol = SimpleQuote(_CALIBRATION_VOLATILITIES[i * len(strikes) + j])
            option = helper(maturity, strike, vol)
            options.append(option)
            market_value = option.market_value()

            # a better start for the calibration of the hybrid model
            vol_quote = SimpleQuote()
            bs_process = ImpliedVolatilityHelper.clone(
                GeneralizedBlackScholesProcess(
                    x0=s0,
                    dividend_ts=dividend_ts,
                    risk_free_ts=risk_free_ts,
                    black_vol_ts=flat_vol(vol.value(), dc),
                ),
                vol_quote,
            )
            engine = AnalyticBSMHullWhiteEngine(corr, bs_process, hull_white_model)
            vt = ImpliedVolatilityHelper.calculate(
                VanillaOption(payoff, exercise), engine, vol_quote, market_value, 1e-8, 100, 0.0001, 10
            )
            vol.set_value(vt)
            option.set_pricing_engine(analytic_engine)

    constraint = _CorrelationConstraint(corr)
    end_criteria = EndCriteria(400, 40, 1.0e-8, 1.0e-4, 1.0e-8)
    analytic_model.calibrate(options, LevenbergMarquardt(1e-6, 1e-8, 1e-8), end_criteria, constraint)

    options.clear()
    fdm_model.set_params(analytic_model.params())
    for i, t in enumerate(maturities):
        engine = FdHestonHullWhiteVanillaEngine(
            fdm_model,
            hull_white,
            corr,
            t_grid=int(max(5.0, t * 5.0)),
            x_grid=45,
            v_grid=11,
            r_grid=5,
            damping_steps=0,
            control_variate=True,
        )
        engine.enable_multiple_strikes_caching(strikes)
        for j in range(len(strikes)):
            # The first option of each maturity should have the average strike: with it the prices for all strikes
            # are calculated.
            js = (j + (len(strikes) - 1) // 2) % len(strikes)
            option = helper(
                months(round(t * 12.0)), strikes[js], SimpleQuote(_CALIBRATION_VOLATILITIES[i * len(strikes) + js])
            )
            option.set_pricing_engine(engine)
            options.append(option)
    fdm_model.calibrate(options, LevenbergMarquardt(1e-6, 1e-2, 1e-2), end_criteria, constraint)

    failures = Failures()
    for name, calculated, expected in (
        ("v0", fdm_model.v0(), 0.12),
        ("theta", fdm_model.theta(), 0.09),
        ("kappa", fdm_model.kappa(), 2.0),
        ("sigma", fdm_model.sigma(), 0.5),
        ("rho", fdm_model.rho(), -0.75),
    ):
        failures.within(calculated, expected, 0.01 * abs(expected), name)
    failures.check()


def test_h1_hw_pricing_engine() -> None:
    """The example of Lech Aleksander Grzelak, "Equity and Foreign Exchange Hybrid Models for Pricing Long-Maturity
    Financial Derivatives",
    http://repository.tudelft.nl/assets/uuid:a8e1a007-bd89-481a-aee3-0e22f15ade6b/PhDThesis_main.pdf.
    """
    today = date(15, JUL, 2012)
    set_evaluation_date(today)
    exercise_date: Date = date(13, JUL, 2022)
    dc = Actual365Fixed()
    risk_free_ts = flat_rate(0.02, dc, today)
    dividend_ts = flat_rate(0.00, dc, today)
    bs_process = GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=dividend_ts,
        risk_free_ts=risk_free_ts,
        black_vol_ts=flat_vol(0.20, dc, today),
    )
    hull_white_model = HullWhite(risk_free_ts, 0.01, 0.01)

    failures = Failures()
    for sigma, volatilities in (
        (0.3, (0.267503, 0.235742, 0.228223, 0.223461, 0.217855)),
        (0.6, (0.263626, 0.211625, 0.199907, 0.193502, 0.190025)),
    ):
        model = HestonModel(heston_process(risk_free_ts, dividend_ts, 100.0, (0.05, 0.3, 0.05, sigma, -0.30)))
        for strike, expected in zip((40.0, 80.0, 100.0, 120.0, 180.0), volatilities, strict=True):
            option = european(_CALL, strike, exercise_date)
            npv = value(option, AnalyticH1HWEngine(model, hull_white_model, 0.6, 144))
            failures.within(option.implied_volatility(npv, bs_process), expected, 0.0001, sigma, strike)
    failures.check()
