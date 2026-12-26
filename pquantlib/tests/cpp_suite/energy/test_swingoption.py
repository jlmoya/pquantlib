"""Swing options and the extended Ornstein-Uhlenbeck process with jumps.

# C++ parity: test-suite/swingoption.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.finitedifferences.fd_ext_ou_jump_vanilla_engine import FdExtOUJumpVanillaEngine
from pquantlib.experimental.finitedifferences.fd_simple_ext_ou_jump_swing_engine import (
    FdSimpleExtOUJumpSwingEngine,
)
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_swing_option import (
    VanillaForwardPayoff,
    VanillaSwingOption,
)
from pquantlib.experimental.processes.ext_ou_with_jumps_process import ExtOUWithJumpsProcess
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    Discretization,
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.array import total
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.factorial import Factorial
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.math.richardson_extrapolation import RichardsonExtrapolation
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.methods.finitedifferences.meshers.exponential_jump_1d_mesher import ExponentialJump1dMesher
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_formula import black_formula, black_formula_implied_std_dev_li_rs
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.fd_simple_bs_swing_engine import FdSimpleBSSwingEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate, flat_vol


def _kluge_process() -> ExtOUWithJumpsProcess:
    ou = ExtendedOrnsteinUhlenbeckProcess(1.0, 2.0, 3.0, lambda _t: 3.0)
    return ExtOUWithJumpsProcess(ou, 0.0, 5.0, 1.0, 2.0)


def _generator(process: ExtOUWithJumpsProcess, grid: TimeGrid) -> MultiPathGenerator:
    rsg = PseudoRandom.make_sequence_generator(process.factors() * (len(grid) - 1), 421)
    return MultiPathGenerator(process, grid, rsg, False)


def test_extended_ornstein_uhlenbeck_process() -> None:
    curves: tuple[Callable[[float], float], ...] = (lambda _x: 1.43, lambda x: x + 1.0, math.sin)
    steps = 10_000
    dt = 10.0 / steps
    failures: list[str] = []
    for n, curve in enumerate(curves):
        reference = ExtendedOrnsteinUhlenbeckProcess(2.5, 0.70, 0.0, curve, Discretization.GaussLobatto, 1e-6)
        for mode in (Discretization.MidPoint, Discretization.Trapezodial):
            process = ExtendedOrnsteinUhlenbeckProcess(2.5, 0.70, 0.0, curve, mode)
            t = p = q = 0.0
            draws = PseudoRandom.make_sequence_generator(steps, 1234).next_sequence().value
            for j, dw in enumerate(draws.tolist()):
                q = process.evolve_1d(t, q, dt, dw)
                p = reference.evolve_1d(t, p, dt, dw)
                if not abs(q - p) <= 1e-6:
                    failures.append(f"curve {n}, {mode.name}, step {j}: {q} vs {p}")
                t += dt
    assert not failures, "\n".join(failures)


def test_fdm_exponential_jump_1d_mesher() -> None:
    beta, eta, intensity = 100.0, 1.0 / 0.4, 4.0
    mesher = ExponentialJump1dMesher(2, beta, intensity, eta)
    ou = ExtendedOrnsteinUhlenbeckProcess(1.0, 1.0, 1.0, lambda _t: 1.0)
    process = ExtOUWithJumpsProcess(ou, 1.0, beta, intensity, eta)
    dt = 1.0 / (10.0 * beta)
    n = 1_000_000
    path = np.empty(n)
    state = process.initial_values()
    draws = PseudoRandom.make_sequence_generator(3 * n, 123).next_sequence().value
    for i, dw in enumerate(draws.reshape(n, 3)):
        state = process.evolve(0.0, state, dt, dw)
        path[i] = state[1]
    path.sort()

    failures: list[str] = []
    x = 1e-12
    while x < 1.0:
        v = mesher.jump_size_distribution(x)
        q = int(path.searchsorted(x)) / n
        if not (abs(q - v) < 2e-3 or (v < 0.9 and abs(q - v) < 2e-2)):
            failures.append(f"jump size {x}: observed {q}, expected {v}")
        x *= 10
    assert not failures, "\n".join(failures)


def test_ext_ou_jump_vanilla_engine() -> None:
    process = _kluge_process()
    today = Date.todays_date()
    ObservableSettings().evaluation_date = today
    dc = ActualActual(Convention.ISDA)
    maturity_date = today + Period(12, TimeUnit.Months)
    maturity = dc.year_fraction(today, maturity_date)
    rates = flat_rate(0.1, dc, today)
    payoff = PlainVanillaPayoff(OptionType.Call, 30.0)
    option = VanillaOption(payoff, EuropeanExercise(maturity_date))
    option.set_pricing_engine(FdExtOUJumpVanillaEngine(process, rates, 25, 200, 50))
    fd = option.npv()

    generator = _generator(process, TimeGrid.regular(maturity, 100))
    npv = GeneralStatistics()
    discount = rates.discount(maturity)
    for _ in range(200_000):
        path = generator.next().value
        npv.add(payoff(math.exp(path[0].back() + path[1].back())) * discount)
    mc, error = npv.mean(), npv.error_estimate()
    assert abs(fd - mc) <= 3.0 * error, f"FD {fd}, MC {mc} +/- {error}"


def _monthly_dates(settlement: Date) -> list[Date]:
    maturity = settlement + Period(12, TimeUnit.Months)
    month = Period(1, TimeUnit.Months)
    dates = [settlement + month]
    while dates[-1] < maturity:
        dates.append(dates[-1] + month)
    return dates


def _european_prices(dates: list[Date], payoff: PlainVanillaPayoff, engine: PricingEngine) -> list[float]:
    # The European prices are the same for every number of exercise rights.
    prices: list[float] = []
    for date in dates:
        option = VanillaOption(payoff, EuropeanExercise(date))
        option.set_pricing_engine(engine)
        prices.append(option.npv())
    return prices


def test_fd_bs_swing_option() -> None:
    settlement = Date.todays_date()
    ObservableSettings().evaluation_date = settlement
    dc = ActualActual(Convention.ISDA)
    payoff = PlainVanillaPayoff(OptionType.Put, 30.0)
    forward = VanillaForwardPayoff(OptionType.Put, 30.0)
    dates = _monthly_dates(settlement)
    exercise = SwingExercise(dates)
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(30.0),
        dividend_ts=flat_rate(0.02, dc),
        risk_free_ts=flat_rate(0.14, dc),
        black_vol_ts=flat_vol(0.4, dc, settlement),
    )
    engine = FdSimpleBSSwingEngine(process, 50, 200)
    bermudan = VanillaOption(payoff, exercise)
    bermudan.set_pricing_engine(FdBlackScholesVanillaEngine(process, 50, 200))
    bermudan_price = bermudan.npv()
    europeans = _european_prices(dates, payoff, AnalyticEuropeanEngine(process))

    failures: list[str] = []
    for rights in range(1, len(dates) + 1):
        swing = VanillaSwingOption(forward, exercise, 0, rights)
        swing.set_pricing_engine(engine)
        price = swing.npv()
        upper = rights * bermudan_price
        lower = total(europeans[-rights:])
        if not (price - upper <= 0.01 and lower - price <= 4e-2):
            failures.append(f"{rights} rights: {price}, upper {upper}, lower {lower}")
    assert not failures, "\n".join(failures)


def test_ext_ou_jump_swing_option() -> None:
    settlement = Date.todays_date()
    ObservableSettings().evaluation_date = settlement
    dc = ActualActual(Convention.ISDA)
    payoff = PlainVanillaPayoff(OptionType.Put, 30.0)
    forward = VanillaForwardPayoff(OptionType.Put, 30.0)
    dates = _monthly_dates(settlement)
    exercise = SwingExercise(dates)
    times = [dc.year_fraction(settlement, date) for date in dates]
    grid = TimeGrid.with_mandatory_and_steps(times, 60)
    process = _kluge_process()
    rates = flat_rate(0.1, dc, settlement)
    engine = FdSimpleExtOUJumpSwingEngine(process, rates, 25, 50, 25)
    vanilla_engine = FdExtOUJumpVanillaEngine(process, rates, 25, 50, 25)
    bermudan = VanillaOption(payoff, exercise)
    bermudan.set_pricing_engine(vanilla_engine)
    bermudan_price = bermudan.npv()
    europeans = _european_prices(dates, payoff, vanilla_engine)

    generator = _generator(process, grid)
    exercises = [(grid.closest_index(t), rates.discount(date)) for t, date in zip(times, dates, strict=True)]
    failures: list[str] = []
    for rights in range(1, len(dates) + 1):
        swing = VanillaSwingOption(forward, exercise, 0, rights)
        swing.set_pricing_engine(engine)
        price = swing.npv()
        upper = rights * bermudan_price
        lower = total(europeans[-rights:])
        if not (price - upper <= 2e-2 and lower - price <= 2e-2):
            failures.append(f"{rights} rights: {price}, upper {upper}, lower {lower}")

        # Perfect foresight permits taking the best discounted cash flows on each path.
        npv = GeneralStatistics()
        for _ in range(16_000):
            path = generator.next().value
            x, y = path[0], path[1]
            values = [payoff(math.exp(x[i] + y[i])) * discount for i, discount in exercises]
            values.sort(reverse=True)
            npv.add(total(values[:rights]))
        mc, error = npv.mean(), npv.error_estimate()
        if not price - mc <= 2.36 * error:
            failures.append(f"{rights} rights: {price}, MC upper bound {mc} +/- {error}")
    assert not failures, "\n".join(failures)


def test_kluge_ch_f_vanilla_pricing() -> None:
    settlement = Date.from_ymd(22, Month.November, 2019)
    ObservableSettings().evaluation_date = settlement
    dc = Actual365Fixed()
    maturity = settlement + Period(6, TimeUnit.Months)
    t = dc.year_fraction(settlement, maturity)
    strike = f0 = 30.0
    beta, eta, intensity, alpha, sig = 5.0, 5.0, 4.0, 4.0, 1.0
    ou = ExtendedOrnsteinUhlenbeckProcess(alpha, sig, 0.0, lambda _t: 0.0)
    process = ExtOUWithJumpsProcess(ou, 0.0, beta, intensity, eta)
    option = VanillaOption(PlainVanillaPayoff(OptionType.Call, strike), EuropeanExercise(maturity))
    ps = (
        math.log(f0)
        - sig * sig / (4 * alpha) * (1 - math.exp(-2 * alpha * t))
        - intensity / beta * math.log((eta - math.exp(-beta * t)) / (eta - 1.0))
    )

    def pde_price(x: float) -> float:
        engine = FdExtOUJumpVanillaEngine(
            process, flat_rate(0.0, dc), int(100 / x), int(200 / x), int(100 / x), [(t, ps)]
        )
        option.set_pricing_engine(engine)
        return option.npv()

    expected = RichardsonExtrapolation(pde_price, 4.0).with_unknown_order(2.0, 1.5)
    std = math.sqrt(
        (
            (2 - 2 * math.exp(-2 * beta * t)) * intensity / (beta * eta * eta)
            + (1 - math.exp(-2 * alpha * t)) * sig * sig / alpha
        )
        / 2.0
    )
    bs = black_formula(OptionType.Call, strike, f0, std)
    g1 = (2 - 2 * math.exp(-3 * beta * t)) * intensity / (beta * eta * eta * eta) / (std * std * std)
    term = (
        2 * alpha * math.exp(2 * alpha * t) * (-1 + math.exp(2 * beta * t)) * intensity
        + beta * math.exp(2 * beta * t) * (-1 + math.exp(2 * alpha * t)) * eta * eta * sig * sig
    )
    g2 = (
        3
        * (
            math.exp((alpha + beta) * t) * (term * term)
            + 16 * alpha * alpha * beta * math.exp((5 * alpha + 3 * beta) * t) * intensity * math.sinh(2 * beta * t)
        )
        / (4.0 * alpha * alpha * beta * beta * math.exp(5 * (alpha + beta) * t) * eta * eta * eta * eta)
        / (std * std * std * std)
        - 3.0
    )
    # Jurczenko, Maillet and Negrea, Multi-Moment Approximate Option Pricing Models (Part 1).
    d = (math.log(f0 / strike) + 0.5 * std * std) / std
    density = NormalDistribution()(d)
    q3 = 1 / Factorial.get(3) * f0 * std * (2 * std - d) * density
    q4 = 1 / Factorial.get(4) * f0 * std * (d * d - 3 * d * std - 1) * density
    q5 = 10 / Factorial.get(6) * f0 * std * (
        d * d * d * d - 5 * d * d * d * std - 6 * d * d + 15 * d * std + 3
    ) * density
    # Corrado and Su (1996), then Rubinstein (1998).
    ccs3 = bs + g1 * q3
    ccs4 = ccs3 + g2 * q4
    cr = ccs4 + g1 * g1 * q5

    def implied(price: float) -> float:
        return black_formula_implied_std_dev_li_rs(OptionType.Call, strike, f0, price, 1.0) / math.sqrt(t)

    reference = implied(expected)
    failures: list[str] = []
    for method, value, tolerance in (
        ("Second Order", bs, 0.01),
        ("Third Order", ccs3, 0.0075),
        ("Fourth Order", ccs4, 0.005),
        ("Rubinstein", cr, 0.004),
    ):
        calculated = implied(value)
        if not abs(calculated - reference) <= tolerance:
            failures.append(f"{method}: {calculated}, expected {reference} within {tolerance}")
    assert not failures, "\n".join(failures)
