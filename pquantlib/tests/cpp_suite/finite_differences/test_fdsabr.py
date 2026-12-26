"""Finite differences in the SABR model against a simulation, limits, approximations and numbers of papers.

# C++ parity: test-suite/fdsabr.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math import elementwise
from pquantlib.math.array import Array
from pquantlib.math.closeness import close_enough
from pquantlib.math.interpolations.sabr_formula import sabr_volatility
from pquantlib.math.randomnumbers.sobol_brownian_bridge_rsg import Ordering, SobolBrownianBridgeRsg
from pquantlib.math.richardson_extrapolation import RichardsonExtrapolation
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_cev_engine import AnalyticCEVEngine
from pquantlib.pricingengines.vanilla.fd_sabr_vanilla_engine import FdSabrVanillaEngine
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..exotic_options._tools import Checks, set_evaluation_date
from ..utilities import flat_rate, flat_vol
from ._tools import bs_process, date

# B. Chen, C.W. Oosterlee, H. Weide: "Efficient unbiased simulation scheme for the SABR stochastic volatility
# model". By maturity and strike: the values for steps of 1/16 and of 1/32 of a year.
_OOSTERLEE: Final = (
    ((0.0610, 0.0604), (0.0468, 0.0463), (0.0347, 0.0343)),
    ((0.0632, 0.0625), (0.0512, 0.0506), (0.0406, 0.0400)),
    ((0.0635, 0.0630), (0.0523, 0.0520), (0.0422, 0.0421)),
)


def _simulated_value(
    f0: float,
    maturity: float,
    payoff: PlainVanillaPayoff,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
) -> Callable[[float], float]:
    """The value of a payoff without discount, by Euler steps of the given length."""

    def value(dt: float) -> float:
        sims = 64 * 1024
        time_steps = int(maturity * (1.0 / dt) + 1e-8)
        sqrt_dt, w = math.sqrt(dt), math.sqrt(1.0 - rho * rho)
        rsg = SobolBrownianBridgeRsg(2, time_steps, Ordering.DIAGONAL, 12345)
        n: Array = np.empty((sims, 2 * time_steps), dtype=np.float64)
        for i in range(sims):
            n[i] = rsg.next_sequence()

        # all paths at once; one that is not above zero stays where it is
        f: Array = np.full(sims, float(f0), dtype=np.float64)
        a: Array = np.full(sims, math.log(alpha), dtype=np.float64)
        for j in range(time_steps):
            alive = np.flatnonzero(f > 0.0)
            r1: Array = n[alive, j]
            r2: Array = rho * r1 + n[alive, j + time_steps] * w
            f[alive] += elementwise.exp(a[alive]) * elementwise.power(f[alive], beta) * r1 * sqrt_dt
            a[alive] += -0.5 * nu * nu * dt + nu * r2 * sqrt_dt
        stats = GeneralStatistics()
        for forward in f.tolist():
            stats.add(payoff(max(0.0, forward)))
        return stats.mean()

    return value


def test_fdm_sabr_op() -> None:
    today = date(22, Month.February, 2018)
    set_evaluation_date(today)
    dc = Actual365Fixed()
    maturity_date = today + Period(2, TimeUnit.Years)
    maturity_time = dc.year_fraction(today, maturity_date)
    strike = 1.5
    exercise = EuropeanExercise(maturity_date)
    put_payoff = PlainVanillaPayoff(OptionType.Put, strike)
    option_put = VanillaOption(put_payoff, exercise)
    option_call = VanillaOption(PlainVanillaPayoff(OptionType.Call, strike), exercise)
    r_ts = flat_rate(0.0, dc, today)
    f0, alpha, nu, rho = 1.0, 0.35, 1.0, 0.25
    process = bs_process(f0, r_ts, r_ts, flat_vol(0.2, dc))
    checks = Checks()
    for beta in (0.25, 0.6):
        engine = FdSabrVanillaEngine(f0, alpha, beta, nu, rho, r_ts, 100, 400, 100)
        option_put.set_pricing_engine(engine)
        option_call.set_pricing_engine(engine)
        put = option_put.npv()
        checks.close(option_call.npv() - put, f0 - strike, 1e-4, "parity of call and put, beta", beta)

        simulated = _simulated_value(f0, maturity_time, put_payoff, alpha, beta, nu, rho)
        mc_npv = RichardsonExtrapolation(simulated, 1 / 4.0).with_unknown_order(4.0, 2.0)
        checks.close(
            option_put.implied_volatility(put, process, 1e-6),
            option_put.implied_volatility(mc_npv, process, 1e-6),
            5e-3,
            "simulation, beta",
            beta,
        )
    checks.done()


def test_fdm_sabr_cev_pricing() -> None:
    """Almost without volatility of the volatility, the model is that of a constant elasticity of variance."""
    today = date(3, Month.January, 2019)
    set_evaluation_date(today)
    exercise = EuropeanExercise(today + Period(12, TimeUnit.Months))
    r_ts = flat_rate(0.05, Actual365Fixed(), today)
    f0, alpha, nu, rho = 1.2, 0.35, 1e-3, 0.25
    checks = Checks()
    for option_type in (OptionType.Put, OptionType.Call):
        for strike in (0.9, 1.5):
            option = VanillaOption(PlainVanillaPayoff(option_type, strike), exercise)
            for beta in (0.1, 0.9):
                option.set_pricing_engine(FdSabrVanillaEngine(f0, alpha, beta, nu, rho, r_ts, 100, 400, 3))
                calculated = option.npv()
                option.set_pricing_engine(AnalyticCEVEngine(f0, alpha, beta, r_ts))
                checks.close(calculated, option.npv(), 5e-5, option_type, strike, beta)
    checks.done()


def test_fdm_sabr_vs_vol_approximation() -> None:
    today = date(8, Month.January, 2019)
    set_evaluation_date(today)
    dc = Actual365Fixed()
    maturity_date = today + Period(6, TimeUnit.Months)
    maturity_time = dc.year_fraction(today, maturity_date)
    r_ts = flat_rate(0.05, dc, today)
    f0, alpha, beta, nu, rho = 100.0, 0.35, 0.85, 0.75, 0.85
    process = bs_process(f0, r_ts, r_ts, flat_vol(0.2, dc))
    checks = Checks()
    for option_type in (OptionType.Put, OptionType.Call):
        for strike in (90.0, 100.0, 110.0):
            option = VanillaOption(PlainVanillaPayoff(option_type, strike), EuropeanExercise(maturity_date))
            option.set_pricing_engine(FdSabrVanillaEngine(f0, alpha, beta, nu, rho, r_ts, 25, 100, 50))
            fdm_vol = option.implied_volatility(option.npv(), process)
            hagen_vol = sabr_volatility(strike, f0, maturity_time, alpha, beta, nu, rho)
            checks.close(fdm_vol, hagen_vol, 2.5e-3, option_type, strike)
    checks.done()


def test_oosterlee_test_case_iv() -> None:
    today = date(8, Month.January, 2019)
    set_evaluation_date(today)
    dc = Actual365Fixed()
    r_ts = flat_rate(0.0, dc, today)
    f0, alpha, nu, beta, rho = 0.07, 0.4, 0.8, 0.4, -0.6
    checks = Checks()
    for years, by_strike in zip((2, 5, 10), _OOSTERLEE, strict=True):
        maturity_date = today + Period(years, TimeUnit.Years)
        time_steps = int(5 * dc.year_fraction(today, maturity_date))
        engine = FdSabrVanillaEngine(f0, alpha, beta, nu, rho, r_ts, time_steps, 200, 21)
        exercise = EuropeanExercise(maturity_date)
        for strike, (coarse, fine) in zip((0.4 * f0, f0, 1.6 * f0), by_strike, strict=True):
            option = VanillaOption(PlainVanillaPayoff(OptionType.Call, strike), exercise)
            option.set_pricing_engine(engine)

            def reference(t: float, coarse: float = coarse, fine: float = fine) -> float:
                if close_enough(t, 1 / 16.0):
                    return coarse
                assert close_enough(t, 1 / 32.0)
                return fine

            expected = RichardsonExtrapolation(reference, 1 / 16.0, 1)(2.0)
            checks.close(option.npv(), expected, 0.00035, strike, maturity_date)
    checks.done()


def test_bench_op_sabr_case() -> None:
    """The SABR problems of a benchmark.

    L. von Sydow et al. (2018): "BENCHOP-SLV: the BENCHmarking project in Option Pricing - Stochastic and Local
    Volatility problems".
    """
    today = date(8, Month.January, 2019)
    set_evaluation_date(today)
    dc = Actual365Fixed()
    r_ts = flat_rate(0.0, dc, today)
    grid_x, grid_y, grid_t, factor = 400, 25, 10, 2
    checks = Checks()
    for years, f0, alpha, nu, beta, rho, expected in (
        (2, 0.5, 0.5, 0.4, 0.5, 0.0, (0.221383196830866, 0.193836689413803, 0.166240814653231)),
        (10, 0.07, 0.4, 0.8, 0.5, -0.6, (0.052450313614407, 0.046585753491306, 0.039291470612989)),
    ):
        maturity = today + Period(years * 365, TimeUnit.Days)
        t = dc.year_fraction(today, maturity)
        strikes = (f0 * math.exp(-0.1 * math.sqrt(t)), f0, f0 * math.exp(0.1 * math.sqrt(t)))
        for strike, value in zip(strikes, expected, strict=True):
            option = VanillaOption(PlainVanillaPayoff(OptionType.Call, strike), EuropeanExercise(maturity))
            option.set_pricing_engine(
                FdSabrVanillaEngine(
                    f0,
                    alpha,
                    beta,
                    nu,
                    rho,
                    r_ts,
                    grid_t * factor,
                    grid_x * factor,
                    int(grid_y * math.sqrt(factor)),
                )
            )
            checks.close(option.npv(), value, 2e-4, strike, maturity)
    checks.done()
