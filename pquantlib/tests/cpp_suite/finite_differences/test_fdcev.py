"""The process with a constant elasticity of variance: its density, simulation and finite differences.

# C++ parity: test-suite/fdcev.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from itertools import chain

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.methods.finitedifferences.utilities.cev_rnd_calculator import CEVRNDCalculator
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_cev_engine import AnalyticCEVEngine
from pquantlib.pricingengines.vanilla.fd_cev_vanilla_engine import FdCEVVanillaEngine
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..exotic_options._tools import Checks, set_evaluation_date
from ..utilities import flat_rate
from ._tools import date


def _simulated_changes(f0: float, alpha: float, beta: float, t: float) -> GeneralStatistics:
    """The value of the process at ``t`` less its value today; a path ends when it reaches zero."""
    sims, steps = 5000, 2000
    dt = t / steps
    sqrt_dt = math.sqrt(dt)
    rng = MersenneTwisterUniformRng(42)
    normals = InverseCumulativeNormal.standard_values
    variates = chain.from_iterable(normals(rng.next_reals(100 * steps)).tolist() for _ in range(sims // 100))
    stat = GeneralStatistics()
    for _ in range(sims):
        f = f0
        for _ in range(steps):
            f += alpha * math.pow(f, beta) * next(variates) * sqrt_dt
            if f <= 0.0:
                f = 0.0
                break
        stat.add(f - f0)
    return stat


def test_local_martingale() -> None:
    t, f0, alpha, eps = 1.0, 2.1, 1.75, 1e-10
    tol = 100 * eps
    checks = Checks()
    for beta in (-2.4, 0.23, 0.9, 1.1, 1.5):
        calculator = CEVRNDCalculator(f0, alpha, beta)
        upper_bound = 10 * calculator.invcdf(1 - eps, t)

        def integrand(f: float, pdf: CEVRNDCalculator = calculator) -> float:
            return f * pdf.pdf(f, t)

        expectation = GaussLobattoIntegral(10000, eps)(integrand, QL_EPSILON, upper_bound)
        diff = expectation - f0
        if beta < 1.0:
            checks.close(expectation, f0, tol, "a martingale, beta", beta)
        else:
            checks.that(diff <= -tol, "only a local martingale, beta", beta, "expectation", expectation)
        if beta > 1.2:
            stat = _simulated_changes(f0, alpha, beta, t)
            checks.close(stat.mean(), diff, 2.35 * stat.error_estimate(), "simulation, beta", beta)
    checks.done()


def test_fdm_cev_op() -> None:
    today = date(22, Month.February, 2018)
    set_evaluation_date(today)
    exercise = EuropeanExercise(today + Period(12, TimeUnit.Months))
    f0, alpha, tol, eps = 2.1, 0.75, 0.01, 1e-3
    checks = Checks()
    for option_type in (OptionType.Call, OptionType.Put):
        r_ts = flat_rate(0.15, Actual365Fixed(), today)
        for beta in (-2.0, -0.5, 0.45, 0.6, 0.9, 1.45):
            option = VanillaOption(PlainVanillaPayoff(option_type, 2.3), exercise)
            analytic: list[float] = []
            for forward in (f0, f0 * (1 + eps), f0 * (1 - eps)):
                option.set_pricing_engine(AnalyticCEVEngine(forward, alpha, beta, r_ts))
                analytic.append(option.npv())
            npv, up, down = analytic
            option.set_pricing_engine(FdCEVVanillaEngine(f0, alpha, beta, r_ts, 100, 1000, 1, 1.0, 1e-6))
            checks.close(option.npv(), npv, tol, "value", option_type, beta)
            checks.close(option.delta(), (up - down) / (2 * eps * f0), tol, "delta", option_type, beta)
    checks.done()
