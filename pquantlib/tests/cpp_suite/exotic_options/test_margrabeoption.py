"""Options to exchange one asset for another.

# C++ parity: test-suite/margrabeoption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.instruments.margrabe_option import MargrabeOption
from pquantlib.pricingengines.exotic.analytic_american_margrabe_engine import AnalyticAmericanMargrabeEngine
from pquantlib.pricingengines.exotic.analytic_european_margrabe_engine import AnalyticEuropeanMargrabeEngine

from ..utilities import time_to_days
from ._tools import Checks, Market, analytic_greeks, date_slope, evaluation_date, slopes


def test_euro_exchange_two_assets() -> None:
    values = [
        # Simplification : we assume that the option always exchanges S2 for S1
        # s1,  s2,  Q1,  Q2,  q1,  q2,  r,  t,  v1,  v2,  rho,  result,
        # delta1,  delta2,  gamma1,  gamma2,  theta, rho, tol
        # data from "given article p.52"
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, -0.50, 2.125, 0.841, -0.818, 0.112, 0.135, -2.043, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, -0.50, 2.199, 0.813, -0.784, 0.109, 0.132, -2.723, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, -0.50, 2.283, 0.788, -0.753, 0.105, 0.126, -3.419, 0.0, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, 0.00, 2.045, 0.883, -0.870, 0.108, 0.131, -1.168, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, 0.00, 2.091, 0.857, -0.838, 0.112, 0.135, -1.698, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, 0.00, 2.152, 0.830, -0.805, 0.111, 0.134, -2.302, 0.0, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, 0.50, 1.974, 0.946, -0.942, 0.079, 0.096, -0.126, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, 0.50, 1.989, 0.929, -0.922, 0.092, 0.111, -0.398, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, 0.50, 2.019, 0.902, -0.891, 0.104, 0.125, -0.838, 0.0, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, -0.50, 2.762, 0.672, -0.602, 0.072, 0.087, -1.207, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, -0.50, 2.989, 0.661, -0.578, 0.064, 0.078, -1.457, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, -0.50, 3.228, 0.653, -0.557, 0.058, 0.070, -1.712, 0.0, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.00, 2.479, 0.695, -0.640, 0.085, 0.102, -0.874, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.00, 2.650, 0.680, -0.616, 0.077, 0.093, -1.078, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.00, 2.847, 0.668, -0.592, 0.069, 0.083, -1.302, 0.0, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.50, 2.138, 0.746, -0.713, 0.106, 0.128, -0.416, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.50, 2.231, 0.728, -0.689, 0.099, 0.120, -0.550, 0.0, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.50, 2.374, 0.707, -0.659, 0.090, 0.109, -0.741, 0.0, 1.0e-3),

        # Quantity tests from Excel calcuations
        (22.0, 10.0, 1, 2, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.50, 2.138, 0.746, -1.426, 0.106, 0.255, -0.987, 0.0, 1.0e-3),
        (11.0, 20.0, 2, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.50, 2.231, 1.455, -0.689, 0.198, 0.120, 0.410, 0.0, 1.0e-3),
        (11.0, 10.0, 2, 2, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.50, 2.374, 1.413, -1.317, 0.181, 0.219, -0.336, 0.0, 1.0e-3),
    ]
    dc = Actual360()
    today = evaluation_date()
    market1 = Market(dc, today)
    market2 = Market(dc, today)
    checks = Checks()
    for (
        s1, s2, quantity1, quantity2, q1, q2, r, t, v1, v2, rho,
        result, delta1, delta2, gamma1, gamma2, theta, rho_greek, tol,
    ) in values:  # fmt: skip
        market1.set(s1, q1, r, v1)
        market2.set(s2, q2, r, v2)
        option = MargrabeOption(quantity1, quantity2, EuropeanExercise(today + time_to_days(t)))
        option.set_pricing_engine(AnalyticEuropeanMargrabeEngine(market1.process, market2.process, rho))
        for name, calculated, expected in (
            ("value", option.npv(), result),
            ("delta1", option.delta1(), delta1),
            ("delta2", option.delta2(), delta2),
            ("gamma1", option.gamma1(), gamma1),
            ("gamma2", option.gamma2(), gamma2),
            ("theta", option.theta(), theta),
            ("rho", option.rho(), rho_greek),
        ):
            checks.close(calculated, expected, tol, name, s1, s2, quantity1, quantity2, t, v1, v2, rho)
    checks.done()


def test_greeks() -> None:
    underlyings = [(22.0, 20.0)]
    q_rates = [(0.06, 0.04), (0.16, 0.14), (0.04, 0.02)]
    r_rates = [0.1, 0.2, 0.08]
    residual_times = [0.1, 0.5]
    # C++ has three volatilities for the second asset and uses as many as it has for the first one.
    vols = [(0.20, 0.15)]

    dc = Actual360()
    today = evaluation_date()
    market1 = Market(dc)
    market2 = Market(dc)
    checks = Checks()

    def set_rate(r: float) -> None:
        market1.r.set_value(r)
        market2.r.set_value(r)

    for residual_time in residual_times:
        option = MargrabeOption(1, 1, EuropeanExercise(today + time_to_days(residual_time)))
        option.set_pricing_engine(AnalyticEuropeanMargrabeEngine(market1.process, market2.process, -0.5))
        for (u1, u2), (q1, q2), r, (v1, v2) in (
            (u, q, r, v) for u in underlyings for q in q_rates for r in r_rates for v in vols
        ):
            market1.set(u1, q1, r, v1)
            market2.set(u2, q2, r, v2)
            value = option.npv()
            calculated = analytic_greeks(option, ("delta1", "delta2", "gamma1", "gamma2", "theta", "rho"))
            if not value > u1 * 1.0e-5:
                continue
            expected: dict[str, float] = {}
            # The step of the second spot is also the one of the first.
            du = u1 * 1.0e-4
            expected["delta1"], expected["gamma1"] = slopes(
                option, ("npv", "delta1"), market1.spot.set_value, u1, du
            )
            expected["delta2"], expected["gamma2"] = slopes(
                option, ("npv", "delta2"), market2.spot.set_value, u2, du
            )
            expected["rho"] = slopes(option, ("npv",), set_rate, r, r * 1.0e-4)[0]
            expected["theta"] = date_slope(option, dc)
            context = (residual_time, u1, u2, q1, q2, r, v1, v2)
            checks.greeks(calculated, expected, *context, reference=u1, tolerance=1.0e-5)
    checks.done()


def test_american_exchange_two_assets() -> None:
    values = [
        # Simplification : we assume that the option always exchanges S2 for S1
        # s1, s2, Q1, Q2, q1, q2, r, t, v1, v2, rho, result, tol
        # data from Haug

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, -0.50, 2.1357, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, -0.50, 2.2074, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, -0.50, 2.2902, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, 0.00, 2.0592, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, 0.00, 2.1032, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, 0.00, 2.1618, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.15, 0.50, 2.0001, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.20, 0.50, 2.0110, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.10, 0.20, 0.25, 0.50, 2.0359, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, -0.50, 2.8051, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, -0.50, 3.0288, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, -0.50, 3.2664, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.00, 2.5282, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.00, 2.6945, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.00, 2.8893, 1.0e-3),

        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.15, 0.50, 2.2053, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.20, 0.50, 2.2906, 1.0e-3),
        (22.0, 20.0, 1, 1, 0.06, 0.04, 0.10, 0.50, 0.20, 0.25, 0.50, 2.4261, 1.0e-3),
    ]
    today = evaluation_date()
    dc = Actual360()
    market1 = Market(dc, today)
    market2 = Market(dc, today)
    checks = Checks()
    for s1, s2, quantity1, quantity2, q1, q2, r, t, v1, v2, rho, result, tol in values:
        market1.set(s1, q1, r, v1)
        market2.set(s2, q2, r, v2)
        option = MargrabeOption(quantity1, quantity2, AmericanExercise(today, today + time_to_days(t)))
        option.set_pricing_engine(AnalyticAmericanMargrabeEngine(market1.process, market2.process, rho))
        checks.close(option.npv(), result, tol, "value", s1, s2, t, v1, v2, rho)
    checks.done()
