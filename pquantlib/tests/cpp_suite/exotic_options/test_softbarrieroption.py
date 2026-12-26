"""Soft barrier options.

# C++ parity: test-suite/softbarrieroption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.barrieroption.soft_barrier_option import SoftBarrierOption
from pquantlib.instruments.barrier_option import BarrierType
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_soft_barrier_engine import AnalyticSoftBarrierEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.time.date import Date
from pquantlib.time.month import Month

from ..utilities import time_to_days
from ._tools import Checks, Market, set_evaluation_date


def test_soft_barrier_haug() -> None:
    # The data below is from "The complete guide to option pricing formulas 2nd Ed",E.G. Haug p.166
    # Note: In the book, b represents the cost of carry (r-q)
    values = [
        # barrierType,       optionType,   S,   X,  U,  L,    q,   r,   T,  v, result, tol
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 95, 0.05, 0.1, 0.5, 0.1, 3.8075, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 90, 0.05, 0.1, 0.5, 0.1, 4.0175, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 85, 0.05, 0.1, 0.5, 0.1, 4.0529, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 80, 0.05, 0.1, 0.5, 0.1, 4.0648, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 75, 0.05, 0.1, 0.5, 0.1, 4.0708, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 70, 0.05, 0.1, 0.5, 0.1, 4.0744, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 65, 0.05, 0.1, 0.5, 0.1, 4.0768, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 60, 0.05, 0.1, 0.5, 0.1, 4.0785, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 55, 0.05, 0.1, 0.5, 0.1, 4.0798, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 50, 0.05, 0.1, 0.5, 0.1, 4.0808, 1e-4),

        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 95, 0.05, 0.1, 0.5, 0.2, 4.5263, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 90, 0.05, 0.1, 0.5, 0.2, 5.5615, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 85, 0.05, 0.1, 0.5, 0.2, 6.0394, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 80, 0.05, 0.1, 0.5, 0.2, 6.2594, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 75, 0.05, 0.1, 0.5, 0.2, 6.3740, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 70, 0.05, 0.1, 0.5, 0.2, 6.4429, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 65, 0.05, 0.1, 0.5, 0.2, 6.4889, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 60, 0.05, 0.1, 0.5, 0.2, 6.5217, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 55, 0.05, 0.1, 0.5, 0.2, 6.5463, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 50, 0.05, 0.1, 0.5, 0.2, 6.5654, 1e-4),

        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 95, 0.05, 0.1, 0.5, 0.3, 4.7297, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 90, 0.05, 0.1, 0.5, 0.3, 6.2595, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 85, 0.05, 0.1, 0.5, 0.3, 7.2496, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 80, 0.05, 0.1, 0.5, 0.3, 7.8567, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 75, 0.05, 0.1, 0.5, 0.3, 8.2253, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 70, 0.05, 0.1, 0.5, 0.3, 8.4578, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 65, 0.05, 0.1, 0.5, 0.3, 8.6142, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 60, 0.05, 0.1, 0.5, 0.3, 8.7260, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 55, 0.05, 0.1, 0.5, 0.3, 8.8099, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 50, 0.05, 0.1, 0.5, 0.3, 8.8751, 1e-4),

        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 95, 0.05, 0.1, 1.0, 0.1, 5.4187, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 90, 0.05, 0.1, 1.0, 0.1, 6.0758, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 85, 0.05, 0.1, 1.0, 0.1, 6.2641, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 80, 0.05, 0.1, 1.0, 0.1, 6.3336, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 75, 0.05, 0.1, 1.0, 0.1, 6.3685, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 70, 0.05, 0.1, 1.0, 0.1, 6.3894, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 65, 0.05, 0.1, 1.0, 0.1, 6.4034, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 60, 0.05, 0.1, 1.0, 0.1, 6.4133, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 55, 0.05, 0.1, 1.0, 0.1, 6.4208, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 50, 0.05, 0.1, 1.0, 0.1, 6.4266, 1e-4),

        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 95, 0.05, 0.1, 1.0, 0.2, 5.3614, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 90, 0.05, 0.1, 1.0, 0.2, 6.9776, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 85, 0.05, 0.1, 1.0, 0.2, 7.9662, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 80, 0.05, 0.1, 1.0, 0.2, 8.5432, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 75, 0.05, 0.1, 1.0, 0.2, 8.8822, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 70, 0.05, 0.1, 1.0, 0.2, 9.0931, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 65, 0.05, 0.1, 1.0, 0.2, 9.2343, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 60, 0.05, 0.1, 1.0, 0.2, 9.3353, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 55, 0.05, 0.1, 1.0, 0.2, 9.4110, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 50, 0.05, 0.1, 1.0, 0.2, 9.4698, 1e-4),

        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 95, 0.05, 0.1, 1.0, 0.3, 5.2300, 1e-4),
        # { Barrier::DownOut, Option::Call, 100, 100, 95, 90, 0.05, 0.1, 1.0, 0.3, 7.2046, 1e-4 }, // this test case has an error of c0.0003 -> // not sure why, but most likely due to tight barriers and high volatility leading to small numerical differences
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 85, 0.05, 0.1, 1.0, 0.3, 8.7092, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 80, 0.05, 0.1, 1.0, 0.3, 9.8118, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 75, 0.05, 0.1, 1.0, 0.3, 10.5964, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 70, 0.05, 0.1, 1.0, 0.3, 11.1476, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 65, 0.05, 0.1, 1.0, 0.3, 11.5384, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 60, 0.05, 0.1, 1.0, 0.3, 11.8228, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 55, 0.05, 0.1, 1.0, 0.3, 12.0369, 1e-4),
        (BarrierType.DownOut, OptionType.Call, 100, 100, 95, 50, 0.05, 0.1, 1.0, 0.3, 12.2036, 1e-4),
    ]
    today = Date.from_ymd(8, Month.August, 2025)
    set_evaluation_date(today)
    market = Market(Actual360(), today)
    process = GeneralizedBlackScholesProcess(
        x0=market.spot,
        dividend_ts=market.dividend_curve,
        risk_free_ts=market.risk_free_curve,
        black_vol_ts=market.volatility,
    )
    checks = Checks()
    for barrier_type, option_type, s, strike, upper, lower, q, r, t, v, result, tol in values:
        market.set(s, q, r, v)
        exercise = EuropeanExercise(today + time_to_days(t))
        payoff = PlainVanillaPayoff(option_type, strike)
        option = SoftBarrierOption(barrier_type, lower, upper, payoff, exercise)
        option.set_pricing_engine(AnalyticSoftBarrierEngine(process))
        checks.close(option.npv(), result, tol, barrier_type.name, option_type.name, strike, upper, lower, t, v)
    checks.done()
