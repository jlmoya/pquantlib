"""Double-barrier options against published values, vanna-volga values and Monte Carlo.

# C++ parity: test-suite/doublebarrieroption.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.barrieroption.binomial_double_barrier_engine import BinomialDoubleBarrierEngine
from pquantlib.experimental.barrieroption.discretized_double_barrier_option import (
    DiscretizedDermanKaniDoubleBarrierOption,
    DiscretizedDoubleBarrierOption,
)
from pquantlib.experimental.barrieroption.mc_double_barrier_engine import MakeMCDoubleBarrierEngine
from pquantlib.experimental.barrieroption.suo_wang_double_barrier_engine import SuoWangDoubleBarrierEngine
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.methods.lattices.binomial_tree import CoxRossRubinstein
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_double_barrier_engine import AnalyticDoubleBarrierEngine
from pquantlib.pricingengines.barrier.fd_heston_double_barrier_engine import FdHestonDoubleBarrierEngine
from pquantlib.pricingengines.barrier.vanna_volga_double_barrier_engine import VannaVolgaDoubleBarrierEngine
from pquantlib.pricingengines.black_formula import black_formula
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.delta_vol_quote import AtmType, DeltaType, DeltaVolQuote
from pquantlib.time.date import Date
from pquantlib.time.month import Month

from ..utilities import time_to_days
from ._tools import Checks, Market, evaluation_date, set_evaluation_date


def _flat_heston(market: Market) -> HestonModel:
    variance = market.vol.value() * market.vol.value()
    return HestonModel(
        HestonProcess(
            risk_free_rate=market.risk_free_curve,
            dividend_yield=market.dividend_curve,
            s0=market.spot,
            v0=variance,
            kappa=1.0,
            theta=variance,
            sigma=0.001,
            rho=0.0,
        )
    )


def test_european_haug_values() -> None:
    values = [
        # The data below are from
        # "The complete guide to option pricing formulas 2nd Ed", E.G. Haug, McGraw-Hill, p.156 and following.
        # Note: The book uses b instead of q (q=r-b)
        # BarrierType, barr.lo,  barr.hi,         type, exercise,strk,     s,   q,   r,    t,    v,  result,
        # tol
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         4.3515, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         6.1644, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         7.0373, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         6.9853, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         7.9336, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         6.5088, 1.0e-4),

        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         4.3505, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         5.8500, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         5.7726, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         6.8082, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         6.3383, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         4.3841, 1.0e-4),

        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         4.3139, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         4.8293, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         3.7765, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         5.9697, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         4.0004, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         2.2563, 1.0e-4),

        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         3.7516, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         2.6387, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         1.4903, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         3.5805, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         1.5098, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         0.5635, 1.0e-4),

        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         1.2055, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         0.3098, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         0.0477, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         0.5537, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         0.0441, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         0.0011, 1.0e-4),

        # BarrierType, barr.lo,  barr.hi,         type, exercise,strk,     s,   q,   r,    t,    v,  result,
        # tol
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         1.8825, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         3.7855, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         5.7191, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         2.1374, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         4.7033, 1.0e-4),
        (DoubleBarrierType.KnockOut, 50.0, 150.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         7.1683, 1.0e-4),

        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         1.8825, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         3.7845, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         5.6060, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         2.1374, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         4.6236, 1.0e-4),
        (DoubleBarrierType.KnockOut, 60.0, 140.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         6.1062, 1.0e-4),

        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         1.8825, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         3.7014, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         4.6472, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         2.1325, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         3.8944, 1.0e-4),
        (DoubleBarrierType.KnockOut, 70.0, 130.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         3.5868, 1.0e-4),

        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         1.8600, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         2.6866, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         2.0719, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         1.8883, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         1.7851, 1.0e-4),
        (DoubleBarrierType.KnockOut, 80.0, 120.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         0.8244, 1.0e-4),

        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         0.9473, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         0.3449, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         0.0578, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         0.4555, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         0.0491, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, OptionType.Put, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         0.0013, 1.0e-4),

        # BarrierType, barr.lo,  barr.hi,         type,  strk,     s,   q,   r,    t,    v,  result, tol
        (DoubleBarrierType.KnockIn, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         0.0000, 1.0e-4),
        (DoubleBarrierType.KnockIn, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         0.0900, 1.0e-4),
        (DoubleBarrierType.KnockIn, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         1.1537, 1.0e-4),
        (DoubleBarrierType.KnockIn, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         0.0292, 1.0e-4),
        (DoubleBarrierType.KnockIn, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         1.6487, 1.0e-4),
        (DoubleBarrierType.KnockIn, 50.0, 150.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         5.7321, 1.0e-4),

        (DoubleBarrierType.KnockIn, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         0.0010, 1.0e-4),
        (DoubleBarrierType.KnockIn, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         0.4045, 1.0e-4),
        (DoubleBarrierType.KnockIn, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         2.4184, 1.0e-4),
        (DoubleBarrierType.KnockIn, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         0.2062, 1.0e-4),
        (DoubleBarrierType.KnockIn, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         3.2439, 1.0e-4),
        (DoubleBarrierType.KnockIn, 60.0, 140.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         7.8569, 1.0e-4),

        (DoubleBarrierType.KnockIn, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         0.0376, 1.0e-4),
        (DoubleBarrierType.KnockIn, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         1.4252, 1.0e-4),
        (DoubleBarrierType.KnockIn, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         4.4145, 1.0e-4),
        (DoubleBarrierType.KnockIn, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         1.0447, 1.0e-4),
        (DoubleBarrierType.KnockIn, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         5.5818, 1.0e-4),
        (DoubleBarrierType.KnockIn, 70.0, 130.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         9.9846, 1.0e-4),

        (DoubleBarrierType.KnockIn, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         0.5999, 1.0e-4),
        (DoubleBarrierType.KnockIn, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         3.6158, 1.0e-4),
        (DoubleBarrierType.KnockIn, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         6.7007, 1.0e-4),
        (DoubleBarrierType.KnockIn, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         3.4340, 1.0e-4),
        (DoubleBarrierType.KnockIn, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         8.0724, 1.0e-4),
        (DoubleBarrierType.KnockIn, 80.0, 120.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         11.6774, 1.0e-4),

        (DoubleBarrierType.KnockIn, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.15,
         3.1460, 1.0e-4),
        (DoubleBarrierType.KnockIn, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.25,
         5.9447, 1.0e-4),
        (DoubleBarrierType.KnockIn, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.25, 0.35,
         8.1432, 1.0e-4),
        (DoubleBarrierType.KnockIn, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.15,
         6.4608, 1.0e-4),
        (DoubleBarrierType.KnockIn, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.25,
         9.5382, 1.0e-4),
        (DoubleBarrierType.KnockIn, 90.0, 110.0, OptionType.Call, 100, 100.0, 0.0, 0.1, 0.50, 0.35,
         12.2398, 1.0e-4),
    ]
    today = evaluation_date()
    market = Market(Actual360(), today)
    checks = Checks()
    for barrier_type, barrier_lo, barrier_hi, option_type, strike, s, q, r, t, v, result, tol in values:
        market.set(s, q, r, v)
        process = market.process
        option = DoubleBarrierOption(
            barrier_type,
            barrier_lo,
            barrier_hi,
            0,  # no rebate
            PlainVanillaPayoff(option_type, strike),
            EuropeanExercise(today + time_to_days(t)),
        )
        engines: dict[str, tuple[PricingEngine, float]] = {
            "Ikeda/Kunitomo": (AnalyticDoubleBarrierEngine(process), tol),
            "Wulin/Yong": (SuoWangDoubleBarrierEngine(process), tol),
            "binomial": (
                BinomialDoubleBarrierEngine(
                    process, 300, tree=CoxRossRubinstein, discretization=DiscretizedDoubleBarrierOption
                ),
                0.28,
            ),
            # error one order of magnitude lower than plain binomial
            "binomial (Derman)": (
                BinomialDoubleBarrierEngine(
                    process, 300, tree=CoxRossRubinstein, discretization=DiscretizedDermanKaniDoubleBarrierOption
                ),
                0.033,
            ),
        }
        if barrier_type == DoubleBarrierType.KnockOut:
            engines["Heston"] = (FdHestonDoubleBarrierEngine(_flat_heston(market), 251, 76, 3), 0.025)
        for name, (engine, limit) in engines.items():
            option.set_pricing_engine(engine)
            context = (barrier_type.name, barrier_lo, barrier_hi, option_type.name, strike, t, v)
            checks.close(option.npv(), result, limit, name, *context)
    checks.done()


def test_vanna_volga_double_barrier_values() -> None:
    values = [

        # BarrierType, barr.1, barr.2, rebate,         type,    strike,          s,         q,         r,
        # t, vol25Put,    volAtm,vol25Call,      vol,    result,   tol

        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Call, 1.13321, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.11638, 0.14413, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Call, 1.22687, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.10088, 0.07456, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Call, 1.31179, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.08925, 0.02710, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Call, 1.38843, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.08463, 0.00569, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Call, 1.46047, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.08412, 0.00013, 1.0e-4),

        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Put, 1.13321, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.11638, 0.00017, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Put, 1.22687, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.10088, 0.00353, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Put, 1.31179, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.08925, 0.02221, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Put, 1.38843, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.08463, 0.06049, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.1, 1.5, 0.0, OptionType.Put, 1.46047, 1.30265, 0.0003541,
         0.0033871, 1.0, 0.10087, 0.08925, 0.08463, 0.08412, 0.11103, 1.0e-4),

        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Call, 1.06145, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.12511, 0.19981, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Call, 1.19545, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.10890, 0.10389, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Call, 1.32238, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.09444, 0.03555, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Call, 1.44298, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.09197, 0.00634, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Call, 1.56345, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.09261, 0.00000, 1.0e-4),

        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Put, 1.06145, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.12511, 0.00000, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Put, 1.19545, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.10890, 0.00436, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Put, 1.32238, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.09444, 0.03173, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Put, 1.44298, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.09197, 0.09346, 1.0e-4),
        (DoubleBarrierType.KnockOut, 1.0, 1.6, 0.0, OptionType.Put, 1.56345, 1.30265, 0.0009418,
         0.0039788, 2.0, 0.10891, 0.09525, 0.09197, 0.09261, 0.17704, 1.0e-4),
    ]
    today = Date.from_ymd(5, Month.March, 2013)
    set_evaluation_date(today)
    market = Market(Actual360(), today)
    vol_25_put, vol_atm, vol_25_call = SimpleQuote(0.0), SimpleQuote(0.0), SimpleQuote(0.0)
    r_curve, q_curve = market.risk_free_curve, market.dividend_curve
    checks = Checks()
    for (
        _, barrier_1, barrier_2, rebate, option_type, strike, s, q, r, t, put_vol, atm_vol, call_vol, v, result, tol,
    ) in values:  # fmt: skip
        market.set(s, q, r, v)
        vol_25_put.set_value(put_vol)
        vol_atm.set_value(atm_vol)
        vol_25_call.set_value(call_vol)
        # always delta neutral atm
        quotes = (
            DeltaVolQuote.atm(vol_atm, DeltaType.Fwd, t, AtmType.AtmDeltaNeutral),
            DeltaVolQuote(-0.25, vol_25_put, t, DeltaType.Fwd),
            DeltaVolQuote(0.25, vol_25_call, t, DeltaType.Fwd),
        )
        vanilla = black_formula(
            option_type,
            strike,
            market.spot.value() * q_curve.discount(t) / r_curve.discount(t),
            v * math.sqrt(t),
            r_curve.discount(t),
        )
        # The result for KO is given in the table, for KI it is vanilla - KO
        for barrier_type, expected in (
            (DoubleBarrierType.KnockIn, vanilla - result),
            (DoubleBarrierType.KnockOut, result),
        ):
            option = DoubleBarrierOption(
                barrier_type,
                barrier_1,
                barrier_2,
                rebate,
                PlainVanillaPayoff(option_type, strike),
                EuropeanExercise(today + time_to_days(t, 365)),
            )
            for engine_type, limit in (
                (SuoWangDoubleBarrierEngine, tol),
                (AnalyticDoubleBarrierEngine, 5.0e-3),  # different engines have somewhat different results
            ):
                option.set_pricing_engine(
                    VannaVolgaDoubleBarrierEngine(
                        *quotes,
                        market.spot,
                        r_curve,
                        q_curve,
                        adapt_van_delta=True,
                        bs_price_with_smile=vanilla,
                        engine_factory=engine_type,
                    )
                )
                context = (engine_type.__name__, barrier_type.name, option_type.name, strike, s, t)
                checks.close(option.npv(), expected, limit, *context)
    checks.done()


def test_monte_carlo_double_barrier_with_analytical() -> None:
    tolerance = 0.01
    settlement = Date.from_ymd(17, Month.May, 1998)
    set_evaluation_date(Date.from_ymd(15, Month.May, 1998))
    underlying = 36
    strike = 40
    process = Market(Actual365Fixed(), settlement, spot=underlying, q=0.00, r=0.06, vol=0.20).process
    payoff = PlainVanillaPayoff(OptionType.Put, strike)
    exercise = EuropeanExercise(Date.from_ymd(17, Month.May, 1999))
    analytic_engine = AnalyticDoubleBarrierEngine(process)

    def prices(barrier_type: DoubleBarrierType, mc_tolerance: float, seed: int) -> tuple[float, float]:
        option = DoubleBarrierOption(barrier_type, underlying * 0.9, underlying * 1.1, 0, payoff, exercise)
        option.set_pricing_engine(analytic_engine)
        analytical = option.npv()
        option.set_pricing_engine(
            MakeMCDoubleBarrierEngine(process, PseudoRandom)
            .with_steps(5000)
            .with_antithetic_variate()
            .with_absolute_tolerance(mc_tolerance)
            .with_seed(seed)
            .build()
        )
        return analytical, option.npv()

    analytical, monte_carlo = prices(DoubleBarrierType.KnockIn, 0.5, 1)
    assert abs(analytical - monte_carlo) / analytical <= tolerance

    analytical, monte_carlo = prices(DoubleBarrierType.KnockOut, tolerance, 10)
    assert abs(analytical - monte_carlo) <= tolerance
