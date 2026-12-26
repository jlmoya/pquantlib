"""Double-barrier binary options.

# C++ parity: test-suite/doublebinaryoption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.experimental.barrieroption.binomial_double_barrier_engine import BinomialDoubleBarrierEngine
from pquantlib.experimental.barrieroption.discretized_double_barrier_option import (
    DiscretizedDoubleBarrierOption,
)
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.lattices.binomial_tree import CoxRossRubinstein
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import CashOrNothingPayoff, OptionType
from pquantlib.pricingengines.barrier.analytic_double_barrier_binary_engine import (
    AnalyticDoubleBarrierBinaryEngine,
)
from pquantlib.pricingengines.barrier.fd_heston_double_barrier_engine import FdHestonDoubleBarrierEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..utilities import time_to_days
from ._tools import Checks, Market, evaluation_date, set_evaluation_date


def test_haug_values() -> None:
    values = [
        # The data below are from "Option pricing formulas 2nd Ed.", E.G. Haug, McGraw-Hill 2007 pag. 181
        # Note: book uses cost of carry b, instead of dividend rate q
        # barrierType,          bar_lo, bar_hi,  cash,   spot,    q,    r,    t,  vol,   value, tol
        (DoubleBarrierType.KnockOut, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 9.8716, 1e-4),
        (DoubleBarrierType.KnockOut, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 8.9307, 1e-4),
        (DoubleBarrierType.KnockOut, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 6.3272, 1e-4),
        (DoubleBarrierType.KnockOut, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 1.9094, 1e-4),

        (DoubleBarrierType.KnockOut, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 9.7961, 1e-4),
        (DoubleBarrierType.KnockOut, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 7.2300, 1e-4),
        (DoubleBarrierType.KnockOut, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 3.7100, 1e-4),
        (DoubleBarrierType.KnockOut, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 0.4271, 1e-4),

        (DoubleBarrierType.KnockOut, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 8.9054, 1e-4),
        (DoubleBarrierType.KnockOut, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 3.6752, 1e-4),
        (DoubleBarrierType.KnockOut, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 0.7960, 1e-4),
        (DoubleBarrierType.KnockOut, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 0.0059, 1e-4),

        (DoubleBarrierType.KnockOut, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 3.6323, 1e-4),
        (DoubleBarrierType.KnockOut, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.0911, 1e-4),
        (DoubleBarrierType.KnockOut, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 0.0002, 1e-4),
        (DoubleBarrierType.KnockOut, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 0.0000, 1e-4),

        (DoubleBarrierType.KIKO, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0000, 1e-4),
        (DoubleBarrierType.KIKO, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.2402, 1e-4),
        (DoubleBarrierType.KIKO, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 1.4076, 1e-4),
        (DoubleBarrierType.KIKO, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 3.8160, 1e-4),

        (DoubleBarrierType.KIKO, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0075, 1e-4),
        (DoubleBarrierType.KIKO, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.9910, 1e-4),
        (DoubleBarrierType.KIKO, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 2.8098, 1e-4),
        (DoubleBarrierType.KIKO, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.6612, 1e-4),

        (DoubleBarrierType.KIKO, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.2656, 1e-4),
        (DoubleBarrierType.KIKO, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 2.7954, 1e-4),
        (DoubleBarrierType.KIKO, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 4.4024, 1e-4),
        (DoubleBarrierType.KIKO, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.9266, 1e-4),

        (DoubleBarrierType.KIKO, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 2.6285, 1e-4),
        (DoubleBarrierType.KIKO, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 4.7523, 1e-4),
        (DoubleBarrierType.KIKO, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 4.9096, 1e-4),
        (DoubleBarrierType.KIKO, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.9675, 1e-4),

        # following values calculated with haug's VBA code
        (DoubleBarrierType.KnockIn, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0042, 1e-4),
        (DoubleBarrierType.KnockIn, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.9450, 1e-4),
        (DoubleBarrierType.KnockIn, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 3.5486, 1e-4),
        (DoubleBarrierType.KnockIn, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 7.9663, 1e-4),

        (DoubleBarrierType.KnockIn, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0797, 1e-4),
        (DoubleBarrierType.KnockIn, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 2.6458, 1e-4),
        (DoubleBarrierType.KnockIn, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 6.1658, 1e-4),
        (DoubleBarrierType.KnockIn, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 9.4486, 1e-4),

        (DoubleBarrierType.KnockIn, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.9704, 1e-4),
        (DoubleBarrierType.KnockIn, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 6.2006, 1e-4),
        (DoubleBarrierType.KnockIn, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 9.0798, 1e-4),
        (DoubleBarrierType.KnockIn, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 9.8699, 1e-4),

        (DoubleBarrierType.KnockIn, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 6.2434, 1e-4),
        (DoubleBarrierType.KnockIn, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 9.7847, 1e-4),
        (DoubleBarrierType.KnockIn, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 9.8756, 1e-4),
        (DoubleBarrierType.KnockIn, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 9.8758, 1e-4),

        (DoubleBarrierType.KOKI, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0041, 1e-4),
        (DoubleBarrierType.KOKI, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 0.7080, 1e-4),
        (DoubleBarrierType.KOKI, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 2.1581, 1e-4),
        (DoubleBarrierType.KOKI, 80.00, 120.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.2061, 1e-4),

        (DoubleBarrierType.KOKI, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.0723, 1e-4),
        (DoubleBarrierType.KOKI, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 1.6663, 1e-4),
        (DoubleBarrierType.KOKI, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 3.3930, 1e-4),
        (DoubleBarrierType.KOKI, 85.00, 115.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 4.8679, 1e-4),

        (DoubleBarrierType.KOKI, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 0.7080, 1e-4),
        (DoubleBarrierType.KOKI, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 3.4424, 1e-4),
        (DoubleBarrierType.KOKI, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 4.7496, 1e-4),
        (DoubleBarrierType.KOKI, 90.00, 110.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 5.0475, 1e-4),

        (DoubleBarrierType.KOKI, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.10, 3.6524, 1e-4),
        (DoubleBarrierType.KOKI, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.20, 5.1256, 1e-4),
        (DoubleBarrierType.KOKI, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.30, 5.0763, 1e-4),
        (DoubleBarrierType.KOKI, 95.00, 105.00, 10.00, 100.00, 0.02, 0.05, 0.25, 0.50, 5.0275, 1e-4),

        # degenerate cases
        (DoubleBarrierType.KnockOut, 95.00, 105.00, 10.00, 80.00, 0.02, 0.05, 0.25, 0.10, 0.0000, 1e-4),
        (DoubleBarrierType.KnockOut, 95.00, 105.00, 10.00, 110.00, 0.02, 0.05, 0.25, 0.10, 0.0000, 1e-4),
        (DoubleBarrierType.KnockIn, 95.00, 105.00, 10.00, 80.00, 0.02, 0.05, 0.25, 0.10, 10.0000, 1e-4),
        (DoubleBarrierType.KnockIn, 95.00, 105.00, 10.00, 110.00, 0.02, 0.05, 0.25, 0.10, 10.0000, 1e-4),
        (DoubleBarrierType.KIKO, 95.00, 105.00, 10.00, 80.00, 0.02, 0.05, 0.25, 0.10, 10.0000, 1e-4),
        (DoubleBarrierType.KIKO, 95.00, 105.00, 10.00, 110.00, 0.02, 0.05, 0.25, 0.10, 0.0000, 1e-4),
        (DoubleBarrierType.KOKI, 95.00, 105.00, 10.00, 80.00, 0.02, 0.05, 0.25, 0.10, 0.0000, 1e-4),
        (DoubleBarrierType.KOKI, 95.00, 105.00, 10.00, 110.00, 0.02, 0.05, 0.25, 0.10, 10.0000, 1e-4),
    ]
    today = evaluation_date()
    market = Market(Actual360(), today)
    checks = Checks()
    for barrier_type, barrier_lo, barrier_hi, cash, s, q, r, t, v, result, tol in values:
        market.set(s, q, r, v)
        ex_date = today + time_to_days(t)
        exercise = (
            AmericanExercise(today, ex_date)
            if barrier_type in (DoubleBarrierType.KIKO, DoubleBarrierType.KOKI)
            else EuropeanExercise(ex_date)
        )
        option = DoubleBarrierOption(
            barrier_type, barrier_lo, barrier_hi, 0, CashOrNothingPayoff(OptionType.Call, 0, cash), exercise
        )
        context = (barrier_type.name, barrier_lo, barrier_hi, s, v)
        option.set_pricing_engine(AnalyticDoubleBarrierBinaryEngine(market.process))
        checks.close(option.npv(), result, tol, "analytic", *context)
        option.set_pricing_engine(
            BinomialDoubleBarrierEngine(
                market.process, 500, tree=CoxRossRubinstein, discretization=DiscretizedDoubleBarrierOption
            )
        )
        checks.close(option.npv(), result, 0.22, "binomial", *context)
    checks.done()


def test_pde_double_barrier_with_analytical() -> None:
    today = Date.from_ymd(30, Month.January, 2023)
    set_evaluation_date(today)
    vol = 0.4
    market = Market(Actual360(), spot=100, q=0.03, r=0.075, vol=vol)
    theta = vol * vol
    heston_model = HestonModel(
        HestonProcess(
            risk_free_rate=market.risk_free_curve,
            dividend_yield=market.dividend_curve,
            s0=market.spot,
            v0=theta,
            kappa=1.0,
            theta=theta,
            sigma=1e-4,
            rho=0.0,
        )
    )
    analytic_engine = AnalyticDoubleBarrierBinaryEngine(market.process)
    fd_engine = FdHestonDoubleBarrierEngine(heston_model, 201, 101, 3, 0, FdmSchemeDesc.hundsdorfer())
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    checks = Checks()
    for i in range(5, 18, 2):
        dist = 10.0 + 5.0 * i
        barrier_lo = max(market.spot.value() - dist, 1e-2)
        barrier_hi = market.spot.value() + dist
        option = DoubleBarrierOption(
            DoubleBarrierType.KnockOut,
            barrier_lo,
            barrier_hi,
            0.0,
            CashOrNothingPayoff(OptionType.Call, 0.0, 1.0),
            exercise,
        )
        option.set_pricing_engine(analytic_engine)
        black_scholes = option.npv()
        option.set_pricing_engine(fd_engine)
        checks.close(option.npv(), black_scholes, 5e-3, barrier_lo, barrier_hi)
    checks.done()
