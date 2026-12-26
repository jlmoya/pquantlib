"""Barrier options against published values, by finite differences, on trees, by Monte Carlo and vanna-volga.

# C++ parity: test-suite/barrieroption.cpp (v1.44.1). ``testPerturbativeOrder0``, ``testPerturbativeOrder1`` and
# ``testPerturbativeOrder2Fast`` are in tests/experimental/barrieroption/test_double_barrier_v143.py.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pytest

from pquantlib.cashflows.dividend import dividend_vector
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.business_252 import Business252
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise, Exercise
from pquantlib.experimental.barrieroption.perturbative_barrier_option_engine import (
    PerturbativeBarrierOptionEngine,
)
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.math.interpolations.bicubic_spline import Bicubic
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.lattices.binomial_tree import CoxRossRubinstein
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_barrier_engine import AnalyticBarrierEngine
from pquantlib.pricingengines.barrier.binomial_barrier_engine import BinomialBarrierEngine
from pquantlib.pricingengines.barrier.discretized_barrier_option import (
    DiscretizedBarrierOption,
    DiscretizedDermanKaniBarrierOption,
)
from pquantlib.pricingengines.barrier.fd_black_scholes_barrier_engine import FdBlackScholesBarrierEngine
from pquantlib.pricingengines.barrier.fd_heston_barrier_engine import FdHestonBarrierEngine
from pquantlib.pricingengines.barrier.mc_barrier_engine import MakeMCBarrierEngine
from pquantlib.pricingengines.barrier.vanna_volga_barrier_engine import VannaVolgaBarrierEngine
from pquantlib.pricingengines.black_formula import black_formula
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.black_scholes_process import BlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import BlackVarianceSurface
from pquantlib.termstructures.volatility.equity_fx.delta_vol_quote import AtmType, DeltaType, DeltaVolQuote
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate, flat_vol, time_to_days
from ._tools import Checks, Market, evaluation_date, set_evaluation_date


def _flat_heston(market: Market, sigma: float) -> HestonModel:
    variance = market.vol.value() * market.vol.value()
    return HestonModel(
        HestonProcess(
            risk_free_rate=market.risk_free_curve,
            dividend_yield=market.dividend_curve,
            s0=market.spot,
            v0=variance,
            kappa=1.0,
            theta=variance,
            sigma=sigma,
            rho=0.0,
        )
    )


def test_parity() -> None:
    """A knock-in and a knock-out option together are a European option."""
    today = evaluation_date()
    dc = Actual360()
    spot = SimpleQuote(100.0)
    risk_free_curve = flat_rate(0.01, dc, today)
    payoff = PlainVanillaPayoff(OptionType.Call, 100.0)
    exercise = EuropeanExercise(today + Period(6, TimeUnit.Months))
    knock_in = BarrierOption(BarrierType.DownIn, 90.0, 0.0, payoff, exercise)
    knock_out = BarrierOption(BarrierType.DownOut, 90.0, 0.0, payoff, exercise)
    european = EuropeanOption(payoff, exercise)
    checks = Checks()
    for vol_day_counter in (dc, Business252(TARGET())):
        process = BlackScholesProcess(
            x0=spot, risk_free_ts=risk_free_curve, black_vol_ts=flat_vol(0.20, vol_day_counter, today)
        )
        knock_in.set_pricing_engine(AnalyticBarrierEngine(process))
        knock_out.set_pricing_engine(AnalyticBarrierEngine(process))
        european.set_pricing_engine(AnalyticEuropeanEngine(process))
        checks.close(knock_in.npv() + knock_out.npv(), european.npv(), 1e-7, vol_day_counter.name())
    checks.done()


def test_put_call_symmetry() -> None:
    # call strike, call barrier, call type, put strike, put barrier, put type
    cases = [
        (90, 95, BarrierType.DownOut, 111.11111, 105.26315, BarrierType.UpOut),
        (95, 95, BarrierType.DownOut, 105.26315, 105.26315, BarrierType.UpOut),
        (100, 95, BarrierType.DownOut, 100.0, 105.26315, BarrierType.UpOut),
        (105, 95, BarrierType.DownOut, 95.23809, 105.26315, BarrierType.UpOut),
        (110, 95, BarrierType.DownOut, 90.90909, 105.26315, BarrierType.UpOut),

        (90.0, 120.0, BarrierType.UpOut, 111.11111, 83.33333, BarrierType.DownOut),
        (95.0, 120.0, BarrierType.UpOut, 105.26315, 83.33333, BarrierType.DownOut),
        (100.0, 120.0, BarrierType.UpOut, 100.0, 83.33333, BarrierType.DownOut),
        (105.0, 120.0, BarrierType.UpOut, 95.23809, 83.33333, BarrierType.DownOut),
        (110.0, 120.0, BarrierType.UpOut, 90.90909, 83.33333, BarrierType.DownOut),
    ]
    today = evaluation_date()
    dc = Actual360()
    exercise = EuropeanExercise(today + 360)
    r = 0.01
    rebate = 0.0
    spot_price = 100
    call_engine = AnalyticBarrierEngine(Market(dc, today, spot=spot_price, q=0.0, r=r, vol=0.25).process)
    put_engine = AnalyticBarrierEngine(Market(dc, today, spot=spot_price, q=r, r=0.0, vol=0.25).process)
    checks = Checks()
    for call_strike, call_barrier, call_type, put_strike, put_barrier, put_type in cases:
        put = BarrierOption(
            put_type, put_barrier, rebate, PlainVanillaPayoff(OptionType.Put, put_strike), exercise
        )
        put.set_pricing_engine(put_engine)
        call = BarrierOption(
            call_type, call_barrier, rebate, PlainVanillaPayoff(OptionType.Call, call_strike), exercise
        )
        call.set_pricing_engine(call_engine)
        call_amount = put_strike / spot_price
        checks.close(put.npv(), call_amount * call.npv(), 1e-4, call_strike, call_barrier, call_type.name)
    checks.done()


class _HaugRow(NamedTuple):
    barrier_type: BarrierType
    barrier: float
    rebate: float
    option_type: OptionType
    exercise_type: Exercise.Type
    strike: float
    s: float
    q: float
    r: float
    t: float
    v: float
    result: float
    tol: float


def _haug_values() -> list[_HaugRow]:
    european = Exercise.Type.European
    american = Exercise.Type.American
    rows = [
        # The data below are from "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 pag. 72
        # barrierType, barrier, rebate,         type, exercise, strk,     s,    q,    r,    t,    v,
        # result, tol
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         9.0246, 1.0e-4),
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         6.7924, 1.0e-4),
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         4.8759, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50,
         0.25, 3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50,
         0.25, 3.0000, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.6789, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.3580, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.3453, 1.0e-4),

        (BarrierType.DownIn, 95.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         7.7627, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         4.0109, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.0576, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         13.8333, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         7.8494, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.9795, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         14.1112, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         8.4482, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         4.5910, 1.0e-4),

        (BarrierType.DownOut, 95.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         8.8334, 1.0e-4),
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         7.0285, 1.0e-4),
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         5.4137, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50,
         0.30, 3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50,
         0.30, 3.0000, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         2.6341, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         2.4389, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         2.4315, 1.0e-4),

        (BarrierType.DownIn, 95.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         9.0093, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         5.1370, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         2.8517, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         14.8816, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         9.2045, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         5.3043, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Call, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         15.2098, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Call, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         9.7278, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Call, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         5.8350, 1.0e-4),


        # barrierType, barrier, rebate,         type, exercise, strk,     s,    q,    r,    t,    v,
        # result, tol
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.2798, 1.0e-4),
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.2947, 1.0e-4),
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.6252, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.0000, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.7760, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         5.4932, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         7.5187, 1.0e-4),

        (BarrierType.DownIn, 95.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.9586, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         6.5677, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         11.9752, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.2845, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         5.9085, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         11.6465, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         1.4653, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.3721, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         7.0846, 1.0e-4),

        (BarrierType.DownOut, 95.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         2.4170, 1.0e-4),
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         2.4258, 1.0e-4),
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         2.6246, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         3.0000, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         4.2293, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         5.8032, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         7.5649, 1.0e-4),

        (BarrierType.DownIn, 95.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         3.8769, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         7.7989, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         13.3078, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         3.3328, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         7.2636, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         12.9713, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Put, european, 90, 100.0, 0.04, 0.08, 0.50, 0.30,
         2.0658, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Put, european, 100, 100.0, 0.04, 0.08, 0.50, 0.30,
         4.4226, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Put, european, 110, 100.0, 0.04, 0.08, 0.50, 0.30,
         8.3686, 1.0e-4),

        # Options with american exercise: values computed with 400 steps of Haug's VBA code (handles only
        # out options)
        # barrierType, barrier, rebate,         type, exercise, strk,     s,    q,    r,    t,    v,
        # result, tol
        (BarrierType.DownOut, 95.0, 0.0, OptionType.Call, american, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         10.4655, 1.0e-4),
        (BarrierType.DownOut, 95.0, 0.0, OptionType.Call, american, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         4.5159, 1.0e-4),
        (BarrierType.DownOut, 95.0, 0.0, OptionType.Call, american, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.5971, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Call, american, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Call, american, 100, 100.0, 0.04, 0.08, 0.50,
         0.25, 3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Call, american, 110, 100.0, 0.04, 0.08, 0.50,
         0.25, 3.0000, 1.0e-4),
        (BarrierType.UpOut, 105.0, 0.0, OptionType.Call, american, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         11.8076, 1.0e-4),
        (BarrierType.UpOut, 105.0, 0.0, OptionType.Call, american, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.3993, 1.0e-4),
        (BarrierType.UpOut, 105.0, 3.0, OptionType.Call, american, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.3457, 1.0e-4),

        (BarrierType.DownOut, 95.0, 3.0, OptionType.Put, american, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.2795, 1.0e-4),
        (BarrierType.DownOut, 95.0, 0.0, OptionType.Put, american, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.3512, 1.0e-4),
        (BarrierType.DownOut, 95.0, 0.0, OptionType.Put, american, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         11.5773, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Put, american, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Put, american, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.0000, 1.0e-4),
        (BarrierType.DownOut, 100.0, 3.0, OptionType.Put, american, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.0000, 1.0e-4),
        (BarrierType.UpOut, 105.0, 0.0, OptionType.Put, american, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         1.4763, 1.0e-4),
        (BarrierType.UpOut, 105.0, 0.0, OptionType.Put, american, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         3.3001, 1.0e-4),
        (BarrierType.UpOut, 105.0, 0.0, OptionType.Put, american, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         10.0000, 1.0e-4),

        # some american in-options - results (roughly) verified with other numerical methods
        # barrierType, barrier, rebate,         type, exercise, strk,     s,    q,    r,    t,    v,
        # result, tol
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Call, american, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         7.7615, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Call, american, 100, 100.0, 0.04, 0.08, 0.50, 0.25,
         4.0118, 1.0e-4),
        (BarrierType.DownIn, 95.0, 3.0, OptionType.Call, american, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         2.0544, 1.0e-4),
        (BarrierType.DownIn, 100.0, 3.0, OptionType.Call, american, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         13.8308, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Call, american, 90, 100.0, 0.04, 0.08, 0.50, 0.25,
         14.1150, 1.0e-4),
        (BarrierType.UpIn, 105.0, 3.0, OptionType.Call, american, 110, 100.0, 0.04, 0.08, 0.50, 0.25,
         4.5900, 1.0e-4),
        # Data from "Going to Extreme: Correcting Simulation Bias in Exotic Option Valuation"
        # D.R. Beaglehole, P.H. Dybvig and G. Zhou, Financial Analysts Journal; Jan / Feb 1997; 53, 1
        # barrierType, barrier, rebate,         type, strike,     s,    q,    r,    t,    v,  result, tol
        # { Barrier::DownOut,    45.0,    0.0,  Option::Put,     50,  50.0,-0.05, 0.10, 0.25, 0.50,   4.032,
        # 1.0e-3 },
        # { Barrier::DownOut,    45.0,    0.0,  Option::Put,     50,  50.0,-0.05, 0.10, 1.00, 0.50,   5.477,
        # 1.0e-3 }
    ]
    return [_HaugRow(*row) for row in rows]


def test_haug_values() -> None:
    today = evaluation_date()
    market = Market(Actual360(), today)
    process = market.process
    engines: list[tuple[str, PricingEngine, float | None, bool]] = [
        # The analytic engine and the finite differences support only European exercise.
        ("analytic", AnalyticBarrierEngine(process), None, True),
        ("finite differences", FdBlackScholesBarrierEngine(process, 200, 400), 5.0e-3, True),
        (
            "binomial (Boyle-Lau)",
            BinomialBarrierEngine(
                process, 400, tree=CoxRossRubinstein, discretization=DiscretizedBarrierOption
            ),
            1.1e-2,
            False,
        ),
        (
            "binomial (Derman)",
            BinomialBarrierEngine(
                process, 400, tree=CoxRossRubinstein, discretization=DiscretizedDermanKaniBarrierOption
            ),
            4e-2,
            False,
        ),
    ]
    checks = Checks()
    for row in _haug_values():
        ex_date = today + time_to_days(row.t)
        is_european = row.exercise_type == Exercise.Type.European
        exercise = EuropeanExercise(ex_date) if is_european else AmericanExercise(ex_date)
        payoff = PlainVanillaPayoff(row.option_type, row.strike)
        option = BarrierOption(row.barrier_type, row.barrier, row.rebate, payoff, exercise)
        is_down = row.barrier_type in (BarrierType.DownIn, BarrierType.DownOut)
        triggered = BarrierOption(
            row.barrier_type, row.s * 1.01 if is_down else row.s * 0.99, row.rebate, payoff, exercise
        )
        for name, engine, limit, only_european in engines:
            market.set(row.s, row.q, row.r, row.v)
            option.set_pricing_engine(engine)
            if is_european or not only_european:
                checks.close(option.npv(), row.result, row.tol if limit is None else limit, name, *row)
            else:
                with pytest.raises(LibraryException):
                    option.npv()
            triggered.set_pricing_engine(engine)
            with pytest.raises(LibraryException):
                triggered.npv()
            market.spot.set_value(0.0)
            with pytest.raises(LibraryException):
                option.npv()
    checks.done()


def _check_analytic_and_mc(
    rows: Sequence[tuple[BarrierType, float, float, float, float, float]],
    market: Market,
    analytic_tolerance: float,
    mc_relative_tolerance: float,
    seed: int,
) -> None:
    exercise = EuropeanExercise(evaluation_date() + 360)
    process = market.process
    engine = AnalyticBarrierEngine(process)
    mc_engine = (
        MakeMCBarrierEngine(process, LowDiscrepancy)
        .with_steps_per_year(1)
        .with_brownian_bridge()
        .with_samples(131071)  # 2^17-1
        .with_max_samples(1048575)  # 2^20-1
        .with_seed(seed)
        .engine()
    )
    checks = Checks()
    for barrier_type, volatility, strike, barrier, call_value, _put_value in rows:
        market.vol.set_value(volatility)
        option = BarrierOption(barrier_type, barrier, 0.0, PlainVanillaPayoff(OptionType.Call, strike), exercise)
        option.set_pricing_engine(engine)
        context = (barrier_type.name, volatility)
        checks.close(option.npv(), call_value, analytic_tolerance, "analytic", *context)
        option.set_pricing_engine(mc_engine)
        value = option.npv()
        error = abs(value - call_value) / call_value
        checks.error(error, mc_relative_tolerance, "Monte Carlo", *context, value, call_value)
    checks.done()


def test_babsiri_values() -> None:
    # Data from "Simulating Path-Dependent Options: A New Approach", M. El Babsiri and G. Noel,
    # Journal of Derivatives; Winter 1998; 6, 2
    # type, volatility, strike, barrier, call value, put value
    rows = [
        (BarrierType.DownIn, 0.10, 100, 90, 0.07187, 0.0),
        (BarrierType.DownIn, 0.15, 100, 90, 0.60638, 0.0),
        (BarrierType.DownIn, 0.20, 100, 90, 1.64005, 0.0),
        (BarrierType.DownIn, 0.25, 100, 90, 2.98495, 0.0),
        (BarrierType.DownIn, 0.30, 100, 90, 4.50952, 0.0),
        (BarrierType.UpIn, 0.10, 100, 110, 4.79148, 0.0),
        (BarrierType.UpIn, 0.15, 100, 110, 7.08268, 0.0),
        (BarrierType.UpIn, 0.20, 100, 110, 9.11008, 0.0),
        (BarrierType.UpIn, 0.25, 100, 110, 11.06148, 0.0),
        (BarrierType.UpIn, 0.30, 100, 110, 12.98351, 0.0),
    ]
    market = Market(Actual360(), evaluation_date(), spot=100.0, q=0.02, r=0.05)
    _check_analytic_and_mc(rows, market, 1.0e-5, 2.0e-2, 5)


def test_beaglehole_values() -> None:
    # Data from "Going to Extreme: Correcting Simulation Bias in Exotic Option Valuation",
    # D.R. Beaglehole, P.H. Dybvig and G. Zhou, Financial Analysts Journal; Jan / Feb 1997; 53, 1
    # type, volatility, strike, barrier, call value, put value
    rows = [
        (BarrierType.DownOut, 0.50, 50, 45, 5.477, 0.0),
    ]
    market = Market(Actual360(), evaluation_date(), spot=50.0, q=0.00, r=math.log(1.1))
    _check_analytic_and_mc(rows, market, 1.0e-3, 0.01, 10)


def test_local_vol_and_heston_comparison() -> None:
    settlement = Date.from_ymd(5, Month.July, 2002)
    set_evaluation_date(settlement)
    dc = Actual365Fixed()
    days = [13, 41, 75, 165, 256, 345, 524, 703]
    zero_rates = [0.0357, 0.0349, 0.0341, 0.0355, 0.0359, 0.0368, 0.0386, 0.0401]
    dates = [settlement + t for t in days]
    risk_free_curve = InterpolatedZeroCurve([settlement, *dates], [0.0357, *zero_rates], dc)
    dividend_curve = flat_rate(0.0, dc, settlement)
    s0 = SimpleQuote(4500.00)
    strikes = [
        100, 500, 2000, 3400, 3600, 3800, 4000, 4200, 4400, 4500,
        4600, 4800, 5000, 5200, 5400, 5600, 7500, 10000, 20000, 30000,
    ]  # fmt: skip
    # one row for each strike, one column for each date
    black_vols = np.array(
        [
            [1.015873, 1.015873, 1.015873, 0.89729, 0.796493, 0.730914, 0.631335, 0.568895],
            [0.711309, 0.711309, 0.711309, 0.641309, 0.635593, 0.583653, 0.508045, 0.463182],
            [0.516034, 0.500534, 0.500534, 0.500534, 0.448706, 0.416661, 0.375470, 0.353442],
            [0.516034, 0.482263, 0.447713, 0.387703, 0.355064, 0.337438, 0.316966, 0.306859],
            [0.497587, 0.464373, 0.430764, 0.374052, 0.344336, 0.328607, 0.310619, 0.301865],
            [0.479511, 0.446815, 0.414194, 0.361010, 0.334204, 0.320301, 0.304664, 0.297180],
            [0.461866, 0.429645, 0.398092, 0.348638, 0.324680, 0.312512, 0.299082, 0.292785],
            [0.444801, 0.413014, 0.382634, 0.337026, 0.315788, 0.305239, 0.293855, 0.288660],
            [0.428604, 0.397219, 0.368109, 0.326282, 0.307555, 0.298483, 0.288972, 0.284791],
            [0.420971, 0.389782, 0.361317, 0.321274, 0.303697, 0.295302, 0.286655, 0.282948],
            [0.413749, 0.382754, 0.354917, 0.316532, 0.300016, 0.292251, 0.284420, 0.281164],
            [0.400889, 0.370272, 0.343525, 0.307904, 0.293204, 0.286549, 0.280189, 0.277767],
            [0.390685, 0.360399, 0.334344, 0.300507, 0.287149, 0.281380, 0.276271, 0.274588],
            [0.383477, 0.353434, 0.327580, 0.294408, 0.281867, 0.276746, 0.272655, 0.271617],
            [0.379106, 0.349214, 0.323160, 0.289618, 0.277362, 0.272641, 0.269332, 0.268846],
            [0.377073, 0.347258, 0.320776, 0.286077, 0.273617, 0.269057, 0.266293, 0.266265],
            [0.399925, 0.369232, 0.338895, 0.289042, 0.265509, 0.255589, 0.249308, 0.249665],
            [0.423432, 0.406891, 0.373720, 0.314667, 0.281009, 0.263281, 0.246451, 0.242166],
            [0.453704, 0.453704, 0.453704, 0.381255, 0.334578, 0.305527, 0.268909, 0.251367],
            [0.517748, 0.517748, 0.517748, 0.416577, 0.364770, 0.331595, 0.287423, 0.264285],
        ]
    )
    vol_surface = BlackVarianceSurface(
        reference_date=settlement,
        calendar=TARGET(),
        dates=dates,
        strikes=strikes,
        black_vol_matrix=black_vols,
        day_counter=dc,
    )
    vol_surface.set_interpolation(Bicubic())
    local_vol_process = BlackScholesMertonProcess(
        x0=s0, dividend_ts=dividend_curve, risk_free_ts=risk_free_curve, black_vol_ts=vol_surface
    )
    heston_model = HestonModel(
        HestonProcess(
            risk_free_rate=risk_free_curve,
            dividend_yield=dividend_curve,
            s0=s0,
            v0=0.195662,
            kappa=5.6628,
            theta=0.0745911,
            sigma=1.1619,
            rho=-0.511493,
        )
    )
    fd_heston_engine = FdHestonBarrierEngine(heston_model, t_grid=100, x_grid=400, v_grid=50)
    fd_local_vol_engine = FdBlackScholesBarrierEngine(
        local_vol_process, 100, 400, 0, FdmSchemeDesc.douglas(), local_vol=True, illegal_local_vol_overwrite=0.35
    )
    option = BarrierOption(
        BarrierType.DownOut,
        3000,
        100,
        PlainVanillaPayoff(OptionType.Put, s0.value()),
        EuropeanExercise(settlement + Period(20, TimeUnit.Months)),
    )
    tol = 0.01
    option.set_pricing_engine(fd_heston_engine)
    expected_heston = 111.5
    assert abs(expected_heston - option.npv()) <= tol * expected_heston
    option.set_pricing_engine(fd_local_vol_engine)
    expected_local_vol = 132.8
    assert abs(expected_local_vol - option.npv()) <= tol * expected_local_vol


def test_dividend_barrier_option() -> None:
    today = Date.from_ymd(11, Month.February, 2018)
    set_evaluation_date(today)
    maturity = today + Period(1, TimeUnit.Years)
    spot = 100.0
    strike = 105.0
    rebate = 5.0
    market = Market(Actual365Fixed(), today, spot=spot, q=0.0, r=0.05, vol=0.02)
    div_amount = 30
    div_date = today + Period(6, TimeUnit.Months)
    dividends = dividend_vector([div_date], [div_amount])
    schemes = {
        "Douglas": FdmSchemeDesc.douglas(),
        "Crank-Nicolson": FdmSchemeDesc.crank_nicolson(),
        "TR-BDF2": FdmSchemeDesc.tr_bdf2(),
        "Craig-Sneyd": FdmSchemeDesc.craig_sneyd(),
        "Hundsdorfer": FdmSchemeDesc.hundsdorfer(),
        "method of lines": FdmSchemeDesc.method_of_lines(),
    }
    engines: dict[str, PricingEngine] = {
        name: FdBlackScholesBarrierEngine(market.process, 100, 100, 0, scheme, dividends=dividends)
        for name, scheme in schemes.items()
    }
    engines["Heston"] = FdHestonBarrierEngine(_flat_heston(market, 0.005), dividends, 50, 101, 3)
    payoff = PlainVanillaPayoff(OptionType.Put, strike)
    exercise = EuropeanExercise(maturity)
    discount = market.risk_free_curve.discount
    cases = [
        (BarrierType.DownOut, 80.0, discount(div_date) * rebate),
        (
            BarrierType.UpOut,
            120.0,
            payoff((spot - div_amount * discount(div_date)) / discount(maturity)) * discount(maturity),
        ),
        (BarrierType.DownIn, 80.0, 29.154),
        (BarrierType.UpIn, 120.0, 4.765),
    ]
    checks = Checks()
    for barrier_type, barrier, expected in cases:
        option = BarrierOption(barrier_type, barrier, rebate, payoff, exercise)
        for name, engine in engines.items():
            option.set_pricing_engine(engine)
            checks.close(option.npv(), expected, 2e-4 * expected, barrier_type.name, name)
    checks.done()


def test_dividend_barrier_option_with_dividends_past_maturity() -> None:
    today = Date.from_ymd(11, Month.February, 2018)
    set_evaluation_date(today)
    market = Market(Actual365Fixed(), today, spot=100.0, q=0.0, r=0.05, vol=0.02)
    dividends = dividend_vector([today + Period(18, TimeUnit.Months)], [30])
    douglas = FdmSchemeDesc.douglas()
    engines: list[tuple[PricingEngine, PricingEngine]] = [
        (
            FdBlackScholesBarrierEngine(market.process, 100, 100, 0, douglas),
            FdBlackScholesBarrierEngine(market.process, 100, 100, 0, douglas, dividends=dividends),
        ),
        (
            FdHestonBarrierEngine(_flat_heston(market, 0.005), t_grid=50, x_grid=101, v_grid=3),
            FdHestonBarrierEngine(_flat_heston(market, 0.005), dividends, 50, 101, 3),
        ),
    ]
    payoff = PlainVanillaPayoff(OptionType.Put, 105.0)
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    checks = Checks()
    for barrier_type, barrier in ((BarrierType.DownOut, 90.0), (BarrierType.UpOut, 110.0)):
        option = BarrierOption(barrier_type, barrier, 5.0, payoff, exercise)
        for engine, engine_with_dividends in engines:
            option.set_pricing_engine(engine)
            without_dividends = option.npv()
            option.set_pricing_engine(engine_with_dividends)
            checks.close(option.npv(), without_dividends, 1e-12, barrier_type.name, type(engine).__name__)
    checks.done()


def test_implied_volatility() -> None:
    today = Date.from_ymd(11, Month.February, 2018)
    set_evaluation_date(today)
    market = Market(Actual365Fixed(), today, spot=100.0, q=0.0, r=0.05, vol=0.0)
    dividends = dividend_vector([today + Period(6, TimeUnit.Months)], [10])
    payoff = PlainVanillaPayoff(OptionType.Put, 105.0)
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    tolerance = 1e-5
    checks = Checks()
    # barrier type, barrier, price without dividends, price with dividends
    for barrier_type, barrier, target, target_with_dividends in (
        (BarrierType.DownOut, 90.0, 1.0, 8.0),
        (BarrierType.UpOut, 110.0, 1.0, 12.0),
        (BarrierType.DownIn, 90.0, 5.0, 9.0),
        (BarrierType.UpIn, 110.0, 5.0, 8.0),
    ):
        option = BarrierOption(barrier_type, barrier, 5.0, payoff, exercise)
        market.vol.set_value(0.0)
        implied_vol = option.implied_volatility(target, market.process, 1e-6)
        market.vol.set_value(implied_vol)
        option.set_pricing_engine(AnalyticBarrierEngine(market.process))
        checks.close(option.npv(), target, tolerance, barrier_type.name, implied_vol)

        market.vol.set_value(0.0)
        implied_vol = option.implied_volatility(
            target_with_dividends, market.process, 1e-6, dividends=dividends
        )
        market.vol.set_value(implied_vol)
        option.set_pricing_engine(FdBlackScholesBarrierEngine(market.process, dividends=dividends))
        checks.close(option.npv(), target_with_dividends, tolerance, barrier_type.name, implied_vol, "dividends")
    checks.done()


def test_low_volatility() -> None:
    # strike, type, barrier, barrier type, rebate, r, q, expected
    cases = [
        (105.0, OptionType.Put, 107.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 3.0),  # fwd = 102, put, ITM, k < H
        (109.0, OptionType.Put, 107.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 7.0),  # fwd = 102, put, ITM, k > H
        (100.0, OptionType.Put, 107.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 0.0),  # fwd = 102, put, OTM
        (99.0, OptionType.Put, 101.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 4.0),  # fwd = 102, knocked out, k < H
        (105.0, OptionType.Put, 101.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 4.0),  # fwd = 102, knocked out, k > H
        (105.0, OptionType.Call, 107.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 0.0),  # fwd = 102, call, OTM, k < H
        (109.0, OptionType.Call, 107.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 0.0),  # fwd = 102, call, OTM, k > H
        (100.0, OptionType.Call, 107.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 2.0),  # fwd = 102, call, ITM
        (105.0, OptionType.Call, 101.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 4.0),  # fwd = 102, knocked out, k < H
        (99.0, OptionType.Call, 101.0, BarrierType.UpOut, 4.0, 0.03, 0.01, 4.0),  # fwd = 102, knocked out, k > H

        (105.0, OptionType.Put, 107.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 4.0),  # fwd = 103, not triggered, k < H
        (109.0, OptionType.Put, 107.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 4.0),  # fwd = 103, not triggered, k > H
        (105.0, OptionType.Put, 101.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 2.0),  # fwd = 103, put, ITM
        (100.0, OptionType.Put, 101.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 0.0),  # fwd = 103, put, OTM, k < H
        (102.0, OptionType.Put, 101.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 0.0),  # fwd = 103, put, OTM, k > H
        (105.0, OptionType.Call, 107.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 4.0),  # fwd = 103, not triggered, k < H
        (109.0, OptionType.Call, 107.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 4.0),  # fwd = 103, not triggered, k > H
        (105.0, OptionType.Call, 101.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 0.0),  # fwd = 103, call, OTM
        (100.0, OptionType.Call, 101.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 3.0),  # fwd = 103, call, ITM, k < H
        (102.0, OptionType.Call, 101.0, BarrierType.UpIn, 4.0, 0.03, 0.0, 1.0),  # fwd = 103, call, ITM, k > H

        (91.0, OptionType.Put, 93.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 0.0),  # fwd = 98, put, OTM, k < H
        (95.0, OptionType.Put, 93.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 0.0),  # fwd = 98, put, OTM, k > H
        (100.0, OptionType.Put, 93.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 2.0),  # fwd = 98, put, ITM
        (97.0, OptionType.Put, 99.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 4.0),  # fwd = 98, knocked out, k < H
        (101.0, OptionType.Put, 99.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 4.0),  # fwd = 98, knocked out, k > H
        (91.0, OptionType.Call, 93.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 7.0),  # fwd = 98, call, ITM
        (95.0, OptionType.Call, 93.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 3.0),  # fwd = 98, call, ITM
        (100.0, OptionType.Call, 93.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 0.0),  # fwd = 98, call, OTM
        (95.0, OptionType.Call, 99.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 4.0),  # fwd = 98, knocked out, k < H
        (101.0, OptionType.Call, 99.0, BarrierType.DownOut, 4.0, 0.01, 0.03, 4.0),  # fwd = 98, knocked out, k > H

        (91.0, OptionType.Put, 93.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 4.0),  # fwd = 97, not triggered, k < H
        (95.0, OptionType.Put, 93.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 4.0),  # fwd = 97, not triggered, k > H
        (100.0, OptionType.Put, 99.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 3.0),  # fwd = 97, put, ITM
        (95.0, OptionType.Put, 99.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 0.0),  # fwd = 97, put, OTM, k < H
        (95.0, OptionType.Put, 99.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 0.0),  # fwd = 97, put, OTM, k > H
        (91.0, OptionType.Call, 93.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 4.0),  # fwd = 97, not triggered, k < H
        (95.0, OptionType.Call, 93.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 4.0),  # fwd = 97, not triggered, k > H
        (98.0, OptionType.Call, 99.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 0.0),  # fwd = 97, call, OTM, k < H
        (100.0, OptionType.Call, 99.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 0.0),  # fwd = 97, call, OTM, k > H
        (95.0, OptionType.Call, 99.0, BarrierType.DownIn, 4.0, 0.01, 0.04, 2.0),  # fwd = 97, call, ITM
    ]
    today = Date.from_ymd(11, Month.February, 2018)
    set_evaluation_date(today)
    market = Market(Actual365Fixed(), today, spot=100.0, vol=1e-7)
    engine = AnalyticBarrierEngine(market.process)
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    checks = Checks()
    for strike, option_type, barrier, barrier_type, rebate, r, q, expected in cases:
        market.r.set_value(r)
        market.q.set_value(q)
        option = BarrierOption(barrier_type, barrier, rebate, PlainVanillaPayoff(option_type, strike), exercise)
        option.set_pricing_engine(engine)
        checks.close(option.npv(), expected, 0.5, option_type.name, strike, barrier_type.name, barrier)
    checks.done()


@pytest.mark.slow
def test_perturbative_order2_full_resolution() -> None:
    today = evaluation_date()
    dc = Actual360()
    vol_curve = BlackVarianceCurve(
        reference_date=today, dates=[today + 90, today + 180], black_vol_curve=[0.105, 0.11], day_counter=dc
    )
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=flat_rate(0.02, dc, today),
        risk_free_ts=flat_rate(0.03, dc, today),
        black_vol_ts=vol_curve,
    )
    option = BarrierOption(
        BarrierType.UpOut,
        101.0,
        0.0,
        PlainVanillaPayoff(OptionType.Put, 101.0),
        EuropeanExercise(today + 180),
    )
    option.set_pricing_engine(PerturbativeBarrierOptionEngine(process, 2, False, 1000, 100))
    assert abs(option.npv() - 0.8943769) < 1.0e-6


def test_vanna_volga_simple_barrier_values() -> None:
    values = [
        # barrierType,barrier,rebate,type,strike,s,q,r,t,vol25Put,volAtm,vol25Call,vol, result, tol
        (BarrierType.UpOut, 1.5, 0, OptionType.Call, 1.13321, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.11638, 0.148127, 1.0e-4),
        (BarrierType.UpOut, 1.5, 0, OptionType.Call, 1.22687, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.10088, 0.075943, 1.0e-4),
        (BarrierType.UpOut, 1.5, 0, OptionType.Call, 1.31179, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08925, 0.0274771, 1.0e-4),
        (BarrierType.UpOut, 1.5, 0, OptionType.Call, 1.38843, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08463, 0.00573, 1.0e-4),
        (BarrierType.UpOut, 1.5, 0, OptionType.Call, 1.46047, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08412, 0.00012, 1.0e-4),

        (BarrierType.UpOut, 1.5, 0, OptionType.Put, 1.13321, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.11638, 0.00697606, 1.0e-4),
        (BarrierType.UpOut, 1.5, 0, OptionType.Put, 1.22687, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.10088, 0.020078, 1.0e-4),
        (BarrierType.UpOut, 1.5, 0, OptionType.Put, 1.31179, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.08925, 0.0489395, 1.0e-4),
        (BarrierType.UpOut, 1.5, 0, OptionType.Put, 1.38843, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.08463, 0.0969877, 1.0e-4),
        (BarrierType.UpOut, 1.5, 0, OptionType.Put, 1.46047, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.08412, 0.157, 1.0e-4),

        (BarrierType.UpIn, 1.5, 0, OptionType.Call, 1.13321, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.11638, 0.0322202, 1.0e-4),
        (BarrierType.UpIn, 1.5, 0, OptionType.Call, 1.22687, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.10088, 0.0241491, 1.0e-4),
        (BarrierType.UpIn, 1.5, 0, OptionType.Call, 1.31179, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.08925, 0.0164275, 1.0e-4),
        (BarrierType.UpIn, 1.5, 0, OptionType.Call, 1.38843, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.08463, 0.01, 1.0e-4),
        (BarrierType.UpIn, 1.5, 0, OptionType.Call, 1.46047, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.08412, 0.00489, 1.0e-4),

        (BarrierType.UpIn, 1.5, 0, OptionType.Put, 1.13321, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.11638, 0.000560713, 1.0e-4),
        (BarrierType.UpIn, 1.5, 0, OptionType.Put, 1.22687, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.10088, 0.000546804, 1.0e-4),
        (BarrierType.UpIn, 1.5, 0, OptionType.Put, 1.31179, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.08925, 0.000130649, 1.0e-4),
        (BarrierType.UpIn, 1.5, 0, OptionType.Put, 1.38843, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.08463, 0.000300828, 1.0e-4),
        (BarrierType.UpIn, 1.5, 0, OptionType.Put, 1.46047, 1.30265, 0.0003541, 0.0033871, 1, 0.10087,
         0.08925, 0.08463, 0.08412, 0.00135, 1.0e-4),

        (BarrierType.DownOut, 1.1, 0, OptionType.Call, 1.13321, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.11638, 0.17746, 1.0e-4),
        (BarrierType.DownOut, 1.1, 0, OptionType.Call, 1.22687, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.10088, 0.0994142, 1.0e-4),
        (BarrierType.DownOut, 1.1, 0, OptionType.Call, 1.31179, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08925, 0.0439, 1.0e-4),
        (BarrierType.DownOut, 1.1, 0, OptionType.Call, 1.38843, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08463, 0.01574, 1.0e-4),
        (BarrierType.DownOut, 1.1, 0, OptionType.Call, 1.46047, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08412, 0.00501, 1.0e-4),

        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.13321, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.11638, 0.00612, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.22687, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.10088, 0.00426, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.31179, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08925, 0.00257, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.38843, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08463, 0.00122, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.46047, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08412, 0.00045, 1.0e-4),

        (BarrierType.DownOut, 1.1, 0, OptionType.Put, 1.13321, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.11638, 0.00022, 1.0e-4),
        (BarrierType.DownOut, 1.1, 0, OptionType.Put, 1.22687, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.10088, 0.00284, 1.0e-4),
        (BarrierType.DownOut, 1.1, 0, OptionType.Put, 1.31179, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08925, 0.02032, 1.0e-4),
        (BarrierType.DownOut, 1.1, 0, OptionType.Put, 1.38843, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08463, 0.058235, 1.0e-4),
        (BarrierType.DownOut, 1.1, 0, OptionType.Put, 1.46047, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08412, 0.109432, 1.0e-4),

        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.13321, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.11638, 0, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.22687, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.10088, 0, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.31179, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08925, 0, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.38843, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08463, 0.00017, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.46047, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08412, 0.00083, 1.0e-4),

        (BarrierType.DownIn, 1.1, 0, OptionType.Call, 1.13321, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.11638, 0.00289, 1.0e-4),
        (BarrierType.DownIn, 1.1, 0, OptionType.Call, 1.22687, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.10088, 0.00067784, 1.0e-4),
        (BarrierType.DownIn, 1.1, 0, OptionType.Call, 1.31179, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08925, 0, 1.0e-4),
        (BarrierType.DownIn, 1.1, 0, OptionType.Call, 1.38843, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08463, 0, 1.0e-4),
        (BarrierType.DownIn, 1.1, 0, OptionType.Call, 1.46047, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08412, 0, 1.0e-4),

        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.13321, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.11638, 0.17423, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.22687, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.10088, 0.09584, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.31179, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08925, 0.04133, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.38843, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08463, 0.01452, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.46047, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08412, 0.00456, 1.0e-4),

        (BarrierType.DownIn, 1.1, 0, OptionType.Put, 1.13321, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.11638, 0.00732, 1.0e-4),
        (BarrierType.DownIn, 1.1, 0, OptionType.Put, 1.22687, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.10088, 0.01778, 1.0e-4),
        (BarrierType.DownIn, 1.1, 0, OptionType.Put, 1.31179, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08925, 0.02875, 1.0e-4),
        (BarrierType.DownIn, 1.1, 0, OptionType.Put, 1.38843, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08463, 0.0390535, 1.0e-4),
        (BarrierType.DownIn, 1.1, 0, OptionType.Put, 1.46047, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08412, 0.0489236, 1.0e-4),

        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.13321, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.11638, 0.00753, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.22687, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.10088, 0.02062, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.31179, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08925, 0.04907, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.38843, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08463, 0.09711, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.46047, 1.30265, 0.0003541, 0.0033871, 1,
         0.10087, 0.08925, 0.08463, 0.08412, 0.15752, 1.0e-4),

        (BarrierType.UpOut, 1.6, 0, OptionType.Call, 1.06145, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.12511, 0.20493, 1.0e-4),
        (BarrierType.UpOut, 1.6, 0, OptionType.Call, 1.19545, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.1089, 0.105577, 1.0e-4),
        (BarrierType.UpOut, 1.6, 0, OptionType.Call, 1.32238, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09444, 0.0358872, 1.0e-4),
        (BarrierType.UpOut, 1.6, 0, OptionType.Call, 1.44298, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09197, 0.00634958, 1.0e-4),
        (BarrierType.UpOut, 1.6, 0, OptionType.Call, 1.56345, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09261, 0, 1.0e-4),

        (BarrierType.UpOut, 1.6, 0, OptionType.Put, 1.06145, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.12511, 0.0108218, 1.0e-4),
        (BarrierType.UpOut, 1.6, 0, OptionType.Put, 1.19545, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.1089, 0.0313339, 1.0e-4),
        (BarrierType.UpOut, 1.6, 0, OptionType.Put, 1.32238, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09444, 0.0751237, 1.0e-4),
        (BarrierType.UpOut, 1.6, 0, OptionType.Put, 1.44298, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09197, 0.153407, 1.0e-4),
        (BarrierType.UpOut, 1.6, 0, OptionType.Put, 1.56345, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09261, 0.253767, 1.0e-4),

        (BarrierType.UpIn, 1.6, 0, OptionType.Call, 1.06145, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.12511, 0.05402, 1.0e-4),
        (BarrierType.UpIn, 1.6, 0, OptionType.Call, 1.19545, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.1089, 0.0410069, 1.0e-4),
        (BarrierType.UpIn, 1.6, 0, OptionType.Call, 1.32238, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09444, 0.0279562, 1.0e-4),
        (BarrierType.UpIn, 1.6, 0, OptionType.Call, 1.44298, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09197, 0.0173055, 1.0e-4),
        (BarrierType.UpIn, 1.6, 0, OptionType.Call, 1.56345, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09261, 0.00764, 1.0e-4),

        (BarrierType.UpIn, 1.6, 0, OptionType.Put, 1.06145, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.12511, 0.000962737, 1.0e-4),
        (BarrierType.UpIn, 1.6, 0, OptionType.Put, 1.19545, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.1089, 0.00102637, 1.0e-4),
        (BarrierType.UpIn, 1.6, 0, OptionType.Put, 1.32238, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09444, 0.000419834, 1.0e-4),
        (BarrierType.UpIn, 1.6, 0, OptionType.Put, 1.44298, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09197, 0.00159277, 1.0e-4),
        (BarrierType.UpIn, 1.6, 0, OptionType.Put, 1.56345, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09261, 0.00473629, 1.0e-4),

        (BarrierType.DownOut, 1, 0, OptionType.Call, 1.06145, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.12511, 0.255098, 1.0e-4),
        (BarrierType.DownOut, 1, 0, OptionType.Call, 1.19545, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.1089, 0.145701, 1.0e-4),
        (BarrierType.DownOut, 1, 0, OptionType.Call, 1.32238, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09444, 0.06384, 1.0e-4),
        (BarrierType.DownOut, 1, 0, OptionType.Call, 1.44298, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09197, 0.02366, 1.0e-4),
        (BarrierType.DownOut, 1, 0, OptionType.Call, 1.56345, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09261, 0.00764, 1.0e-4),

        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.06145, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.12511, 0.00592, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.19545, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.1089, 0.00421, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.32238, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09444, 0.00256, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.44298, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09197, 0.0012, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Call, 1.56345, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09261, 0.0004, 1.0e-4),

        (BarrierType.DownOut, 1, 0, OptionType.Put, 1.06145, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.12511, 0, 1.0e-4),
        (BarrierType.DownOut, 1, 0, OptionType.Put, 1.19545, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.1089, 0.00280549, 1.0e-4),
        (BarrierType.DownOut, 1, 0, OptionType.Put, 1.32238, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09444, 0.0279945, 1.0e-4),
        (BarrierType.DownOut, 1, 0, OptionType.Put, 1.44298, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09197, 0.0896352, 1.0e-4),
        (BarrierType.DownOut, 1, 0, OptionType.Put, 1.56345, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09261, 0.175182, 1.0e-4),

        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.06145, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.12511, 0.00000, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.19545, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.1089, 0.00000, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.32238, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09444, 0.00000, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.44298, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09197, 0.0002, 1.0e-4),
        (BarrierType.DownOut, 1.3, 0, OptionType.Put, 1.56345, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09261, 0.00096, 1.0e-4),

        (BarrierType.DownIn, 1, 0, OptionType.Call, 1.06145, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.12511, 0.00384783, 1.0e-4),
        (BarrierType.DownIn, 1, 0, OptionType.Call, 1.19545, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.1089, 0.000883232, 1.0e-4),
        (BarrierType.DownIn, 1, 0, OptionType.Call, 1.32238, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09444, 0, 1.0e-4),
        (BarrierType.DownIn, 1, 0, OptionType.Call, 1.44298, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09197, 0.00000, 1.0e-4),
        (BarrierType.DownIn, 1, 0, OptionType.Call, 1.56345, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09261, 0.00000, 1.0e-4),

        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.06145, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.12511, 0.25302, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.19545, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.1089, 0.14238, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.32238, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09444, 0.06128, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.44298, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09197, 0.02245, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Call, 1.56345, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09261, 0.00725, 1.0e-4),

        (BarrierType.DownIn, 1, 0, OptionType.Put, 1.06145, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.12511, 0.01178, 1.0e-4),
        (BarrierType.DownIn, 1, 0, OptionType.Put, 1.19545, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.1089, 0.0295548, 1.0e-4),
        (BarrierType.DownIn, 1, 0, OptionType.Put, 1.32238, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09444, 0.047549, 1.0e-4),
        (BarrierType.DownIn, 1, 0, OptionType.Put, 1.44298, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09197, 0.0653642, 1.0e-4),
        (BarrierType.DownIn, 1, 0, OptionType.Put, 1.56345, 1.30265, 0.0009418, 0.0039788, 2, 0.10891,
         0.09525, 0.09197, 0.09261, 0.0833221, 1.0e-4),

        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.06145, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.12511, 0.01178, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.19545, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.1089, 0.03236, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.32238, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09444, 0.07554, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.44298, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09197, 0.15479, 1.0e-4),
        (BarrierType.DownIn, 1.3, 0, OptionType.Put, 1.56345, 1.30265, 0.0009418, 0.0039788, 2,
         0.10891, 0.09525, 0.09197, 0.09261, 0.25754, 1.0e-4),
    ]
    today = Date.from_ymd(5, Month.March, 2013)
    set_evaluation_date(today)
    market = Market(Actual365Fixed(), today)
    vol_25_put, vol_atm, vol_25_call = SimpleQuote(0.0), SimpleQuote(0.0), SimpleQuote(0.0)
    r_curve, q_curve = market.risk_free_curve, market.dividend_curve
    checks = Checks()
    for (
        barrier_type, barrier, rebate, option_type, strike, s, q, r, t, put_vol, atm_vol, call_vol, v, result, tol,
    ) in values:  # fmt: skip
        market.set(s, q, r, v)
        vol_25_put.set_value(put_vol)
        vol_atm.set_value(atm_vol)
        vol_25_call.set_value(call_vol)
        vanilla = black_formula(
            option_type,
            strike,
            market.spot.value() * q_curve.discount(t) / r_curve.discount(t),
            v * math.sqrt(t),
            r_curve.discount(t),
        )
        option = BarrierOption(
            barrier_type,
            barrier,
            rebate,
            PlainVanillaPayoff(option_type, strike),
            EuropeanExercise(today + time_to_days(t, 365)),
        )
        option.set_pricing_engine(
            VannaVolgaBarrierEngine(
                DeltaVolQuote.atm(vol_atm, DeltaType.Fwd, t, AtmType.AtmDeltaNeutral),
                DeltaVolQuote(-0.25, vol_25_put, t, DeltaType.Fwd),
                DeltaVolQuote(0.25, vol_25_call, t, DeltaType.Fwd),
                market.spot,
                r_curve,
                q_curve,
                adapt_van_delta=True,
                bs_price_with_smile=vanilla,
            )
        )
        checks.close(option.npv(), result, tol, barrier_type.name, barrier, option_type.name, strike, s, t)
    checks.done()
