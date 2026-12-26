"""Finite differences in the Heston model: meshers, engines, schemes, and relations between options.

# C++ parity: test-suite/fdheston.cpp (v1.44.1).
"""

from __future__ import annotations

import math
import sys
from itertools import pairwise
from typing import Final, NamedTuple, final

from pquantlib.cashflows.dividend import dividend_vector
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.finitedifferences.meshers.fdm_heston_variance_mesher import (
    FdmHestonLocalVolatilityVarianceMesher,
    FdmHestonVarianceMesher,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_heston_solver import FdmHestonSolver
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_barrier_engine import AnalyticBarrierEngine
from pquantlib.pricingengines.barrier.fd_heston_barrier_engine import FdHestonBarrierEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import FdHestonVanillaEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.volatility.equity_fx.local_constant_vol import LocalConstantVol
from pquantlib.termstructures.volatility.equity_fx.local_vol_term_structure import LocalVolTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..exotic_options._tools import Checks, Market, set_evaluation_date
from ..utilities import flat_rate, flat_vol, time_to_days
from ._tools import bs_process, date, heston_process

# barrier type, barrier, rebate, option type, strike, spot, q, r, time and volatility, from
# "Option pricing formulas", E.G. Haug, McGraw-Hill 1998, page 72
_HAUG: Final = (
    ("DownOut", 95.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownOut", 95.0, 3.0, "Call", 100.0, 100.0, 0.00, 0.08, 1.00, 0.30),
    ("DownOut", 95.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownOut", 100.0, 3.0, "Call", 90.0, 100.0, 0.00, 0.08, 0.25, 0.25),
    ("DownOut", 100.0, 3.0, "Call", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownOut", 100.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpOut", 105.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpOut", 105.0, 3.0, "Call", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpOut", 105.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 95.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 95.0, 3.0, "Call", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 95.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 100.0, 3.0, "Call", 90.0, 100.0, 0.00, 0.08, 0.25, 0.25),
    ("DownIn", 100.0, 3.0, "Call", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 100.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpIn", 105.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpIn", 105.0, 3.0, "Call", 100.0, 100.0, 0.00, 0.08, 0.40, 0.25),
    ("UpIn", 105.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.15),
    ("DownOut", 95.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownOut", 95.0, 3.0, "Call", 100.0, 100.0, 0.00, 0.08, 0.40, 0.35),
    ("DownOut", 95.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownOut", 100.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.15),
    ("DownOut", 100.0, 3.0, "Call", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownOut", 100.0, 3.0, "Call", 110.0, 100.0, 0.00, 0.00, 1.00, 0.20),
    ("UpOut", 105.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpOut", 105.0, 3.0, "Call", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpOut", 105.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 95.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 95.0, 3.0, "Call", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 95.0, 3.0, "Call", 110.0, 100.0, 0.00, 0.08, 1.00, 0.30),
    ("DownIn", 100.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 100.0, 3.0, "Call", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 100.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpIn", 105.0, 3.0, "Call", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpIn", 105.0, 3.0, "Call", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpIn", 105.0, 3.0, "Call", 110.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownOut", 95.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownOut", 95.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownOut", 95.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownOut", 100.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownOut", 100.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownOut", 100.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpOut", 105.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpOut", 105.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpOut", 105.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 95.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 95.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 95.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 100.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 100.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("DownIn", 100.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpIn", 105.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpIn", 105.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.25),
    ("UpIn", 105.0, 3.0, "Put", 110.0, 100.0, 0.00, 0.04, 1.00, 0.15),
    ("DownOut", 95.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownOut", 95.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownOut", 95.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownOut", 100.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownOut", 100.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownOut", 100.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpOut", 105.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpOut", 105.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpOut", 105.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 95.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 95.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 95.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 100.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 100.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("DownIn", 100.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 1.00, 0.15),
    ("UpIn", 105.0, 3.0, "Put", 90.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpIn", 105.0, 3.0, "Put", 100.0, 100.0, 0.04, 0.08, 0.50, 0.30),
    ("UpIn", 105.0, 3.0, "Put", 110.0, 100.0, 0.04, 0.08, 0.50, 0.30),
)


@final
class _ParableLocalVolatility(LocalVolTermStructure):
    def __init__(self, reference_date: Date, s0: float, alpha: float, day_counter: DayCounter) -> None:
        super().__init__(
            reference_date=reference_date,
            calendar=NullCalendar(),
            business_day_convention=BusinessDayConvention.Following,
            day_counter=day_counter,
        )
        self._s0, self._alpha = s0, alpha

    def max_date(self) -> Date:
        return Date.max_date()

    def min_strike(self) -> float:
        return 0.0

    def max_strike(self) -> float:
        return sys.float_info.max

    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        difference = self._s0 - underlying_level
        return self._alpha * (difference * difference + 25.0)


def _american_market_process() -> HestonProcess:
    """The model of the barrier and American cases, seen from 28 March 2004."""
    r_ts, q_ts = flat_rate(0.05, Actual365Fixed()), flat_rate(0.0, Actual365Fixed())
    process = heston_process(r_ts, q_ts, 100.0, 0.04, 2.5, 0.04, 0.66, -0.8)
    set_evaluation_date(date(28, Month.March, 2004))
    return process


def _check_greeks(
    option: OneAssetOption,
    value: float,
    delta: float,
    gamma: float,
    tol: float,
    gamma_tol: float | None = None,
) -> None:
    checks = Checks()
    checks.close(option.npv(), value, tol, "value")
    checks.close(option.delta(), delta, tol, "delta")
    checks.close(option.gamma(), gamma, tol if gamma_tol is None else gamma_tol, "gamma")
    checks.done()


def test_fdm_heston_variance_mesher() -> None:
    today = date(22, Month.February, 2018)
    dc = Actual365Fixed()
    set_evaluation_date(today)
    process = heston_process(flat_rate(0.02, dc), flat_rate(0.02, dc), 100.0, 0.09, 1.0, 0.09, 0.2, -0.5)
    mesher = FdmHestonVarianceMesher(5, process, 1.0)
    tol = 1e-6
    checks = Checks()
    expected = (0.0, 6.652314e-02, 9.000000e-02, 1.095781e-01, 2.563610e-01)
    for calculated, location in zip(mesher.locations().tolist(), expected, strict=True):
        checks.close(calculated, location, tol, "location")

    constant = LocalConstantVol(reference_date=today, volatility=2.5, day_counter=dc)
    constant_mesher = FdmHestonLocalVolatilityVarianceMesher(5, process, constant, 1.0)
    checks.close(constant_mesher.vola_estimate(), 2.5 * mesher.vola_estimate(), tol, "constant leverage")

    leverage_fct = _ParableLocalVolatility(today, 100.0, 0.01, dc)
    slv_mesher = FdmHestonLocalVolatilityVarianceMesher(5, process, leverage_fct, 0.5, 1, 0.01)
    initial_estimate = FdmHestonVarianceMesher(5, process, 0.5, 1, 0.01).vola_estimate()
    # The number is Mathematica's integral of alpha*((100*exp(vEst*x*sqrt(0.5)) - 100)^2 + 25) times the
    # normal density, from the quantile of 1% to that of 99%, where vEst is the initial estimate times the
    # leverage at the spot.
    leverage_average = 0.455881 / (1 - 0.02)
    estimate = 0.5 * (leverage_average + leverage_fct.local_vol_at_time(0, 100)) * initial_estimate
    checks.close(slv_mesher.vola_estimate(), estimate, 0.001, "leverage function")
    checks.done()


def test_fdm_heston_barrier_vs_black_scholes() -> None:
    dc = Actual365Fixed()
    today = date(28, Month.March, 2004)
    set_evaluation_date(today)
    market = Market(dc)
    analytic_engine = AnalyticBarrierEngine(market.process)
    checks = Checks()
    for barrier_name, barrier, rebate, type_name, strike, s, q, r, t, v in _HAUG:
        market.set(s, q, r, v)
        option = BarrierOption(
            BarrierType[barrier_name],
            barrier,
            rebate,
            PlainVanillaPayoff(OptionType[type_name], strike),
            EuropeanExercise(today + time_to_days(t, 365)),
        )
        v0 = v * v
        process = heston_process(
            market.risk_free_curve, market.dividend_curve, market.spot, v0, 1.0, v0, 0.005, 0.0
        )
        option.set_pricing_engine(
            FdHestonBarrierEngine(HestonModel(process), t_grid=200, x_grid=101, v_grid=3)
        )
        calculated = option.npv()
        option.set_pricing_engine(analytic_engine)
        expected = option.npv()
        checks.error(
            abs(calculated - expected) / expected, 0.0025, barrier_name, barrier, type_name, strike, t, v
        )
    checks.done()


def test_fdm_heston_barrier() -> None:
    process = _american_market_process()
    payoff = PlainVanillaPayoff(OptionType.Call, 100)
    option = BarrierOption(BarrierType.UpOut, 135, 0.0, payoff, EuropeanExercise(date(28, Month.March, 2005)))
    option.set_pricing_engine(FdHestonBarrierEngine(HestonModel(process), t_grid=50, x_grid=400, v_grid=100))
    _check_greeks(option, 9.1530, 0.5218, -0.0354, 0.01)


def test_fdm_heston_american() -> None:
    process = _american_market_process()
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Put, 100), AmericanExercise(date(28, Month.March, 2005))
    )
    option.set_pricing_engine(FdHestonVanillaEngine(HestonModel(process), t_grid=200, x_grid=100, v_grid=50))
    _check_greeks(option, 5.66032, -0.30065, 0.02202, 0.01)


def test_fdm_heston_ikonen_toivanen() -> None:
    """American puts of a paper.

    S. Ikonen, J. Toivanen: "Efficient numerical methods for pricing American options under stochastic volatility".
    """
    r_ts, q_ts = flat_rate(0.10, Actual360()), flat_rate(0.0, Actual360())
    set_evaluation_date(date(28, Month.March, 2004))
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Put, 10), AmericanExercise(date(26, Month.June, 2004))
    )
    checks = Checks()
    for spot, expected in ((8, 2.00000), (9, 1.10763), (10, 0.520038), (11, 0.213681), (12, 0.082046)):
        process = heston_process(r_ts, q_ts, float(spot), 0.0625, 5, 0.16, 0.9, 0.1)
        option.set_pricing_engine(FdHestonVanillaEngine(HestonModel(process), t_grid=100, x_grid=400))
        checks.close(option.npv(), expected, 0.001, "spot", spot)
    checks.done()


def test_fdm_heston_black_scholes() -> None:
    """Almost without volatility of the variance, the Heston model is that of Black and Scholes."""
    set_evaluation_date(date(28, Month.March, 2004))
    r_ts, q_ts = flat_rate(0.10, Actual360()), flat_rate(0.0, Actual360())
    vol_ts = flat_vol(0.25, r_ts.day_counter(), r_ts.reference_date())
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Put, 10), EuropeanExercise(date(26, Month.June, 2004))
    )
    tol = 0.0001
    checks = Checks()
    for spot in (8.0, 9.0, 10.0, 11.0, 12.0):
        option.set_pricing_engine(AnalyticEuropeanEngine(bs_process(spot, q_ts, r_ts, vol_ts)))
        expected = option.npv()
        model = HestonModel(heston_process(r_ts, q_ts, spot, 0.0625, 1, 0.0625, 0.0001, 0.0))
        for t_grid, scheme in ((100, FdmSchemeDesc.hundsdorfer()), (4000, FdmSchemeDesc.explicit_euler())):
            option.set_pricing_engine(
                FdHestonVanillaEngine(model, t_grid=t_grid, x_grid=400, v_grid=3, scheme_desc=scheme)
            )
            checks.close(option.npv(), expected, tol, "spot", spot, scheme.type.name)
    checks.done()


def test_fdm_heston_european_with_dividends() -> None:
    process = _american_market_process()
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Put, 100), AmericanExercise(date(28, Month.March, 2005))
    )
    dividends = dividend_vector([date(28, Month.September, 2004)], [5.0])
    option.set_pricing_engine(
        FdHestonVanillaEngine(HestonModel(process), dividends, t_grid=50, x_grid=100, v_grid=50)
    )
    _check_greeks(option, 7.38216, -0.397902, 0.027747, 0.01, gamma_tol=0.001)


def test_fdm_heston_convergence() -> None:
    """The models of a paper.

    K.J. in 't Hout, S. Foulon: "ADI finite difference schemes for option pricing in the Heston model with
    correlation".
    """
    values = (
        # kappa, theta, sigma, rho, r, q, t, strike
        (1.5, 0.04, 0.3, -0.9, 0.025, 0.0, 1.0, 100),
        (3.0, 0.12, 0.04, 0.6, 0.01, 0.04, 1.0, 100),
        (0.6067, 0.0707, 0.2928, -0.7571, 0.03, 0.0, 3.0, 100),
        (2.5, 0.06, 0.5, -0.1, 0.0507, 0.0469, 0.25, 100),
    )
    schemes = (
        FdmSchemeDesc.hundsdorfer(),
        FdmSchemeDesc.modified_craig_sneyd(),
        FdmSchemeDesc.modified_hundsdorfer(),
        FdmSchemeDesc.craig_sneyd(),
        FdmSchemeDesc.tr_bdf2(),
        FdmSchemeDesc.crank_nicolson(),
    )
    today = date(28, Month.March, 2004)
    set_evaluation_date(today)
    dc = Actual365Fixed()
    checks = Checks()
    for i, (kappa, theta, sigma, rho, r, q, t, strike) in enumerate(values):
        process = heston_process(flat_rate(r, dc), flat_rate(q, dc), 75.0, 0.04, kappa, theta, sigma, rho)
        exercise = EuropeanExercise(today + Period(int(t * 365), TimeUnit.Days))
        option = VanillaOption(PlainVanillaPayoff(OptionType.Call, strike), exercise)
        option.set_pricing_engine(AnalyticHestonEngine(HestonModel(process), 144))
        expected = option.npv()
        for scheme in schemes:
            option.set_pricing_engine(
                FdHestonVanillaEngine(
                    HestonModel(process),
                    t_grid=60,
                    x_grid=101,
                    v_grid=51,
                    damping_steps=0,
                    scheme_desc=scheme,
                )
            )
            # an error of 2% or of 0.002
            tolerance = max(0.02 * expected, 0.002)
            checks.close(option.npv(), expected, tolerance, "case", i, scheme.type.name, scheme.theta)
    checks.done()


@final
class _MinutesToExpiry(DayCounter):
    """Actual/365 (Fixed) for a day that is only so many minutes long."""

    def __init__(self, minutes: int) -> None:
        self._minutes = minutes

    def name(self) -> str:
        return f"Actual/365 (Fixed), {self._minutes} minutes a day"

    def year_fraction(
        self, d1: Date, d2: Date, ref_period_start: Date | None = None, ref_period_end: Date | None = None
    ) -> float:
        return (d2 - d1) * self._minutes / (24 * 60) / 365.0


def test_fdm_heston_intraday_pricing() -> None:
    """Gamma in the last hours of an option, from 15:00 until 17:15, a quarter of an hour before it expires.

    C++ has this case only when dates have a time of day. They have none here, so the option expires the day after,
    and the day counter of the curves says how long that is.
    """
    strike, risk_free_rate, dividend_yield = 36.0, 0.06, 0.0
    now = date(17, Month.May, 2014)
    set_evaluation_date(now)
    option = VanillaOption(PlainVanillaPayoff(OptionType.Put, strike), EuropeanExercise(now + 1))
    r_ts, q_ts = RelinkableYieldTermStructure(), RelinkableYieldTermStructure()
    v0 = 0.2
    process = heston_process(r_ts, q_ts, strike, v0, 1.0, v0, 0.0065, -0.75)
    option.set_pricing_engine(
        FdHestonVanillaEngine(HestonModel(process), t_grid=20, x_grid=100, v_grid=26, damping_steps=0)
    )
    gamma_expected = (1.46757, 1.54696, 1.6408, 1.75409, 1.89464, 2.07548, 2.32046, 2.67944, 3.28164, 4.64096)
    checks = Checks()
    for i, expected in enumerate(gamma_expected):
        minutes = 150 - i * 15
        day_counter = _MinutesToExpiry(minutes)
        r_ts.link_to(flat_rate(risk_free_rate, day_counter, now))
        q_ts.link_to(flat_rate(dividend_yield, day_counter, now))
        checks.close(option.gamma(), expected, 1e-4, minutes, "minutes before the end")
    checks.done()


def test_method_of_lines_and_cn() -> None:
    dc = Actual365Fixed()
    today = date(21, Month.February, 2018)
    set_evaluation_date(today)
    spot, v0 = 100.0, 0.09
    zero_curve = flat_rate(0.0, dc, today)
    model = HestonModel(heston_process(zero_curve, zero_curve, spot, v0, 1.0, v0, 0.4, -0.75))
    maturity = today + Period(3, TimeUnit.Months)
    payoff = PlainVanillaPayoff(OptionType.Put, spot)
    others = (FdmSchemeDesc.method_of_lines(), FdmSchemeDesc.crank_nicolson())
    checks = Checks()

    option = VanillaOption(payoff, AmericanExercise(maturity))
    option.set_pricing_engine(FdHestonVanillaEngine(model, t_grid=10, x_grid=21, v_grid=7))
    expected = option.npv()
    for scheme in others:
        option.set_pricing_engine(
            FdHestonVanillaEngine(model, t_grid=10, x_grid=21, v_grid=7, scheme_desc=scheme)
        )
        checks.close(option.npv(), expected, 0.005, "American", scheme.type.name)

    barrier_option = BarrierOption(BarrierType.DownOut, 85.0, 10.0, payoff, EuropeanExercise(maturity))
    barrier_option.set_pricing_engine(FdHestonBarrierEngine(model, t_grid=100, x_grid=31, v_grid=11))
    expected = barrier_option.npv()
    for scheme in others:
        barrier_option.set_pricing_engine(
            FdHestonBarrierEngine(model, t_grid=100, x_grid=31, v_grid=11, scheme_desc=scheme)
        )
        checks.close(barrier_option.npv(), expected, 0.01, "barrier", scheme.type.name)
    checks.done()


def test_spurious_oscillations() -> None:
    """Gamma jumps from point to point with some schemes and not with others."""
    dc = Actual365Fixed()
    today = date(7, Month.June, 2018)
    set_evaluation_date(today)
    spot, v0 = 100.0, 0.005
    r_ts, q_ts = flat_rate(0.0, dc, today), flat_rate(0.1, dc, today)
    process = heston_process(r_ts, q_ts, spot, v0, 1.0, 0.005, 0.4, -0.75)
    engine = FdHestonVanillaEngine(
        HestonModel(process), t_grid=6, x_grid=200, v_grid=13, scheme_desc=FdmSchemeDesc.tr_bdf2()
    )
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Call, spot), EuropeanExercise(today + Period(1, TimeUnit.Years))
    )
    option.setup_arguments(engine.get_arguments())
    checks = Checks()
    for name, scheme, spurious in (
        ("Craig-Sneyd", FdmSchemeDesc.craig_sneyd(), True),
        ("Hundsdorfer", FdmSchemeDesc.hundsdorfer(), True),
        ("modified Hundsdorfer", FdmSchemeDesc.modified_hundsdorfer(), True),
        ("Douglas", FdmSchemeDesc.douglas(), True),
        ("Crank-Nicolson", FdmSchemeDesc.crank_nicolson(), True),
        ("implicit", FdmSchemeDesc.implicit_euler(), False),
        ("TR-BDF2", FdmSchemeDesc.tr_bdf2(), False),
    ):
        solver = FdmHestonSolver(process, engine.get_solver_desc(1.0), scheme)
        gammas: list[float] = []
        x = 99.0
        while x < 101.001:
            gammas.append(solver.gamma_at(x, v0))
            x += 0.1
        assert len(gammas) == 21
        assert all(map(math.isfinite, gammas))
        maximum = max(abs(b - a) for a, b in pairwise(gammas))
        checks.that((maximum > 0.01) == spurious, name, "largest jump", maximum)
    checks.done()


class _OptionSpec(NamedTuple):
    spot: float
    strike: float
    maturity_in_days: int
    r: float
    q: float
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float


def test_american_call_put_parity() -> None:
    """A call has the value of a put in another Heston model, where spot and strike have changed places.

    A. Battauz, M. De Donno, A. Sbuelz: "The put-call symmetry for American options in the Heston
    stochastic volatility model".
    """
    dc = Actual365Fixed()
    today = date(15, Month.April, 2022)
    set_evaluation_date(today)

    def npv(option_type: OptionType, spec: _OptionSpec) -> float:
        maturity = today + Period(spec.maturity_in_days, TimeUnit.Days)
        process = heston_process(
            flat_rate(spec.r, dc),
            flat_rate(spec.q, dc),
            spec.spot,
            spec.v0,
            spec.kappa,
            spec.theta,
            spec.sigma,
            spec.rho,
        )
        option = VanillaOption(
            PlainVanillaPayoff(option_type, spec.strike), AmericanExercise(today, maturity)
        )
        time_steps_per_year = 50
        t_grid = int(dc.year_fraction(today, maturity) * time_steps_per_year)
        option.set_pricing_engine(
            FdHestonVanillaEngine(HestonModel(process), t_grid=t_grid, x_grid=200, v_grid=25)
        )
        return option.npv()

    checks = Checks()
    for call in (
        _OptionSpec(100.0, 90.0, 365, 0.02, 0.15, 0.25, 1.0, 0.09, 0.5, -0.75),
        _OptionSpec(100.0, 90.0, 365, 0.05, 0.20, 0.5, 1.0, 0.05, 0.75, -0.9),
    ):
        kappa = call.kappa - call.sigma * call.rho
        put = _OptionSpec(
            spot=call.strike,
            strike=call.spot,
            maturity_in_days=call.maturity_in_days,
            r=call.q,
            q=call.r,
            v0=call.v0,
            kappa=kappa,
            theta=call.kappa * call.theta / kappa,
            sigma=call.sigma,
            rho=-call.rho,
        )
        checks.close(npv(OptionType.Put, put), npv(OptionType.Call, call), 0.025, call)
    checks.done()
