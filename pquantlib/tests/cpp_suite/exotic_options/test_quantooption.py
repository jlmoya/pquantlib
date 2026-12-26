"""Quanto options: vanilla, forward-starting, with barriers, and by finite differences.

# C++ parity: test-suite/quantooption.cpp (v1.44.1).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

from pquantlib.cashflows.dividend import dividend_vector
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.experimental.barrieroption.quanto_double_barrier_option import QuantoDoubleBarrierOption
from pquantlib.instruments.barrier_option import BarrierOptionArguments, BarrierType
from pquantlib.instruments.double_barrier_option import DoubleBarrierOptionArguments, DoubleBarrierType
from pquantlib.instruments.forward_vanilla_option import ForwardOptionArguments
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.instruments.quanto_barrier_option import QuantoBarrierOption
from pquantlib.instruments.quanto_forward_vanilla_option import QuantoForwardVanillaOption
from pquantlib.instruments.quanto_vanilla_option import QuantoVanillaOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.methods.finitedifferences.meshers.fdm_black_scholes_mesher import FdmBlackScholesMesher
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.utilities.fdm_quanto_helper import FdmQuantoHelper
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.option import OptionArguments
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_barrier_engine import AnalyticBarrierEngine
from pquantlib.pricingengines.barrier.analytic_double_barrier_engine import AnalyticDoubleBarrierEngine
from pquantlib.pricingengines.forward.forward_performance_vanilla_engine import (
    ForwardPerformanceVanillaEngine,
)
from pquantlib.pricingengines.forward.forward_vanilla_engine import ForwardVanillaEngine
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.quanto.quanto_engine import QuantoEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import FdHestonVanillaEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.local_constant_vol import LocalConstantVol
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate, flat_vol, time_to_days
from ._tools import Checks, Market, analytic_greeks, evaluation_date, numerical_greeks, quote_slope

_ForwardRow = tuple[
    OptionType, float, float, float, float, float, float, float, float, float, float, float, float
]


class _QuantoMarket(Market):
    """The market of the underlying and, behind quotes too, the one of the exchange rate."""

    def __init__(self, day_counter: DayCounter, today: Date | None = None) -> None:
        super().__init__(day_counter, today)
        self.fx_rate, self.fx_vol, self.correlation = SimpleQuote(0.0), SimpleQuote(0.0), SimpleQuote(0.0)
        self.fx_curve = flat_rate(self.fx_rate, day_counter, today)
        self.fx_volatility = flat_vol(self.fx_vol, day_counter, today)

    def set_fx(self, rate: float, vol: float, correlation: float) -> None:
        self.fx_rate.set_value(rate)
        self.fx_vol.set_value(vol)
        self.correlation.set_value(correlation)

    def engine[ArgsT: OptionArguments](
        self,
        arguments: ArgsT,
        engine_factory: Callable[[GeneralizedBlackScholesProcess], GenericEngine[ArgsT, OneAssetOptionResults]],
    ) -> QuantoEngine[ArgsT]:
        return QuantoEngine(
            self.process, self.fx_curve, self.fx_volatility, self.correlation, arguments, engine_factory
        )


def test_values() -> None:
    values = [
        # The data below are from "Option pricing formulas", E.G. Haug, McGraw-Hill 1998
        # type, strike,  spot,  div, rate,   t, vol, fx risk-free rate, fx volatility, correlation,
        # result, tol
        # "Option pricing formulas", pag 105-106
        (OptionType.Call, 105.0, 100.0, 0.04, 0.08, 0.5, 0.2, 0.05, 0.10, 0.3, 5.3280 / 1.5, 1.0e-4),
        # "Option pricing formulas", VBA code
        (OptionType.Put, 105.0, 100.0, 0.04, 0.08, 0.5, 0.2, 0.05, 0.10, 0.3, 8.1636, 1.0e-4),
    ]
    today = evaluation_date()
    market = _QuantoMarket(Actual360(), today)
    engine = market.engine(OptionArguments(), AnalyticEuropeanEngine)
    checks = Checks()
    for option_type, strike, s, q, r, t, v, fxr, fxv, corr, result, tol in values:
        market.set(s, q, r, v)
        market.set_fx(fxr, fxv, corr)
        option = QuantoVanillaOption(
            PlainVanillaPayoff(option_type, strike), EuropeanExercise(today + time_to_days(t))
        )
        option.set_pricing_engine(engine)
        checks.close(option.npv(), result, tol, option_type.name)
    checks.done()


def _check_greeks(
    market: _QuantoMarket, option: QuantoVanillaOption | QuantoForwardVanillaOption, checks: Checks, *context: object
) -> None:
    greeks = ("delta", "gamma", "theta", "rho", "dividend_rho", "vega")
    quanto_greeks = ("qrho", "qvega", "qlambda")
    r_rates = (0.01, 0.05, 0.15)
    vols = (0.11, 1.20)
    for u, q, r, v, fxr, fxv, corr in itertools.product(
        (100.0,), (0.04, 0.05), r_rates, vols, r_rates, vols, (0.10, 0.90)
    ):
        market.set(u, q, r, v)
        market.set_fx(fxr, fxv, corr)
        value = option.npv()
        calculated = analytic_greeks(option, greeks + quanto_greeks)
        if value > u * 1.0e-5:
            expected = numerical_greeks(option, market, greeks)
            expected["qrho"] = quote_slope(option, market.fx_rate)
            expected["qvega"] = quote_slope(option, market.fx_vol)
            expected["qlambda"] = quote_slope(option, market.correlation)
            checks.greeks(
                calculated, expected, *context, q, r, v, fxr, fxv, corr, reference=u, tolerance=1.0e-5
            )


def test_greeks() -> None:
    today = evaluation_date()
    market = _QuantoMarket(Actual360())
    engine = market.engine(OptionArguments(), AnalyticEuropeanEngine)
    exercise = EuropeanExercise(today + Period(2, TimeUnit.Years))
    checks = Checks()
    for option_type, strike in itertools.product(
        (OptionType.Call, OptionType.Put), (50.0, 99.5, 100.0, 100.5, 150.0)
    ):
        option = QuantoVanillaOption(PlainVanillaPayoff(option_type, strike), exercise)
        option.set_pricing_engine(engine)
        _check_greeks(market, option, checks, option_type.name, strike)
    checks.done()


def _check_forward_values(values: list[_ForwardRow], engine_type: type[ForwardVanillaEngine]) -> None:
    today = evaluation_date()
    market = _QuantoMarket(Actual360(), today)
    engine = market.engine(
        ForwardOptionArguments(), lambda process: engine_type(process, AnalyticEuropeanEngine)
    )
    checks = Checks()
    for option_type, moneyness, s, q, r, start, t, v, fxr, fxv, corr, result, tol in values:
        market.set(s, q, r, v)
        market.set_fx(fxr, fxv, corr)
        option = QuantoForwardVanillaOption(
            moneyness,
            today + time_to_days(start),
            PlainVanillaPayoff(option_type, 0.0),
            EuropeanExercise(today + time_to_days(t)),
        )
        option.set_pricing_engine(engine)
        checks.close(option.npv(), result, tol, option_type.name, start)
    checks.done()


def test_forward_values() -> None:
    values: list[_ForwardRow] = [
        # type, moneyness,  spot,  div, risk-free rate, reset, maturity,  vol, fx risk-free rate, fx vol,
        # corr,     result, tol
        # reset=0.0, quanto (not-forward) options
        (OptionType.Call, 1.05, 100.0, 0.04, 0.08, 0.00, 0.5, 0.20, 0.05, 0.10, 0.3, 5.3280 / 1.5, 1.0e-4),
        (OptionType.Put, 1.05, 100.0, 0.04, 0.08, 0.00, 0.5, 0.20, 0.05, 0.10, 0.3, 8.1636, 1.0e-4),
        # reset!=0.0, quanto-forward options (cursory checked against FinCAD 7)
        (OptionType.Call, 1.05, 100.0, 0.04, 0.08, 0.25, 0.5, 0.20, 0.05, 0.10, 0.3, 2.0171, 1.0e-4),
        (OptionType.Put, 1.05, 100.0, 0.04, 0.08, 0.25, 0.5, 0.20, 0.05, 0.10, 0.3, 6.7296, 1.0e-4),
    ]
    _check_forward_values(values, ForwardVanillaEngine)


def test_forward_greeks() -> None:
    today = evaluation_date()
    market = _QuantoMarket(Actual360())
    engine = market.engine(
        ForwardOptionArguments(), lambda process: ForwardVanillaEngine(process, AnalyticEuropeanEngine)
    )
    exercise = EuropeanExercise(today + Period(2, TimeUnit.Years))
    checks = Checks()
    for option_type, moneyness, start_month in itertools.product(
        (OptionType.Call, OptionType.Put), (0.9, 1.0, 1.1), (6, 9)
    ):
        option = QuantoForwardVanillaOption(
            moneyness, today + Period(start_month, TimeUnit.Months), PlainVanillaPayoff(option_type, 0.0), exercise
        )
        option.set_pricing_engine(engine)
        _check_greeks(market, option, checks, option_type.name, moneyness, start_month)
    checks.done()


def test_forward_performance_values() -> None:
    values: list[_ForwardRow] = [
        # type, moneyness,  spot,  div, risk-free rate, reset, maturity,  vol, fx risk-free rate, fx vol,
        # corr,     result, tol
        # reset=0.0, quanto-(not-forward)-performance options
        # exactly one hundredth of the non-performance version
        (OptionType.Call, 1.05, 100.0, 0.04, 0.08, 0.00, 0.5, 0.20, 0.05, 0.10, 0.3, 5.3280 / 150, 1.0e-4),
        (OptionType.Put, 1.05, 100.0, 0.04, 0.08, 0.00, 0.5, 0.20, 0.05, 0.10, 0.3, 0.0816, 1.0e-4),
        # reset!=0.0, quanto-forward-performance options (roughly one hundredth of the non-performance
        # version)
        (OptionType.Call, 1.05, 100.0, 0.04, 0.08, 0.25, 0.5, 0.20, 0.05, 0.10, 0.3, 0.0201, 1.0e-4),
        (OptionType.Put, 1.05, 100.0, 0.04, 0.08, 0.25, 0.5, 0.20, 0.05, 0.10, 0.3, 0.0672, 1.0e-4),
    ]
    _check_forward_values(values, ForwardPerformanceVanillaEngine)


def test_barrier_values() -> None:
    # barrier_type, barrier, rebate, type, spot, strike, q, r, T, vol, fx risk-free rate, fx vol, corr, result, tol
    values = [
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Call, 100, 90,
         0.04, 0.0212, 0.50, 0.25, 0.05, 0.2, 0.3, 8.247, 0.5),
        (BarrierType.DownOut, 95.0, 3.0, OptionType.Put, 100, 90,
         0.04, 0.0212, 0.50, 0.25, 0.05, 0.2, 0.3, 2.274, 0.5),
        (BarrierType.DownIn, 95.0, 0, OptionType.Put, 100, 90,
         0.04, 0.0212, 0.50, 0.25, 0.05, 0.2, 0.3, 2.85, 0.5),
    ]  # fmt: skip
    today = evaluation_date()
    market = _QuantoMarket(Actual360(), today)
    engine = market.engine(BarrierOptionArguments(), AnalyticBarrierEngine)
    checks = Checks()
    for barrier_type, barrier, rebate, option_type, s, strike, q, r, t, v, fxr, fxv, corr, result, tol in values:
        market.set(s, q, r, v)
        market.set_fx(fxr, fxv, corr)
        option = QuantoBarrierOption(
            barrier_type,
            barrier,
            rebate,
            PlainVanillaPayoff(option_type, strike),
            EuropeanExercise(today + time_to_days(t)),
        )
        option.set_pricing_engine(engine)
        checks.close(option.npv(), result, tol, barrier_type.name, option_type.name)
    checks.done()


def test_fdm_quanto_helper() -> None:
    dc = Actual360()
    today = Date.from_ymd(22, Month.April, 2019)
    s = 100.0
    domestic_r = 0.1
    foreign_r = 0.2
    q = 0.3
    vol = 0.3
    fx_vol = 0.2
    exch_rate_atm_level = 1.0
    equity_fx_correlation = -0.75

    market = Market(dc, today, spot=s, q=q, r=domestic_r, vol=vol)
    quanto_helper = FdmQuantoHelper(
        market.risk_free_curve,
        flat_rate(foreign_r, dc, today),
        flat_vol(fx_vol, dc, today),
        equity_fx_correlation,
        exch_rate_atm_level,
    )
    expected_quanto_adj = domestic_r - foreign_r + equity_fx_correlation * vol * fx_vol
    tol = 1e-10
    assert abs(quanto_helper.quanto_adjustment(vol, 0.0, 1.0) - expected_quanto_adj) <= tol

    maturity_time = dc.year_fraction(today, today + Period(6, TimeUnit.Months))
    eps = 0.0002
    scaling_factor = 1.25
    mesher = FdmBlackScholesMesher(
        3,
        market.process,
        maturity_time,
        s,
        eps=eps,
        scale_factor=scaling_factor,
        quanto_helper=quanto_helper,
    )
    norm_inv_eps = InverseCumulativeNormal()(1 - eps)
    sigma_sqrt_t = vol * math.sqrt(maturity_time)
    q_quanto = q + expected_quanto_adj
    expected_drift_rate = domestic_r - q_quanto
    log_fwd = math.log(s) + expected_drift_rate * maturity_time
    x_min = log_fwd - sigma_sqrt_t * norm_inv_eps * scaling_factor
    x_max = math.log(s) + sigma_sqrt_t * norm_inv_eps * scaling_factor
    locations = mesher.locations()
    assert abs(locations[0] - x_min) <= tol
    assert abs(locations[-1] - x_max) <= tol


def test_pde_option_values() -> None:
    dc = Actual360()
    today = Date.from_ymd(21, Month.April, 2019)
    # type, strike, spot, div, domestic rate, t, vol, foreign rate, fx vol, correlation
    values = [
        (OptionType.Call, 105.0, 100.0, 0.04, 0.08, 0.5, 0.2, 0.05, 0.10, 0.3),
        (OptionType.Call, 100.0, 100.0, 0.16, 0.08, 0.25, 0.15, 0.05, 0.20, -0.3),
        (OptionType.Call, 105.0, 100.0, 0.04, 0.08, 0.5, 0.2, 0.05, 0.10, 0.3),
        (OptionType.Put, 105.0, 100.0, 0.04, 0.08, 0.5, 0.2, 0.05, 0.10, 0.3),
        (OptionType.Call, 0.0, 100.0, 0.04, 0.08, 0.3, 0.3, 0.05, 0.10, 0.75),
    ]
    # C++ lists gamma and theta too, but compares delta for them: with these time steps they are further off than its
    # limit. tests/pricingengines/vanilla/test_fd_quanto_greeks_reference.py has their values in C++.
    tolerance = {"npv": 2e-4, "delta": 1e-4}
    checks = Checks()
    for option_type, strike, s, q, r, t, v, fxr, fxv, corr in values:
        market = _QuantoMarket(dc, today)
        market.set(s, q, r, v)
        market.set_fx(fxr, fxv, corr)
        quanto_helper = FdmQuantoHelper(market.risk_free_curve, market.fx_curve, market.fx_volatility, corr, 1.0)
        option = VanillaOption(
            PlainVanillaPayoff(option_type, strike), EuropeanExercise(today + time_to_days(t))
        )
        option.set_pricing_engine(
            FdBlackScholesVanillaEngine(market.process, int(t * 200), 500, 1, quanto_helper=quanto_helper)
        )
        calculated = analytic_greeks(option, tolerance)
        option.set_pricing_engine(market.engine(OptionArguments(), AnalyticEuropeanEngine))
        expected = analytic_greeks(option, tolerance)
        for name, tol in tolerance.items():
            checks.close(calculated[name], expected[name], tol, name, option_type.name, strike, q, t, v, fxv, corr)
    checks.done()


def test_american_quanto_option() -> None:
    dc = Actual365Fixed()
    today = Date.from_ymd(21, Month.April, 2019)
    maturity = today + Period(9, TimeUnit.Months)
    domestic_r = 0.025
    foreign_r = 0.075
    vol = 0.3
    fx_vol = 0.15
    exch_rate_atm_level = 1.0
    equity_fx_correlation = -0.75
    market = Market(dc, today, spot=100.0, q=0.03, r=domestic_r, vol=vol)
    quanto_helper = FdmQuantoHelper(
        market.risk_free_curve,
        flat_rate(foreign_r, dc, today),
        flat_vol(fx_vol, dc, today),
        equity_fx_correlation,
        exch_rate_atm_level,
    )
    dividends = dividend_vector([today + Period(6, TimeUnit.Months)], [8.0])
    option = VanillaOption(PlainVanillaPayoff(OptionType.Call, 105.0), AmericanExercise(maturity))
    tol = 1e-4
    expected = 8.90611734
    checks = Checks()

    def black_scholes_npv(local_vol: bool) -> float:
        option.set_pricing_engine(
            FdBlackScholesVanillaEngine(
                market.process,
                100,
                400,
                1,
                local_vol=local_vol,
                dividends=dividends,
                quanto_helper=quanto_helper,
            )
        )
        return option.npv()

    # C++ means the second one to use the local volatility, but its engine is the same as the first.
    bs_calculated = black_scholes_npv(local_vol=False)
    local_vol_calculated = black_scholes_npv(local_vol=True)
    checks.close(bs_calculated, expected, tol, "Black-Scholes-Merton")
    checks.close(local_vol_calculated, expected, tol, "local volatility")
    checks.close(bs_calculated, local_vol_calculated, 1e-6, "Black-Scholes-Merton and local volatility")

    v0 = vol * vol
    kappa = 1.0
    theta = v0
    sigma = 1e-4
    rho = 0.0

    def heston_npv(scale: float, leverage: LocalConstantVol | None) -> float:
        model = HestonModel(
            HestonProcess(
                risk_free_rate=market.risk_free_curve,
                dividend_yield=market.dividend_curve,
                s0=market.spot,
                v0=scale * v0,
                kappa=kappa,
                theta=scale * theta,
                sigma=sigma,
                rho=rho,
            )
        )
        option.set_pricing_engine(
            FdHestonVanillaEngine(
                model,
                dividends,
                quanto_helper,
                100,
                400,
                3,
                1,
                scheme_desc=FdmSchemeDesc.hundsdorfer(),
                leverage_fct=leverage,
            )
        )
        return option.npv()

    checks.close(heston_npv(1.0, None), expected, tol, "Heston")
    local_const_vol = LocalConstantVol(reference_date=today, volatility=2.0, day_counter=dc)
    checks.close(heston_npv(0.25, local_const_vol), expected, tol, "Heston local volatility")
    checks.done()


def test_double_barrier_values() -> None:
    values = [
        # barrierType,           bar.lo, bar.hi, rebate,         type, spot,  strk,    q,   r,    T,  vol,
        # fx rate, fx vol, corr, result, tol
        (DoubleBarrierType.KnockOut, 50.0, 150.0, 0, OptionType.Call, 100, 100.0, 0.00, 0.1, 0.25,
         0.15, 0.05, 0.2, 0.3, 3.4623, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, 0, OptionType.Call, 100, 100.0, 0.00, 0.1, 0.50,
         0.15, 0.05, 0.2, 0.3, 0.5236, 1.0e-4),
        (DoubleBarrierType.KnockOut, 90.0, 110.0, 0, OptionType.Put, 100, 100.0, 0.00, 0.1, 0.25, 0.15,
         0.05, 0.2, 0.3, 1.1320, 1.0e-4),
        (DoubleBarrierType.KnockIn, 80.0, 120.0, 0, OptionType.Call, 100, 102.0, 0.00, 0.1, 0.25, 0.25,
         0.05, 0.2, 0.3, 2.6313, 1.0e-4),
        (DoubleBarrierType.KnockIn, 80.0, 120.0, 0, OptionType.Call, 100, 102.0, 0.00, 0.1, 0.50, 0.15,
         0.05, 0.2, 0.3, 1.9305, 1.0e-4),
    ]
    today = evaluation_date()
    market = _QuantoMarket(Actual360(), today)
    engine = market.engine(DoubleBarrierOptionArguments(), AnalyticDoubleBarrierEngine)
    checks = Checks()
    for (
        barrier_type, barrier_lo, barrier_hi, rebate, option_type, s, strike, q, r, t, v, fxr, fxv, corr, result, tol,
    ) in values:  # fmt: skip
        market.set(s, q, r, v)
        market.set_fx(fxr, fxv, corr)
        option = QuantoDoubleBarrierOption(
            barrier_type,
            barrier_lo,
            barrier_hi,
            rebate,
            PlainVanillaPayoff(option_type, strike),
            EuropeanExercise(today + time_to_days(t)),
        )
        option.set_pricing_engine(engine)
        checks.close(option.npv(), result, tol, barrier_type.name, barrier_lo, option_type.name, t)
    checks.done()
