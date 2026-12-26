"""Forward-starting options and their performance form.

# C++ parity: test-suite/forwardoption.cpp (v1.44.1).
"""

from __future__ import annotations

import itertools
import math

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.forward_vanilla_option import ForwardVanillaOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.forward.analytic_heston_forward_european_engine import (
    AnalyticHestonForwardEuropeanEngine,
)
from pquantlib.pricingengines.forward.forward_performance_vanilla_engine import (
    ForwardPerformanceVanillaEngine,
)
from pquantlib.pricingengines.forward.forward_vanilla_engine import ForwardVanillaEngine
from pquantlib.pricingengines.forward.mc_forward_european_bs_engine import MakeMCForwardEuropeanBSEngine
from pquantlib.pricingengines.forward.mc_forward_european_heston_engine import (
    MakeMCForwardEuropeanHestonEngine,
)
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..utilities import relative_error, time_to_days
from ._tools import Checks, Market, analytic_greeks, evaluation_date, numerical_greeks

_Row = tuple[OptionType, float, float, float, float, float, float, float, float, float]


def _check_values(values: list[_Row], engine_type: type[ForwardVanillaEngine]) -> None:
    today = evaluation_date()
    market = Market(Actual360(), today)
    engine = engine_type(market.process, AnalyticEuropeanEngine)
    checks = Checks()
    for option_type, moneyness, s, q, r, start, t, v, result, tol in values:
        market.set(s, q, r, v)
        option = ForwardVanillaOption(
            moneyness,
            today + time_to_days(start),
            PlainVanillaPayoff(option_type, 0.0),
            EuropeanExercise(today + time_to_days(t)),
        )
        option.set_pricing_engine(engine)
        checks.close(option.npv(), result, tol, option_type.name)
    checks.done()


def _check_greeks(engine_type: type[ForwardVanillaEngine]) -> None:
    greeks = ("delta", "gamma", "theta", "rho", "dividend_rho", "vega")
    today = evaluation_date()
    market = Market(Actual360())
    engine = engine_type(market.process, AnalyticEuropeanEngine)
    markets = list(itertools.product([100.0], [0.04, 0.05, 0.06], [0.01, 0.05, 0.15], [0.11, 0.50, 1.20]))
    checks = Checks()
    for option_type, moneyness, length, start_month in itertools.product(
        (OptionType.Call, OptionType.Put), (0.9, 1.0, 1.1), (1, 2), (6, 9)
    ):
        option = ForwardVanillaOption(
            moneyness,
            today + Period(start_month, TimeUnit.Months),
            PlainVanillaPayoff(option_type, 0.0),
            EuropeanExercise(today + Period(length, TimeUnit.Years)),
        )
        option.set_pricing_engine(engine)
        for u, q, r, v in markets:
            market.set(u, q, r, v)
            value = option.npv()
            calculated = analytic_greeks(option, greeks)
            if value > u * 1.0e-5:
                expected = numerical_greeks(option, market, greeks)
                context = (option_type.name, moneyness, length, start_month, q, r, v)
                checks.greeks(calculated, expected, *context, reference=u, tolerance=1.0e-5)
    checks.done()


def test_values() -> None:
    values: list[_Row] = [
        # The data below are from "Option pricing formulas", E.G. Haug, McGraw-Hill 1998
        # type, moneyness, spot,  div, rate,start,   t,  vol, result, tol
        # "Option pricing formulas", pag. 37
        (OptionType.Call, 1.1, 60.0, 0.04, 0.08, 0.25, 1.0, 0.30, 4.4064, 1.0e-4),
        # "Option pricing formulas", VBA code
        (OptionType.Put, 1.1, 60.0, 0.04, 0.08, 0.25, 1.0, 0.30, 8.2971, 1.0e-4),
    ]
    _check_values(values, ForwardVanillaEngine)


def test_performance_values() -> None:
    values: list[_Row] = [
        # The data below are the performance equivalent of the forward options tested above and taken from
        # "Option pricing formulas", E.G. Haug, McGraw-Hill 1998
        # type, moneyness, spot,  div, rate,start, maturity,  vol,                       result, tol
        (OptionType.Call, 1.1, 60.0, 0.04, 0.08, 0.25, 1.0, 0.30, 4.4064 / 60 * math.exp(-0.04 * 0.25),
         1.0e-4),
        (OptionType.Put, 1.1, 60.0, 0.04, 0.08, 0.25, 1.0, 0.30, 8.2971 / 60 * math.exp(-0.04 * 0.25),
         1.0e-4),
    ]
    _check_values(values, ForwardPerformanceVanillaEngine)


def test_greeks() -> None:
    _check_greeks(ForwardVanillaEngine)


def test_performance_greeks() -> None:
    _check_greeks(ForwardPerformanceVanillaEngine)


def test_greeks_initialization() -> None:
    """What the wrapped engine does not calculate, the forward engine does not make up."""

    def binomial_engine(process: GeneralizedBlackScholesProcess) -> BinomialVanillaEngine:
        return BinomialVanillaEngine(process, 300)

    today = evaluation_date()
    market = Market(Actual360(), spot=100.0, q=0.04, r=0.01, vol=0.11)
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    payoff = PlainVanillaPayoff(OptionType.Call, 0.0)
    option = ForwardVanillaOption(0.9, today + Period(6, TimeUnit.Months), payoff, exercise)
    option.set_pricing_engine(ForwardVanillaEngine(market.process, binomial_engine))
    control = VanillaOption(payoff, exercise)
    control.set_pricing_engine(binomial_engine(market.process))

    refused: list[str] = []
    for greek in ("delta", "rho", "dividend_rho", "vega"):
        try:
            getattr(control, greek)()
        except LibraryException:
            refused.append(greek)
            with pytest.raises(LibraryException, match="not provided"):
                getattr(option, greek)()
    assert refused == ["rho", "dividend_rho", "vega"]


def test_mc_prices() -> None:
    time_steps = 100
    number_of_samples = 5000
    mc_seed = 42
    s = 100.0
    today = evaluation_date()
    market = Market(Actual360(), spot=s, q=0.04, r=0.01, vol=0.11)
    analytic_engine = ForwardVanillaEngine(market.process, AnalyticEuropeanEngine)
    mc_engine = (
        MakeMCForwardEuropeanBSEngine(market.process)
        .with_steps(time_steps)
        .with_samples(number_of_samples)
        .with_seed(mc_seed)
        .engine()
    )
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    reset = today + Period(6, TimeUnit.Months)
    payoff = PlainVanillaPayoff(OptionType.Call, 0.0)
    checks = Checks()
    for moneyness, tol in ((0.8, 0.002), (0.9, 0.001), (1.0, 0.0006), (1.1, 5e-4), (1.2, 5e-4)):
        option = ForwardVanillaOption(moneyness, reset, payoff, exercise)
        option.set_pricing_engine(analytic_engine)
        analytic_price = option.npv()
        option.set_pricing_engine(mc_engine)
        mc_price = option.npv()
        checks.error(relative_error(analytic_price, mc_price, s), tol, moneyness, analytic_price, mc_price)
    checks.done()


def _heston_process(
    market: Market, *, v0: float, kappa: float, theta: float, sigma: float, rho: float
) -> HestonProcess:
    return HestonProcess(
        risk_free_rate=market.risk_free_curve,
        dividend_yield=market.dividend_curve,
        s0=market.spot,
        v0=v0,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
    )


@pytest.mark.parametrize(
    ("option_type", "mc_forward_start_tolerance", "tol"),
    [
        (OptionType.Call, (7e-4, 8e-4, 6e-4, 5e-4, 5e-4), (9e-4, 9e-4, 6e-4, 5e-4, 5e-4)),
        (OptionType.Put, (6e-4, 5e-4, 6e-4, 0.001, 0.001), (6e-4, 5e-4, 8e-4, 0.002, 0.002)),
    ],
)
def test_heston_mc_prices(
    option_type: OptionType, mc_forward_start_tolerance: tuple[float, ...], tol: tuple[float, ...]
) -> None:
    analytic_tolerance = 5e-4
    time_steps = 50
    number_of_samples = 4095
    mc_seed = 42
    sigma_bs = 0.245
    s = 100.0
    rho = -0.93
    moneynesses = (0.8, 0.9, 1.0, 1.1, 1.2)
    today = evaluation_date()
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    payoff = PlainVanillaPayoff(option_type, 0.0)
    market = Market(Actual360(), spot=s, q=0.04, r=0.01, vol=sigma_bs)
    checks = Checks()

    def mc_engine_of(process: HestonProcess) -> PricingEngine:
        return (
            MakeMCForwardEuropeanHestonEngine(process, LowDiscrepancy)
            .with_steps(time_steps)
            .with_samples(number_of_samples)
            .with_seed(mc_seed)
            .engine()
        )

    # Test 1: Set up an equivalent flat Heston and compare to analytical BS pricing
    reset = today + Period(6, TimeUnit.Months)
    analytic_engine = ForwardVanillaEngine(market.process, AnalyticEuropeanEngine)
    mc_engine = mc_engine_of(
        _heston_process(market, v0=sigma_bs * sigma_bs, kappa=1e-8, theta=sigma_bs * sigma_bs, sigma=1e-8, rho=rho)
    )
    for moneyness, tolerance in zip(moneynesses, mc_forward_start_tolerance, strict=True):
        option = ForwardVanillaOption(moneyness, reset, payoff, exercise)
        option.set_pricing_engine(analytic_engine)
        analytic_price = option.npv()
        option.set_pricing_engine(mc_engine)
        mc_price = option.npv()
        error = relative_error(analytic_price, mc_price, s)
        checks.error(error, tolerance, "flat Heston", moneyness, analytic_price, mc_price)

    # Test 2: Using an arbitrary Heston model, check that prices match semi-analytical
    # Heston prices when reset date is t=0
    smile_process = _heston_process(market, v0=sigma_bs * sigma_bs, kappa=1.0, theta=0.08, sigma=0.39, rho=rho)
    analytic_heston_engine = AnalyticHestonEngine(HestonModel(smile_process), 96)
    mc_smile_engine = mc_engine_of(smile_process)
    forward_heston_engine = AnalyticHestonForwardEuropeanEngine(smile_process)
    for moneyness, tolerance in zip(moneynesses, tol, strict=True):
        vanilla = VanillaOption(PlainVanillaPayoff(option_type, s * moneyness), exercise)
        vanilla.set_pricing_engine(analytic_heston_engine)
        analytic_price = vanilla.npv()
        forward = ForwardVanillaOption(moneyness, today, payoff, exercise)
        forward.set_pricing_engine(mc_smile_engine)
        mc_price = forward.npv()
        error = relative_error(analytic_price, mc_price, s)
        checks.error(error, tolerance, "Heston", moneyness, analytic_price, mc_price)

        # T=0, testing the Analytic Pricer's T=0 analytical solution
        forward.set_pricing_engine(forward_heston_engine)
        heston_price = forward.npv()
        error = relative_error(analytic_price, heston_price, s)
        checks.error(error, analytic_tolerance, "analytic", moneyness, analytic_price, heston_price)
    checks.done()


@pytest.mark.parametrize(("option_type", "tol"), [
    # moneyness 0.8, 1.0 and 1.2, without and with control variate. C++ steps over 1.0 when it runs through the limits.
    (OptionType.Call, ((0.002, 0.002), (0.001, 0.001), (0.001, 0.001))),
    (OptionType.Put, ((0.001, 0.001), (0.003, 0.003), (0.003, 0.003))),
])
def test_heston_analytical_vs_mc_prices(
    option_type: OptionType, tol: tuple[tuple[float, float], ...]
) -> None:
    time_steps = 50
    number_of_samples = 5000
    mc_seed = 42
    s = 100.0
    vol = 0.3
    today = evaluation_date()
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    reset = today + Period(6, TimeUnit.Months)
    payoff = PlainVanillaPayoff(option_type, 0.0)
    market = Market(Actual360(), spot=s, q=0.03, r=0.005)
    process = _heston_process(market, v0=vol * vol, kappa=11.35, theta=0.022, sigma=0.618, rho=-0.5)
    mc_engines = [
        MakeMCForwardEuropeanHestonEngine(process)
        .with_steps(time_steps)
        .with_samples(number_of_samples)
        .with_seed(mc_seed)
        .with_control_variate(control_variate)
        .engine()
        for control_variate in (False, True)
    ]
    analytic_engine = AnalyticHestonForwardEuropeanEngine(process)
    checks = Checks()
    for moneyness, tolerances in zip((0.8, 1.0, 1.2), tol, strict=True):
        option = ForwardVanillaOption(moneyness, reset, payoff, exercise)
        option.set_pricing_engine(analytic_engine)
        analytic_price = option.npv()
        for engine, tolerance in zip(mc_engines, tolerances, strict=True):
            option.set_pricing_engine(engine)
            mc_price = option.npv()
            error = relative_error(analytic_price, mc_price, s)
            checks.error(error, tolerance, moneyness, engine is mc_engines[1], analytic_price, mc_price)
    checks.done()
