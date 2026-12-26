"""Option values and Greeks at arithmetic boundaries, from QuantLib v1.44.1."""

from __future__ import annotations

import math
import sys

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.instruments.asian_option import AverageType, ContinuousAveragingAsianOption
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.lookback_option import ContinuousPartialFixedLookbackOption
from pquantlib.instruments.two_asset_correlation_option import TwoAssetCorrelationOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.integrals.fourier_integration import FourierIntegration
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.shortrate.onefactor.vasicek import Vasicek
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, GapPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.american_payoff_at_expiry import AmericanPayoffAtExpiry
from pquantlib.pricingengines.asian.continuous_arithmetic_asian_levy_engine import (
    ContinuousArithmeticAsianLevyEngine,
)
from pquantlib.pricingengines.bachelier_calculator import BachelierCalculator
from pquantlib.pricingengines.barrier.analytic_binary_barrier_engine import AnalyticBinaryBarrierEngine
from pquantlib.pricingengines.black_calculator import BlackCalculator
from pquantlib.pricingengines.black_formula import black_formula_std_dev_second_derivative
from pquantlib.pricingengines.exoticoptions.analytic_two_asset_correlation_engine import (
    AnalyticTwoAssetCorrelationEngine,
)
from pquantlib.pricingengines.lookback.analytic_continuous_partial_fixed_lookback_engine import (
    AnalyticContinuousPartialFixedLookbackEngine,
)
from pquantlib.pricingengines.vanilla.analytic_digital_american_engine import AnalyticDigitalAmericanEngine
from pquantlib.pricingengines.vanilla.analytic_european_vasicek_engine import AnalyticBlackVasicekEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine, ComplexLogFormula
from pquantlib.pricingengines.vanilla.cos_heston_engine import COSHestonEngine
from pquantlib.pricingengines.vanilla.jump_diffusion_engine import JumpDiffusionEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.merton76_process import Merton76Process
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.tolerance import exact, tight
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(2, Month.January, 2025)
_END = _TODAY + 365
_CALL = OptionType.Call


def _heston(sigma: float) -> HestonModel:
    ObservableSettings().evaluation_date = _TODAY
    dc = Actual365Fixed()
    return HestonModel(
        HestonProcess(
            risk_free_rate=FlatForward(_TODAY, 0.03, dc),
            dividend_yield=FlatForward(_TODAY, 0.0, dc),
            s0=SimpleQuote(100.0),
            v0=0.04,
            kappa=1.0,
            theta=0.04,
            sigma=sigma,
            rho=-0.5,
        )
    )


def test_cos_heston_zero_strike() -> None:
    option = VanillaOption(PlainVanillaPayoff(_CALL, 0.0), EuropeanExercise(_END))
    option.set_pricing_engine(COSHestonEngine(_heston(0.3)))
    exact(option.npv(), 100.0)


def _black(rate: float = 0.03, vol: float = 0.2, today: Date = _TODAY) -> BlackScholesMertonProcess:
    ObservableSettings().evaluation_date = today
    dc = Actual365Fixed()
    return BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward(today, 0.0, dc),
        risk_free_ts=FlatForward(today, rate, dc),
        black_vol_ts=BlackConstantVol(
            reference_date=today, calendar=NullCalendar(), day_counter=dc, volatility=vol
        ),
    )


def test_black_vasicek_zero_strike() -> None:
    option = VanillaOption(PlainVanillaPayoff(_CALL, 0.0), EuropeanExercise(_END))
    option.set_pricing_engine(AnalyticBlackVasicekEngine(_black(), Vasicek(), 0.0))
    exact(option.npv(), 100.0)


def test_correlation_zero_second_strike() -> None:
    process = _black()
    engine = AnalyticTwoAssetCorrelationEngine(process, process, SimpleQuote(0.5))
    option = TwoAssetCorrelationOption(_CALL, 100.0, 0.0, EuropeanExercise(_END))
    option.set_pricing_engine(engine)
    tight(option.npv(), 55.961769237024271)


def test_correlation_refuses_zero_first_strike() -> None:
    process = _black()
    option = TwoAssetCorrelationOption(_CALL, 0.0, 100.0, EuropeanExercise(_END))
    option.set_pricing_engine(AnalyticTwoAssetCorrelationEngine(process, process, SimpleQuote(0.5)))
    with pytest.raises(LibraryException, match=r"^strike must be positive$"):
        option.npv()


def test_american_payoff_at_expiry_zero_strike() -> None:
    payoff = CashOrNothingPayoff(_CALL, 0.0, 10.0)
    exact(AmericanPayoffAtExpiry(100.0, 1.0, 1.0, 0.04, payoff).value(), 10.0)


@pytest.mark.parametrize("strike", [0.0, 1.0])
def test_american_digital_at_expiry(strike: float) -> None:
    today = Date.from_ymd(2, Month.January, 2026)
    exercise = AmericanExercise(today, today + 365, True)
    option = VanillaOption(CashOrNothingPayoff(_CALL, strike, 10.0), exercise)
    option.set_pricing_engine(AnalyticDigitalAmericanEngine(_black(rate=0.0, today=today)))
    exact(option.npv(), 10.0)


@pytest.mark.parametrize("strike", [0.0, 1.0])
@pytest.mark.parametrize(
    ("year", "rate", "side", "expected"),
    [
        (2026, 0.0, BarrierType.DownIn, 2.9493969095609329),
        (2026, 0.0, BarrierType.DownOut, 7.0506030904390666),
        (2025, 0.03, BarrierType.DownOut, 7.278206577139005),
    ],
)
def test_binary_barrier_below_barrier_strike(
    strike: float, year: int, rate: float, side: BarrierType, expected: float
) -> None:
    today = Date.from_ymd(2, Month.January, year)
    exercise = AmericanExercise(today, today + 365, True)
    option = BarrierOption(side, 80.0, 0.0, CashOrNothingPayoff(_CALL, strike, 10.0), exercise)
    option.set_pricing_engine(AnalyticBinaryBarrierEngine(_black(rate=rate, today=today)))
    tight(option.npv(), expected)


@pytest.mark.parametrize("side", [_CALL, OptionType.Put])
@pytest.mark.parametrize("start", [180, 0, 365])
def test_partial_fixed_lookback_zero_carry(side: OptionType, start: int) -> None:
    option = ContinuousPartialFixedLookbackOption(
        _TODAY + start, PlainVanillaPayoff(side, 100.0), EuropeanExercise(_END)
    )
    option.set_pricing_engine(AnalyticContinuousPartialFixedLookbackEngine(_black(rate=0.0)))
    assert math.isnan(option.npv())


def test_partial_fixed_lookback_zero_strike_call() -> None:
    option = ContinuousPartialFixedLookbackOption(
        _TODAY + 180, PlainVanillaPayoff(_CALL, 0.0), EuropeanExercise(_END)
    )
    option.set_pricing_engine(AnalyticContinuousPartialFixedLookbackEngine(_black()))
    assert math.isnan(option.npv())


def test_partial_fixed_lookback_refuses_zero_strike_put() -> None:
    option = ContinuousPartialFixedLookbackOption(
        _TODAY + 180, PlainVanillaPayoff(OptionType.Put, 0.0), EuropeanExercise(_END)
    )
    option.set_pricing_engine(AnalyticContinuousPartialFixedLookbackEngine(_black()))
    with pytest.raises(LibraryException, match=r"^Strike must be positive$"):
        option.npv()


@pytest.mark.parametrize(
    ("vol", "intensity", "expected"),
    [(0.0, 0.5, 6.9318790405300774), (0.0, 0.0, 2.9554466451491823), (0.2, 0.5, 11.133191880487988)],
)
def test_merton_diffusion_volatility(vol: float, intensity: float, expected: float) -> None:
    process = _black(vol=vol)
    merton = Merton76Process(
        state_variable=process.state_variable(),
        dividend_ts=process.dividend_yield(),
        risk_free_ts=process.risk_free_rate(),
        black_vol_ts=process.black_volatility(),
        jump_int=SimpleQuote(intensity),
        log_j_mean=SimpleQuote(-0.1),
        log_j_vol=SimpleQuote(0.2),
    )
    option = VanillaOption(PlainVanillaPayoff(_CALL, 100.0), EuropeanExercise(_END))
    option.set_pricing_engine(JumpDiffusionEngine(merton, 1e-12, 100))
    tight(option.npv(), expected)
    if vol == 0.0:
        assert math.isnan(option.vega())
        assert math.isnan(option.theta())


@pytest.mark.parametrize("vol", [0.0, 0.2])
def test_levy_arithmetic_zero_carry(vol: float) -> None:
    process = _black(rate=0.0, vol=vol)
    option = ContinuousAveragingAsianOption(
        AverageType.Arithmetic, PlainVanillaPayoff(_CALL, 100.0), EuropeanExercise(_END), _TODAY
    )
    option.set_pricing_engine(ContinuousArithmeticAsianLevyEngine(process, SimpleQuote(100.0)))
    if vol == 0.0:
        assert math.isnan(option.npv())
    else:
        tight(option.npv(), 4.6117027565090893)


def test_bachelier_zero_spot(subtests: pytest.Subtests) -> None:
    calculator = BachelierCalculator.from_type_strike(_CALL, 0.01, 0.01, 0.01)
    with subtests.test("delta"):
        exact(calculator.delta(0.0), math.inf)
    with subtests.test("gamma"):
        exact(calculator.gamma(0.0), math.inf)
    with subtests.test("theta"):
        assert math.isnan(calculator.theta(0.0, 1.0))
    with subtests.test("elasticity"):
        assert math.isnan(calculator.elasticity(0.0))


def test_black_theta_zero_spot() -> None:
    calculator = BlackCalculator.from_type_strike(_CALL, 100.0, 100.0, 0.2)
    for theta in (calculator.theta, calculator.theta_per_day):
        exact(theta(0.0, 0.0), 0.0)
        with pytest.raises(LibraryException, match=r"^positive spot value required: 0 not allowed$"):
            theta(0.0, 1.0)


def test_black_theta_maturity_precedes_spot_check() -> None:
    calculator = BlackCalculator.from_type_strike(_CALL, 100.0, 100.0, 0.2)
    with pytest.raises(LibraryException, match=r"^maturity \(-1\) must be non-negative$"):
        calculator.theta(0.0, -1.0)
    exact(calculator.theta(0.0, 1e-30), 0.0)
    tight(calculator.theta(100.0, 1.0), -3.9695254747701196)


def test_black_subnormal_spot(subtests: pytest.Subtests) -> None:
    spot = math.ulp(0.0)
    calculator = BlackCalculator.from_type_strike(_CALL, 100.0, 100.0, 0.2)
    for greek in (calculator.delta, calculator.gamma, calculator.elasticity):
        with subtests.test(greek.__name__):
            assert math.isnan(greek(spot))
    for theta in (calculator.theta, calculator.theta_per_day):
        with subtests.test(theta.__name__):
            assert math.isnan(theta(spot, 1.0))
    with subtests.test("gap delta"):
        gap = BlackCalculator(GapPayoff(_CALL, 100.0, -1.0), 100.0, 0.2)
        exact(gap.delta(spot), math.inf)


def test_black_subnormal_spot_vanna(subtests: pytest.Subtests) -> None:
    spot = math.ulp(0.0)
    for forward, expected in ((100.0, math.inf), (110.0, -math.inf)):
        with subtests.test(forward=forward):
            calculator = BlackCalculator.from_type_strike(_CALL, 100.0, forward, 0.2)
            exact(calculator.vanna(spot, 1.0), expected)
    with subtests.test("expiry"):
        calculator = BlackCalculator.from_type_strike(_CALL, 100.0, 100.0, 0.2)
        assert math.isnan(calculator.vanna(spot, 0.0))


def test_black_subnormal_forward(subtests: pytest.Subtests) -> None:
    forward = math.ulp(0.0)
    calculator = BlackCalculator.from_type_strike(_CALL, 100.0, forward, 0.2)
    with subtests.test("delta"):
        assert math.isnan(calculator.delta_forward())
    with subtests.test("gamma"):
        assert math.isnan(calculator.gamma_forward())
    with subtests.test("elasticity"):
        exact(calculator.elasticity_forward(), -sys.float_info.max)
    # At three times the minimum, stdDev * forward still rounds to a positive value.
    nearby = BlackCalculator.from_type_strike(_CALL, 100.0, 3.0 * forward, 0.2)
    exact(nearby.delta_forward(), 0.0)
    exact(nearby.elasticity_forward(), 0.0)


def test_black_spot_and_forward_refusals() -> None:
    calculator = BlackCalculator.from_type_strike(_CALL, 100.0, 100.0, 0.2)
    for greek in (calculator.delta, calculator.gamma, calculator.elasticity):
        with pytest.raises(LibraryException, match=r"^positive spot value required: 0 not allowed$"):
            greek(0.0)
    with pytest.raises(LibraryException, match=r"^positive spot value required: 0 not allowed$"):
        calculator.vanna(0.0, -1.0)
    with pytest.raises(LibraryException, match=r"^negative maturity not allowed$"):
        calculator.vanna(math.ulp(0.0), -1.0)
    with pytest.raises(LibraryException, match=r"^forward \(0\) must be positive$"):
        BlackCalculator.from_type_strike(_CALL, 100.0, 0.0, 0.2)


def test_black_second_derivative_underflow() -> None:
    assert math.isnan(black_formula_std_dev_second_derivative(100.0, 100.0, 1e-200, 1.0, 0.0))
    exact(black_formula_std_dev_second_derivative(100.0, 100.0, 0.0, 1.0, 0.0), 0.0)


@pytest.mark.parametrize(
    ("strike", "sigma", "formula", "evaluations"),
    [
        (0.0, 1.0, ComplexLogFormula.OptimalCV, 16),
        (100.0, 0.0, ComplexLogFormula.Gatheral, 32),
        (100.0, 1.0, ComplexLogFormula.OptimalCV, 16),
    ],
)
def test_heston_explicit_parameters(
    strike: float, sigma: float, formula: ComplexLogFormula, evaluations: int
) -> None:
    engine = AnalyticHestonEngine(_heston(1.0), 16)
    value, count = engine.do_calculation(
        math.exp(-0.03),
        1.0,
        100.0,
        strike,
        1.0,
        1.0,
        0.04,
        sigma,
        0.04,
        -0.5,
        PlainVanillaPayoff(_CALL, strike),
        FourierIntegration.gauss_laguerre(16),
        formula,
        engine,
    )
    assert count == evaluations
    if strike == 0.0 or sigma == 0.0:
        assert math.isnan(value)
    else:
        tight(value, 7.5499320653840272)


def test_analytic_heston_zero_strike() -> None:
    option = VanillaOption(PlainVanillaPayoff(_CALL, 0.0), EuropeanExercise(_END))
    option.set_pricing_engine(AnalyticHestonEngine(_heston(1.0), 16))
    assert math.isnan(option.npv())
