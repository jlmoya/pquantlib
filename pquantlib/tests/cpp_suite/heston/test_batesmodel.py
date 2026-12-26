"""The Bates model and its variants against Black, Merton and Monte Carlo, and a calibration to DAX volatilities.

# C++ parity: test-suite/batesmodel.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.models.equity.bates_det_jump_model import BatesDetJumpModel
from pquantlib.models.equity.bates_double_exp_det_jump_model import BatesDoubleExpDetJumpModel
from pquantlib.models.equity.bates_double_exp_model import BatesDoubleExpModel
from pquantlib.models.equity.bates_model import BatesModel
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_formula import black_formula
from pquantlib.pricingengines.vanilla.bates_engine import (
    BatesDetJumpEngine,
    BatesDoubleExpDetJumpEngine,
    BatesDoubleExpEngine,
    BatesEngine,
)
from pquantlib.pricingengines.vanilla.fd_bates_vanilla_engine import FdBatesVanillaEngine
from pquantlib.pricingengines.vanilla.jump_diffusion_engine import JumpDiffusionEngine
from pquantlib.pricingengines.vanilla.mc_european_heston_engine import MakeMCEuropeanHestonEngine
from pquantlib.processes.bates_process import BatesProcess
from pquantlib.processes.merton76_process import Merton76Process
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_term_structure import YieldTermStructure

from ..basics._tools import JUL, MAR, date, evaluation_date, months, set_evaluation_date, years
from ..linear_algebra._tools import Failures
from ..utilities import flat_rate, flat_vol
from ._tools import dax_market, european, heston_process, value


def _bates_process(
    risk_free_ts: YieldTermStructure,
    dividend_ts: YieldTermStructure,
    s0: float,
    heston_parameters: Sequence[float],
    jump_parameters: Sequence[float],
) -> BatesProcess:
    """v0, kappa, theta, sigma and rho; lambda, nu and delta."""
    v0, kappa, theta, sigma, rho = heston_parameters
    lambda_, nu, delta = jump_parameters
    return BatesProcess(
        risk_free_rate=risk_free_ts,
        dividend_yield=dividend_ts,
        s0=SimpleQuote(s0),
        v0=v0,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
        lambda_=lambda_,
        nu=nu,
        delta=delta,
    )


def test_analytic_vs_black() -> None:
    settlement_date = evaluation_date()
    day_counter = ActualActual(Convention.ISDA)
    exercise_date = settlement_date + months(6)
    risk_free_ts = flat_rate(0.1, day_counter)
    dividend_ts = flat_rate(0.04, day_counter)

    year_fraction = day_counter.year_fraction(settlement_date, exercise_date)
    forward_price = 32.0 * math.exp((0.1 - 0.04) * year_fraction)
    expected = black_formula(OptionType.Put, 30.0, forward_price, math.sqrt(0.05 * year_fraction)) * math.exp(
        -0.1 * year_fraction
    )
    process = _bates_process(
        risk_free_ts, dividend_ts, 32.0, (0.05, 5.0, 0.05, 1.0e-4, 0.0), (0.0001, 0.0, 0.0001)
    )
    option = european(OptionType.Put, 30.0, exercise_date)
    failures = Failures()
    for engine in (
        BatesEngine(BatesModel(process), 64),
        BatesDetJumpEngine(BatesDetJumpModel(process, 1.0, 0.0001), 64),
        BatesDoubleExpEngine(BatesDoubleExpModel(process, 0.0001, 0.0001, 0.0001), 64),
        BatesDoubleExpDetJumpEngine(
            BatesDoubleExpDetJumpModel(process, 0.0001, 0.0001, 0.0001, 0.5, 1.0, 0.0001), 64
        ),
    ):
        failures.within(value(option, engine), expected, 2.0e-7, type(engine).__name__)
    failures.check()


def test_analytic_and_mc_vs_jump_diffusion() -> None:
    settlement_date = evaluation_date()
    day_counter = ActualActual(Convention.ISDA)
    risk_free_ts = flat_rate(0.1, day_counter)
    dividend_ts = flat_rate(0.04, day_counter)
    v0 = 0.0433
    jump_intensity, mean_log_jump, jump_vol = 2.0, -0.2, 0.2
    bates_process = _bates_process(
        risk_free_ts, dividend_ts, 100.0, (v0, 0.5, v0, 1.0e-4, 0.0), (jump_intensity, mean_log_jump, jump_vol)
    )
    merton_process = Merton76Process(
        state_variable=SimpleQuote(100.0),
        dividend_ts=dividend_ts,
        risk_free_ts=risk_free_ts,
        black_vol_ts=flat_vol(math.sqrt(v0), day_counter, settlement_date),
        jump_int=SimpleQuote(jump_intensity),
        log_j_mean=SimpleQuote(mean_log_jump),
        log_j_vol=SimpleQuote(jump_vol),
    )
    bates_engine = BatesEngine(BatesModel(bates_process), 160)
    mc_tolerance = 0.1
    mc_bates_engine = (
        MakeMCEuropeanHestonEngine(bates_process, PseudoRandom)
        .with_steps_per_year(2)
        .with_antithetic_variate()
        .with_absolute_tolerance(mc_tolerance)
        .with_seed(1234)
        .engine()
    )
    merton_engine = JumpDiffusionEngine(merton_process, 1e-10, 1000)

    failures = Failures()
    for i in (1, 3, 5):
        exercise_date = settlement_date + years(i)
        option = european(OptionType.Put, 95.0, exercise_date)
        calculated = value(option, bates_engine)
        mc_calculated = value(option, mc_bates_engine)
        merton_option = EuropeanOption(
            PlainVanillaPayoff(OptionType.Put, 95.0), EuropeanExercise(exercise_date)
        )
        merton_option.set_pricing_engine(merton_engine)
        expected = merton_option.npv()
        failures.within(calculated, expected, 2e-8 * expected, i, "years, semi-analytic")
        failures.within(mc_calculated, expected, 3 * mc_tolerance, i, "years, Monte Carlo")
    failures.check()


# v0, kappa, theta, sigma, rho; r and q
_HESTON_MODELS = {
    # K. J. in 't Hout and S. Foulon, ADI finite difference schemes for option pricing in the Heston model with
    # correlation
    "'t Hout case 1": ((0.04, 1.5, 0.04, 0.3, -0.9), 0.025, 0.0),
    # S. Ikonen and J. Toivanen, Efficient numerical methods for pricing American options under stochastic volatility
    "Ikonen-Toivanen": ((0.0625, 5.0, 0.16, 0.9, 0.1), 0.1, 0.0),
    # C. Kahl and P. Jaeckel, Not-so-complex logarithms in the Heston model
    "Kahl-Jaeckel": ((0.16, 1.0, 0.16, 2.0, -0.8), 0.0, 0.0),
    # self defined
    "equity case": ((0.07, 2.0, 0.04, 0.55, -0.8), 0.03, 0.035),
}


def test_analytic_vs_mc_pricing() -> None:
    set_evaluation_date(date(30, MAR, 2007))
    day_counter = ActualActual(Convention.ISDA)
    option = european(OptionType.Put, 100.0, date(30, MAR, 2012))
    mc_tolerance = 0.5
    failures = Failures()
    for name, (parameters, r, q) in _HESTON_MODELS.items():
        process = _bates_process(
            flat_rate(r, day_counter), flat_rate(q, day_counter), 100.0, parameters, (2.0, -0.2, 0.1)
        )
        mc_engine = (
            MakeMCEuropeanHestonEngine(process, PseudoRandom)
            .with_steps_per_year(20)
            .with_antithetic_variate()
            .with_absolute_tolerance(mc_tolerance)
            .with_seed(1234)
            .engine()
        )
        model = BatesModel(process)
        expected = value(option, BatesEngine(model, 160))
        failures.within(value(option, mc_engine), expected, 3 * mc_tolerance, name, "Monte Carlo")
        fd_engine = FdBatesVanillaEngine(model, t_grid=50, x_grid=100, v_grid=30)
        failures.within(value(option, fd_engine), expected, 0.2, name, "finite differences")
    failures.check()


def test_dax_calibration() -> None:
    set_evaluation_date(date(5, JUL, 2002))
    market = dax_market()
    s0 = market.s0.value()
    v0 = 0.0433
    heston_parameters = (v0, 1.0, v0, 1.0, 0.0)
    model = BatesModel(
        _bates_process(market.risk_free_ts, market.dividend_ts, s0, heston_parameters, (1.1098, -0.1285, 0.1702))
    )
    market.set_pricing_engine(BatesEngine(model, 64))
    model.calibrate(market.options, LevenbergMarquardt(), EndCriteria(400, 40, 1.0e-8, 1.0e-8, 1.0e-8))
    failures = Failures()
    failures.within(market.squared_errors(), 36.6, 2.5, "calibration")

    # the prices of the derived engines
    bates_process = _bates_process(
        market.risk_free_ts, market.dividend_ts, s0, heston_parameters, (1.0, -0.1, 0.1)
    )
    process = heston_process(market.risk_free_ts, market.dividend_ts, s0, heston_parameters)
    for engine, expected in (
        (BatesDetJumpEngine(BatesDetJumpModel(bates_process), 64), 5896.37),
        (BatesDoubleExpEngine(BatesDoubleExpModel(process, 1.0), 64), 5499.29),
        (BatesDoubleExpDetJumpEngine(BatesDoubleExpDetJumpModel(process, 1.0), 64), 6497.89),
    ):
        market.set_pricing_engine(engine)
        failures.within(market.squared_errors(), expected, 0.1, type(engine).__name__)
    failures.check()
