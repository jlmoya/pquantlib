"""The Heston model: its engines against each other and against published prices, and calibrations.

# C++ parity: test-suite/hestonmodel.cpp (v1.44.1).

``testKahlJaeckelCase`` and ``testAllIntegrationMethods`` are in
tests/pricingengines/vanilla/test_heston_integration_methods.py, ``testOptimalAlphaKmin`` and ``testOptimalAlphaKmax``
in tests/pricingengines/vanilla/test_heston_optimal_alpha.py.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.optimization.constraint import BoundaryConstraint, PositiveConstraint
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.math.statistics.statistics import Statistics
from pquantlib.methods.finitedifferences.operators.numerical_differentiation import (
    NumericalDifferentiation,
    Scheme,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.models.equity.heston_model_helper import HestonModelHelper
from pquantlib.models.equity.piecewise_time_dependent_heston_model import PiecewiseTimeDependentHestonModel
from pquantlib.models.parameter import ConstantParameter, PiecewiseConstantParameter
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.fd_heston_barrier_engine import FdHestonBarrierEngine
from pquantlib.pricingengines.black_formula import black_formula, black_formula_implied_std_dev
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine, Integration
from pquantlib.pricingengines.vanilla.analytic_pdf_heston_engine import AnalyticPDFHestonEngine
from pquantlib.pricingengines.vanilla.analytic_ptd_heston_engine import AnalyticPTDHestonEngine
from pquantlib.pricingengines.vanilla.cos_heston_engine import COSHestonEngine
from pquantlib.pricingengines.vanilla.exponential_fitting_heston_engine import ExponentialFittingHestonEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import (
    FdHestonVanillaEngine,
    MakeFdHestonVanillaEngine,
)
from pquantlib.pricingengines.vanilla.heston_expansion_engine import (
    FordeHestonExpansion,
    HestonExpansionEngine,
    HestonExpansionFormula,
    LPP2HestonExpansion,
    LPP3HestonExpansion,
)
from pquantlib.pricingengines.vanilla.mc_european_heston_engine import MakeMCEuropeanHestonEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.heston_process import Discretization
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.heston_black_vol_surface import HestonBlackVolSurface
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.time_grid import TimeGrid

from ..basics._tools import (
    APR,
    AUG,
    DEC,
    FEB,
    JAN,
    JUL,
    JUN,
    MAR,
    MAY,
    SEP,
    date,
    days,
    evaluation_date,
    months,
    set_evaluation_date,
    weeks,
    years,
)
from ..linear_algebra._tools import Failures
from ..utilities import flat_rate, flat_vol
from ._tools import dax_market, european, heston_model, heston_process, value

_CALL, _PUT = OptionType.Call, OptionType.Put

# reference prices of Alan Lewis, http://wilmott.com/messageview.cfm?catid=34&threadid=90957: strike, put and call
_ALAN_LEWIS = [
    (80.0, 7.958878113256768285213263077598987193482161301733, 26.774758743998854221382195325726949201687074848341),
    (90.0, 12.017966707346304987709573290236471654992071308187, 20.933349000596710388139445766564068085476194042256),
    (100.0, 17.055270961270109413522653999411000974895436309183, 16.070154917028834278213466703938231827658768230714),
    (110.0, 23.017825898442800538908781834822560777763225722188, 12.132211516709844867860534767549426052805766831181),
    (120.0, 29.811026202682471843340682293165857439167301370697, 9.024913483457835636553375454092357136489051667150),
]
_ALAN_LEWIS_PARAMETERS = (0.04, 4.0, 0.25, 1.0, -0.5)


def _calibration_criteria() -> tuple[LevenbergMarquardt, EndCriteria]:
    return LevenbergMarquardt(1e-8, 1e-8, 1e-8), EndCriteria(400, 40, 1.0e-8, 1.0e-8, 1.0e-8)


def test_black_calibration() -> None:
    """A volatility surface without a smile: the volatility of the variance vanishes, and theta and v0 are the
    constant variance.
    """
    day_counter = Actual360()
    calendar = NullCalendar()
    risk_free_ts = flat_rate(0.04, day_counter)
    dividend_ts = flat_rate(0.50, day_counter)
    s0 = SimpleQuote(1.0)
    vol = SimpleQuote(0.1)
    volatility = vol.value()

    options: list[HestonModelHelper] = []
    for maturity in (months(1), months(2), months(3), months(6), months(9), years(1), years(2)):
        reference_date = risk_free_ts.reference_date()
        tau = day_counter.year_fraction(reference_date, calendar.advance_period(reference_date, maturity))
        fwd_price = s0.value() * dividend_ts.discount(tau) / risk_free_ts.discount(tau)
        for moneyness in (-1.0, 0.0, 1.0):
            options.append(
                HestonModelHelper(
                    maturity=maturity,
                    calendar=calendar,
                    s0=s0,
                    strike_price=fwd_price * math.exp(-moneyness * volatility * math.sqrt(tau)),
                    volatility=vol,
                    risk_free_rate=risk_free_ts,
                    dividend_yield=dividend_ts,
                )
            )

    failures = Failures()
    tolerance = 3.0e-3
    sigma = 0.1
    while sigma < 0.7:
        model = heston_model(risk_free_ts, dividend_ts, 1.0, (0.01, 0.2, 0.02, sigma, -0.75))
        engine = AnalyticHestonEngine(model, 96)
        for option in options:
            option.set_pricing_engine(engine)
        model.calibrate(options, *_calibration_criteria())
        failures.expect(model.sigma() <= tolerance, "start", sigma, "sigma", model.sigma())
        failures.expect(
            abs(model.kappa() * (model.theta() - volatility * volatility)) <= tolerance,
            "start", sigma, "kappa", model.kappa(), "theta", model.theta(),
        )  # fmt: skip
        failures.within(model.v0(), volatility * volatility, tolerance, "start", sigma, "v0")
        sigma += 0.2
    failures.check()


def test_dax_calibration() -> None:
    set_evaluation_date(date(5, JUL, 2002))
    market = dax_market()
    model = heston_model(market.risk_free_ts, market.dividend_ts, market.s0.value(), (0.1, 1.0, 0.1, 0.5, -0.5))
    failures = Failures()
    params = model.params()
    for engine in (
        AnalyticHestonEngine(model, 64),
        COSHestonEngine(model, 12, 75),
        ExponentialFittingHestonEngine(model),
    ):
        model.set_params(params)
        market.set_pricing_engine(engine)
        model.calibrate(market.options, *_calibration_criteria())
        # see the article by A. Sepp
        failures.within(market.squared_errors(), 177.2, 1.0, type(engine).__name__)
    failures.check()


def test_analytic_vs_black() -> None:
    settlement_date = evaluation_date()
    day_counter = ActualActual(Convention.ISDA)
    exercise_date = settlement_date + months(6)
    risk_free_ts = flat_rate(0.1, day_counter)
    dividend_ts = flat_rate(0.04, day_counter)
    model = heston_model(risk_free_ts, dividend_ts, 32.0, (0.05, 5.0, 0.05, 1.0e-4, 0.0))
    option = european(_PUT, 30.0, exercise_date)

    year_fraction = day_counter.year_fraction(settlement_date, exercise_date)
    forward_price = 32 * math.exp((0.1 - 0.04) * year_fraction)
    expected = black_formula(_PUT, 30.0, forward_price, math.sqrt(0.05 * year_fraction)) * math.exp(
        -0.1 * year_fraction
    )

    failures = Failures()
    failures.within(value(option, AnalyticHestonEngine(model, 144)), expected, 2.0e-7, "analytic")
    engine = FdHestonVanillaEngine(model, t_grid=200, x_grid=200, v_grid=100)
    failures.within(value(option, engine), expected, 1.0e-3, "finite differences")
    failures.check()


def test_analytic_vs_cached() -> None:
    settlement_date = date(27, DEC, 2004)
    set_evaluation_date(settlement_date)
    day_counter = ActualActual(Convention.ISDA)
    failures = Failures()

    model = heston_model(
        flat_rate(0.0225, day_counter), flat_rate(0.02, day_counter), 1.0, (0.1, 3.16, 0.09, 0.4, -0.2)
    )
    calculated = value(european(_CALL, 1.05, date(28, MAR, 2005)), AnalyticHestonEngine(model, 64))
    tolerance = 1.0e-8
    failures.within(calculated, 0.0404774515, tolerance, "strike 1.05")

    # reference values from www.wilmott.com, technical forum, search for "Heston or VG price check"
    strikes = (0.9, 1.0, 1.1)
    expected = (0.1330371, 0.0641016, 0.0270645)
    risk_free_ts = flat_rate(0.05, day_counter)
    dividend_ts = flat_rate(0.02, day_counter)
    s = risk_free_ts.discount(0.7) / dividend_ts.discount(0.7)
    engine = AnalyticHestonEngine(heston_model(risk_free_ts, dividend_ts, s, (0.09, 1.2, 0.08, 1.8, -0.45)))
    first, second = date(8, SEP, 2005), date(9, SEP, 2005)

    # The values are for a time of 0.7, which is between the two dates.
    t1 = day_counter.year_fraction(settlement_date, first)
    t2 = day_counter.year_fraction(settlement_date, second)
    for strike, price in zip(strikes, expected, strict=True):
        p1 = value(european(_CALL, strike, first), engine)
        p2 = value(european(_CALL, strike, second), engine)
        failures.within(p1 + (p2 - p1) / (t2 - t1) * (0.7 - t1), price, 100 * tolerance, "strike", strike)
    failures.check()


def test_mc_vs_cached() -> None:
    set_evaluation_date(date(27, DEC, 2004))
    day_counter = ActualActual(Convention.ISDA)
    process = heston_process(
        flat_rate(0.7, day_counter),
        flat_rate(0.4, day_counter),
        1.05,
        (0.3, 1.16, 0.2, 0.8, 0.8),
        Discretization.QuadraticExponentialMartingale,
    )
    option = european(_PUT, 1.05, date(28, MAR, 2005))
    calculated = value(
        option,
        MakeMCEuropeanHestonEngine(process, PseudoRandom)
        .with_steps_per_year(11)
        .with_antithetic_variate()
        .with_samples(50000)
        .with_seed(1234)
        .engine(),
    )
    error_estimate = option.error_estimate()
    assert abs(calculated - 0.0632851308977151) <= 2.34 * error_estimate
    assert error_estimate <= 7.5e-4


def test_fd_barrier_vs_cached() -> None:
    dc = Actual360()
    today = evaluation_date()
    model = heston_model(
        flat_rate(0.08, dc, today), flat_rate(0.04, dc, today), 100.0, (0.25 * 0.25, 1.0, 0.25 * 0.25, 0.001, 0.0)
    )
    engine = FdHestonBarrierEngine(model, t_grid=200, x_grid=400, v_grid=100)
    failures = Failures()
    for barrier_type, expected in ((BarrierType.DownOut, 9.0246), (BarrierType.DownIn, 7.7627)):
        option = BarrierOption(
            barrier_type, 95.0, 3.0, PlainVanillaPayoff(_CALL, 90.0), EuropeanExercise(today + 180)
        )
        option.set_pricing_engine(engine)
        failures.within(option.npv(), expected, 1.0e-3, barrier_type)
    failures.check()


def test_fd_vanilla_vs_cached() -> None:
    set_evaluation_date(date(27, DEC, 2004))
    day_counter = ActualActual(Convention.ISDA)
    model = heston_model(
        flat_rate(0.7, day_counter), flat_rate(0.4, day_counter), 1.05, (0.3, 1.16, 0.2, 0.8, 0.8)
    )
    engine = MakeFdHestonVanillaEngine(model).with_t_grid(100).with_x_grid(200).with_v_grid(100).engine()
    calculated = value(european(_PUT, 1.05, date(28, MAR, 2005)), engine)
    assert abs(calculated - 0.06325) <= 1.0e-4


def test_fd_vanilla_with_dividends_vs_cached() -> None:
    settlement_date = date(27, DEC, 2004)
    set_evaluation_date(settlement_date)
    day_counter = ActualActual(Convention.ISDA)
    exercise_date = date(28, MAR, 2006)

    dividend_dates = [settlement_date + months(3)]
    while (d := dividend_dates[-1] + months(6)) < exercise_date:
        dividend_dates.append(d)
    model = heston_model(
        flat_rate(0.05, day_counter), flat_rate(0.0, day_counter), 100.0, (0.04, 1.0, 0.04, 0.001, 0.0)
    )
    engine = (
        MakeFdHestonVanillaEngine(model)
        .with_cash_dividends(dividend_dates, [1.0] * len(dividend_dates))
        .with_t_grid(200)
        .with_x_grid(400)
        .with_v_grid(100)
        .engine()
    )
    calculated = value(european(_CALL, 95.0, exercise_date), engine)
    # calculated with an independent framework of finite differences and validated with one of Monte Carlo
    assert abs(calculated - 12.946) <= 5.0e-3


def test_fd_american() -> None:
    settlement_date = date(27, DEC, 2004)
    set_evaluation_date(settlement_date)
    day_counter = ActualActual(Convention.ISDA)
    risk_free_ts = flat_rate(0.05, day_counter)
    dividend_ts = flat_rate(0.03, day_counter)
    model = heston_model(risk_free_ts, dividend_ts, 100.0, (0.04, 1.0, 0.04, 0.001, 0.0))
    option = VanillaOption(
        PlainVanillaPayoff(_PUT, 95.0), AmericanExercise(settlement_date, date(28, MAR, 2006))
    )
    calculated = value(
        option, MakeFdHestonVanillaEngine(model).with_t_grid(200).with_x_grid(400).with_v_grid(100).engine()
    )
    reference_process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=dividend_ts,
        risk_free_ts=risk_free_ts,
        black_vol_ts=flat_vol(0.2, day_counter, settlement_date),
    )
    expected = value(option, FdBlackScholesVanillaEngine(reference_process, 200, 400))
    assert abs(calculated - expected) <= 1.0e-3


def test_different_integrals() -> None:
    settlement_date = date(27, DEC, 2004)
    set_evaluation_date(settlement_date)
    day_counter = ActualActual(Convention.ISDA)
    risk_free_ts = flat_rate(0.05, day_counter)
    dividend_ts = flat_rate(0.03, day_counter)

    # v0, kappa, theta, sigma and rho, and the tolerance
    cases = {
        "equity and fx": ((0.07, 2.0, 0.04, 0.55, -0.8), 1e-3),
        "high correlation": ((0.07, 1.0, 0.04, 0.55, 0.995), 1e-3),
        "low volatility of volatility": ((0.07, 1.0, 0.04, 0.025, -0.75), 0.2),
        "high volatility of volatility": ((0.07, 1.0, 0.04, 5.0, -0.75), 0.01),
        "kappa is sigma times rho": ((0.07, 0.4, 0.04, 0.5, 0.8), 1e-3),
    }
    failures = Failures()
    for name, (parameters, tolerance) in cases.items():
        model = heston_model(risk_free_ts, dividend_ts, 1.0, parameters)
        lobatto_engine = AnalyticHestonEngine.with_lobatto(model, 1e-10, 1000000)
        engines = {
            "Laguerre": AnalyticHestonEngine(model, 128),
            "Legendre": AnalyticHestonEngine.with_integration(
                model, AnalyticHestonEngine.Gatheral, Integration.gauss_legendre(512)
            ),
            "Chebyshev": AnalyticHestonEngine.with_integration(
                model, AnalyticHestonEngine.Gatheral, Integration.gauss_chebyshev(512)
            ),
            "Chebyshev, second kind": AnalyticHestonEngine.with_integration(
                model, AnalyticHestonEngine.Gatheral, Integration.gauss_chebyshev_2nd(512)
            ),
        }
        max_differences = dict.fromkeys(engines, 0.0)
        for maturity in (1, 2, 3, 12, 60, 120, 360):
            for strike in (0.5, 0.7, 1.0, 1.25, 1.5, 2.0):
                for option_type in (_PUT, _CALL):
                    option = european(option_type, strike, settlement_date + months(maturity))
                    lobatto = value(option, lobatto_engine)
                    for method, engine in engines.items():
                        difference = abs(lobatto - value(option, engine))
                        max_differences[method] = max(max_differences[method], difference)
        for method, difference in max_differences.items():
            failures.expect(difference <= tolerance, name, method, difference)
    failures.check()


def test_multiple_strikes_engine() -> None:
    set_evaluation_date(date(27, DEC, 2004))
    day_counter = ActualActual(Convention.ISDA)
    model = heston_model(
        flat_rate(0.06, day_counter), flat_rate(0.02, day_counter), 1.05, (0.16, 2.5, 0.09, 0.8, -0.8)
    )
    strikes = [1.0, 0.5, 0.75, 1.5, 2.0]
    single_strike_engine = FdHestonVanillaEngine(model, t_grid=20, x_grid=400, v_grid=50)
    multi_strike_engine = FdHestonVanillaEngine(model, t_grid=20, x_grid=400, v_grid=50)
    multi_strike_engine.enable_multiple_strikes_caching(strikes)

    failures = Failures()
    for strike in strikes:
        option = european(_PUT, strike, date(28, MAR, 2006))
        results: list[tuple[float, float, float, float]] = []
        for engine in (multi_strike_engine, single_strike_engine):
            option.set_pricing_engine(engine)
            results.append((option.npv(), option.delta(), option.gamma(), option.theta()))
        for name, calculated, expected in zip(("npv", "delta", "gamma", "theta"), *results, strict=True):
            failures.within(calculated, expected, 5e-3 * abs(expected), "strike", strike, name)
    failures.check()


def test_analytic_piecewise_time_dependent() -> None:
    settlement_date = date(27, DEC, 2004)
    set_evaluation_date(settlement_date)
    day_counter = ActualActual(Convention.ISDA)
    dates = [settlement_date, date(1, JAN, 2007)]
    risk_free_ts = ZeroCurve(dates, [0.0, 0.2], day_counter)
    dividend_ts = ZeroCurve(dates, [0.0, 0.3], day_counter)
    v0 = 0.1
    theta = ConstantParameter(0.09, PositiveConstraint())
    kappa = ConstantParameter(3.16, PositiveConstraint())
    sigma = ConstantParameter(4.40, PositiveConstraint())
    rho = ConstantParameter(-0.8, BoundaryConstraint(-1.0, 1.0))
    model = PiecewiseTimeDependentHestonModel(
        risk_free_rate=risk_free_ts,
        dividend_yield=dividend_ts,
        s0=SimpleQuote(1.0),
        v0=v0,
        theta=theta,
        kappa=kappa,
        sigma=sigma,
        rho=rho,
        time_grid=TimeGrid.regular(20.0, 2),
    )
    option = european(_CALL, 1.0, date(28, MAR, 2005))
    constant = heston_model(risk_free_ts, dividend_ts, 1.0, (v0, kappa(0.0), theta(0.0), sigma(0.0), rho(0.0)))
    expected = value(option, AnalyticHestonEngine(constant))

    failures = Failures()
    failures.within(value(option, AnalyticPTDHestonEngine(model, 192)), expected, 1e-7, "Gatheral")
    andersen_piterbarg = AnalyticPTDHestonEngine.with_integration(
        model, AnalyticPTDHestonEngine.AndersenPiterbarg, Integration.gauss_lobatto(1e-12, None, 100000)
    )
    failures.within(value(option, andersen_piterbarg), expected, 1e-9, "Andersen and Piterbarg")
    failures.check()


def test_dax_calibration_of_time_dependent_model() -> None:
    set_evaluation_date(date(5, JUL, 2002))
    market = dax_market()
    times = [0.25]
    kappa = PiecewiseConstantParameter(times, PositiveConstraint())
    for i in range(len(times) + 1):
        kappa.set_param(i, 10.0)
    model = PiecewiseTimeDependentHestonModel(
        risk_free_rate=market.risk_free_ts,
        dividend_yield=market.dividend_ts,
        s0=market.s0,
        v0=0.1,
        theta=ConstantParameter(0.1, PositiveConstraint()),
        kappa=kappa,
        sigma=ConstantParameter(0.5, PositiveConstraint()),
        rho=ConstantParameter(-0.5, BoundaryConstraint(-1.0, 1.0)),
        time_grid=TimeGrid.with_mandatory([0.25, 10.0]),
    )
    failures = Failures()
    # Each calibration starts where the one before has ended.
    for name, engine in (
        ("Gatheral", AnalyticPTDHestonEngine(model)),
        (
            "Andersen and Piterbarg, Laguerre",
            AnalyticPTDHestonEngine.with_integration(
                model, AnalyticPTDHestonEngine.AndersenPiterbarg, Integration.gauss_laguerre(64)
            ),
        ),
        (
            "Andersen and Piterbarg, trapezoid",
            AnalyticPTDHestonEngine.with_integration(
                model, AnalyticPTDHestonEngine.AndersenPiterbarg, Integration.discrete_trapezoid(72)
            ),
        ),
    ):
        market.set_pricing_engine(engine)
        model.calibrate(market.options, *_calibration_criteria())
        failures.within(market.squared_errors(), 74.4, 1.0, name)
    failures.check()


def test_alan_lewis_reference_prices() -> None:
    set_evaluation_date(date(5, JUL, 2002))
    maturity_date = date(5, JUL, 2003)
    day_counter = Actual365Fixed()
    model = heston_model(
        flat_rate(0.01, day_counter), flat_rate(0.02, day_counter), 100.0, _ALAN_LEWIS_PARAMETERS
    )

    def lobatto() -> Integration:
        return Integration.gauss_lobatto(None, 1e-14, 1000000)

    engines: dict[str, PricingEngine] = {
        "Laguerre": AnalyticHestonEngine(model, 128),
        "Lobatto": AnalyticHestonEngine.with_lobatto(model, QL_EPSILON, 100000),
        "cosine": COSHestonEngine(model, 20, 400),
        "Andersen and Piterbarg": AnalyticHestonEngine.with_integration(
            model, AnalyticHestonEngine.AndersenPiterbarg, lobatto(), QL_EPSILON
        ),
        "exponential fitting": ExponentialFittingHestonEngine(model),
        "angled contour": AnalyticHestonEngine.with_integration(
            model, AnalyticHestonEngine.AngledContour, lobatto(), QL_EPSILON
        ),
        "optimal control variate": AnalyticHestonEngine.with_integration(
            model, AnalyticHestonEngine.OptimalCV, lobatto(), QL_EPSILON
        ),
    }
    failures = Failures()
    for strike, put, call in _ALAN_LEWIS:
        for option_type, expected in ((_PUT, put), (_CALL, call)):
            option = european(option_type, strike, maturity_date)
            for name, engine in engines.items():
                calculated = value(option, engine)
                failures.within(calculated, expected, 1e-12 * expected, name, option_type, "strike", strike)
    failures.check()


def test_expansion_on_alan_lewis_reference() -> None:
    set_evaluation_date(date(5, JUL, 2002))
    maturity_date = date(5, JUL, 2003)
    day_counter = Actual365Fixed()
    model = heston_model(
        flat_rate(0.01, day_counter), flat_rate(0.02, day_counter), 100.0, _ALAN_LEWIS_PARAMETERS
    )
    failures = Failures()
    # not that of Forde, which does not behave well on this example
    for formula, tolerance in ((HestonExpansionFormula.LPP2, 1.003e-2), (HestonExpansionFormula.LPP3, 3.645e-3)):
        engine = HestonExpansionEngine(model, formula)
        for strike, put, call in _ALAN_LEWIS:
            for option_type, expected in ((_PUT, put), (_CALL, call)):
                calculated = value(european(option_type, strike, maturity_date), engine)
                failures.within(calculated, expected, tolerance * expected, formula, option_type, "strike", strike)
    failures.check()


def test_expansion_on_forde_reference() -> None:
    forward = 100.0
    v0, rho, sigma, kappa, theta = 0.04, -0.4, 0.2, 1.15, 0.04
    terms = (0.1, 1.0, 5.0, 10.0)
    strikes = (60.0, 80.0, 90.0, 100.0, 110.0, 120.0, 140.0)
    # fmt: off
    reference_vols = [
        [0.27284673574924445, 0.22360758200372477, 0.21023988547031242, 0.1990674789471587, 0.19118230678920461, 0.18721342919371017, 0.1899869903378507],
        [0.25200775151345, 0.2127275920953156, 0.20286528150874591, 0.19479398358151515, 0.18872591728967686, 0.18470857955411824, 0.18204457060905446],
        [0.21637821506229973, 0.20077227130455172, 0.19721753043236154, 0.1942233023784151, 0.191693211401571, 0.18955229722896752, 0.18491727548069495],
        [0.20672925973965342, 0.198583062164427, 0.19668274423922746, 0.1950420231354201, 0.193610364344706, 0.1923502827886502, 0.18934360917857015],
    ]
    # fmt: on
    # the expansion, and its tolerances by term: for all strikes, and at the money
    expansions = (
        (LPP2HestonExpansion, (0.06, 0.03, 0.03, 0.02), (4e-6, 7e-4, 2e-3, 9e-4)),
        (LPP3HestonExpansion, (0.15, 0.08, 0.04, 0.02), (7e-6, 4e-4, 9e-4, 4e-4)),
        # breaks down for long maturities
        (FordeHestonExpansion, (0.06, 0.08, 1.0, 1.0), (4e-4, 3e-2, 0.28, 1.0)),
    )
    failures = Failures()
    for expansion_type, tolerances, at_the_money in expansions:
        for j, term in enumerate(terms):
            expansion = expansion_type(kappa, theta, sigma, v0, rho, term)
            for strike, expected in zip(strikes, reference_vols[j], strict=True):
                calculated = expansion.implied_volatility(strike, forward)
                tolerance = at_the_money[j] if strike == forward else tolerances[j]
                failures.within(
                    calculated, expected, tolerance * expected, expansion_type.__name__, "term", term, "strike", strike
                )
    failures.check()


def _log_ch_f(engine: COSHestonEngine, n: int, t: float) -> Callable[[float], float]:
    """The function whose nth derivative at zero is the nth cumulant."""
    alpha = 1j
    for _ in range(1, n):
        alpha *= 1j
    return lambda u: (cmath.log(engine.ch_f(u, t)) / alpha).real


def test_cos_heston_cumulants() -> None:
    set_evaluation_date(date(7, FEB, 2017))
    day_counter = Actual365Fixed()
    model = heston_model(
        flat_rate(0.15, day_counter), flat_rate(0.075, day_counter), 100.0, (0.1, 4.0, 0.25, 0.4, -0.75)
    )
    engine = COSHestonEngine(model)
    failures = Failures()
    tolerance = 1e-7
    # order, step size, number of steps and tolerance
    cases = (
        (1, engine.c1, 1e-5, 5, tolerance),
        (2, engine.c2, 1e-2, 5, tolerance),
        (3, engine.c3, 5e-3, 7, tolerance),
        (4, engine.c4, 5e-2, 9, 10 * tolerance),
    )
    t = 0.01
    while t < 41.0:
        for n, cumulant, step_size, steps, limit in cases:
            numerical = NumericalDifferentiation.from_scheme(
                _log_ch_f(engine, n, t), n, step_size, steps, Scheme.Central
            )(0.0)
            failures.within(cumulant(t), numerical, limit, "cumulant", n, "t", t)
        t += t
    failures.check()


def test_cos_heston_engine() -> None:
    settlement_date = date(7, FEB, 2017)
    set_evaluation_date(settlement_date)
    day_counter = Actual365Fixed()
    s0 = 100.0
    model = heston_model(
        flat_rate(0.15, day_counter), flat_rate(0.07, day_counter), s0, (0.1, 4.0, 0.22, 1.8, -0.75)
    )
    engine = COSHestonEngine(model, 25, 600)
    failures = Failures()
    for option_type, strike, expected in (
        (_CALL, s0 + 20, 9.364410588426075),
        (_CALL, s0 + 150, 0.01036797658132471),
        (_PUT, s0 - 20, 5.319092971836708),
        (_PUT, s0 - 90, 0.01032681906278383),
    ):
        calculated = value(european(option_type, strike, settlement_date + years(1)), engine)
        failures.within(calculated, expected, 1e-10, option_type, "strike", strike)
    failures.check()


def test_cos_heston_engine_truncation() -> None:
    todays_date = date(22, AUG, 2022)
    set_evaluation_date(todays_date)
    zero = flat_rate(0.0, Actual365Fixed(), todays_date)
    model = heston_model(zero, zero, 100.0, (0.007, 0.8, 0.007, 0.1, -0.2))
    calculated = value(european(_CALL, 200.0, date(23, AUG, 2022)), COSHestonEngine(model))
    assert abs(calculated) <= 1e-7


def test_characteristic_fct() -> None:
    set_evaluation_date(date(30, MAR, 2017))
    day_counter = Actual365Fixed()
    model = heston_model(
        flat_rate(0.35, day_counter), flat_rate(0.17, day_counter), 100.0, (0.1, 2.0, 0.15, 0.8, -0.85)
    )
    cos_engine = COSHestonEngine(model)
    analytic_engine = AnalyticHestonEngine(model)
    failures = Failures()
    for u in (1.0, 0.45, 3.0, 4.0):
        for t in (0.01, 23.2, 3.2):
            c = cos_engine.ch_f(u, t)
            a = analytic_engine.ch_f(complex(u), t)
            failures.expect(abs(a - c) <= 100 * QL_EPSILON, "u", u, "t", t, "cosine", c, "analytic", a)
    failures.check()


def test_andersen_piterbarg_pricing() -> None:
    settlement_date = date(30, MAR, 2017)
    set_evaluation_date(settlement_date)
    day_counter = Actual365Fixed()
    model = heston_model(
        flat_rate(0.10, day_counter), flat_rate(0.06, day_counter), 100.0, (0.1, 1.0, 0.1, 0.75, 0.80)
    )

    def andersen_piterbarg(integration: Integration, *epsilon: float) -> AnalyticHestonEngine:
        return AnalyticHestonEngine.with_integration(
            model, AnalyticHestonEngine.AndersenPiterbarg, integration, *epsilon
        )

    engines = {
        "Gauss-Laguerre": andersen_piterbarg(Integration.gauss_laguerre()),
        "Gauss-Lobatto": andersen_piterbarg(Integration.gauss_lobatto(None, 1e-9, 10000), 1e-9),
        "discrete Simpson": andersen_piterbarg(Integration.discrete_simpson(256), 1e-8),
        "discrete trapezoid": andersen_piterbarg(Integration.discrete_trapezoid(164), 1e-8),
        "trapezoid": andersen_piterbarg(Integration.trapezoid(1e-8, 256), 1e-8),
        "exponential fitting": ExponentialFittingHestonEngine(model),
    }
    analytic_engine = AnalyticHestonEngine(model, 192)
    failures = Failures()
    for maturity in (days(1), weeks(1), years(1), years(10)):
        for option_type in (_CALL, _PUT):
            for strike in (50.0, 75.0, 90.0, 100.0, 110.0, 130.0, 150.0, 200.0):
                option = european(option_type, strike, settlement_date + maturity)
                expected = value(option, analytic_engine)
                for name, engine in engines.items():
                    calculated = value(option, engine)
                    failures.within(calculated, expected, 1e-8, name, maturity, option_type, "strike", strike)
    failures.check()


def test_andersen_piterbarg_control_variate_integrand() -> None:
    settlement_date = date(17, APR, 2017)
    set_evaluation_date(settlement_date)
    maturity_date = settlement_date + years(2)
    day_counter = Actual365Fixed()
    r, q = 0.075, 0.05
    r_ts = flat_rate(r, day_counter)
    q_ts = flat_rate(q, day_counter)
    maturity = day_counter.year_fraction(settlement_date, maturity_date)
    df = r_ts.discount(maturity)
    s0 = 100.0
    fwd = s0 * q_ts.discount(maturity) / df
    strike = 150.0
    sx = math.log(strike)
    dd = math.log(s0 * q_ts.discount(maturity) / df)

    v0, kappa, theta = 0.08, 4.0, 0.05
    model = heston_model(r_ts, q_ts, s0, (v0, kappa, theta, 0.5, -0.8))
    cos_engine = COSHestonEngine(model)
    engine = AnalyticHestonEngine.with_integration(
        model, AnalyticHestonEngine.AndersenPiterbarg, Integration.gauss_laguerre()
    )
    ref_npv = value(european(_CALL, strike, maturity_date), engine)

    def implied_variance(price: float) -> float:
        std_dev = black_formula_implied_std_dev(_CALL, strike, fwd, price, df)
        return std_dev * std_dev

    var = cos_engine.var(maturity)
    std_dev = math.sqrt(var)
    d = (math.log(s0 / strike) + (r - q) * maturity + 0.5 * var) / std_dev
    skew = cos_engine.skew(maturity)
    kurt = cos_engine.kurtosis(maturity)
    n = NormalDistribution()(d)
    q3 = 1 / 6.0 * s0 * std_dev * (2 * std_dev - d) * n
    q4 = 1 / 24.0 * s0 * std_dev * (d * d - 3 * d * std_dev - 1) * n
    q5 = (
        1 / 72.0 * s0 * std_dev * (d * d * d * d - 5 * d * d * d * std_dev - 6 * d * d + 15 * d * std_dev + 3) * n
    )
    bs_npv = black_formula(_CALL, strike, fwd, std_dev, df)

    # different variances for the control variate
    variances = (
        v0 * maturity,
        ((1 - math.exp(-kappa * maturity)) * (v0 - theta) / (kappa * maturity) + theta) * maturity,
        # the second moment
        var,
        # prices with the third and the fourth moment, C. Corrado and T. Su (1996-b), "Skewness and Kurtosis in
        # S&P 500 IndexReturns Implied by Option Prices", Journal of Financial Research 19 (2), 175-192
        implied_variance(bs_npv + skew * q3),
        implied_variance(bs_npv + skew * q3 + kurt * q4),
        # M. Rubinstein (1998), "Edgeworth Binomial Trees", Journal of Derivatives 5 (3), 20-27
        implied_variance(bs_npv + skew * q3 + kurt * q4 + skew * skew * q5),
        # the implied volatility
        implied_variance(ref_npv),
        # the remaining function becomes zero for u -> 0
        -8.0 * math.log(engine.ch_f(-0.5j, maturity).real),
    )
    failures = Failures()
    for i, variance in enumerate(variances):
        sigma_bs = math.sqrt(variance / maturity)
        u = 0.001
        while u < 15:
            z = complex(u, -0.5)
            phi_bs = cmath.exp(-0.5 * sigma_bs * sigma_bs * maturity * (z * z + complex(-z.imag, z.real)))
            ex = cmath.exp(complex(0.0, u * (dd - sx)))
            cv = (ex * (phi_bs - engine.ch_f(z, maturity)) / (u * u + 0.25)).real
            failures.expect(abs(cv) <= 0.03, "control variate", i, "u", u, "value", cv)
            u *= 1.05
    failures.check()


def test_andersen_piterbarg_convergence() -> None:
    set_evaluation_date(date(5, JUL, 2002))
    day_counter = Actual365Fixed()
    model = heston_model(
        flat_rate(0.01, day_counter), flat_rate(0.02, day_counter), 100.0, _ALAN_LEWIS_PARAMETERS
    )
    option = european(_CALL, 100.0, date(5, JUL, 2003))
    (reference,) = (call for strike, _, call in _ALAN_LEWIS if strike == 100.0)
    failures = Failures()
    for n, difference in (
        (10, 0.0892433814611486298),
        (20, 0.00013096156482816923),
        (30, 1.34107015270501506e-07),
        (40, 1.22913235145460931e-10),
        (50, 1.24344978758017533e-13),
    ):
        engine = AnalyticHestonEngine.with_integration(
            model, AnalyticHestonEngine.AndersenPiterbarg, Integration.discrete_trapezoid(n), 1e-13
        )
        failures.within(value(option, engine), reference, 1.25 * difference, "evaluations", n)
    failures.check()


def test_piecewise_time_dependent_ch_f_vs_heston_ch_f() -> None:
    settlement_date = date(5, JUL, 2017)
    set_evaluation_date(settlement_date)
    day_counter = Actual365Fixed()
    r_ts = flat_rate(0.01, day_counter)
    q_ts = flat_rate(0.02, day_counter)
    v0, kappa, theta, sigma, rho = parameters = (0.04, 4.0, 0.25, 1.0, -0.5)
    analytic_engine = AnalyticHestonEngine(heston_model(r_ts, q_ts, 100.0, parameters))
    ptd_engine = AnalyticPTDHestonEngine(
        PiecewiseTimeDependentHestonModel(
            risk_free_rate=r_ts,
            dividend_yield=q_ts,
            s0=SimpleQuote(100.0),
            v0=v0,
            theta=ConstantParameter(theta, PositiveConstraint()),
            kappa=ConstantParameter(kappa, PositiveConstraint()),
            sigma=ConstantParameter(sigma, PositiveConstraint()),
            rho=ConstantParameter(rho, BoundaryConstraint(-1.0, 1.0)),
            time_grid=TimeGrid.regular(day_counter.year_fraction(settlement_date, date(5, JUL, 2018)), 10),
        )
    )
    failures = Failures()
    r = 0.1
    while r < 4:
        for phi in range(0, 360, 60):
            t = 0.1
            while t <= 1.0:
                z = r * cmath.exp(complex(0, phi))
                a = analytic_engine.ch_f(z, t)
                b = ptd_engine.ch_f(z, t)
                failures.expect(abs(a - b) <= 100 * QL_EPSILON, "z", z, "t", t, "constant", a, "time dependent", b)
                t += 0.3
        r += 0.25
    failures.check()


def test_piecewise_time_dependent_comparison() -> None:
    settlement_date = date(5, JUL, 2017)
    set_evaluation_date(settlement_date)
    dc = Actual365Fixed()
    maturity_date = date(5, JUL, 2018)
    maturity = dc.year_fraction(settlement_date, maturity_date)
    r_ts = flat_rate(0.05, dc)
    q_ts = flat_rate(0.08, dc)
    v0, kappa, theta, rho = 0.1, 1.0, 0.1, -0.75
    times = [0.25, 0.75]
    sigmas = (0.30, 0.15, 1.25)
    sigma = PiecewiseConstantParameter(times, PositiveConstraint())
    for i, s in enumerate(sigmas):
        sigma.set_param(i, s)
    model = PiecewiseTimeDependentHestonModel(
        risk_free_rate=r_ts,
        dividend_yield=q_ts,
        s0=SimpleQuote(100.0),
        v0=v0,
        theta=ConstantParameter(theta, PositiveConstraint()),
        kappa=ConstantParameter(kappa, PositiveConstraint()),
        sigma=sigma,
        rho=ConstantParameter(rho, BoundaryConstraint(-1.0, 1.0)),
        time_grid=TimeGrid.with_mandatory([0.25, 0.75, 10.0]),
    )
    option = european(_CALL, 100.0, maturity_date)
    gatheral = value(option, AnalyticPTDHestonEngine(model))
    andersen_piterbarg = value(
        option,
        AnalyticPTDHestonEngine.with_integration(
            model, AnalyticPTDHestonEngine.AndersenPiterbarg, Integration.discrete_trapezoid(128), 1e-12
        ),
    )
    assert abs(gatheral - andersen_piterbarg) <= 1e-10

    def generator(
        spot: float, variance: float, vol_of_vol: float, length: float, steps: int, seed: int
    ) -> MultiPathGenerator:
        return MultiPathGenerator(
            heston_process(
                r_ts,
                q_ts,
                spot,
                (variance, kappa, theta, vol_of_vol, rho),
                Discretization.QuadraticExponentialMartingale,
            ),
            TimeGrid.regular(length, steps),
            PseudoRandom.make_sequence_generator(2 * steps, seed),
        )

    first_path_gen = generator(100.0, v0, sigmas[0], times[0], 6, 1234)
    urng = MersenneTwisterUniformRng(5678)
    stat = Statistics()
    df = r_ts.discount(maturity_date)
    payoff = PlainVanillaPayoff(_CALL, 100.0)
    for _ in range(10000):
        price = 0.0
        for sample in (first_path_gen.next, first_path_gen.antithetic):
            path1 = sample().value
            path2 = (
                generator(path1[0].back(), path1[1].back(), sigmas[1], times[1] - times[0], 12, urng.next_int32())
                .next()
                .value
            )
            path3 = (
                generator(path2[0].back(), path2[1].back(), sigmas[2], maturity - times[1], 6, urng.next_int32())
                .next()
                .value
            )
            price += 0.5 * payoff(path3[0].back())
        stat.add(price * df)
    assert abs(stat.mean() - gatheral) <= 3.0 * stat.error_estimate()


def test_piecewise_time_dependent_ch_f_asymtotic() -> None:
    settlement_date = date(5, JUL, 2017)
    set_evaluation_date(settlement_date)
    maturity_date = settlement_date + months(13)
    dc = Actual365Fixed()
    maturity = dc.year_fraction(settlement_date, maturity_date)
    r_ts = flat_rate(0.0, dc)
    model_times = [0.01, 0.5, 2.0]
    model_grid = TimeGrid.with_mandatory(model_times)
    v0 = 0.1
    s0 = 100.0
    sigmas = (0.01, 0.2, 0.6)
    thetas = (0.16, 0.06, 0.36)
    kappas = (1.0, 0.3, 4.0)
    rhos = (0.5, -0.75, -0.25)

    def parameter(
        values: tuple[float, float, float], constraint: PositiveConstraint | BoundaryConstraint
    ) -> PiecewiseConstantParameter:
        result = PiecewiseConstantParameter(model_times[:-1], constraint)
        for i, v in enumerate(values):
            result.set_param(i, v)
        return result

    model = PiecewiseTimeDependentHestonModel(
        risk_free_rate=r_ts,
        dividend_yield=r_ts,
        s0=SimpleQuote(s0),
        v0=v0,
        theta=parameter(thetas, PositiveConstraint()),
        kappa=parameter(kappas, PositiveConstraint()),
        sigma=parameter(sigmas, PositiveConstraint()),
        rho=parameter(rhos, BoundaryConstraint(-1.0, 1.0)),
        time_grid=model_grid,
    )
    eps = 1e-8
    engine = AnalyticPTDHestonEngine.with_integration(
        model, AnalyticPTDHestonEngine.AndersenPiterbarg, Integration.discrete_trapezoid(128), eps
    )

    d_u_inf = -complex(math.sqrt(1 - rhos[0] * rhos[0]), rhos[0]) / sigmas[0]
    dd = complex(
        kappas[0], (2 * kappas[0] * rhos[0] - sigmas[0]) / (2 * math.sqrt(1 - rhos[0] * rhos[0]))
    ) / (sigmas[0] * sigmas[0])
    c_u_inf = cc = clog = 0j
    for i, (sigma, theta, kappa, rho) in enumerate(zip(sigmas, thetas, kappas, rhos, strict=True)):
        tau = min(maturity, model_grid[i + 1]) - model_grid[i]
        root = math.sqrt(1 - rho * rho)
        c_u_inf += -kappa * theta * tau / sigma * complex(root, rho)
        cc += kappa * complex(2 * kappa, (2 * kappa * rho - sigma) / root) * tau * theta / (2 * sigma * sigma)
        d_i = (
            sigma / sigmas[i + 1] * complex(math.sqrt(1 - rhos[i + 1] * rhos[i + 1]), rhos[i + 1]) if i < 2 else 0j
        )
        clog += (
            2
            * kappa
            * theta
            / (sigma * sigma)
            * cmath.log(1.0 - (d_i - complex(root, rho)) / (d_i + complex(root, -rho)))
        )

    failures = Failures()
    u_m = Integration.andersen_piterbarg_integration_limit(
        -(c_u_inf + d_u_inf * v0).real, eps * math.pi / s0, v0, maturity
    )
    failures.within(u_m, 18.6918883427, 1e-5, "integration limit")

    u = 1e8
    expected = engine.ln_ch_f(complex(u), maturity)
    asymptotic = (d_u_inf * u + dd) * v0 + c_u_inf * u + cc + clog
    failures.expect(abs(expected - asymptotic) <= 0.01, "ln(ChF)", expected, "asymptotic", asymptotic)

    failures.within(value(european(_CALL, s0, maturity_date), engine), 17.43851162589377, 1e-9, "price")
    failures.check()


def test_small_sigma_expansion() -> None:
    settlement_date = date(20, MAR, 2020)
    set_evaluation_date(settlement_date)
    maturity_date = settlement_date + years(2)
    dc = Actual365Fixed()
    t = dc.year_fraction(settlement_date, maturity_date)
    r_ts = flat_rate(0.0, dc)
    theta = 0.1 * 0.1
    v0 = theta + 0.02
    kappa = 1.25
    sigma = 1e-9
    model = heston_model(r_ts, r_ts, 100.0, (v0, kappa, theta, sigma, -0.9))

    failures = Failures()
    calculated_ch_f = AnalyticHestonEngine(model).ch_f(complex(0.55, -0.5), t)
    expected_ch_f = complex(0.990463578538352651, 2.60693475987521132e-12)
    failures.expect(abs(expected_ch_f - calculated_ch_f) <= 1e-12, "characteristic function", calculated_ch_f)

    engine = AnalyticHestonEngine.with_integration(
        model, AnalyticHestonEngine.AndersenPiterbarg, Integration.gauss_laguerre(192)
    )
    std_dev = math.sqrt(((1 - math.exp(-kappa * t)) * (v0 - theta) / (kappa * t) + theta) * t)
    failures.within(
        value(european(_CALL, 120.0, maturity_date), engine),
        black_formula(_CALL, 120.0, 100.0, std_dev),
        50 * sigma,
        "price",
    )
    failures.check()


def test_small_sigma_expansion_4_exp_fitting() -> None:
    todays_date = date(13, MAR, 2020)
    set_evaluation_date(todays_date)
    dc = Actual365Fixed()
    r_ts = flat_rate(0.05, dc)
    q_ts = flat_rate(0.075, dc)
    spot = 100.0
    failures = Failures()

    # special case: reduce sigma
    maturity_date = date(14, MAR, 2021)
    maturity = dc.year_fraction(todays_date, maturity_date)
    fwd = spot * q_ts.discount(maturity) / r_ts.discount(maturity)
    v0, kappa, theta, rho = 0.04, 4.0, 0.04, -0.5
    moneyness = 0.1
    strike = math.exp(-moneyness * math.sqrt(theta * maturity)) * fwd
    expected = black_formula(_CALL, strike, fwd, math.sqrt(v0 * maturity), r_ts.discount(maturity))
    option = european(_CALL, strike, maturity_date)
    sigma = 1e-4
    while sigma > 1e-12:
        engine = ExponentialFittingHestonEngine(heston_model(r_ts, q_ts, spot, (v0, kappa, theta, sigma, rho)))
        failures.within(value(option, engine), expected, 0.01 * sigma, "sigma", sigma)
        sigma *= 0.1

    # generic cases
    for n in (1, 31, 182, 1850):
        maturity_date = todays_date + days(n)
        df = r_ts.discount(maturity_date)
        fwd = spot * q_ts.discount(maturity_date) / df
        t = dc.year_fraction(todays_date, maturity_date)
        option_type = _CALL
        for kappa in (0.5, 1.0, 4.0):
            for theta in (0.04, 0.09):
                for v0 in (0.025, 0.20):
                    engine = ExponentialFittingHestonEngine(
                        heston_model(r_ts, q_ts, spot, (v0, kappa, theta, 1e-13, -0.8))
                    )
                    std_dev = math.sqrt(((1 - math.exp(-kappa * t)) * (v0 - theta) / (kappa * t) + theta) * t)
                    strike = spot * math.exp(-10 * std_dev)
                    while strike < spot * math.exp(10 * std_dev):
                        failures.within(
                            value(european(option_type, strike, maturity_date), engine),
                            black_formula(option_type, strike, fwd, std_dev, df),
                            1e-10,
                            n, "days, kappa", kappa, "theta", theta, "v0", v0, option_type, "strike", strike,
                        )  # fmt: skip
                        option_type = _PUT if option_type == _CALL else _CALL
                        strike *= 1.2
    failures.check()


def test_exponential_fitting_4_strikes_and_maturities() -> None:
    todays_date = date(13, MAY, 2020)
    set_evaluation_date(todays_date)
    dc = Actual365Fixed()
    r_ts = flat_rate(0.0507, dc)
    q_ts = flat_rate(0.0469, dc)
    theta = 0.06
    engine = ExponentialFittingHestonEngine(heston_model(r_ts, q_ts, 1.0, (0.04, 2.5, theta, 0.75, -0.6)))

    moneyness = (-20, -10, -5, 2.5, 1, 0, 1, 2.5, 5, 10, 20)
    # from an implementation of the AnalyticHestonEngine with more digits,
    # https://github.com/klausspanderen/HestonExponentialFitting
    # fmt: off
    reference_values = {
        days(1): (
            1.1631865252540813e-58, 1.06426822273258466e-49, 6.92896489110422086e-16, 8.19515526286263236e-06,
            0.000625608178476390504, 0.00417261379371945684, 0.000625608178476390504, 8.19515526286263236e-06,
            1.92308901296741414e-10, 1.57327901822368115e-23, 5.7830515043285098e-58,
        ),
        months(1): (
            3.56081886910098813e-48, 2.9489071194212509e-23, 1.54181757781090727e-11, 0.000367960011879847279,
            0.00493886106106039818, 0.0227152343265593776, 0.00493886106106039818, 0.000367960011879847279,
            3.06653474407784574e-06, 8.86665241279348934e-11, 1.51206812371708868e-20,
        ),
        years(1): (
            4.18506719865401643e-29, 2.46637786897559908e-15, 1.75338784910563671e-08, 0.00284789176080218294,
            0.0199133097064688458, 0.0776848755698912041, 0.0199133097064688458, 0.00284789176080218294,
            0.00012462190796343504, 2.59755319566692257e-07, 1.13853114743124721e-12,
        ),
        years(10): (
            4.27612073892114211e-39, 1.08387452075906664e-25, 4.15179522944463802e-11, 0.00134157732880653131,
            0.029018582813884912, 0.176405213088554197, 0.029018582813884912, 0.00134157732880653131,
            5.43674074281991917e-06, 6.51443921040230507e-11, 9.25756999394709285e-21,
        ),
    }
    # fmt: on
    failures = Failures()
    for maturity, references in reference_values.items():
        maturity_date = todays_date + maturity
        t = dc.year_fraction(todays_date, maturity_date)
        df = r_ts.discount(t)
        fwd = q_ts.discount(t) / df
        for m, reference in zip(moneyness, references, strict=True):
            strike = math.exp(-m * math.sqrt(theta * t)) * fwd
            # The references are those of the options out of the money.
            call = reference if fwd < strike else (fwd - strike) * df + reference
            put = reference if fwd > strike else reference - (fwd - strike) * df
            for option_type, expected in ((_CALL, call), (_PUT, put)):
                calculated = value(european(option_type, strike, maturity_date), engine)
                failures.within(calculated, expected, 1e-8, maturity, option_type, "strike", strike)
    failures.check()


def test_heston_engine_integration() -> None:
    integration = Integration.gauss_lobatto(1e-12, 1e-12)
    calls = 0

    def max_bound() -> float:
        nonlocal calls
        calls += 1
        return 1.0

    for bound in (1.0, max_bound):
        assert abs(integration.calculate(1.0, lambda x: x * x, bound) - 1 / 3.0) <= 1e-10
    assert calls > 0


def test_optimal_control_variate_choice() -> None:
    v0, rho, sigma, kappa, theta = 0.0225, 0.5, 2.0, 0.1, 0.01
    t = 2.0
    choice = AnalyticHestonEngine.optimal_control_variate
    assert choice(t, v0, kappa, theta, sigma, rho) == AnalyticHestonEngine.AsymptoticChF
    assert choice(t, v0, kappa, theta, 0.05, rho) == AnalyticHestonEngine.AngledContour
    assert choice(t, 0.5, kappa, theta, sigma, rho) == AnalyticHestonEngine.AngledContour


def test_asymptotic_control_variate() -> None:
    todays_date = date(4, AUG, 2020)
    set_evaluation_date(todays_date)
    dc = Actual365Fixed()
    r_ts = flat_rate(0.0, dc)
    theta = 0.01
    model = heston_model(r_ts, r_ts, 1.0, (0.0225, 0.1, theta, 2.0, 0.5))
    maturity_date = todays_date + years(2)
    t = dc.year_fraction(todays_date, maturity_date)

    expected_values = {
        -15: 0.0074676425640918,
        -10: 0.008680823863233695,
        -5: 0.010479611906112223,
        0: 0.023590088942038945,
        5: 0.0019575784806211706,
        10: 0.0005490310253748906,
        15: 0.0001657118753134695,
    }
    optimal_cv = AnalyticHestonEngine.OptimalCV
    failures = Failures()
    for name, engine in (
        (
            "Lobatto",
            AnalyticHestonEngine.with_integration(model, optimal_cv, Integration.gauss_lobatto(1e-10, 1e-10, 100000)),
        ),
        ("Laguerre", AnalyticHestonEngine.with_integration(model, optimal_cv, Integration.gauss_laguerre(96))),
        ("exponential fitting", ExponentialFittingHestonEngine(model)),
    ):
        for moneyness, expected in expected_values.items():
            strike = math.exp(-moneyness * math.sqrt(theta * t))
            option = european(_CALL if strike > 1.0 else _PUT, strike, maturity_date)
            failures.within(value(option, engine), expected, 5e-8, name, "moneyness", moneyness)
            if isinstance(engine, AnalyticHestonEngine):
                evaluations = engine.number_of_evaluations()
                failures.expect(evaluations <= 5000, name, "moneyness", moneyness, "evaluations", evaluations)
    failures.check()


def test_local_vol_from_heston_model() -> None:
    todays_date = date(28, JUN, 2021)
    set_evaluation_date(todays_date)
    dc = Actual365Fixed()
    maturity_date = todays_date + years(1)
    r_ts = ZeroCurve(
        [todays_date, todays_date + days(90), todays_date + days(180), maturity_date],
        [0.075, 0.05, 0.075, 0.1],
        dc,
    )
    q_ts = ZeroCurve([todays_date, todays_date + days(90), maturity_date], [0.06, 0.04, 0.12], dc)
    model = heston_model(r_ts, q_ts, 100.0, (0.1, 1.0, 0.16, 0.8, -0.75))
    optimal_cv = AnalyticHestonEngine.OptimalCV

    option = european(_CALL, 120.0, maturity_date)
    expected = value(
        option, AnalyticHestonEngine.with_integration(model, optimal_cv, Integration.gauss_laguerre(192))
    )
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=q_ts,
        risk_free_ts=r_ts,
        black_vol_ts=HestonBlackVolSurface(model, optimal_cv, Integration.gauss_laguerre(24)),
    )
    engine = FdBlackScholesVanillaEngine(process, 25, 125, 1, FdmSchemeDesc.douglas(), True, 0.4)
    calculated = value(option, engine)
    assert abs(calculated - expected) <= 0.002


def test_heston_black_vol_surface_atm_level() -> None:
    today = date(4, MAR, 2026)
    set_evaluation_date(today)
    dc = Actual365Fixed()
    s0 = 100.0
    r_ts = flat_rate(0.05, dc, today)
    q_ts = flat_rate(0.02, dc, today)
    surface = HestonBlackVolSurface(heston_model(r_ts, q_ts, s0, (0.04, 1.0, 0.04, 0.3, -0.5)))
    failures = Failures()
    for t in (0.25, 1.0, 5.0):
        failures.within(surface.atm_level(t), s0 * q_ts.discount(t) / r_ts.discount(t), 1e-12, "t", t)
    failures.check()


def test_analytic_pdf_heston_engine() -> None:
    settlement_date = date(5, JAN, 2014)
    set_evaluation_date(settlement_date)
    day_counter = Actual365Fixed()
    risk_free_ts = flat_rate(0.07, day_counter)
    model = heston_model(risk_free_ts, flat_rate(0.185, day_counter), 100.0, (0.1, 4.0, 0.05, 1.0, -0.5))
    tolerance = 1e-6
    pdf_engine = AnalyticPDFHestonEngine(model, tolerance)
    analytic_engine = AnalyticHestonEngine(model, 178)
    maturity_date = date(5, JUL, 2014)
    maturity = day_counter.year_fraction(settlement_date, maturity_date)
    failures = Failures()

    # 1. plain vanilla calls
    for strike in range(40, 190, 20):
        option = european(_CALL, float(strike), maturity_date)
        failures.within(
            value(option, pdf_engine), value(option, analytic_engine), 3 * tolerance, "vanilla, strike", strike
        )

    # 2. digital calls, approximated with a call spread, and the distribution function
    d = risk_free_ts.discount(maturity_date)
    eps = 0.01
    for strike in range(40, 190, 10):
        digital = VanillaOption(CashOrNothingPayoff(_CALL, float(strike), 1.0), EuropeanExercise(maturity_date))
        long_call = value(european(_CALL, strike - eps, maturity_date), analytic_engine)
        short_call = value(european(_CALL, strike + eps, maturity_date), analytic_engine)
        expected = (long_call - short_call) / (2 * eps)
        failures.within(value(digital, pdf_engine), expected, tolerance, "digital, strike", strike)
        failures.within(
            pdf_engine.cdf(float(strike), maturity), 1.0 - expected / d, tolerance, "distribution, strike", strike
        )
    failures.check()
