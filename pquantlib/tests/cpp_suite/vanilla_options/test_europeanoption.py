"""European options: literature values, greeks, implied volatilities and every engine against the formula.

# C++ parity: test-suite/europeanoption.cpp (v1.44.1).

Its other cases are in ``tests/pricingengines/vanilla/test_european_option_edges.py``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from pquantlib.cashflows.dividend import dividend_vector
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.interpolations.bicubic_spline import Bicubic
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy, PseudoRandom
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc, FdmSchemeType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import (
    AssetOrNothingPayoff,
    CashOrNothingPayoff,
    GapPayoff,
    OptionType,
    PlainVanillaPayoff,
    StrikedTypePayoff,
)
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_dividend_european_engine import AnalyticDividendEuropeanEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.fft_vanilla_engine import FFTVanillaEngine
from pquantlib.pricingengines.vanilla.integral_engine import IntegralEngine
from pquantlib.pricingengines.vanilla.mc_european_engine import MakeMCEuropeanEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.black_scholes_process import BlackScholesProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import BlackVarianceSurface
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import BlackVolTermStructure
from pquantlib.termstructures.yield_.forward_curve import ForwardCurve
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import Flag, flat_rate, flat_vol, relative_error, time_to_days

_CALL, _PUT = OptionType.Call, OptionType.Put


def _process(
    spot: Quote, q: YieldTermStructure, r: YieldTermStructure, vol: BlackVolTermStructure
) -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(x0=spot, dividend_ts=q, risk_free_ts=r, black_vol_ts=vol)


class _Market:
    """The quotes of a case and the process on them."""

    def __init__(self, today: Date | None) -> None:
        day_counter = Actual360()
        self.spot, self.q, self.r, self.vol = (SimpleQuote(0.0) for _ in range(4))
        self.process = _process(
            self.spot,
            flat_rate(self.q, day_counter, today),
            flat_rate(self.r, day_counter, today),
            flat_vol(self.vol, day_counter, today),
        )

    def set(self, spot: float, q: float, r: float, vol: float) -> None:
        self.spot.set_value(spot)
        self.q.set_value(q)
        self.r.set_value(r)
        self.vol.set_value(vol)

    def __str__(self) -> str:
        return f"spot {self.spot.value()}, q {self.q.value()}, r {self.r.value()}, vol {self.vol.value()}"


def _describe(option: VanillaOption) -> str:
    payoff = option.payoff()
    assert isinstance(payoff, StrikedTypePayoff)
    return f"{payoff.name()} {payoff.option_type().name} {payoff.strike()} to {option.exercise().last_date()}"


def _today() -> Date:
    return ObservableSettings().evaluation_date_or_today()


def _check_engine_consistency(
    make_engine: Callable[[BlackScholesMertonProcess], PricingEngine], tolerance: dict[str, float]
) -> None:
    """``testEngineConsistency``: the engine against the formula, with greeks if there is a tolerance for them."""
    today = _today()
    market = _Market(today)
    failures: list[str] = []
    for option_type in (_CALL, _PUT):
        for strike in (75.0, 100.0, 125.0):
            for length in (1,):
                exercise = EuropeanExercise(today + length * 360)
                payoff = PlainVanillaPayoff(option_type, strike)
                reference = EuropeanOption(payoff, exercise)
                reference.set_pricing_engine(AnalyticEuropeanEngine(market.process))
                option = EuropeanOption(payoff, exercise)
                option.set_pricing_engine(make_engine(market.process))
                for u in (100.0,):
                    for q in (0.00, 0.05):
                        for r in (0.01, 0.05, 0.15):
                            for v in (0.11, 0.50, 1.20):
                                market.set(u, q, r, v)
                                expected = {"value": reference.npv()}
                                calculated = {"value": option.npv()}
                                if len(tolerance) > 1 and option.npv() > market.spot.value() * 1.0e-5:
                                    for greek in ("delta", "gamma", "theta"):
                                        expected[greek] = getattr(reference, greek)()
                                        calculated[greek] = getattr(option, greek)()
                                failures += [
                                    f"{greek} of {_describe(option)}, {market}: {value}, expected {expected[greek]}"
                                    for greek, value in calculated.items()
                                    if not relative_error(expected[greek], value, u) <= tolerance[greek]
                                ]
    assert failures == []


# Option pricing formulas, E.G. Haug, McGraw-Hill 1998
_VALUES = [
    # pag 2-8
    # type, strike,   spot,    q,    r,    t,  vol,   value,    tol
    (_CALL, 65.00, 60.00, 0.00, 0.08, 0.25, 0.30, 2.1334, 1.0e-4),
    (_PUT, 95.00, 100.00, 0.05, 0.10, 0.50, 0.20, 2.4648, 1.0e-4),
    (_PUT, 19.00, 19.00, 0.10, 0.10, 0.75, 0.28, 1.7011, 1.0e-4),
    (_CALL, 19.00, 19.00, 0.10, 0.10, 0.75, 0.28, 1.7011, 1.0e-4),
    (_CALL, 1.60, 1.56, 0.08, 0.06, 0.50, 0.12, 0.0291, 1.0e-4),
    (_PUT, 70.00, 75.00, 0.05, 0.10, 0.50, 0.35, 4.0870, 1.0e-4),
    # pag 24
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 0.0205, 1.0e-4),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734, 1.0e-4),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 9.9413, 1.0e-4),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25, 0.3150, 1.0e-4),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25, 3.1217, 1.0e-4),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 10.3556, 1.0e-4),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35, 0.9474, 1.0e-4),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35, 4.3693, 1.0e-4),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 11.1381, 1.0e-4),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15, 0.8069, 1.0e-4),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15, 4.0232, 1.0e-4),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 10.5769, 1.0e-4),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25, 2.7026, 1.0e-4),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25, 6.6997, 1.0e-4),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 12.7857, 1.0e-4),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35, 4.9329, 1.0e-4),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35, 9.3679, 1.0e-4),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 15.3086, 1.0e-4),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 9.9210, 1.0e-4),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734, 1.0e-4),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 0.0408, 1.0e-4),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25, 10.2155, 1.0e-4),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25, 3.1217, 1.0e-4),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 0.4551, 1.0e-4),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35, 10.8479, 1.0e-4),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35, 4.3693, 1.0e-4),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 1.2376, 1.0e-4),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15, 10.3192, 1.0e-4),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15, 4.0232, 1.0e-4),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 1.0646, 1.0e-4),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25, 12.2149, 1.0e-4),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25, 6.6997, 1.0e-4),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 3.2734, 1.0e-4),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35, 14.4452, 1.0e-4),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35, 9.3679, 1.0e-4),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 5.7963, 1.0e-4),
    # pag 27
    (_CALL, 40.00, 42.00, 0.08, 0.04, 0.75, 0.35, 5.0975, 1.0e-4),
]


def test_values() -> None:
    today = _today()
    market = _Market(today)
    failures: list[str] = []
    for option_type, strike, s, q, r, t, v, expected, limit in _VALUES:
        option = EuropeanOption(
            PlainVanillaPayoff(option_type, strike), EuropeanExercise(today + time_to_days(t))
        )
        market.set(s, q, r, v)
        for engine, tolerance in (
            (AnalyticEuropeanEngine(market.process), limit),
            (FdBlackScholesVanillaEngine(market.process, 200, 400), 1.0e-3),
        ):
            option.set_pricing_engine(engine)
            calculated = option.npv()
            if not abs(calculated - expected) <= tolerance:
                failures.append(
                    f"{type(engine).__name__}, {_describe(option)}, {market}: {calculated}, not {expected}"
                )
    assert failures == []


# the same book, pages 11 to 16: type, strike, spot, q, r, t, vol, value
_GREEKS = [
    ("delta", _CALL, 100.00, 105.00, 0.10, 0.10, 0.500000, 0.36, 0.5946),
    ("delta", _PUT, 100.00, 105.00, 0.10, 0.10, 0.500000, 0.36, -0.3566),
    ("elasticity", _PUT, 100.00, 105.00, 0.10, 0.10, 0.500000, 0.36, -4.8775),
    ("gamma", _CALL, 60.00, 55.00, 0.00, 0.10, 0.750000, 0.30, 0.0278),
    ("gamma", _PUT, 60.00, 55.00, 0.00, 0.10, 0.750000, 0.30, 0.0278),
    ("vega", _CALL, 60.00, 55.00, 0.00, 0.10, 0.750000, 0.30, 18.9358),
    ("vega", _PUT, 60.00, 55.00, 0.00, 0.10, 0.750000, 0.30, 18.9358),
    ("theta", _PUT, 405.00, 430.00, 0.05, 0.07, 1.0 / 12.0, 0.20, -31.1924),
    ("theta_per_day", _PUT, 405.00, 430.00, 0.05, 0.07, 1.0 / 12.0, 0.20, -0.0855),
    ("rho", _CALL, 75.00, 72.00, 0.00, 0.09, 1.000000, 0.19, 38.7325),
    ("dividend_rho", _PUT, 490.00, 500.00, 0.05, 0.08, 0.250000, 0.15, 42.2254),
]


def test_greek_values() -> None:
    today = _today()
    market = _Market(today)
    engine = AnalyticEuropeanEngine(market.process)
    failures: list[str] = []
    for greek, option_type, strike, s, q, r, t, v, expected in _GREEKS:
        market.set(s, q, r, v)
        option = EuropeanOption(
            PlainVanillaPayoff(option_type, strike), EuropeanExercise(today + time_to_days(t))
        )
        option.set_pricing_engine(engine)
        calculated = getattr(option, greek)()
        if not abs(calculated - expected) <= 1e-4:
            failures.append(f"{greek} of {_describe(option)}, {market}: {calculated}, not {expected}")
    assert failures == []


def test_greeks() -> None:
    tolerance = 1.0e-5
    greeks = ("delta", "gamma", "theta", "rho", "dividend_rho", "vega")
    today = _today()
    settings = ObservableSettings()
    settings.evaluation_date = today
    market = _Market(None)
    dt = Actual360().year_fraction(today - 1, today + 1)
    failures: list[str] = []

    def bumped(quote: SimpleQuote, step: float, option: EuropeanOption) -> float:
        value = quote.value()
        quote.set_value(value + step)
        up = option.npv()
        quote.set_value(value - step)
        down = option.npv()
        quote.set_value(value)
        return (up - down) / (2 * step)

    for option_type in (_CALL, _PUT):
        for strike in (50.0, 99.5, 100.0, 100.5, 150.0):
            for residual_time in (1.0, 2.0):
                exercise = EuropeanExercise(today + time_to_days(residual_time))
                for payoff in (
                    PlainVanillaPayoff(option_type, strike),
                    CashOrNothingPayoff(option_type, strike, 100.0),
                    AssetOrNothingPayoff(option_type, strike),
                    GapPayoff(option_type, strike, 100.0),
                ):
                    option = EuropeanOption(payoff, exercise)
                    option.set_pricing_engine(AnalyticEuropeanEngine(market.process))
                    for u in (100.0,):
                        for q in (0.04, 0.05, 0.06):
                            for r in (0.01, 0.05, 0.15):
                                for v in (0.11, 0.50, 1.20):
                                    market.set(u, q, r, v)
                                    value = option.npv()
                                    calculated = {greek: getattr(option, greek)() for greek in greeks}
                                    if not value > market.spot.value() * 1.0e-5:
                                        continue
                                    expected: dict[str, float] = {}

                                    du = u * 1.0e-4
                                    market.spot.set_value(u + du)
                                    value_p, delta_p = option.npv(), option.delta()
                                    market.spot.set_value(u - du)
                                    value_m, delta_m = option.npv(), option.delta()
                                    market.spot.set_value(u)
                                    expected["delta"] = (value_p - value_m) / (2 * du)
                                    expected["gamma"] = (delta_p - delta_m) / (2 * du)

                                    expected["rho"] = bumped(market.r, r * 1.0e-4, option)
                                    expected["dividend_rho"] = bumped(market.q, q * 1.0e-4, option)
                                    expected["vega"] = bumped(market.vol, v * 1.0e-4, option)

                                    settings.evaluation_date = today - 1
                                    value_m = option.npv()
                                    settings.evaluation_date = today + 1
                                    value_p = option.npv()
                                    settings.evaluation_date = today
                                    expected["theta"] = (value_p - value_m) / dt

                                    failures += [
                                        f"{greek} of {_describe(option)}, {market}: "
                                        f"{calculated[greek]}, expected {expected[greek]}"
                                        for greek in greeks
                                        if not relative_error(expected[greek], calculated[greek], u)
                                        <= tolerance
                                    ]
    assert failures == []


def _check_implied_volatilities(*, with_dividends: bool) -> None:
    max_evaluations, tolerance = 100, 1.0e-6
    today = _today()
    market = _Market(today)
    failures: list[str] = []
    for option_type in (_CALL, _PUT):
        for strike in (90.0, 99.5, 100.0, 100.5, 110.0):
            for length in (36, 180, 360, 1080):
                option = EuropeanOption(
                    PlainVanillaPayoff(option_type, strike), EuropeanExercise(today + length)
                )
                dividends = dividend_vector([today + length // 2], [1.0]) if with_dividends else []
                option.set_pricing_engine(
                    AnalyticDividendEuropeanEngine(market.process, dividends)
                    if with_dividends
                    else AnalyticEuropeanEngine(market.process)
                )
                for u in (90.0, 95.0, 99.9, 100.0, 100.1, 105.0, 110.0):
                    for q in (0.01, 0.05, 0.10):
                        for r in (0.01, 0.05, 0.10):
                            for v in (0.01, 0.20, 0.30, 0.70, 0.90):
                                market.set(u, q, r, v)
                                value = option.npv()
                                if value == 0.0:
                                    continue
                                # shift the guess; if the price does not move, solving is pointless and unstable
                                market.vol.set_value(v * 0.5)
                                if abs(value - option.npv()) <= 1.0e-12:
                                    continue
                                try:
                                    implied = option.implied_volatility(
                                        value, market.process, tolerance, max_evaluations, dividends=dividends
                                    )
                                except LibraryException as e:
                                    failures.append(
                                        f"{_describe(option)}, {market}, vol {v}, value {value}: {e}"
                                    )
                                    implied = 0.0
                                if not abs(implied - v) <= tolerance:
                                    # the difference might not matter
                                    market.vol.set_value(implied)
                                    value2 = option.npv()
                                    if not relative_error(value, value2, u) <= tolerance:
                                        failures.append(
                                            f"{_describe(option)}, {market}: {value} with volatility {v}, "
                                            f"{value2} with the implied one"
                                        )
    assert failures == []


def test_implied_vol() -> None:
    _check_implied_volatilities(with_dividends=False)


def test_implied_vol_with_dividends() -> None:
    _check_implied_volatilities(with_dividends=True)


def test_implied_vol_containment() -> None:
    today = _today()
    market = _Market(today)
    market.set(100.0, 0.05, 0.03, 0.20)
    exercise = EuropeanExercise(today + Period(1, TimeUnit.Years))
    payoff = PlainVanillaPayoff(_CALL, 100.0)
    engine = AnalyticEuropeanEngine(market.process)
    # both use the same process, which the calls of either must not change
    option1 = EuropeanOption(payoff, exercise)
    option1.set_pricing_engine(engine)
    option2 = EuropeanOption(payoff, exercise)
    option2.set_pricing_engine(engine)

    reference = option2.npv()
    flag = Flag()
    option2.register_with(flag)

    option1.implied_volatility(reference * 1.5, market.process, 1.0e-6, 100)
    assert not flag.is_up(), "the calculation triggered a change in another instrument"
    option2.recalculate()
    assert abs(option2.npv() - reference) < 1.0e-8

    market.vol.set_value(market.vol.value() * 1.5)
    assert flag.is_up(), "volatility change not notified"
    assert abs(option2.npv() - reference) > 1.0e-8


def _check_binomial_engine(tree: TreeBuilder, steps: int, value_tolerance: float) -> None:
    _check_engine_consistency(
        lambda process: BinomialVanillaEngine(process, steps, tree),
        {"value": value_tolerance, "delta": 1.0e-3, "gamma": 1.0e-4, "theta": 0.03},
    )


def test_jr_binomial_engines() -> None:
    _check_binomial_engine(TreeBuilder.JarrowRudd, 251, 0.002)


def test_crr_binomial_engines() -> None:
    _check_binomial_engine(TreeBuilder.CoxRossRubinstein, 501, 0.02)


def test_eqp_binomial_engines() -> None:
    _check_binomial_engine(TreeBuilder.AdditiveEQPBinomialTree, 501, 0.02)


def test_tgeo_binomial_engines() -> None:
    _check_binomial_engine(TreeBuilder.Trigeorgis, 251, 0.002)


def test_tian_binomial_engines() -> None:
    _check_binomial_engine(TreeBuilder.Tian, 251, 0.002)


def test_lr_binomial_engines() -> None:
    _check_binomial_engine(TreeBuilder.LeisenReimer, 251, 1.0e-6)


def test_joshi_binomial_engines() -> None:
    _check_binomial_engine(TreeBuilder.Joshi4, 251, 1.0e-7)


def test_fd_engines() -> None:
    _check_engine_consistency(
        lambda process: FdBlackScholesVanillaEngine(process, 500, 500),
        {"value": 1.0e-4, "delta": 1.0e-6, "gamma": 1.0e-6, "theta": 1.0e-3},
    )


def test_integral_engines() -> None:
    _check_engine_consistency(IntegralEngine, {"value": 0.0001})


def test_mc_engines() -> None:
    _check_engine_consistency(
        lambda process: (
            MakeMCEuropeanEngine(process, PseudoRandom)
            .with_steps(1)
            .with_samples(40000)
            .with_seed(42)
            .engine()
        ),
        {"value": 0.01},
    )


def test_qmc_engines() -> None:
    _check_engine_consistency(
        lambda process: (
            MakeMCEuropeanEngine(process, LowDiscrepancy).with_steps(1).with_samples(4095).engine()
        ),
        {"value": 0.01},
    )


_LOCAL_VOL_STRIKES = [
    100.0, 500.0, 2000.0, 3400.0, 3600.0, 3800.0, 4000.0, 4200.0, 4400.0, 4500.0,
    4600.0, 4800.0, 5000.0, 5200.0, 5400.0, 5600.0, 7500.0, 10000.0, 20000.0, 30000.0,
]  # fmt: skip
_LOCAL_VOLS = [
    1.015873, 1.015873, 1.015873, 0.89729, 0.796493, 0.730914, 0.631335, 0.568895,
    0.711309, 0.711309, 0.711309, 0.641309, 0.635593, 0.583653, 0.508045, 0.463182,
    0.516034, 0.500534, 0.500534, 0.500534, 0.448706, 0.416661, 0.375470, 0.353442,
    0.516034, 0.482263, 0.447713, 0.387703, 0.355064, 0.337438, 0.316966, 0.306859,
    0.497587, 0.464373, 0.430764, 0.374052, 0.344336, 0.328607, 0.310619, 0.301865,
    0.479511, 0.446815, 0.414194, 0.361010, 0.334204, 0.320301, 0.304664, 0.297180,
    0.461866, 0.429645, 0.398092, 0.348638, 0.324680, 0.312512, 0.299082, 0.292785,
    0.444801, 0.413014, 0.382634, 0.337026, 0.315788, 0.305239, 0.293855, 0.288660,
    0.428604, 0.397219, 0.368109, 0.326282, 0.307555, 0.298483, 0.288972, 0.284791,
    0.420971, 0.389782, 0.361317, 0.321274, 0.303697, 0.295302, 0.286655, 0.282948,
    0.413749, 0.382754, 0.354917, 0.316532, 0.300016, 0.292251, 0.284420, 0.281164,
    0.400889, 0.370272, 0.343525, 0.307904, 0.293204, 0.286549, 0.280189, 0.277767,
    0.390685, 0.360399, 0.334344, 0.300507, 0.287149, 0.281380, 0.276271, 0.274588,
    0.383477, 0.353434, 0.327580, 0.294408, 0.281867, 0.276746, 0.272655, 0.271617,
    0.379106, 0.349214, 0.323160, 0.289618, 0.277362, 0.272641, 0.269332, 0.268846,
    0.377073, 0.347258, 0.320776, 0.286077, 0.273617, 0.269057, 0.266293, 0.266265,
    0.399925, 0.369232, 0.338895, 0.289042, 0.265509, 0.255589, 0.249308, 0.249665,
    0.423432, 0.406891, 0.373720, 0.314667, 0.281009, 0.263281, 0.246451, 0.242166,
    0.453704, 0.453704, 0.453704, 0.381255, 0.334578, 0.305527, 0.268909, 0.251367,
    0.517748, 0.517748, 0.517748, 0.416577, 0.364770, 0.331595, 0.287423, 0.264285,
]  # fmt: skip


def test_local_volatility() -> None:
    settlement = Date.from_ymd(5, Month.July, 2002)
    ObservableSettings().evaluation_date = settlement
    day_counter = Actual365Fixed()

    days = [13, 41, 75, 165, 256, 345, 524, 703]
    dates = [settlement, *(settlement + t for t in days)]
    rates = [0.0357, 0.0357, 0.0349, 0.0341, 0.0355, 0.0359, 0.0368, 0.0386, 0.0401]
    surface = BlackVarianceSurface(
        reference_date=settlement,
        calendar=TARGET(),
        dates=dates[1:],
        strikes=_LOCAL_VOL_STRIKES,
        black_vol_matrix=np.array(_LOCAL_VOLS).reshape(len(_LOCAL_VOL_STRIKES), len(days)),
        day_counter=day_counter,
    )
    surface.set_interpolation(Bicubic())
    process = _process(
        SimpleQuote(4500.00),
        flat_rate(0.0, day_counter, settlement),
        ZeroCurve(dates, rates, day_counter),
        surface,
    )
    schemes = {
        "Douglas": FdmSchemeDesc.douglas(),
        "Crank-Nicolson": FdmSchemeDesc.crank_nicolson(),
        "Mod. Craig-Sneyd": FdmSchemeDesc.modified_craig_sneyd(),
    }

    tolerance = 0.001
    failures: list[str] = []
    for i in range(2, len(dates), 2):
        for j in range(3, len(_LOCAL_VOL_STRIKES) - 5, 5):
            option = EuropeanOption(
                PlainVanillaPayoff(_CALL, _LOCAL_VOL_STRIKES[j]), EuropeanExercise(dates[i])
            )
            option.set_pricing_engine(AnalyticEuropeanEngine(process))
            expected = {name: getattr(option, name)() for name in ("npv", "delta", "gamma")}

            # implied pricing first
            option.set_pricing_engine(FdBlackScholesVanillaEngine(process, 200, 400))
            for name, value in expected.items():
                calculated = getattr(option, name)()
                if not abs(value - calculated) <= tolerance * value:
                    failures.append(f"{name} of {_describe(option)}: {calculated}, expected {value}")

            # delta and gamma of a local volatility are not the same by definition
            for scheme, description in schemes.items():
                option.set_pricing_engine(
                    FdBlackScholesVanillaEngine(process, 25, 100, 0, description, True, 0.35)
                )
                calculated = option.npv()
                if not abs(expected["npv"] - calculated) <= tolerance * expected["npv"]:
                    failures.append(
                        f"local volatility, {scheme}, {_describe(option)}: {calculated}, expected {expected['npv']}"
                    )
    assert failures == []


def test_analytic_engine_discount_curve() -> None:
    today = _today()
    market = _Market(today)
    market.set(1000.0, 0.01, 0.015, 0.02)
    discount_rate = SimpleQuote(0.015)
    discount_curve = flat_rate(discount_rate, Actual360(), today)

    option = EuropeanOption(
        PlainVanillaPayoff(_CALL, 1025.0), EuropeanExercise(today + Period(1, TimeUnit.Years))
    )
    option.set_pricing_engine(AnalyticEuropeanEngine(market.process))
    npv_single_curve = option.npv()
    option.set_pricing_engine(AnalyticEuropeanEngine(market.process, discount_curve))
    assert option.npv() == npv_single_curve
    discount_rate.set_value(0.023)
    assert option.npv() != npv_single_curve


def test_pde_schemes() -> None:
    today = Date.from_ymd(18, Month.February, 2018)
    ObservableSettings().evaluation_date = today
    day_counter = Actual365Fixed()
    process = _process(
        SimpleQuote(100.0),
        flat_rate(0.06, day_counter, today),
        flat_rate(0.10, day_counter, today),
        flat_vol(0.35, day_counter, today),
    )
    # Crank-Nicolson and Douglas are the same in one dimension
    schemes = {
        "Douglas": (15, FdmSchemeDesc.douglas()),
        "Crank-Nicolson": (15, FdmSchemeDesc.crank_nicolson()),
        "Implicit-Euler": (500, FdmSchemeDesc.implicit_euler()),
        "Explicit-Euler": (1000, FdmSchemeDesc.explicit_euler()),
        "Method-of-Lines": (1, FdmSchemeDesc.method_of_lines()),
        "Hundsdorfer": (10, FdmSchemeDesc.hundsdorfer()),
        "Craig-Sneyd": (10, FdmSchemeDesc.craig_sneyd()),
        "Modified Craig-Sneyd": (15, FdmSchemeDesc.modified_craig_sneyd()),
        "TR-BDF2": (15, FdmSchemeDesc.tr_bdf2()),
    }
    option = VanillaOption(
        PlainVanillaPayoff(_PUT, 100.0), EuropeanExercise(today + Period(6, TimeUnit.Months))
    )
    option.set_pricing_engine(AnalyticEuropeanEngine(process))
    expected = option.npv()

    failures: list[str] = []
    for name, (time_steps, scheme) in schemes.items():
        option.set_pricing_engine(FdBlackScholesVanillaEngine(process, time_steps, 100, 0, scheme))
        calculated = option.npv()
        if not abs(expected - calculated) <= 0.006:
            failures.append(f"{name}: {calculated}, expected {expected}")
    assert failures == []


def test_fd_engine_with_non_constant_parameters() -> None:
    today = _today()
    day_counter = Actual360()
    dates = [today + 90 * i for i in range(5)]
    curve = ForwardCurve(dates, [0.0, 0.001, 0.002, 0.005, 0.01], day_counter)
    process = BlackScholesProcess(
        x0=SimpleQuote(190.0), risk_free_ts=curve, black_vol_ts=flat_vol(0.20, day_counter, today)
    )
    option = EuropeanOption(PlainVanillaPayoff(_CALL, 190.0), EuropeanExercise(today + 360))
    option.set_pricing_engine(AnalyticEuropeanEngine(process))
    expected = option.npv()
    option.set_pricing_engine(FdBlackScholesVanillaEngine(process, 200, 201))
    assert abs(expected - option.npv()) <= 0.01


def test_douglas_vs_crank_nicolson() -> None:
    today = Date.from_ymd(5, Month.October, 2018)
    ObservableSettings().evaluation_date = today
    day_counter = Actual365Fixed()
    process = _process(
        SimpleQuote(100.0),
        flat_rate(0.02, day_counter, today),
        flat_rate(0.075, day_counter, today),
        flat_vol(0.25, day_counter, today),
    )
    option = VanillaOption(
        PlainVanillaPayoff(_PUT, 102.0), EuropeanExercise(today + Period(6, TimeUnit.Months))
    )
    option.set_pricing_engine(AnalyticEuropeanEngine(process))
    expected = option.npv()

    failures: list[str] = []
    theta = 0.2
    while theta < 0.81:
        npv: dict[FdmSchemeType, float] = {}
        for scheme in (FdmSchemeType.CrankNicolsonType, FdmSchemeType.DouglasType):
            option.set_pricing_engine(
                FdBlackScholesVanillaEngine(process, 500, 100, 0, FdmSchemeDesc(scheme, theta, 0.0))
            )
            npv[scheme] = option.npv()
        crank_nicolson, douglas = npv.values()
        if not abs(crank_nicolson - expected) <= 1e-2:
            failures.append(f"theta {theta}: Crank-Nicolson {crank_nicolson}, expected {expected}")
        if not abs(crank_nicolson - douglas) <= 1e-12:
            failures.append(f"theta {theta}: Crank-Nicolson {crank_nicolson}, Douglas {douglas}")
        theta += 0.1
    assert failures == []


def test_fft_engines() -> None:
    _check_engine_consistency(FFTVanillaEngine, {"value": 0.01})
