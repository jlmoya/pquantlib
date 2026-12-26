"""American and shout options: literature values, greeks, dividends, parity and the QD+ engines.

# C++ parity: test-suite/americanoption.cpp (v1.44.1).

Its other cases are in ``tests/pricingengines/vanilla/test_american_edge_cases.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from pquantlib.cashflows.dividend import dividend_vector
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.integrals.integrator import Integrator
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.math.randomnumbers.inverse_cumulative_rng import InverseCumulativeRng
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.statistics.incremental_statistics import IncrementalStatistics
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.barone_adesi_whaley_engine import BaroneAdesiWhaleyApproximationEngine
from pquantlib.pricingengines.vanilla.bjerksund_stensland_engine import BjerksundStenslandApproximationEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_shout_engine import FdBlackScholesShoutEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import (
    FdBlackScholesVanillaEngine,
    MakeFdBlackScholesVanillaEngine,
)
from pquantlib.pricingengines.vanilla.ju_quadratic_engine import JuQuadraticApproximationEngine
from pquantlib.pricingengines.vanilla.qd_fp_american_engine import (
    QdFpAmericanEngine,
    QdFpIterationScheme,
    QdFpLegendreScheme,
    QdFpLegendreTanhSinhScheme,
    QdFpTanhSinhIterationScheme,
)
from pquantlib.pricingengines.vanilla.qd_plus_american_engine import QdPlusAmericanEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate, flat_vol, relative_error, time_to_days

_CALL, _PUT = OptionType.Call, OptionType.Put
_M, _Y = TimeUnit.Months, TimeUnit.Years


def _set_today(day: int, month: Month, year: int) -> Date:
    today = Date.from_ymd(day, month, year)
    ObservableSettings().evaluation_date = today
    return today


def _process(
    spot: float | Quote,
    q: float | Quote,
    r: float | Quote,
    vol: float | Quote,
    day_counter: DayCounter,
    today: Date | None = None,
) -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=spot if isinstance(spot, Quote) else SimpleQuote(spot),
        dividend_ts=flat_rate(q, day_counter, today),
        risk_free_ts=flat_rate(r, day_counter, today),
        black_vol_ts=flat_vol(vol, day_counter, today),
    )


class _Market:
    """The quotes of a case."""

    def __init__(self) -> None:
        self.spot, self.q, self.r, self.vol = (SimpleQuote(0.0) for _ in range(4))

    def process(self, day_counter: DayCounter, today: Date | None = None) -> BlackScholesMertonProcess:
        return _process(self.spot, self.q, self.r, self.vol, day_counter, today)

    def set(self, spot: float, q: float, r: float, vol: float) -> None:
        self.spot.set_value(spot)
        self.q.set_value(q)
        self.r.set_value(r)
        self.vol.set_value(vol)

    def __str__(self) -> str:
        return f"spot {self.spot.value()}, q {self.q.value()}, r {self.r.value()}, vol {self.vol.value()}"


def _option(
    option_type: OptionType, strike: float, exercise: Exercise, engine: PricingEngine | None = None
) -> VanillaOption:
    option = VanillaOption(PlainVanillaPayoff(option_type, strike), exercise)
    if engine is not None:
        option.set_pricing_engine(engine)
    return option


type _Row = tuple[OptionType, float, float, float, float, float, float, float]


def _check_values(
    values: list[_Row], make_engine: Callable[[BlackScholesMertonProcess], PricingEngine], tolerance: float
) -> None:
    today = ObservableSettings().evaluation_date_or_today()
    market = _Market()
    engine = make_engine(market.process(Actual360(), today))
    failures: list[str] = []
    for option_type, strike, s, q, r, t, v, expected in values:
        maturity = today + time_to_days(t)
        market.set(s, q, r, v)
        calculated = _option(option_type, strike, AmericanExercise(today, maturity), engine).npv()
        if not abs(calculated - expected) <= tolerance:
            failures.append(
                f"{option_type.name} {strike} to {maturity}, {market}: {calculated}, not {expected}"
            )
    assert failures == []


# Option pricing formulas, E.G. Haug, McGraw-Hill 1998, page 24. These were replicated only up to the second digit
# by the VB code of Haug, on which the C++ implementation is based.
_BARONE_ADESI_WHALEY_VALUES: list[_Row] = [
    # type, strike,   spot,    q,    r,    t,  vol,   value
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 0.0206),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8771),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 10.0089),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25, 0.3159),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25, 3.1280),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 10.3919),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35, 0.9495),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35, 4.3777),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 11.1679),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15, 0.8208),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15, 4.0842),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 10.8087),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25, 2.7437),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25, 6.8015),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 13.0170),
    (_CALL, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35, 5.0063),
    (_CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35, 9.5106),
    (_CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 15.5689),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 10.0000),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8770),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 0.0410),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25, 10.2533),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25, 3.1277),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 0.4562),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35, 10.8787),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35, 4.3777),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 1.2402),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15, 10.5595),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15, 4.0842),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 1.0822),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25, 12.4419),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25, 6.8014),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 3.3226),
    (_PUT, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35, 14.6945),
    (_PUT, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35, 9.5104),
    (_PUT, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 5.8823),
    (_PUT, 100.00, 100.00, 0.00, 0.00, 0.50, 0.15, 4.2294),
]


def test_barone_adesi_whaley_values() -> None:
    _check_values(_BARONE_ADESI_WHALEY_VALUES, BaroneAdesiWhaleyApproximationEngine, 3.0e-3)


_BJERKSUND_STENSLAND_VALUES: list[_Row] = [
    # type, strike,   spot,    q,    r,    t,  vol,   value, tol
    # from "Option pricing formulas", Haug, McGraw-Hill 1998, pag 27
    (_CALL, 40.00, 42.00, 0.08, 0.04, 0.75, 0.35, 5.2704),
    # from "Option pricing formulas", Haug, McGraw-Hill 1998, VBA code
    (_PUT, 40.00, 36.00, 0.00, 0.06, 1.00, 0.20, 4.4531),
    # ATM option with very small volatility, reference value taken from R
    (_CALL, 100, 100, 0.05, 0.05, 1.0, 0.0021, 0.08032314),
    # ATM option with very small volatility,
    # reference value taken from Barone-Adesi and Whaley Approximation
    (_CALL, 100, 100, 0.05, 0.05, 1.0, 0.0001, 0.003860656),
    (_CALL, 100, 99.99, 0.05, 0.05, 1.0, 0.0001, 0.00081),
    # ITM option with a very small volatility
    (_CALL, 100, 110, 0.05, 0.05, 1.0, 0.0001, 10.0),
    (_PUT, 110, 100, 0.05, 0.05, 1.0, 0.0001, 10.0),
    # ATM option with a very large volatility
    (_PUT, 100, 110, 0.05, 0.05, 1.0, 10, 95.12289),
]


def test_bjerksund_stensland_values() -> None:
    _check_values(_BJERKSUND_STENSLAND_VALUES, BjerksundStenslandApproximationEngine, 5.0e-5)


# An Approximate Formula for Pricing American Options, N. Ju, Journal of Derivatives, Winter 1999
_JU_VALUES: list[_Row] = [
    # type, strike,   spot,    q,    r,    t,     vol,   value, tol
    # These values are from Exhibit 3 - Short dated Put Options
    (_PUT, 35.00, 40.00, 0.0, 0.0488, 0.0833, 0.2, 0.006),
    (_PUT, 35.00, 40.00, 0.0, 0.0488, 0.3333, 0.2, 0.201),
    (_PUT, 35.00, 40.00, 0.0, 0.0488, 0.5833, 0.2, 0.433),
    (_PUT, 40.00, 40.00, 0.0, 0.0488, 0.0833, 0.2, 0.851),
    (_PUT, 40.00, 40.00, 0.0, 0.0488, 0.3333, 0.2, 1.576),
    (_PUT, 40.00, 40.00, 0.0, 0.0488, 0.5833, 0.2, 1.984),
    (_PUT, 45.00, 40.00, 0.0, 0.0488, 0.0833, 0.2, 5.000),
    (_PUT, 45.00, 40.00, 0.0, 0.0488, 0.3333, 0.2, 5.084),
    (_PUT, 45.00, 40.00, 0.0, 0.0488, 0.5833, 0.2, 5.260),
    (_PUT, 35.00, 40.00, 0.0, 0.0488, 0.0833, 0.3, 0.078),
    (_PUT, 35.00, 40.00, 0.0, 0.0488, 0.3333, 0.3, 0.697),
    (_PUT, 35.00, 40.00, 0.0, 0.0488, 0.5833, 0.3, 1.218),
    (_PUT, 40.00, 40.00, 0.0, 0.0488, 0.0833, 0.3, 1.309),
    (_PUT, 40.00, 40.00, 0.0, 0.0488, 0.3333, 0.3, 2.477),
    (_PUT, 40.00, 40.00, 0.0, 0.0488, 0.5833, 0.3, 3.161),
    (_PUT, 45.00, 40.00, 0.0, 0.0488, 0.0833, 0.3, 5.059),
    (_PUT, 45.00, 40.00, 0.0, 0.0488, 0.3333, 0.3, 5.699),
    (_PUT, 45.00, 40.00, 0.0, 0.0488, 0.5833, 0.3, 6.231),
    (_PUT, 35.00, 40.00, 0.0, 0.0488, 0.0833, 0.4, 0.247),
    (_PUT, 35.00, 40.00, 0.0, 0.0488, 0.3333, 0.4, 1.344),
    (_PUT, 35.00, 40.00, 0.0, 0.0488, 0.5833, 0.4, 2.150),
    (_PUT, 40.00, 40.00, 0.0, 0.0488, 0.0833, 0.4, 1.767),
    (_PUT, 40.00, 40.00, 0.0, 0.0488, 0.3333, 0.4, 3.381),
    (_PUT, 40.00, 40.00, 0.0, 0.0488, 0.5833, 0.4, 4.342),
    (_PUT, 45.00, 40.00, 0.0, 0.0488, 0.0833, 0.4, 5.288),
    (_PUT, 45.00, 40.00, 0.0, 0.0488, 0.3333, 0.4, 6.501),
    (_PUT, 45.00, 40.00, 0.0, 0.0488, 0.5833, 0.4, 7.367),
    # Type in Exhibits 4 and 5 if you have some spare time ;-)
    # type, strike,   spot,    q,    r,    t,     vol,   value, tol
    # values from Exhibit 6 - Long dated Call Options with dividends
    (_CALL, 100.00, 80.00, 0.07, 0.03, 3.0, 0.2, 2.605),
    (_CALL, 100.00, 90.00, 0.07, 0.03, 3.0, 0.2, 5.182),
    (_CALL, 100.00, 100.00, 0.07, 0.03, 3.0, 0.2, 9.065),
    (_CALL, 100.00, 110.00, 0.07, 0.03, 3.0, 0.2, 14.430),
    (_CALL, 100.00, 120.00, 0.07, 0.03, 3.0, 0.2, 21.398),
    (_CALL, 100.00, 80.00, 0.07, 0.03, 3.0, 0.4, 11.336),
    (_CALL, 100.00, 90.00, 0.07, 0.03, 3.0, 0.4, 15.711),
    (_CALL, 100.00, 100.00, 0.07, 0.03, 3.0, 0.4, 20.760),
    (_CALL, 100.00, 110.00, 0.07, 0.03, 3.0, 0.4, 26.440),
    (_CALL, 100.00, 120.00, 0.07, 0.03, 3.0, 0.4, 32.709),
    (_CALL, 100.00, 80.00, 0.07, 0.00001, 3.0, 0.3, 5.552),
    (_CALL, 100.00, 90.00, 0.07, 0.00001, 3.0, 0.3, 8.868),
    (_CALL, 100.00, 100.00, 0.07, 0.00001, 3.0, 0.3, 13.158),
    (_CALL, 100.00, 110.00, 0.07, 0.00001, 3.0, 0.3, 18.458),
    (_CALL, 100.00, 120.00, 0.07, 0.00001, 3.0, 0.3, 24.786),
    (_CALL, 100.00, 80.00, 0.03, 0.07, 3.0, 0.3, 12.177),
    (_CALL, 100.00, 90.00, 0.03, 0.07, 3.0, 0.3, 17.411),
    (_CALL, 100.00, 100.00, 0.03, 0.07, 3.0, 0.3, 23.402),
    (_CALL, 100.00, 110.00, 0.03, 0.07, 3.0, 0.3, 30.028),
    (_CALL, 100.00, 120.00, 0.03, 0.07, 3.0, 0.3, 37.177),
]


def test_ju_values() -> None:
    _check_values(_JU_VALUES, JuQuadraticApproximationEngine, 1.0e-3)


def test_fd_values() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    market = _Market()
    process = market.process(Actual360(), today)
    fine_engine = FdBlackScholesVanillaEngine(process, 100, 400)
    default_engine = FdBlackScholesVanillaEngine(process)
    failures: list[str] = []
    for option_type, strike, s, q, r, t, v, expected in _JU_VALUES:
        market.set(s, q, r, v)
        option = _option(option_type, strike, AmericanExercise(today, today + time_to_days(t)), fine_engine)
        fine = option.npv()
        name = f"{option_type.name} {strike} after {t}, {market}"
        if not abs(fine - expected) <= 8.0e-2:
            failures.append(f"{name}: {fine}, expected {expected}")
        option.set_pricing_engine(default_engine)
        default = option.npv()
        if not abs(fine - default) <= 2e-2:
            failures.append(f"{name}: {default} with the default grid, {fine} with the fine one")
    assert failures == []


def _check_fd_greeks(make_engine: Callable[[BlackScholesMertonProcess], PricingEngine]) -> None:
    tolerance = {"delta": 7.0e-4, "gamma": 2.0e-4}
    today = ObservableSettings().evaluation_date_or_today()
    ObservableSettings().evaluation_date = today
    market = _Market()
    process = market.process(Actual360())
    failures: list[str] = []
    for option_type in (_CALL, _PUT):
        for strike in (50.0, 99.5, 100.0, 100.5, 150.0):
            for years in (1, 2):
                exercise = AmericanExercise(today, today + Period(years, _Y))
                option = _option(option_type, strike, exercise, make_engine(process))
                for u in (100.0,):
                    for q in (0.04, 0.05, 0.06):
                        for r in (0.01, 0.05, 0.15):
                            for v in (0.11, 0.50, 1.20):
                                market.set(u, q, r, v)
                                value = option.npv()
                                calculated = {"delta": option.delta(), "gamma": option.gamma()}
                                if not value > market.spot.value() * 1.0e-5:
                                    continue
                                du = u * 1.0e-4
                                market.spot.set_value(u + du)
                                value_p, delta_p = option.npv(), option.delta()
                                market.spot.set_value(u - du)
                                value_m, delta_m = option.npv(), option.delta()
                                market.spot.set_value(u)
                                expected = {
                                    "delta": (value_p - value_m) / (2 * du),
                                    "gamma": (delta_p - delta_m) / (2 * du),
                                }
                                failures += [
                                    f"{greek} of {option_type.name} {strike}, {years} years, {market}: "
                                    f"{calculated[greek]}, expected {expected[greek]}"
                                    for greek, limit in tolerance.items()
                                    if not relative_error(expected[greek], calculated[greek], u) <= limit
                                ]
    assert failures == []


def test_fd_american_greeks() -> None:
    _check_fd_greeks(lambda process: FdBlackScholesVanillaEngine(process, 50))


def test_fd_shout_greeks() -> None:
    _check_fd_greeks(lambda process: FdBlackScholesShoutEngine(process, 50))


def test_fd_shout_npv() -> None:
    today = _set_today(4, Month.February, 2021)
    process = _process(100.0, 0.03, 0.06, 0.25, Actual365Fixed())
    engine = FdBlackScholesShoutEngine(process, 400, 200)
    exercise = AmericanExercise(today + Period(5, _Y))
    failures: list[str] = []
    for strike, option_type, expected in (
        (105.0, _PUT, 19.136),
        (105.0, _CALL, 28.211),
        (120.0, _PUT, 28.02),
        (80.0, _CALL, 40.785),
    ):
        calculated = _option(option_type, strike, exercise, engine).npv()
        if not abs(calculated - expected) <= 2e-2:
            failures.append(f"{option_type.name} {strike}: {calculated}, expected {expected}")
    assert failures == []


def test_zero_vol_fd_shout_npv() -> None:
    today = _set_today(14, Month.February, 2021)
    process = _process(100.0, 0.03, 0.07, 1e-6, Actual365Fixed())
    maturity = today + Period(1, _Y)
    dividend_date = today + Period(3, _M)
    dividends = dividend_vector([dividend_date], [10.0])
    exercise = AmericanExercise(today, maturity)

    american = _option(
        _PUT, 100.0, exercise, FdBlackScholesVanillaEngine(process, 50, 50, dividends=dividends)
    ).npv()
    shout = _option(
        _PUT, 100.0, exercise, FdBlackScholesShoutEngine(process, 50, 50, dividends=dividends)
    ).npv()
    r = process.risk_free_rate()
    df = r.discount(maturity) / r.discount(dividend_date)
    assert abs(american - shout / df) <= 1e-3


def test_large_dividend_shout_npv() -> None:
    today = _set_today(21, Month.February, 2021)
    process = _process(100.0, 0.0, 0.0, 0.25, Actual365Fixed())
    maturity = today + Period(6, _M)
    dividend_date = today + Period(3, _M)
    dividends = dividend_vector([dividend_date], [30.0])

    calculated = _option(
        _CALL,
        80.0,
        AmericanExercise(today, maturity),
        FdBlackScholesShoutEngine(process, 100, 400, dividends=dividends),
    ).npv()
    until_dividend = _option(
        _CALL, 80.0, AmericanExercise(today, dividend_date), FdBlackScholesShoutEngine(process, 100, 400)
    ).npv()
    r = process.risk_free_rate()
    expected = until_dividend * r.discount(maturity) / r.discount(dividend_date)
    assert abs(expected - calculated) <= 5e-2


def test_escrowed_vs_spot_american_option() -> None:
    today = _set_today(27, Month.February, 2021)
    vol = SimpleQuote(0.3)
    process = _process(100.0, 0.08, 0.04, vol, Actual360())
    dividend_dates = [today + Period(10, _M)]
    dividend_amounts = [10.0]

    option = _option(_CALL, 100.0, AmericanExercise(today, today + Period(12, _M)))
    dividends = dividend_vector(dividend_dates, dividend_amounts)
    option.set_pricing_engine(FdBlackScholesVanillaEngine(process, 100, 400, dividends=dividends))
    spot_npv, spot_delta = option.npv(), option.delta()

    vol.set_value(100 / 90.0 * 0.3)
    option.set_pricing_engine(
        MakeFdBlackScholesVanillaEngine(process)
        .with_t_grid(100)
        .with_x_grid(400)
        .with_cash_dividends(dividend_dates, dividend_amounts)
        .with_cash_dividend_model(FdBlackScholesVanillaEngine.Escrowed)
        .engine()
    )
    assert abs(option.npv() - spot_npv) <= 1e-2
    assert abs(option.delta() - spot_delta) <= 1e-2


def test_today_is_dividend_date() -> None:
    today = _set_today(27, Month.February, 2021)
    vol = SimpleQuote(0.3)
    process = _process(100.0, 0.05, 0.07, vol, Actual360())
    option = _option(_PUT, 90.0, AmericanExercise(today, today + Period(12, _M)))
    tolerance = 5e-2

    def engines(first_dividend: Date) -> list[PricingEngine]:
        return [
            MakeFdBlackScholesVanillaEngine(process)
            .with_t_grid(100)
            .with_x_grid(400)
            .with_cash_dividends([first_dividend, today + Period(11, _M)], [5.0, 5.0])
            .with_cash_dividend_model(model)
            .engine()
            for model in (FdBlackScholesVanillaEngine.Spot, FdBlackScholesVanillaEngine.Escrowed)
        ]

    spot_engine, escrowed_engine = engines(today)
    option.set_pricing_engine(spot_engine)
    spot_npv, spot_delta = option.npv(), option.delta()
    with pytest.raises(LibraryException):
        option.theta()

    vol.set_value(100 / 95.0 * 0.3)
    option.set_pricing_engine(escrowed_engine)
    escrowed_npv, escrowed_delta = option.npv(), option.delta()
    with pytest.raises(LibraryException):
        option.theta()
    assert abs(escrowed_npv - spot_npv) <= tolerance
    assert abs(escrowed_delta - spot_delta) <= tolerance

    spot_engine, escrowed_engine = engines(today + 1)
    vol.set_value(0.3)
    option.set_pricing_engine(spot_engine)
    spot_npv = option.npv()
    vol.set_value(100 / 95.0 * 0.3)
    option.set_pricing_engine(escrowed_engine)
    escrowed_npv = option.npv()
    option.theta()
    assert abs(escrowed_npv - spot_npv) <= tolerance


def test_call_put_parity() -> None:
    # R.L. McDonald, M.D. Schroder: A parity result for American option
    day_counter = Actual365Fixed()
    today = _set_today(8, Month.April, 2022)
    failures: list[str] = []
    for spot, strike, days, vol, r, q in (
        (100.0, 100.0, 365, 0.5, 0.15, 0.02),
        (100.0, 90.0, 365, 0.5, 0.15, 0.02),
        (100.0, 125.0, 730, 0.4, 0.15, 0.05),
        (100.0, 125.0, 730, 0.4, 0.06, 0.05),
    ):
        maturity = today + days
        t_grid = int(day_counter.year_fraction(today, maturity) * 50)
        exercise = AmericanExercise(today, maturity)
        put = _option(
            _PUT,
            strike,
            exercise,
            FdBlackScholesVanillaEngine(_process(spot, q, r, vol, day_counter), t_grid, 400),
        ).npv()
        call = _option(
            _CALL,
            spot,
            exercise,
            FdBlackScholesVanillaEngine(_process(strike, r, q, vol, day_counter), t_grid, 400),
        ).npv()
        if not abs(put - call) <= 0.001:
            failures.append(
                f"spot {spot}, strike {strike}, {days} days, vol {vol}, r {r}, q {q}: {put}, {call}"
            )
    assert failures == []


def test_qd_plus_boundary_values() -> None:
    engine = QdPlusAmericanEngine(None, 10)
    failures: list[str] = []
    for tau, expected in (
        (4.9, 87.76960949965387),
        (4.0, 88.39053003614612),
        (2.5, 90.14327315762256),
        (1.0, 94.49793803095984),
        (0.1, 106.2588964442338),
    ):
        evaluations, boundary = engine.put_exercise_boundary_at_tau(100.0, 120.0, 0.1, 0.03, 0.25, 5.0, tau)
        if not abs(boundary - expected) <= 1e-12:
            failures.append(f"tau {tau}: {boundary}, expected {expected}")
        if evaluations > 10:
            failures.append(f"tau {tau}: {evaluations} evaluations")
    assert failures == []


def test_qd_plus_boundary_convergence() -> None:
    solvers = QdPlusAmericanEngine.SolverType
    maturity = 10.0
    failures: list[str] = []
    for r, q, strike, limit in (
        (0.10, 0.03, 120.0, 2000),
        (0.0001, 0.03, 120.0, 2000),
        (0.0001, 0.000002, 120.0, 2000),
        (0.01, 0.75, 120.0, 2000),
        (0.03, 0.0, 30.0, 2000),
        (0.03, 0.0, 1e7, 2500),
        (0.075, 0.0, 1e-8, 2000),
    ):
        for solver in (solvers.Brent, solvers.Newton, solvers.Ridder, solvers.Halley, solvers.SuperHalley):
            engine = QdPlusAmericanEngine(None, solver_type=solver, eps=1e-8)
            evaluations = 0
            t = 0.0
            while t < maturity:
                evaluations += engine.put_exercise_boundary_at_tau(100.0, strike, r, q, 0.25, maturity, t)[0]
                t += 0.1
            max_evaluations = 750 if solver in (solvers.Halley, solvers.SuperHalley) else limit
            if evaluations > max_evaluations:
                failures.append(f"{solver.name}, r {r}, q {q}, strike {strike}: {evaluations} evaluations")
    assert failures == []


# type, spot, strike, days to maturity, volatility, r, q, value, precision
_QD_EDGES = [
    # standard put option
    (_PUT, 100.0, 120.0, 3650, 0.25, 0.10, 0.03, 22.97383256003585, 1e-8),
    # call-put parity on standard option
    (_CALL, 120.0, 100.0, 3650, 0.25, 0.03, 0.10, 22.97383256003585, 1e-8),
    # zero strike put
    (_PUT, 100.0, 0.0, 365, 0.25, 0.02, 0.02, 0.0, 1e-14),
    (_PUT, 100.0, 1e-8, 365, 0.25, 0.02, 0.02, 0.0, 1e-14),
    # zero strike call
    (_CALL, 100.0, 0.0, 365, 0.25, 0.05, 0.01, 100.0, 1e-11),
    (_CALL, 100.0, 1e-7, 365, 0.25, 0.05, 0.01, 100.0 - 1e-7, 1e-9),
    # zero vol call
    (_CALL, 100.0, 50.0, 365, 0.0, 0.05, 0.01, 51.4435121498811085, 1e-10),
    (_CALL, 100.0, 50.0, 365, 1e-8, 0.05, 0.01, 51.4435121498811156, 1e-8),
    # zero vol put 1
    (_PUT, 100.0, 120.0, 4 * 3650, 1e-6, 0.01, 0.50, 108.980920365700442, 1e-4),
    (_PUT, 100.0, 120.0, 4 * 3650, 0.0, 0.01, 0.50, 108.980904561184602, 1e-10),
    # zero vol put 2
    (_PUT, 100.0, 120.0, 365, 1e-7, 0.05, 0.01, 20.0, 1e-9),
    (_PUT, 100.0, 120.0, 365, 0.0, 0.05, 0.01, 20.0, 1e-12),
    # zero vol put 3
    (_PUT, 100.0, 120.0, 365, 1e-7, 0.00, 0.05, 24.8770575499286082, 1e-8),
    (_PUT, 100.0, 120.0, 365, 0.0, 0.00, 0.05, 24.8770575499286082, 1e-10),
    # zero spot put
    (_PUT, 1e-6, 120.0, 365, 0.25, -0.075, 0.05, 129.346097154926355, 1e-9),
    (_PUT, 0.0, 120.0, 365, 0.25, -0.075, 0.05, 129.346098106155779, 1e-10),
    # zero spot call
    (_CALL, 1e-6, 120.0, 365, 0.25, 0.075, 0.05, 0.0, 1e-14),
    (_CALL, 0.0, 120.0, 365, 0.25, 0.075, 0.05, 0.0, 1e-14),
    # put option with one day left
    (_PUT, 100.0, 120.0, 1, 0.25, 0.05, 0.0, 20.0, 1e-10),
    # put option at maturity
    (_PUT, 100.0, 120.0, 0, 0.25, 0.05, 0.0, 0.0, 1e-14),
    # zero everything
    (_PUT, 0.0, 0.0, 365, 0.0, 0.0, 0.0, 0.0, 1e-14),
    # zero strike call with zero vol
    (_CALL, 100.0, 1e-7, 365, 1e-8, 0.05, 0.025, 100.0 - 1e-7, 1e-8),
    (_CALL, 100.0, 0.0, 365, 1e-8, 0.05, 0.025, 100.0, 1e-8),
    (_CALL, 100.0, 1e-7, 365, 0.0, 0.05, 0.025, 100.0 - 1e-7, 1e-8),
    (_CALL, 100.0, 0.0, 365, 0.0, 0.05, 0.025, 100.0, 1e-8),
    # zero spot call with zero vol
    (_CALL, 1e-8, 100, 365, 1e-8, 0.05, 0.025, 0.0, 1e-10),
    (_CALL, 0.0, 100, 365, 0.0, 0.05, 0.025, 0.0, 1e-14),
    # zero interest rate call
    (_CALL, 100, 100, 365, 0.25, 0.0, 0.025, 8.871505915120776, 1e-8),
    # zero dividend rate call
    (_CALL, 100, 100, 365, 0.25, 0.05, 0.0, 12.3359989303687243, 1e-8),
    # extreme spot call
    (_CALL, 1e10, 100, 365, 0.25, 0.01, 0.05, 1e10 - 100.0, -1),
    # extreme strike call
    (_CALL, 100, 1e10, 365, 0.25, 0.01, 0.05, 0.0, 1e-14),
    # extreme vol call
    (_CALL, 100, 100, 365, 100.0, 0.01, 0.05, 99.9874942266127, 1e-8),
    # extreme dividend yield call
    (_CALL, 100, 100, 365, 0.25, 0.10, 10.0, 0.1159627202107989, 1e-8),
    # extreme maturity call
    (_CALL, 100, 100, 170 * 365, 0.25, 0.01, 0.002, 80.37468392429741, 1e-8),
]

_QD_PDE_VALUES = [
    581.46895, 113.78442, 581.44547, 1408.579, 49.19448, 1060.27367,
    834.83366, 176.48305, 120.38008, 307.11264, 602.7006, 233.80171,
    204.74596, 0.30987, 0, 0, 5.36215, 0.01711, 0, 84.51193, 0.67131,
    0.06414, 152.67188, 54.75257, 90.31861, 168.50289, 18.38926, 0,
    282.4995, 0, 0.08428, 12.30929, 42.26359, 139.87748, 0.28724, 0.00421,
    0, 0.00206, 0, 658.60427, 140.51139, 23.17387, 0.35612, 0, 909.14828,
    0, 0.11549, 5.46749, 144.25428, 2576.6754, 562.16484, 0, 122.725,
    383.48463, 278.7447, 3.52566, 82.34348, 81.06139, 0, 10.42824,
    4.95917, 25.28602, 31.38869, 3.53697, 0, 0.012, 0, 0.4263, 162.16184,
    0.4618, 97.714, 283.03442, 0.38176, 70.25367, 134.94142, 2.19293,
    226.4746, 76.74309, 46.03123, 15.76214, 0.01666, 1806.26208, 0,
    103.93726, 6.82956, 337.81301, 0.64236, 677.63248, 25.01763,
    443.79052, 1793.78327, 118.6293, 185.79849, 11.59313, 679.01736,
    17.99005, 403.57554, 1.67418, 0, 0.03795, 3326.09089, 71.1996,
    0, 485.10353, 0, 1681.25166, 0, 43.15432, 0.75825, 0.05895, 34.71493,
    0.00015, 5.58671, 115.98793, 37.7713, 399.24494, 0.00766, 445.42207,
    152.65397, 0, 47.05874, 0.96921, 14.21875, 257.84754, 109.62533,
    2553.99295, 138.46663, 192.33614, 81.41877, 18.21403, 113.926,
    27.28409, 174.77093, 42.70527, 0.90326, 0, 967.9901, 616.0143,
    253.56442, 0.00397, 2493.82098, 9.29406, 11.00023, 0, 0, 234.12481,
    0, 72.46356, 0, 9.00932, 48.67934, 29.42756, 13.4271, 0, 0, 0, 0, 20.71417,
    48.57474, 2.26452, 0, 109.0243, 0, 21.26801, 1.21164, 0, 86.25232,
    36.00437, 4.53844, 7.40503, 313.53602, 379.76105, 165.84347, 77.19665,
    9.02466, 0.10634, 214.84982, 6.13387, 133.44645, 303.25953, 0,
    134.26724, 246.89804, 0, 123.32975, 32.83429, 9.56819, 7.42582, 0,
    73.82832, 196.84831, 0.00001, 72.70391, 2173.8649, 123.00513,
    153.83539, 21.63003, 209.84752, 30.12425, 0, 197.6502, 0, 164.02863,
    7.65143, 56.57631, 2392.70018, 0, 0, 34.23457, 171.08459, 0.49387,
    31.13395, 237.68801, 0.01262, 0, 0, 0, 0, 41.56635, 0, 8.41535, 55.01775,
    310.50094, 0, 14.85456, 174.34018, 7.19772, 0.00001, 0, 91.70874,
    0.00001, 17.51724, 0.00587, 0, 532.24902, 2.05553, 36.80843, 0,
    33.39288, 0.00006, 0.04439, 1.3434, 0, 0.41816, 926.37642, 0, 247.61559,
    151.98965, 0.35243, 4.33198, 23294.47744, 0.00791, 12.51996, 53.47727,
    167.95572, 0.0062, 6.8482, 0, 347.83408, 852.85742, 558.21422, 0,
    53.89293, 78.61011, 187.3978, 9.18927, 0.00553, 113.48101, 1467.30556,
    74.82251, 94.84476, 0, 101.3649, 59.27007, 0, 773.81251, 0, 542.7889, 0,
    68.96209, 96.0435, 0.00004, 0.10738, 0.00187, 324.97758, 245.68455,
    30.52818, 129.84472, 0, 46.86288, 368.41675, 139.29763, 4.4393, 16.29594,
    25.7554, 64.02621, 89.41363, 0.62751, 219.65237, 0.26039, 0, 12.02172,
    101.97733, 69.37456, 45.81122, 1263.33603, 164.31607, 15.88788, 0, 48.77797,
    0.13233, 147.16808, 10.31217, 7.50634, 7.48611, 177.95409, 225.77562, 3.56947,
    0.02531, 4.88869, 8.76632, 0, 0, 0.02214, 305.08468, 44.52185, 182.17332,
    538.31458, 0, 46.97229, 0, 31.94202, 410.43038, 0, 70.35432, 15.58346, 74.14177,
    953.67663, 11.79128, 59.83061, 0, 37.86557, 1184.22731, 2411.37823, 0, 0, 0, 0,
    49.3179, 236.38654, 21.36225, 218.048, 517.57006, 0, 0, 12.52933, 256.71967,
    0.00025, 1.47981, 158.19166, 0, 1923.70709, 4.94441, 1199.81196, 45.92353,
    85.73255, 14.91338, 88.81459, 21.42459, 3456.9466, 31.97838, 233.26863,
    49.34801, 2684.07758, 0, 0, 32.24149, 0, 111.79552, 0.00506, 8.77602, 0,
    406.54213, 0.32974, 365.53998, 1.49714, 19.65603, 37.33877, 205.06928,
    0.01805, 589.23478, 9.58273, 0.02946, 286.48706, 463.34512, 528.21392, 0,
    47.71294, 21.0864, 114.81771, 80.489, 21.30905, 41.95873, 19.03598, 156.09295,
    0, 73.6509, 0, 0, 168.17576, 0, 32.71243, 36.75044, 177.64583, 0.05618,
    156.38616, 1370.4754, 24.5976, 59.83173, 0, 354.93074, 34.96889, 0.00532,
    16.95287, 1259.72993, 241.05777, 18.9778, 0.57635, 43.98093, 25.2678,
    369.39896, 0.31549, 0, 31.95512, 101.60559, 11.22079, 970.16273, 0, 0,
    1.55445, 0, 18.6067, 0, 1124.20117, 52.67762, 10.38273, 0, 10.22588, 251.27813,
    0, 431.82244, 0, 1.31252, 0, 84.72154, 100.98411, 160.95557, 129.51372,
    0.00026, 103.81663, 421.64767, 0.00031, 0, 104.48529, 162.59225, 0,
    1504.0869, 88.11253, 4.14052, 0.07195, 203.78754, 0.00002, 42.5395, 0,
    17.05087, 26.89157, 64.64923, 0, 390.87453, 124.55406, 0.01018, 94.23963
]  # fmt: skip


def test_qd_american_engines() -> None:
    today = _set_today(1, Month.June, 2022)
    rng = InverseCumulativeRng(MersenneTwisterUniformRng(12345))
    cases: list[tuple[OptionType, float, float, int, float, float, float, float, float]] = []
    for value in _QD_PDE_VALUES:
        option_type = _CALL if rng.next().value > 0 else _PUT
        spot = 100 * math.exp(1.5 * rng.next().value)
        strike = 100 * math.exp(1.5 * rng.next().value)
        days = int(1 + 365 * math.exp(2 * rng.next().value))
        vol = 0.5 * math.exp(rng.next().value)
        r = 0.10 * math.exp(rng.next().value)
        q = 0.10 * math.exp(rng.next().value)
        cases.append((option_type, spot, strike, days, vol, r, q, value, -1))
    cases += _QD_EDGES

    market = _Market()
    engine = QdPlusAmericanEngine(
        market.process(Actual365Fixed(), today), 8, QdPlusAmericanEngine.SolverType.Halley, 1e-10
    )
    failures: list[str] = []
    for option_type, spot, strike, days, vol, r, q, expected, precision in cases:
        market.set(spot, q, r, vol)
        calculated = _option(option_type, strike, AmericanExercise(today, today + days), engine).npv()
        error = abs(expected - calculated)
        if precision > 0:
            passed = error <= precision
        elif expected > 0.1:
            passed = error / expected <= 0.005
        else:
            passed = error <= 5e-4
        if not passed:
            failures.append(
                f"{option_type.name} {strike}, {days} days, {market}: {calculated}, not {expected}"
            )
    assert failures == []


def test_qd_fp_iteration_scheme() -> None:
    tolerance = 1e-8
    l, m, n, p = 32, 6, 18, 36  # noqa: E741
    density = NormalDistribution()
    for scheme in (
        QdFpLegendreScheme(l, m, n, p),
        QdFpLegendreTanhSinhScheme(l, m, n, tolerance),
        QdFpTanhSinhIterationScheme(m, n, tolerance),
    ):
        assert scheme.get_number_of_chebyshev_interpolation_nodes() == n
        assert scheme.get_number_of_jacobi_newton_fixed_point_steps() == 1
        assert scheme.get_number_of_naive_fixed_point_steps() == m - 1
        for integrator in (
            scheme.get_fixed_point_integrator(),
            scheme.get_exercise_boundary_to_price_integrator(),
        ):
            assert abs(integrator(density, -10.0, 10.0) - 1.0) < tolerance


def test_andersen_lake_high_precision_example() -> None:
    # Leif Andersen, Mark Lake and Dimitri Offengenden (2015), "High Performance American Option Pricing",
    # https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2547027
    today = _set_today(25, Month.July, 2022)
    equations = QdFpAmericanEngine.FixedPointEquation
    maturity = today + Period(1, _Y)
    failures: list[str] = []
    for l, m, n, r, fp_a, fp_b, tolerance in (  # noqa: E741
        (24, 3, 9, 0.05, 0.1069528125898476, 0.1069524359360852, 1e-6),
        (5, 1, 4, 0.05, 0.1070237787625299, 0.1070042740171235, 1e-3),
        (11, 2, 5, 0.05, 0.106938750864602, 0.1069479057531648, 1e-4),
        (35, 8, 16, 0.05, 0.1069527032381714, 0.106952558361499, 1e-9),
        (65, 8, 32, 0.05, 0.1069527028247546, 0.1069526779971959, 1e-11),
        (5, 1, 4, 0.075, 0.3674420299196104, 0.3674766444325588, 1e-3),
        (11, 2, 5, 0.075, 0.3671056766787473, 0.3671024005532715, 1e-4),
        (35, 8, 16, 0.075, 0.3671116758420414, 0.3671111055677869, 1e-9),
        (65, 8, 32, 0.075, 0.3671112309062572, 0.3671111267813689, 1e-11),
    ):
        process = _process(100.0, 0.05, r, 0.25, Actual365Fixed(), today)
        european = _option(_PUT, 100.0, EuropeanExercise(maturity), AnalyticEuropeanEngine(process)).npv()
        for equation, expected in ((equations.FP_A, fp_a), (equations.FP_B, fp_b)):
            engine = QdFpAmericanEngine(process, QdFpLegendreTanhSinhScheme(l, m, n, tolerance), equation)
            american = _option(_PUT, 100.0, AmericanExercise(today, maturity), engine).npv()
            if not abs(american - european - expected) <= tolerance:
                failures.append(
                    f"{equation.name}, ({l}, {m}, {n}), r {r}: {american - european}, not {expected}"
                )
    assert failures == []


def test_qd_engine_standard_example() -> None:
    today = _set_today(1, Month.June, 2022)
    equations = QdFpAmericanEngine.FixedPointEquation
    maturity = today + Period(1, _Y)
    process = _process(100.0, 0.05, 0.075, 0.25, Actual365Fixed(), today)
    european = _option(_PUT, 95.0, EuropeanExercise(maturity), AnalyticEuropeanEngine(process)).npv()
    failures: list[str] = []
    for equation, expected in ((equations.FP_A, 0.2386475283369327), (equations.FP_B, 0.2386596962737606)):
        engine = QdFpAmericanEngine(process, QdFpLegendreScheme(32, 2, 15, 48), equation)
        calculated = _option(_PUT, 95.0, AmericanExercise(today, maturity), engine).npv() - european
        if not abs(calculated - expected) <= 7e-15:
            failures.append(f"{equation.name}: {calculated}, expected {expected}")
    assert failures == []


class _QdFpGaussLobattoScheme(QdFpIterationScheme):
    def __init__(self, m: int, n: int, eps: float) -> None:
        self._m = m
        self._n = n
        self._integrator = GaussLobattoIntegral(100000, QL_MAX_REAL, 0.1 * eps)

    def get_number_of_chebyshev_interpolation_nodes(self) -> int:
        return self._n

    def get_number_of_naive_fixed_point_steps(self) -> int:
        return self._m - 1

    def get_number_of_jacobi_newton_fixed_point_steps(self) -> int:
        return 1

    def get_fixed_point_integrator(self) -> Integrator:
        return self._integrator

    def get_exercise_boundary_to_price_integrator(self) -> Integrator:
        return self._integrator


def test_bulk_qd_fp_american_engine() -> None:
    # examples of the same article; as in C++ not the whole set, which takes too long
    today = _set_today(1, Month.June, 2022)
    market = _Market()
    process = market.process(Actual365Fixed(), today)
    fast_engine = QdFpAmericanEngine(process, QdFpAmericanEngine.fast_scheme())
    accurate_engine = QdFpAmericanEngine(process, QdFpAmericanEngine.accurate_scheme())
    lobatto_engine = QdFpAmericanEngine(process, _QdFpGaussLobattoScheme(3, 7, 1e-5))

    accurate_statistics, lobatto_statistics = IncrementalStatistics(), IncrementalStatistics()
    for t in (30, 182, 365):
        option = _option(_PUT, 100.0, AmericanExercise(today, today + t))
        for r in (0.02, 0.04, 0.06, 0.1):
            for q in (0.0, 0.04, 0.08, 0.12):
                for v in (0.1, 0.25, 0.6):
                    for s in (25.0, 75.0, 100.0, 125.0, 200.0):
                        market.set(s, q, r, v)
                        option.set_pricing_engine(fast_engine)
                        fast = option.npv()
                        option.set_pricing_engine(accurate_engine)
                        accurate = option.npv()
                        accurate_statistics.add(abs(fast - accurate))
                        option.set_pricing_engine(lobatto_engine)
                        lobatto_statistics.add(abs(accurate - option.npv()))
    for statistics in (accurate_statistics, lobatto_statistics):
        assert statistics.standard_deviation() <= 1e-4
        assert statistics.max() <= 2.5e-3


def test_qd_engine_with_lobatto_integral() -> None:
    today = _set_today(5, Month.November, 2022)
    spot = SimpleQuote(36.0)
    process = _process(spot, 0.01, 0.075, 0.40, Actual365Fixed(), today)
    option = _option(_PUT, 40.0, AmericanExercise(today, today + Period(2, _Y)))
    lobatto_scheme = _QdFpGaussLobattoScheme(10, 30, 1e-10)
    failures: list[str] = []
    for equation in (QdFpAmericanEngine.FixedPointEquation.FP_A, QdFpAmericanEngine.FixedPointEquation.FP_B):
        high_precision_engine = QdFpAmericanEngine(
            process, QdFpAmericanEngine.high_precision_scheme(), equation
        )
        lobatto_engine = QdFpAmericanEngine(process, lobatto_scheme, equation)
        for s in (36.0, 40 - 1e-8, 40.0, 40 + 1e-8, 50.0):
            spot.set_value(s)
            option.set_pricing_engine(high_precision_engine)
            high_precision = option.npv()
            option.set_pricing_engine(lobatto_engine)
            lobatto = option.npv()
            if not abs(lobatto - high_precision) <= 1e-11:
                failures.append(f"{equation.name}, spot {s}: {lobatto}, high precision {high_precision}")
    assert failures == []


def test_qd_negative_dividend_yield() -> None:
    today = _set_today(5, Month.December, 2022)
    market = _Market()
    market.set(100.0, 0.0, 0.0, 0.4)
    process = market.process(Actual365Fixed())
    option = _option(_PUT, 90.0, AmericanExercise(today, today + Period(18, _M)))
    qd_plus_engine = QdPlusAmericanEngine(process)
    qd_fp_engine = QdFpAmericanEngine(process)
    fdm_engine = FdBlackScholesVanillaEngine(process, 800, 200)
    tolerance = 1.5e-2
    failures: list[str] = []
    for r in (0.025, 0.5, 0.0, 1e-6):
        for q in (-0.05, -0.1, -0.5, 0.0):
            market.r.set_value(r)
            market.q.set_value(q)
            option.set_pricing_engine(qd_fp_engine)
            qd_fp = option.npv()
            option.set_pricing_engine(qd_plus_engine)
            qd_plus = option.npv()
            option.set_pricing_engine(fdm_engine)
            fdm = option.npv()
            if not abs(fdm - qd_fp) <= tolerance:
                failures.append(f"r {r}, q {q}: fixed point {qd_fp}, finite differences {fdm}")
            if not abs(fdm - qd_plus) <= 5 * tolerance:
                failures.append(f"r {r}, q {q}: QD+ {qd_plus}, finite differences {fdm}")
    assert failures == []


def test_bjerksund_stensland_european_greeks() -> None:
    today = _set_today(5, Month.November, 2022)
    q, r = SimpleQuote(0.0), SimpleQuote(0.0)
    maturity = today + 724
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=flat_rate(q, Actual365Fixed()),
        risk_free_ts=flat_rate(r, Actual360()),
        black_vol_ts=flat_vol(0.40, Thirty360(Convention.European), today),
    )
    european_engine = AnalyticEuropeanEngine(process)
    american_engine = BjerksundStenslandApproximationEngine(process)
    # BOOST_CHECK_CLOSE takes a percentage
    tolerance = 1000 * QL_EPSILON / 100.0
    failures: list[str] = []
    for option_type, r_value, q_value in ((_PUT, -0.05, 0.02), (_CALL, 0.05, -0.025)):
        q.set_value(q_value)
        r.set_value(r_value)
        american = _option(option_type, 105.0, AmericanExercise(today, maturity), american_engine)
        european = _option(option_type, 105.0, EuropeanExercise(maturity), european_engine)
        for name in (
            "npv",
            "delta",
            "strike_sensitivity",
            "gamma",
            "vega",
            "theta",
            "theta_per_day",
            "rho",
            "dividend_rho",
        ):
            a, b = getattr(european, name)(), getattr(american, name)()
            if not abs(a - b) <= tolerance * min(abs(a), abs(b)):
                failures.append(f"{name} of the {option_type.name}: {b}, European {a}")
    assert failures == []


def test_bjerksund_stensland_american_greeks() -> None:
    today = _set_today(5, Month.December, 2022)
    market = _Market()
    process = BlackScholesMertonProcess(
        x0=market.spot,
        dividend_ts=flat_rate(market.q, Actual360()),
        risk_free_ts=flat_rate(market.r, Actual365Fixed()),
        black_vol_ts=flat_vol(market.vol, Thirty360(Convention.ISDA), today),
    )
    engine = BjerksundStenslandApproximationEngine(process)
    strike = 100.0
    f_d, f_g, f_q = 1e-5, 5e-5, 1e-6
    failures: list[str] = []

    def bumped(option: VanillaOption, quote: SimpleQuote, up: float, down: float) -> tuple[float, float]:
        value = quote.value()
        quote.set_value(up)
        value_up = option.npv()
        quote.set_value(down)
        value_down = option.npv()
        quote.set_value(value)
        return value_up, value_down

    for option_type in (_CALL, _PUT):
        for t in (30, 182, 365, 1825):
            maturity = today + t
            exercise = AmericanExercise(today, maturity)
            option = _option(option_type, strike, exercise, engine)
            strike_up = _option(option_type, strike * (1 + f_d), exercise, engine)
            strike_down = _option(option_type, strike * (1 - f_d), exercise, engine)
            day_up = _option(option_type, strike, AmericanExercise(today, maturity + 1), engine)
            day_down = _option(option_type, strike, AmericanExercise(today, maturity - 1), engine)

            def check(
                name: str,
                calculated: float,
                numerical: float,
                tolerance: float,
                what: str = f"{option_type.name}, {t} days",
            ) -> None:
                if not abs(calculated - numerical) <= tolerance:
                    failures.append(f"{name}, {what}, {market}: {calculated}, numerical {numerical}")

            for r in (0.0, 0.02, 0.06, 0.1, 0.2):
                for q in (0.0, 0.08, 0.12):
                    for v in (0.1, 0.2, 0.4, 1.0):
                        for s in (25.0, 50.0, 99.9, 110.0, 150.0, 200.0):
                            market.set(s, q, r, v)
                            npv = option.npv()
                            greeks = {
                                name: getattr(option, name)()
                                for name in (
                                    "delta",
                                    "gamma",
                                    "strike_sensitivity",
                                    "dividend_rho",
                                    "rho",
                                    "vega",
                                    "theta",
                                )
                            }
                            exercise_type = option.additional_results()["exerciseType"]

                            f2, f1 = bumped(option, market.spot, s * (1 + f_d), s * (1 - f_d))
                            check("delta", greeks["delta"], (f2 - f1) / (2 * f_d * s), 5e-6)

                            gp2, gm2 = bumped(option, market.spot, s * (1 + 2 * f_g), s * (1 - 2 * f_g))
                            gp1, gm1 = bumped(option, market.spot, s * (1 + f_g), s * (1 - f_g))
                            if t < 1000:
                                gamma = (-gp2 + 16 * gp1 - 30 * npv + 16 * gm1 - gm2) / (12 * (f_g * s) ** 2)
                                check("gamma", greeks["gamma"], gamma, 1e-4)

                            slope = (strike_up.npv() - strike_down.npv()) / (2 * f_d * strike)
                            check("strike_sensitivity", greeks["strike_sensitivity"], slope, 5e-6)

                            if q != 0.0:
                                q2, q1 = bumped(option, market.q, q + f_q, q - f_q)
                                check("dividend_rho", greeks["dividend_rho"], (q2 - q1) / (2 * f_q), 3e-2)
                                r2, r1 = bumped(option, market.r, r + f_q, r - f_q)
                                check("rho", greeks["rho"], (r2 - r1) / (2 * f_q), 3e-2)

                            v2, v1 = bumped(option, market.vol, v + f_d, v - f_d)
                            check("vega", greeks["vega"], (v2 - v1) / (2 * f_d), 5e-4)

                            if exercise_type == "American":
                                theta = 365 * ((day_down.npv() - day_up.npv()) / 2)
                                check("theta", greeks["theta"], theta, 3.0 if t < 60 else 5e-4)
    assert failures == []


def test_single_bjerksund_stensland_greeks() -> None:
    today = _set_today(20, Month.January, 2023)
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=flat_rate(0.04, Actual365Fixed()),
        risk_free_ts=flat_rate(0.07, Actual365Fixed()),
        black_vol_ts=flat_vol(0.3, Actual365Fixed(), today),
    )
    exercise = AmericanExercise(today, today + Period(2, _Y))
    option = _option(_CALL, 100.0, exercise, BjerksundStenslandApproximationEngine(process))
    tolerance = 1e6 * QL_EPSILON
    failures: list[str] = []
    for name, expected in (
        ("npv", 17.9251834488399169),
        ("delta", 0.590801845261082592),
        ("gamma", 0.00825347110063545664),
        ("strike_sensitivity", -0.411550010772683383),
        ("dividend_rho", -114.137818682236826),
        ("rho", 80.4900013901554416),
        ("vega", 49.2906331545933227),
        ("theta", -4.22540293840206704),
        ("theta_per_day", -4.22540293840206704 / 365),
    ):
        calculated = getattr(option, name)()
        if not abs(calculated - expected) <= tolerance:
            failures.append(f"{name}: {calculated}, expected {expected}")
    assert failures == []
    assert option.additional_results()["exerciseType"] == "American"


def test_fd_earliest_exercise_date() -> None:
    today = _set_today(15, Month.January, 2025)
    process = _process(80.0, 0.0, 0.05, 0.25, Actual365Fixed(), today)
    maturity = today + Period(1, _Y)
    engine = FdBlackScholesVanillaEngine(process, 200, 200, 0)

    def american(start: Date) -> float:
        return _option(_PUT, 100.0, AmericanExercise(start, maturity), engine).npv()

    full = american(today)
    european = _option(_PUT, 100.0, EuropeanExercise(maturity), AnalyticEuropeanEngine(process)).npv()
    assert full - european > 1.0, "early exercise is valuable for this put"

    last_three_months = american(maturity - Period(3, _M))
    assert full - last_three_months > 0.01
    assert last_three_months > european + 0.01

    last_six_months = american(maturity - Period(6, _M))
    assert last_six_months >= last_three_months - 1e-8
    assert full >= last_six_months - 1e-8
