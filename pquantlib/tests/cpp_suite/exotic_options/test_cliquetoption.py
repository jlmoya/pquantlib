"""Cliquet options and their performance form.

# C++ parity: test-suite/cliquetoption.cpp (v1.44.1).
"""

from __future__ import annotations

import itertools

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.cliquet_option import CliquetOption
from pquantlib.payoffs import OptionType, PercentageStrikePayoff
from pquantlib.pricingengines.cliquet.analytic_cliquet_engine import AnalyticCliquetEngine
from pquantlib.pricingengines.cliquet.analytic_performance_engine import AnalyticPerformanceEngine
from pquantlib.pricingengines.cliquet.mc_performance_engine import MakeMCPerformanceEngine
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ._tools import Checks, Market, analytic_greeks, evaluation_date, numerical_greeks


def _reset_dates(maturity: Date, tenor: Period) -> list[Date]:
    """The dates after today and before the maturity, each one tenor after the one before."""
    dates: list[Date] = []
    d = evaluation_date() + tenor
    while d < maturity:
        dates.append(d)
        d = d + tenor
    return dates


def test_values() -> None:
    today = evaluation_date()
    market = Market(Actual360(), today, spot=60.0, q=0.04, r=0.08, vol=0.30)
    reset = [today + 90]
    moneyness = 1.1
    option = CliquetOption(
        PercentageStrikePayoff(OptionType.Call, moneyness), EuropeanExercise(today + 360), reset
    )
    option.set_pricing_engine(AnalyticCliquetEngine(market.process))
    assert abs(option.npv() - 4.4064) <= 1e-4  # Haug, p.37


def _check_greeks(engine_type: type[AnalyticCliquetEngine | AnalyticPerformanceEngine]) -> None:
    greeks = ("delta", "gamma", "theta", "rho", "dividend_rho", "vega")
    today = evaluation_date()
    market = Market(Actual360())
    markets = list(itertools.product([100.0], [0.04, 0.05, 0.06], [0.01, 0.05, 0.15], [0.11, 0.50, 1.20]))
    checks = Checks()
    for option_type, moneyness, length, frequency in itertools.product(
        (OptionType.Call, OptionType.Put),
        (0.9, 1.0, 1.1),
        (1, 2),
        (Frequency.Semiannual, Frequency.Quarterly),
    ):
        maturity = today + Period(length, TimeUnit.Years)
        option = CliquetOption(
            PercentageStrikePayoff(option_type, moneyness),
            EuropeanExercise(maturity),
            _reset_dates(maturity, Period.from_frequency(frequency)),
        )
        option.set_pricing_engine(engine_type(market.process))
        for u, q, r, v in markets:
            market.set(u, q, r, v)
            value = option.npv()
            calculated = analytic_greeks(option, greeks)
            if value > u * 1.0e-5:
                expected = numerical_greeks(option, market, greeks)
                context = (option_type.name, moneyness, length, frequency.name, q, r, v)
                checks.greeks(calculated, expected, *context, reference=u, tolerance=1.0e-5)
    checks.done()


def test_greeks() -> None:
    _check_greeks(AnalyticCliquetEngine)


def test_performance_greeks() -> None:
    _check_greeks(AnalyticPerformanceEngine)


def test_mc_performance() -> None:
    today = evaluation_date()
    market = Market(Actual360())
    reference_engine = AnalyticPerformanceEngine(market.process)
    markets = list(itertools.product([100.0], [0.04, 0.06], [0.01, 0.10], [0.10, 0.90]))
    checks = Checks()
    for option_type, moneyness, length, frequency in itertools.product(
        (OptionType.Call, OptionType.Put),
        (0.9, 1.1),
        (2, 4),
        (Frequency.Semiannual, Frequency.Quarterly),
    ):
        tenor = Period.from_frequency(frequency)
        maturity = today + length * tenor
        option = CliquetOption(
            PercentageStrikePayoff(option_type, moneyness),
            EuropeanExercise(maturity),
            _reset_dates(maturity, tenor),
        )
        mc_engine = (
            MakeMCPerformanceEngine(market.process)
            .with_brownian_bridge()
            .with_absolute_tolerance(5.0e-3)
            .with_seed(42)
            .engine()
        )
        for u, q, r, v in markets:
            market.set(u, q, r, v)
            option.set_pricing_engine(reference_engine)
            reference = option.npv()
            option.set_pricing_engine(mc_engine)
            context = (option_type.name, moneyness, length, frequency.name, q, r, v)
            checks.close(option.npv(), reference, 1.5e-2, *context)
    checks.done()
