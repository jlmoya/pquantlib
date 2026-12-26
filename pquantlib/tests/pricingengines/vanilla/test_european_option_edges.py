"""The cases of C++'s test-suite/europeanoption.cpp about trees that degenerate."""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def _process(today: Date, q: float, r: float, vol: float, day_counter: DayCounter) -> BlackScholesMertonProcess:
    ObservableSettings().evaluation_date = today
    return BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward.from_rate(today, q, day_counter),
        risk_free_ts=FlatForward.from_rate(today, r, day_counter),
        black_vol_ts=BlackConstantVol(
            volatility=vol, day_counter=day_counter, reference_date=today, calendar=NullCalendar()
        ),
    )


def _option(option_type: OptionType, strike: float, maturity: Date, engine: PricingEngine) -> VanillaOption:
    option = VanillaOption(PlainVanillaPayoff(option_type, strike), EuropeanExercise(maturity))
    option.set_pricing_engine(engine)
    return option


def test_large_drift_binomial_engines() -> None:
    today = Date.from_ymd(15, Month.August, 2026)
    maturity = today + Period(1, TimeUnit.Years)
    process = _process(today, 0.0, 0.10, 0.02, Actual365Fixed())
    expected = _option(OptionType.Call, 100.0, maturity, AnalyticEuropeanEngine(process)).npv()

    def calculated(steps: int) -> float:
        engine = BinomialVanillaEngine(process, steps, TreeBuilder.AdditiveEQPBinomialTree)
        return _option(OptionType.Call, 100.0, maturity, engine).npv()

    # at ten steps 4 * variance is below 3 * drift^2, so the up step has no real solution
    with pytest.raises(LibraryException, match="more steps are needed"):
        calculated(10)
    assert abs(calculated(501) - expected) <= 0.02 * expected


def test_binomial_greeks_with_coincident_nodes() -> None:
    # the up probability is 0.99999999999999645, and the up and down factors round to one double
    today = Date.from_ymd(16, Month.September, 2015)
    maturity = today + Period(1, TimeUnit.Years)
    process = _process(today, 0.0, 0.0, 0.01, Actual360())
    option = _option(
        OptionType.Call, 20.0, maturity, BinomialVanillaEngine(process, 801, TreeBuilder.LeisenReimer)
    )
    expected = _option(OptionType.Call, 20.0, maturity, AnalyticEuropeanEngine(process)).npv()
    assert abs(option.npv() - expected) <= 1.0e-10 * min(option.npv(), expected)
    for name in ("delta", "gamma", "theta"):
        with pytest.raises(LibraryException, match=f"{name} not provided"):
            getattr(option, name)()
