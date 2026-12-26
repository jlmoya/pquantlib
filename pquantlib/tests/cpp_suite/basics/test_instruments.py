"""Instruments.

# C++ parity: test-suite/instruments.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.composite_instrument import CompositeInstrument
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.instruments.stock import Stock
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.date import Date

from ..utilities import Flag, flat_rate, flat_vol
from ._tools import set_evaluation_date


def test_observable() -> None:
    """C++ also relinks the handle of the quote to another one. There is no handle here, so this step is left out."""
    quote = SimpleQuote(0.0)
    stock = Stock(quote)
    f = Flag()
    stock.register_with(f)

    stock.npv()
    quote.set_value(3.14)
    assert f.is_up(), "the observer was not notified of the change of the instrument"

    stock.npv()
    f.lower()
    stock.freeze()
    stock.npv()
    quote.set_value(2.71)
    assert not f.is_up(), "the observer was notified of the change of a frozen instrument"
    stock.npv()
    stock.unfreeze()
    assert f.is_up(), "the observer was not notified of the change of the instrument"


def test_composite_when_shifting_dates() -> None:
    today = Date.todays_date()
    dc = Actual360()
    option = EuropeanOption(PlainVanillaPayoff(OptionType.Call, 100.0), EuropeanExercise(today + 30))
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=flat_rate(0.0, dc),
        risk_free_ts=flat_rate(0.01, dc),
        black_vol_ts=flat_vol(0.1, dc),
    )
    option.set_pricing_engine(AnalyticEuropeanEngine(process))
    composite = CompositeInstrument()
    composite.add(option)

    set_evaluation_date(today + 45)
    assert composite.is_expired()
    assert composite.npv() == 0.0

    set_evaluation_date(today)
    assert not composite.is_expired()
    assert composite.npv() != 0.0, "the composite was not calculated again"
