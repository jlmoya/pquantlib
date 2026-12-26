"""Simple and complex chooser options.

# C++ parity: test-suite/chooseroption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.complex_chooser_option import ComplexChooserOption
from pquantlib.instruments.simple_chooser_option import SimpleChooserOption
from pquantlib.pricingengines.exotic.analytic_complex_chooser_engine import AnalyticComplexChooserEngine
from pquantlib.pricingengines.exotic.analytic_simple_chooser_engine import AnalyticSimpleChooserEngine

from ._tools import Market, evaluation_date


def test_analytic_simple_chooser_engine() -> None:
    """The data are from "Complete Guide to Option Pricing Formulas", Espen Gaarder Haug, pages 39-40."""
    today = evaluation_date()
    market = Market(Actual360(), today, spot=50.0, q=0.0, r=0.08, vol=0.25)
    option = SimpleChooserOption(today + 90, 50.0, EuropeanExercise(today + 180))
    option.set_pricing_engine(AnalyticSimpleChooserEngine(market.process))
    assert abs(option.npv() - 6.1071) <= 3e-5


def test_analytic_complex_chooser_engine() -> None:
    """The example is from "Complete Guide to Option Pricing Formulas", Espen Gaarder Haug."""
    today = evaluation_date()
    market = Market(Actual360(), today, spot=50.0, q=0.05, r=0.10, vol=0.35)
    call_strike = 55.0
    put_strike = 48.0
    choosing_date = today + 90
    option = ComplexChooserOption(
        choosing_date,
        call_strike,
        put_strike,
        EuropeanExercise(choosing_date + 180),
        EuropeanExercise(choosing_date + 210),
    )
    option.set_pricing_engine(AnalyticComplexChooserEngine(market.process))
    assert abs(option.npv() - 6.0508) <= 1e-4
