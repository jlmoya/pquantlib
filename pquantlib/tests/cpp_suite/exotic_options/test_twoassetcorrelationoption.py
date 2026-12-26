"""Two-asset correlation options.

# C++ parity: test-suite/twoassetcorrelationoption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.two_asset_correlation_option import TwoAssetCorrelationOption
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.exoticoptions.analytic_two_asset_correlation_engine import (
    AnalyticTwoAssetCorrelationEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote

from ._tools import Market, evaluation_date


def test_analytic_engine() -> None:
    today = evaluation_date()
    dc = Actual360()
    strike1 = 50.0
    strike2 = 70.0
    option = TwoAssetCorrelationOption(OptionType.Call, strike1, strike2, EuropeanExercise(today + 180))
    market1 = Market(dc, today, spot=52.0, q=0.0, r=0.1, vol=0.2)
    market2 = Market(dc, today, spot=65.0, q=0.0, r=0.1, vol=0.3)
    correlation = SimpleQuote(0.75)
    option.set_pricing_engine(AnalyticTwoAssetCorrelationEngine(market1.process, market2.process, correlation))
    assert abs(option.npv() - 4.7073) <= 1e-4
