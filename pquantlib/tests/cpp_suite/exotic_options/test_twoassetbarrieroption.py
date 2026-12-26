"""Options on one asset with a barrier on another.

# C++ parity: test-suite/twoassetbarrieroption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.barrier_option import BarrierType
from pquantlib.instruments.two_asset_barrier_option import TwoAssetBarrierOption
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.exoticoptions.analytic_two_asset_barrier_engine import (
    AnalyticTwoAssetBarrierEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote

from ._tools import Checks, Market, evaluation_date


def test_haug_values() -> None:
    # The data below are from "Option pricing formulas", E.G. Haug, McGraw-Hill 1998
    # barrier_type, type, barrier, strike, s1, q1, v1, s2, q2, v2, correlation, r, result
    values = [
        (BarrierType.DownOut, OptionType.Call, 95, 90, 100.0, 0.0, 0.2, 100.0, 0.0, 0.2, 0.5, 0.08, 6.6592),
        (BarrierType.UpOut, OptionType.Call, 105, 90, 100.0, 0.0, 0.2, 100.0, 0.0, 0.2, -0.5, 0.08, 4.6670),
        (BarrierType.DownOut, OptionType.Put, 95, 90, 100.0, 0.0, 0.2, 100.0, 0.0, 0.2, -0.5, 0.08, 0.6184),
        (BarrierType.UpOut, OptionType.Put, 105, 100, 100.0, 0.0, 0.2, 100.0, 0.0, 0.2, 0.0, 0.08, 0.8246),
    ]
    dc = Actual360()
    today = evaluation_date()
    exercise = EuropeanExercise(today + 180)
    market1 = Market(dc, today)
    market2 = Market(dc, today)
    rho = SimpleQuote()
    engine = AnalyticTwoAssetBarrierEngine(market1.process, market2.process, rho)
    checks = Checks()
    for barrier_type, option_type, barrier, strike, s1, q1, v1, s2, q2, v2, correlation, r, result in values:
        market1.set(s1, q1, r, v1)
        market2.set(s2, q2, r, v2)
        rho.set_value(correlation)
        option = TwoAssetBarrierOption(barrier_type, barrier, PlainVanillaPayoff(option_type, strike), exercise)
        option.set_pricing_engine(engine)
        checks.close(option.npv(), result, 4.0e-3, barrier_type.name, option_type.name, barrier, strike)
    checks.done()
