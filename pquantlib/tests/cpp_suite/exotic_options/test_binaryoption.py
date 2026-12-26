"""Barrier options with a cash-or-nothing or asset-or-nothing payoff.

# C++ parity: test-suite/binaryoption.cpp (v1.44.1). ``testCashOrNothingLowVolatility`` is in
# tests/pricingengines/test_low_volatility_binaries.py.
"""

from __future__ import annotations

from collections.abc import Callable

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import AmericanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.payoffs import AssetOrNothingPayoff, CashOrNothingPayoff, OptionType, StrikedTypePayoff
from pquantlib.pricingengines.barrier.analytic_binary_barrier_engine import AnalyticBinaryBarrierEngine

from ..utilities import time_to_days
from ._tools import Checks, Market, evaluation_date

_Row = tuple[BarrierType, float, float, OptionType, float, float, float, float, float, float, float, float]


def _check(values: list[_Row], payoff_of: Callable[[OptionType, float, float], StrikedTypePayoff]) -> None:
    today = evaluation_date()
    market = Market(Actual360(), today, spot=100.0, q=0.04, r=0.01, vol=0.25)
    checks = Checks()
    for barrier_type, barrier, cash, option_type, strike, s, q, r, t, v, result, tol in values:
        exercise = AmericanExercise(today, today + time_to_days(t), payoff_at_expiry=True)
        market.set(s, q, r, v)
        option = BarrierOption(barrier_type, barrier, 0.0, payoff_of(option_type, strike, cash), exercise)
        option.set_pricing_engine(AnalyticBinaryBarrierEngine(market.process))
        checks.close(option.npv(), result, tol, barrier_type.name, barrier, option_type.name, strike, s, q)
    checks.done()


def test_cash_or_nothing_haug_values() -> None:
    values: list[_Row] = [
        # The data below are from
        # "Option pricing formulas 2nd Ed.", E.G. Haug, McGraw-Hill 2007 pag. 180 - cases 13,14,17,18,21,22,25,26
        # Note: q is the dividend rate, while the book gives b, the cost of carry (q=r-b)
        # barrierType, barrier,  cash,         type, strike,   spot,    q,    r,   t,  vol,   value, tol
        (BarrierType.DownIn, 100.00, 15.00, OptionType.Call, 102.00, 105.00, 0.00, 0.10, 0.5, 0.20, 4.9289, 1e-4),
        (BarrierType.DownIn, 100.00, 15.00, OptionType.Call, 98.00, 105.00, 0.00, 0.10, 0.5, 0.20, 6.2150, 1e-4),
        # following value is wrong in book.
        (BarrierType.UpIn, 100.00, 15.00, OptionType.Call, 102.00, 95.00, 0.00, 0.10, 0.5, 0.20, 5.8926, 1e-4),
        (BarrierType.UpIn, 100.00, 15.00, OptionType.Call, 98.00, 95.00, 0.00, 0.10, 0.5, 0.20, 7.4519, 1e-4),
        # 17,18
        (BarrierType.DownIn, 100.00, 15.00, OptionType.Put, 102.00, 105.00, 0.00, 0.10, 0.5, 0.20, 4.4314, 1e-4),
        (BarrierType.DownIn, 100.00, 15.00, OptionType.Put, 98.00, 105.00, 0.00, 0.10, 0.5, 0.20, 3.1454, 1e-4),
        (BarrierType.UpIn, 100.00, 15.00, OptionType.Put, 102.00, 95.00, 0.00, 0.10, 0.5, 0.20, 5.3297, 1e-4),
        (BarrierType.UpIn, 100.00, 15.00, OptionType.Put, 98.00, 95.00, 0.00, 0.10, 0.5, 0.20, 3.7704, 1e-4),
        # 21,22
        (BarrierType.DownOut, 100.00, 15.00, OptionType.Call, 102.00, 105.00, 0.00, 0.10, 0.5, 0.20, 4.8758, 1e-4),
        (BarrierType.DownOut, 100.00, 15.00, OptionType.Call, 98.00, 105.00, 0.00, 0.10, 0.5, 0.20, 4.9081, 1e-4),
        (BarrierType.UpOut, 100.00, 15.00, OptionType.Call, 102.00, 95.00, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4),
        (BarrierType.UpOut, 100.00, 15.00, OptionType.Call, 98.00, 95.00, 0.00, 0.10, 0.5, 0.20, 0.0407, 1e-4),
        # 25,26
        (BarrierType.DownOut, 100.00, 15.00, OptionType.Put, 102.00, 105.00, 0.00, 0.10, 0.5, 0.20, 0.0323, 1e-4),
        (BarrierType.DownOut, 100.00, 15.00, OptionType.Put, 98.00, 105.00, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4),
        (BarrierType.UpOut, 100.00, 15.00, OptionType.Put, 102.00, 95.00, 0.00, 0.10, 0.5, 0.20, 3.0461, 1e-4),
        (BarrierType.UpOut, 100.00, 15.00, OptionType.Put, 98.00, 95.00, 0.00, 0.10, 0.5, 0.20, 3.0054, 1e-4),

        # other values calculated with book vba
        (BarrierType.UpIn, 100.00, 15.00, OptionType.Call, 102.00, 95.00, -0.14, 0.10, 0.5, 0.20, 8.6806, 1e-4),
        (BarrierType.UpIn, 100.00, 15.00, OptionType.Call, 102.00, 95.00, 0.03, 0.10, 0.5, 0.20, 5.3112, 1e-4),
        # degenerate conditions (barrier touched)
        (BarrierType.DownIn, 100.00, 15.00, OptionType.Call, 98.00, 95.00, 0.00, 0.10, 0.5, 0.20, 7.4926, 1e-4),
        (BarrierType.UpIn, 100.00, 15.00, OptionType.Call, 98.00, 105.00, 0.00, 0.10, 0.5, 0.20, 11.1231, 1e-4),
        # 17,18
        (BarrierType.DownIn, 100.00, 15.00, OptionType.Put, 102.00, 98.00, 0.00, 0.10, 0.5, 0.20, 7.1344, 1e-4),
        (BarrierType.UpIn, 100.00, 15.00, OptionType.Put, 102.00, 101.00, 0.00, 0.10, 0.5, 0.20, 5.9299, 1e-4),
        # 21,22
        (BarrierType.DownOut, 100.00, 15.00, OptionType.Call, 98.00, 99.00, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4),
        (BarrierType.UpOut, 100.00, 15.00, OptionType.Call, 98.00, 101.00, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4),
        # 25,26
        (BarrierType.DownOut, 100.00, 15.00, OptionType.Put, 98.00, 99.00, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4),
        (BarrierType.UpOut, 100.00, 15.00, OptionType.Put, 98.00, 101.00, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4),
    ]
    _check(values, CashOrNothingPayoff)


def test_asset_or_nothing_haug_values() -> None:
    values: list[_Row] = [
        # The data below are from
        # "Option pricing formulas 2nd Ed.", E.G. Haug, McGraw-Hill 2007 pag. 180 - cases 15,16,19,20,23,24,27,28
        # Note: q is the dividend rate, while the book gives b, the cost of carry (q=r-b)
        # barrierType, barrier,  cash,         type, strike,   spot,    q,    r,   t,  vol,   value, tol
        (BarrierType.DownIn, 100.00, 0.00, OptionType.Call, 102.00, 105.00, 0.00, 0.10, 0.5, 0.20, 37.2782, 1e-4),
        (BarrierType.DownIn, 100.00, 0.00, OptionType.Call, 98.00, 105.00, 0.00, 0.10, 0.5, 0.20, 45.8530, 1e-4),
        (BarrierType.UpIn, 100.00, 0.00, OptionType.Call, 102.00, 95.00, 0.00, 0.10, 0.5, 0.20, 44.5294, 1e-4),
        (BarrierType.UpIn, 100.00, 0.00, OptionType.Call, 98.00, 95.00, 0.00, 0.10, 0.5, 0.20, 54.9262, 1e-4),
        # 19,20
        (BarrierType.DownIn, 100.00, 0.00, OptionType.Put, 102.00, 105.00, 0.00, 0.10, 0.5, 0.20, 27.5644, 1e-4),
        (BarrierType.DownIn, 100.00, 0.00, OptionType.Put, 98.00, 105.00, 0.00, 0.10, 0.5, 0.20, 18.9896, 1e-4),
        # following value is wrong in book.
        (BarrierType.UpIn, 100.00, 0.00, OptionType.Put, 102.00, 95.00, 0.00, 0.10, 0.5, 0.20, 33.1723, 1e-4),
        (BarrierType.UpIn, 100.00, 0.00, OptionType.Put, 98.00, 95.00, 0.00, 0.10, 0.5, 0.20, 22.7755, 1e-4),
        # 23,24
        (BarrierType.DownOut, 100.00, 0.00, OptionType.Call, 102.00, 105.00, 0.00, 0.10, 0.5, 0.20, 39.9391, 1e-4),
        (BarrierType.DownOut, 100.00, 0.00, OptionType.Call, 98.00, 105.00, 0.00, 0.10, 0.5, 0.20, 40.1574, 1e-4),
        (BarrierType.UpOut, 100.00, 0.00, OptionType.Call, 102.00, 95.00, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4),
        (BarrierType.UpOut, 100.00, 0.00, OptionType.Call, 98.00, 95.00, 0.00, 0.10, 0.5, 0.20, 0.2676, 1e-4),
        # 27,28
        (BarrierType.DownOut, 100.00, 0.00, OptionType.Put, 102.00, 105.00, 0.00, 0.10, 0.5, 0.20, 0.2183, 1e-4),
        (BarrierType.DownOut, 100.00, 0.00, OptionType.Put, 98.00, 105.00, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4),
        (BarrierType.UpOut, 100.00, 0.00, OptionType.Put, 102.00, 95.00, 0.00, 0.10, 0.5, 0.20, 17.2983, 1e-4),
        (BarrierType.UpOut, 100.00, 0.00, OptionType.Put, 98.00, 95.00, 0.00, 0.10, 0.5, 0.20, 17.0306, 1e-4),
    ]
    _check(values, lambda option_type, strike, _cash: AssetOrNothingPayoff(option_type, strike))
