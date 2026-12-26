"""Options that the holder or the writer can extend.

# C++ parity: test-suite/extensibleoptions.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.holder_extensible_option import HolderExtensibleOption
from pquantlib.instruments.writer_extensible_option import WriterExtensibleOption
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.exotic.analytic_holder_extensible_option_engine import (
    AnalyticHolderExtensibleOptionEngine,
)
from pquantlib.pricingengines.exotic.analytic_writer_extensible_option_engine import (
    AnalyticWriterExtensibleOptionEngine,
)
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess

from ._tools import Market, evaluation_date


def test_analytic_holder_extensible_option_engine() -> None:
    option_type = OptionType.Call
    strike1 = 100.0
    strike2 = 105.0
    today = evaluation_date()
    ex_date1 = today + 180
    ex_date2 = today + 270
    premium = 1.0
    market = Market(Actual360(), today, spot=100.0, q=0.0, r=0.08, vol=0.25)
    option = HolderExtensibleOption(
        option_type,
        premium,
        ex_date2,
        strike2,
        PlainVanillaPayoff(option_type, strike1),
        EuropeanExercise(ex_date1),
    )
    option.set_pricing_engine(AnalyticHolderExtensibleOptionEngine(market.process))
    assert abs(option.npv() - 9.4233) <= 1e-4


def test_analytic_writer_extensible_option_engine() -> None:
    option_type = OptionType.Call
    strike1 = 90.0
    strike2 = 82.0
    today = evaluation_date()
    ex_date1 = today + 180
    ex_date2 = today + 270
    market = Market(Actual360(), today, spot=80.0, q=0.0, r=0.10, vol=0.30)
    process = GeneralizedBlackScholesProcess(
        x0=market.spot,
        dividend_ts=market.dividend_curve,
        risk_free_ts=market.risk_free_curve,
        black_vol_ts=market.volatility,
    )
    option = WriterExtensibleOption(
        PlainVanillaPayoff(option_type, strike1),
        EuropeanExercise(ex_date1),
        PlainVanillaPayoff(option_type, strike2),
        EuropeanExercise(ex_date2),
    )
    option.set_pricing_engine(AnalyticWriterExtensibleOptionEngine(process))
    assert abs(option.npv() - 6.8238) <= 1e-4
