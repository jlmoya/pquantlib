"""Value and Greeks with dividends before, on and after the settlement date and on the exercise date."""

from __future__ import annotations

import pytest

from pquantlib.cashflows.dividend import FixedDividend
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_dividend_european_engine import (
    AnalyticDividendEuropeanEngine,
)
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

from ._option_results import check_option

_TODAY = Date.from_ymd(15, Month.June, 2026)


def test_matches_cpp(subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    for case in load("java/pricingengines/vanilla/analytic/dividend/european")["cases"]:
        with subtests.test(case["name"]):
            inputs = case["inputs"]
            # three day counters, so that a mixed-up time shows
            process = BlackScholesMertonProcess(
                x0=SimpleQuote(100.0),
                dividend_ts=FlatForward.from_rate(
                    reference_date=_TODAY, forward_rate=inputs["q"], day_counter=Actual360()
                ),
                risk_free_ts=FlatForward.from_rate(
                    reference_date=_TODAY, forward_rate=inputs["r"], day_counter=Actual360()
                ),
                black_vol_ts=BlackConstantVol(
                    reference_date=_TODAY,
                    calendar=NullCalendar(),
                    day_counter=Actual365Fixed(),
                    volatility=inputs["vol"],
                ),
            )
            option = VanillaOption(
                PlainVanillaPayoff(OptionType.Call if inputs["call"] else OptionType.Put, inputs["strike"]),
                EuropeanExercise(Date.from_ymd(15, Month.December, 2027)),
            )
            dividends = [FixedDividend(5.0, _TODAY + d) for d in inputs["dividend_days"]]
            option.set_pricing_engine(AnalyticDividendEuropeanEngine(process, dividends))
            check_option(option, case["expected"], case["name"])
