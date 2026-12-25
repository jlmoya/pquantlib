"""Every result of the binomial engine for each tree and exercise type, with odd, even and the fewest possible steps."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ._option_results import check_option

_TODAY = Date.from_ymd(15, Month.June, 2026)
_DAYS = 400


def _process(spot: float, q: float, r: float, vol: float) -> BlackScholesMertonProcess:
    # sloped curves: theta takes the short rates, the tree those of the exercise date
    dates = [_TODAY, _TODAY + Period(5, TimeUnit.Years)]
    return BlackScholesMertonProcess(
        x0=SimpleQuote(spot),
        dividend_ts=InterpolatedZeroCurve(dates, [q, q + 0.01], Actual365Fixed()),
        risk_free_ts=InterpolatedZeroCurve(dates, [r, r + 0.02], Actual360()),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), day_counter=Actual365Fixed(), volatility=vol
        ),
    )


def _exercise(kind: str) -> Exercise:
    if kind == "european":
        return EuropeanExercise(_TODAY + _DAYS)
    if kind == "american":
        return AmericanExercise(_TODAY, _TODAY + _DAYS)
    return BermudanExercise([_TODAY + 100, _TODAY + 250, _TODAY + _DAYS])


def test_matches_cpp(subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    for case in load("java/pricingengines/vanilla/binomial/vanilla/engine")["cases"]:
        name, inputs = case["name"], case["inputs"]
        if "tree" not in inputs:
            continue
        with subtests.test(name):
            option = VanillaOption(
                PlainVanillaPayoff(OptionType.Call if inputs["call"] else OptionType.Put, 100.0),
                _exercise(inputs["exercise"]),
            )
            process = _process(inputs["spot"], inputs["q"], inputs["r"], inputs["vol"])
            option.set_pricing_engine(
                BinomialVanillaEngine(process, inputs["steps"], TreeBuilder[inputs["tree"]])
            )
            check_option(option, case["expected"], name)


def test_refuses_what_cpp_refuses(subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY

    def run(inputs: dict[str, Any]) -> None:
        engine = BinomialVanillaEngine(_process(90.0, 0.01, 0.05, 0.30), inputs.get("steps", 10))
        if "plain" in inputs:
            plain = PlainVanillaPayoff(OptionType.Call, 100.0)
            digital = CashOrNothingPayoff(OptionType.Call, 100.0, 10.0)
            option = VanillaOption(plain if inputs["plain"] else digital, _exercise("european"))
            option.set_pricing_engine(engine)
            option.npv()

    for case in load("java/pricingengines/vanilla/binomial/vanilla/engine")["cases"]:
        if "tree" in case["inputs"]:
            continue
        with subtests.test(case["name"]):
            if case["expected"]["throws"]:
                with pytest.raises(LibraryException):
                    run(case["inputs"])
            else:
                run(case["inputs"])
