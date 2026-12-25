"""Options that expire after the volatility curve: the engines do not extrapolate it unless the curve allows that."""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_bsm_hull_white_engine import AnalyticBSMHullWhiteEngine
from pquantlib.pricingengines.vanilla.analytic_digital_american_engine import AnalyticDigitalAmericanEngine
from pquantlib.pricingengines.vanilla.analytic_dividend_european_engine import (
    AnalyticDividendEuropeanEngine,
)
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.barone_adesi_whaley_engine import (
    BaroneAdesiWhaleyApproximationEngine,
)
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine
from pquantlib.pricingengines.vanilla.bjerksund_stensland_engine import (
    BjerksundStenslandApproximationEngine,
)
from pquantlib.pricingengines.vanilla.integral_engine import IntegralEngine
from pquantlib.pricingengines.vanilla.ju_quadratic_engine import JuQuadraticApproximationEngine
from pquantlib.pricingengines.vanilla.jump_diffusion_engine import JumpDiffusionEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.merton76_process import Merton76Process
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(15, Month.June, 2026)
_AMERICAN = {"barone_adesi_whaley", "ju_quadratic", "bjerksund_stensland", "analytic_digital_american"}


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(reference_date=_TODAY, forward_rate=rate, day_counter=Actual365Fixed())


def _engine(name: str, vol: BlackVarianceCurve) -> PricingEngine:
    if name == "jump_diffusion":
        return JumpDiffusionEngine(
            Merton76Process(
                state_variable=SimpleQuote(95.0),
                dividend_ts=_flat(0.02),
                risk_free_ts=_flat(0.05),
                black_vol_ts=vol,
                jump_int=SimpleQuote(0.3),
                log_j_mean=SimpleQuote(-0.1),
                log_j_vol=SimpleQuote(0.15),
            )
        )
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(95.0), dividend_ts=_flat(0.02), risk_free_ts=_flat(0.05), black_vol_ts=vol
    )
    if name == "analytic_bsm_hull_white":
        return AnalyticBSMHullWhiteEngine(-0.3, process, HullWhite(_flat(0.05)))
    if name == "binomial":
        return BinomialVanillaEngine(process, 20)
    return {
        "analytic_european": AnalyticEuropeanEngine,
        "analytic_dividend_european": AnalyticDividendEuropeanEngine,
        "integral": IntegralEngine,
        "barone_adesi_whaley": BaroneAdesiWhaleyApproximationEngine,
        "ju_quadratic": JuQuadraticApproximationEngine,
        "bjerksund_stensland": BjerksundStenslandApproximationEngine,
        "analytic_digital_american": AnalyticDigitalAmericanEngine,
    }[name](process)


def test_matches_cpp(subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    for case in load("v143/pe/volrange")["cases"]:
        name = case["engine"]
        with subtests.test(f"{name}, extrapolate={case['extrapolate']}"):
            vol = BlackVarianceCurve(
                reference_date=_TODAY,
                dates=[_TODAY + 180, _TODAY + 365],
                black_vol_curve=[0.20, 0.25],
                day_counter=Actual365Fixed(),
                calendar=NullCalendar(),  # some engines ask for it, and here a missing one is an error
            )
            vol.enable_extrapolation(case["extrapolate"])
            option = VanillaOption(
                CashOrNothingPayoff(OptionType.Call, 100.0, 10.0)
                if name == "analytic_digital_american"
                else PlainVanillaPayoff(OptionType.Put, 100.0),
                AmericanExercise(_TODAY, _TODAY + 730) if name in _AMERICAN else EuropeanExercise(_TODAY + 730),
            )
            option.set_pricing_engine(_engine(name, vol))
            if case["npv"] == "throws":
                with pytest.raises(LibraryException):
                    option.npv()
            else:
                tight(option.npv(), case["npv"])
