"""The cases of C++'s test-suite/europeanoption.cpp about trees that degenerate and payoffs without a strike."""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, Payoff, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.fd_cir_vanilla_engine import MakeFdCIRVanillaEngine
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import FdHestonVanillaEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.cox_ingersoll_ross_process import CoxIngersollRossProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def _process(
    today: Date, q: float, r: float, vol: float, day_counter: DayCounter
) -> BlackScholesMertonProcess:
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


def test_far_out_of_the_money_binomial_engines() -> None:
    """# C++ parity: test-suite/europeanoption.cpp, testFarOutOfTheMoneyBinomialEngines."""
    today = Date.from_ymd(15, Month.August, 2026)
    tomorrow = today + 1
    process = _process(today, 0.01, 0.03, 0.15, Actual365Fixed())
    leisen_reimer = BinomialVanillaEngine(process, 801, TreeBuilder.LeisenReimer)

    expected = _option(OptionType.Put, 500.0, tomorrow, AnalyticEuropeanEngine(process)).npv()
    calculated = _option(OptionType.Put, 500.0, tomorrow, leisen_reimer).npv()
    assert abs(calculated - expected) <= 1.0e-6 * expected

    # the up probability of Joshi is an asymptotic series and diverges this far from the money
    joshi = BinomialVanillaEngine(process, 801, TreeBuilder.Joshi4)
    with pytest.raises(LibraryException, match="invalid up probability"):
        _option(OptionType.Put, 500.0, tomorrow, joshi).npv()

    # in the other direction the one of Leisen and Reimer rounds to one, which leaves no down step
    with pytest.raises(LibraryException, match="invalid up probability"):
        _option(OptionType.Call, 20.0, tomorrow, leisen_reimer).npv()


def test_large_drift_binomial_engines() -> None:
    """# C++ parity: test-suite/europeanoption.cpp, testLargeDriftBinomialEngines."""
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
    """# C++ parity: test-suite/europeanoption.cpp, testBinomialGreeksWithCoincidentNodes."""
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


class _CappedCallPayoff(Payoff):
    def name(self) -> str:
        return "CappedCall"

    def description(self) -> str:
        return self.name()

    def __call__(self, price: float) -> float:
        return min(max(price - 100.0, 0.0), 20.0)


def test_fd_engines_with_non_striked_payoff() -> None:
    """# C++ parity: test-suite/europeanoption.cpp, testFdEnginesWithNonStrikedPayoff."""
    today = Date.from_ymd(15, Month.May, 2026)
    process = _process(today, 0.0, 0.03, 0.2, Actual360())
    heston = HestonModel(
        HestonProcess(
            risk_free_rate=process.risk_free_rate(),
            dividend_yield=process.dividend_yield(),
            s0=process.state_variable(),
            v0=0.04,
            kappa=1.0,
            theta=0.04,
            sigma=0.5,
            rho=-0.7,
        )
    )
    cir = CoxIngersollRossProcess(1.0, 0.02, 0.03, 0.03)
    option = OneAssetOption(_CappedCallPayoff(), EuropeanExercise(today + Period(1, TimeUnit.Years)))
    for engine in (
        FdBlackScholesVanillaEngine(process),
        FdHestonVanillaEngine(heston),
        MakeFdCIRVanillaEngine(cir, process, 0.0).engine(),
    ):
        option.set_pricing_engine(engine)
        with pytest.raises(LibraryException, match="non-striked payoff given"):
            option.npv()
