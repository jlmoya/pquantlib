"""Option values and Greeks at arithmetic boundaries, from QuantLib v1.44.1."""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.shortrate.onefactor.vasicek import Vasicek
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_european_vasicek_engine import AnalyticBlackVasicekEngine
from pquantlib.pricingengines.vanilla.cos_heston_engine import COSHestonEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.tolerance import exact
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(2, Month.January, 2025)
_END = _TODAY + 365
_CALL = OptionType.Call


def _heston(sigma: float) -> HestonModel:
    ObservableSettings().evaluation_date = _TODAY
    dc = Actual365Fixed()
    return HestonModel(
        HestonProcess(
            risk_free_rate=FlatForward(_TODAY, 0.03, dc),
            dividend_yield=FlatForward(_TODAY, 0.0, dc),
            s0=SimpleQuote(100.0),
            v0=0.04,
            kappa=1.0,
            theta=0.04,
            sigma=sigma,
            rho=-0.5,
        )
    )


def test_cos_heston_zero_strike() -> None:
    option = VanillaOption(PlainVanillaPayoff(_CALL, 0.0), EuropeanExercise(_END))
    option.set_pricing_engine(COSHestonEngine(_heston(0.3)))
    exact(option.npv(), 100.0)


def _black(rate: float = 0.03, vol: float = 0.2, today: Date = _TODAY) -> BlackScholesMertonProcess:
    ObservableSettings().evaluation_date = today
    dc = Actual365Fixed()
    return BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward(today, 0.0, dc),
        risk_free_ts=FlatForward(today, rate, dc),
        black_vol_ts=BlackConstantVol(
            reference_date=today, calendar=NullCalendar(), day_counter=dc, volatility=vol
        ),
    )


def test_black_vasicek_zero_strike() -> None:
    option = VanillaOption(PlainVanillaPayoff(_CALL, 0.0), EuropeanExercise(_END))
    option.set_pricing_engine(AnalyticBlackVasicekEngine(_black(), Vasicek(), 0.0))
    exact(option.npv(), 100.0)
