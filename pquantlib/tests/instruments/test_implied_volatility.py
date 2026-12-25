"""``implied_volatility`` of the options with a Black-Scholes process.

Reference: ``java/instruments/v143_implied_volatility``: with and without dividends, for each exercise type, with the
default and with given limits of the solver, and what C++ refuses. The rates, the dividend yields and the volatilities
have different day counters.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.dividend import dividend_vector
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.business_252 import Business252
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise, Exercise
from pquantlib.experimental.barrieroption.soft_barrier_option import SoftBarrierOption
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_barrier_engine import AnalyticBarrierEngine
from pquantlib.pricingengines.barrier.fd_black_scholes_barrier_engine import FdBlackScholesBarrierEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REFERENCE: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/instruments/v143_implied_volatility")["cases"]
}
_TODAY = Date.from_ymd(17, Month.May, 2023)
_CALL = PlainVanillaPayoff(OptionType.Call, 105.0)
_PUT = PlainVanillaPayoff(OptionType.Put, 98.0)


def _in(months: int) -> Date:
    return _TODAY + Period(months, TimeUnit.Months)


@pytest.fixture(autouse=True)
def _evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = saved


def _process() -> GeneralizedBlackScholesProcess:
    def zero(rates: list[float], day_counter: DayCounter) -> InterpolatedZeroCurve:
        return InterpolatedZeroCurve([_TODAY, _in(6), _in(36)], rates, day_counter)

    return GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=zero([0.01, 0.015, 0.03], Actual365Fixed()),
        risk_free_ts=zero([0.02, 0.035, 0.04], Actual360()),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=TARGET(), volatility=0.9, day_counter=Business252(TARGET())
        ),
    )


def _option(kind: str, shape: str, exercise: Exercise) -> Any:
    if kind == "vanilla":
        return VanillaOption(_CALL if shape == "call" else _PUT, exercise)
    if kind == "barrier":
        barrier_type, level = {
            "down_in": (BarrierType.DownIn, 85.0),
            "down_out": (BarrierType.DownOut, 85.0),
            "up_in": (BarrierType.UpIn, 120.0),
            "up_out": (BarrierType.UpOut, 120.0),
        }[shape]
        return BarrierOption(barrier_type, level, 2.0, _CALL, exercise)
    if kind == "double_barrier":
        double_type = DoubleBarrierType.KnockIn if shape == "knock_in" else DoubleBarrierType.KnockOut
        return DoubleBarrierOption(double_type, 80.0, 130.0, 0.0, _CALL, exercise)
    assert kind == "soft_barrier"
    soft_type = BarrierType.DownIn if shape == "down_in" else BarrierType.DownOut
    return SoftBarrierOption(soft_type, 80.0, 90.0, _CALL, exercise)


_VARIANTS: dict[str, tuple[float, ...]] = {
    "": (),
    "none": (),
    "accuracy": (1.0e-9,),
    "evaluations": (1.0e-9, 4),
    "limits": (1.0e-6, 60, 0.05, 1.5),
    "outside": (1.0e-4, 100, 2.0, 3.0),
}


@pytest.mark.parametrize("name", sorted(_REFERENCE))
def test_implied_volatility_matches_cpp(name: str) -> None:
    kind, shape, exercise_type, variant = (*name.split("/"), "")[:4]
    exercise = {
        "european": EuropeanExercise(_in(10)),
        "american": AmericanExercise(_TODAY, _in(10)),
        "bermudan": BermudanExercise([_in(4), _in(10)]),
        "expired": EuropeanExercise(_TODAY - 1),
    }[exercise_type]
    option = _option(kind.removesuffix("_dividends"), shape, exercise)
    target: float = _REFERENCE[name]["inputs"]["target"]
    keywords: dict[str, Any] = {}
    if kind.endswith("_dividends"):
        keywords["dividends"] = [] if variant == "none" else dividend_vector([_in(2), _in(7)], [1.5, 2.0])

    expected = _REFERENCE[name]["expected"]
    if "refused" in expected:
        # the messages of the solver contain rounded numbers
        start = expected["refused"]
        for prefix in ("root not bracketed", "maximum number of function evaluations"):
            if start.startswith(prefix):
                start = prefix
        with pytest.raises(LibraryException, match=start):
            option.implied_volatility(target, _process(), *_VARIANTS[variant], **keywords)
    else:
        actual = option.implied_volatility(target, _process(), *_VARIANTS[variant], **keywords)
        tolerance.tight(actual, expected["volatility"])


@pytest.mark.parametrize(
    ("barrier_type", "barrier", "target", "target_with_dividends"),
    [
        (BarrierType.DownOut, 90.0, 1.0, 8.0),
        (BarrierType.UpOut, 110.0, 1.0, 12.0),
        (BarrierType.DownIn, 90.0, 5.0, 9.0),
        (BarrierType.UpIn, 110.0, 5.0, 8.0),
    ],
)
def test_barrier_implied_volatility_gives_the_price(
    barrier_type: BarrierType, barrier: float, target: float, target_with_dividends: float
) -> None:
    """C++ ``barrieroption.cpp``, ``testImpliedVolatility``, with its tolerance for the price."""
    day_counter = Actual365Fixed()
    today = Date.from_ymd(11, Month.February, 2018)
    ObservableSettings().evaluation_date = today
    maturity = today + Period(1, TimeUnit.Years)
    dividends = dividend_vector([today + Period(6, TimeUnit.Months)], [10.0])

    def process(volatility: float) -> GeneralizedBlackScholesProcess:
        return GeneralizedBlackScholesProcess(
            x0=SimpleQuote(100.0),
            dividend_ts=FlatForward.from_rate(reference_date=today, forward_rate=0.0, day_counter=day_counter),
            risk_free_ts=FlatForward.from_rate(reference_date=today, forward_rate=0.05, day_counter=day_counter),
            black_vol_ts=BlackConstantVol(
                reference_date=today, calendar=NullCalendar(), volatility=volatility, day_counter=day_counter
            ),
        )

    option = BarrierOption(
        barrier_type, barrier, 5.0, PlainVanillaPayoff(OptionType.Put, 105.0), EuropeanExercise(maturity)
    )
    implied = option.implied_volatility(target, process(0.0), 1e-6)
    option.set_pricing_engine(AnalyticBarrierEngine(process(implied)))
    tolerance.custom(option.npv(), target, abs_tol=1e-5, rel_tol=0.0, reason="the tolerance of the C++ test")

    implied = option.implied_volatility(target_with_dividends, process(0.0), 1e-6, dividends=dividends)
    option.set_pricing_engine(FdBlackScholesBarrierEngine(process(implied), dividends=dividends))
    tolerance.custom(option.npv(), target_with_dividends, abs_tol=1e-5, rel_tol=0.0, reason="the tolerance of the C++ test")
