"""American binaries at small volatilities, where a power overflows and the probability that it multiplies underflows.

Reference: ``migration-harness/cpp/probes/java/pricingengines/low_volatility_binaries_probe.cpp``, and the cases
``testCashAtHitOrNothingAmericanLowVolatility`` (test-suite/digitaloption.cpp) and ``testCashOrNothingLowVolatility``
(test-suite/binaryoption.cpp) of C++.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exercise import AmericanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import AssetOrNothingPayoff, CashOrNothingPayoff, OptionType
from pquantlib.pricingengines.barrier.analytic_binary_barrier_engine import AnalyticBinaryBarrierEngine
from pquantlib.pricingengines.vanilla.analytic_digital_american_engine import AnalyticDigitalAmericanEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

from .vanilla._option_results import check_option

_TODAY = Date.from_ymd(16, Month.September, 2015)
_CASES: list[dict[str, Any]] = load("java/pricingengines/low/volatility/binaries")["cases"]
_CALL, _PUT = OptionType.Call, OptionType.Put


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


def _process(q: float, r: float, vol: float, dc: DayCounter, spot: float = 100.0) -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=SimpleQuote(spot),
        dividend_ts=FlatForward.from_rate(_TODAY, q, dc),
        risk_free_ts=FlatForward.from_rate(_TODAY, r, dc),
        black_vol_ts=BlackConstantVol(
            volatility=vol, day_counter=dc, reference_date=_TODAY, calendar=NullCalendar()
        ),
    )


def _payoff(inputs: dict[str, Any]) -> CashOrNothingPayoff | AssetOrNothingPayoff:
    side = OptionType(inputs["side"])
    if inputs["cash"]:
        return CashOrNothingPayoff(side, inputs["strike"], 10.0)
    return AssetOrNothingPayoff(side, inputs["strike"])


def test_digital_american_engine_matches_cpp(subtests: pytest.Subtests) -> None:
    for case in _CASES:
        i = case["inputs"]
        if "barrier" in i:
            continue
        with subtests.test(case["name"]):
            option = VanillaOption(_payoff(i), AmericanExercise(_TODAY, _TODAY + 365))
            option.set_pricing_engine(
                AnalyticDigitalAmericanEngine(_process(i["q"], i["r"], i["vol"], Actual365Fixed()))
            )
            check_option(option, case["expected"], case["name"])


def test_binary_barrier_engine_matches_cpp(subtests: pytest.Subtests) -> None:
    for case in _CASES:
        i = case["inputs"]
        if "barrier" not in i:
            continue
        with subtests.test(case["name"]):
            option = BarrierOption(
                BarrierType(i["type"]),
                i["barrier"],
                0.0,
                _payoff(i),
                AmericanExercise(_TODAY, _TODAY + 365, payoff_at_expiry=True),
            )
            option.set_pricing_engine(
                AnalyticBinaryBarrierEngine(_process(i["q"], i["r"], i["vol"], Actual365Fixed()))
            )
            tight(option.npv(), case["expected"]["npv"], reason=case["name"])


@pytest.mark.parametrize(
    ("option_type", "strike", "q", "r", "vol", "expected"),
    [
        (_CALL, 105.0, 0.03, 0.08, 0.01, 5.47651520145713),
        (_CALL, 105.0, 0.03, 0.08, 0.003, 6.18748832699530),
        (_CALL, 100.0 * math.exp(0.03), 0.0, 0.03, 0.001, 4.91867026469375),
        (_PUT, 99.0, 0.03, -0.02, 0.0001, 10.0402822567873),
    ],
)
def test_cash_at_hit_or_nothing_american_low_volatility(
    option_type: OptionType, strike: float, q: float, r: float, vol: float, expected: float
) -> None:
    """The expected values are the closed form in arithmetic of 50 digits, as given by the C++ test."""
    option = VanillaOption(CashOrNothingPayoff(option_type, strike, 10.0), AmericanExercise(_TODAY, _TODAY + 360))

    def price(spot: float = 100.0, shift: float = 0.0) -> float:
        option.set_pricing_engine(AnalyticDigitalAmericanEngine(_process(q, r + shift, vol, Actual360(), spot)))
        return option.npv()

    ds, dr = 1.0e-4, 1.0e-7
    delta = (price(spot=100.0 + ds) - price(spot=100.0 - ds)) / (2.0 * ds)
    rho = (price(shift=dr) - price(shift=-dr)) / (2.0 * dr)
    assert __import__('tolspy3').under((price()), (expected), (1e-8), False, 'pquantlib/tests/pricingengines/test_low_volatility_binaries.py:124')
    assert __import__('tolspy3').under((option.delta()), (delta), (1.0e-4 * max(1.0, abs(delta))), False, 'pquantlib/tests/pricingengines/test_low_volatility_binaries.py:125')
    assert __import__('tolspy3').under((option.rho()), (rho), (1.0e-4 * max(1.0, abs(rho))), False, 'pquantlib/tests/pricingengines/test_low_volatility_binaries.py:126')


@pytest.mark.parametrize(
    ("barrier_type", "barrier", "option_type", "strike", "q", "r", "vol", "expected"),
    [
        (BarrierType.DownOut, 90.0, _CALL, 95.0, 0.03, -0.02, 0.003, 6.797152649161316),
        (BarrierType.UpOut, 110.0, _PUT, 105.0, 0.0, 0.03, 0.001, 9.704455335485082),
        (BarrierType.DownOut, 90.0, _CALL, 100.0, 0.0, -0.02, 0.001, 0.0),
    ],
)
def test_cash_or_nothing_low_volatility(
    barrier_type: BarrierType,
    barrier: float,
    option_type: OptionType,
    strike: float,
    q: float,
    r: float,
    vol: float,
    expected: float,
) -> None:
    option = BarrierOption(
        barrier_type,
        barrier,
        0.0,
        CashOrNothingPayoff(option_type, strike, 10.0),
        AmericanExercise(_TODAY, _TODAY + 360, payoff_at_expiry=True),
    )
    option.set_pricing_engine(AnalyticBinaryBarrierEngine(_process(q, r, vol, Actual360())))
    assert __import__('tolspy3').under((option.npv()), (expected), (1e-8), False, 'pquantlib/tests/pricingengines/test_low_volatility_binaries.py:155')
