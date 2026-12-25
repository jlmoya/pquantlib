"""implied_volatility of Swaption and IrregularSwaption.

Reference: ``migration-harness/cpp/probes/java/instruments/swaption_implied_volatility_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import BermudanExercise, EuropeanExercise, Exercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.instrument import InstrumentResults
from pquantlib.instruments.irregular_swap import IrregularSwap
from pquantlib.instruments.irregular_swaption import IrregularSwaption, IrregularSwaptionArguments
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType, Swaption, SwaptionPriceType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c for c in load("java/instruments/swaption/implied/volatility")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_CURVE = FlatForward.from_rate(_TODAY, 0.031, Actual365Fixed())
_INDEX = Euribor(Period(6, TimeUnit.Months), _CURVE)
_EXPIRY = TARGET().advance(_TODAY, 2, TimeUnit.Years)
_START = TARGET().advance(_EXPIRY, 2, TimeUnit.Days)
_END = _START + Period(5, TimeUnit.Years)


def _schedule(tenor: Period) -> Schedule:
    following = BusinessDayConvention.ModifiedFollowing
    return Schedule.from_rule(
        _START, _END, tenor, TARGET(), following, following, DateGeneration.Forward, False
    )


def _swaption(
    exercise: Exercise | None = None,
    swap_type: SwapType = SwapType.Payer,
    strike: float = 0.03,
    spread: float = 0.0,
    settlement: tuple[SettlementType, SettlementMethod] = (
        SettlementType.Physical,
        SettlementMethod.PhysicalOTC,
    ),
) -> Swaption:
    swap = VanillaSwap(
        swap_type,
        100.0,
        _schedule(Period(1, TimeUnit.Years)),
        strike,
        Thirty360(Convention.BondBasis),
        _schedule(Period(6, TimeUnit.Months)),
        _INDEX,
        spread,
        _INDEX.day_counter(),
    )
    return Swaption(swap, exercise or EuropeanExercise(_EXPIRY), *settlement)


class _Engine(GenericEngine[IrregularSwaptionArguments, InstrumentResults]):
    """Prices an irregular swaption, so that only the search for the volatility is left to fail."""

    def __init__(self) -> None:
        super().__init__(IrregularSwaptionArguments(), InstrumentResults())

    def calculate(self) -> None:
        self._results.value = 2.0


def _irregular(exercise: Exercise, with_engine: bool = False) -> float:
    fixed = FixedRateCoupon.from_rate(_END, 100.0, 0.03, Actual365Fixed(), _START, _END)
    swaption = IrregularSwaption(
        IrregularSwap(SwapType.Payer, [fixed], [IborCoupon(_END, 100.0, _START, _END, 2, _INDEX)]), exercise
    )
    if with_engine:
        swaption.set_pricing_engine(_Engine())
    return swaption.implied_volatility(2.5, _CURVE, 0.3)


def _by_parameters(i: dict[str, Any]) -> float:
    return _swaption(None, SwapType(i["type"]), i["strike"], i["spread"]).implied_volatility(
        i["target"],
        _CURVE,
        i["guess"],
        1.0e-10,
        100,
        1.0e-7,
        4.0,
        VolatilityType.Normal if i["normal"] else VolatilityType.ShiftedLognormal,
        i["displacement"],
        SwaptionPriceType.Forward if i["forward"] else SwaptionPriceType.Spot,
    )


_OTHERS: dict[str, Callable[[], float]] = {
    "defaults": lambda: _swaption().implied_volatility(2.5, _CURVE, 0.3),
    "cash": lambda: _swaption(
        settlement=(SettlementType.Cash, SettlementMethod.ParYieldCurve)
    ).implied_volatility(2.5, _CURVE, 0.3, 1.0e-9),
    "evaluations": lambda: _swaption().implied_volatility(2.5, _CURVE, 3.9, 1.0e-12, 3),
    "unreachable": lambda: _swaption().implied_volatility(1000.0, _CURVE, 0.3),
    "bermudan": lambda: _swaption(BermudanExercise([_EXPIRY - 30, _EXPIRY])).implied_volatility(
        2.5, _CURVE, 0.3
    ),
    "expired": lambda: _swaption(EuropeanExercise(_TODAY - 1)).implied_volatility(2.5, _CURVE, 0.3),
    "irregular/no engine": lambda: _irregular(EuropeanExercise(_EXPIRY)),
    "irregular/expired": lambda: _irregular(EuropeanExercise(_TODAY - 1)),
    "irregular/engine": lambda: _irregular(EuropeanExercise(_EXPIRY), with_engine=True),
}


@pytest.mark.parametrize("name", _CASES)
def test_implied_volatility_matches_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    case = _CASES[name]
    expected = case["expected"]

    def value() -> float:
        return _OTHERS[name]() if name in _OTHERS else _by_parameters(case["inputs"])

    if "refused" in expected:
        with pytest.raises(LibraryException) as refused:
            value()
        assert str(refused.value) == expected["refused"]
    else:
        tight(value(), expected["volatility"])
