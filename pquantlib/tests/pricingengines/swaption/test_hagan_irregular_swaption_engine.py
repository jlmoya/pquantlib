"""Swaptions on swaps with a changing notional, against C++.

Reference:
``migration-harness/cpp/probes/java/pricingengines/swaption/hagan_irregular_swaption_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.irregular_swap import IrregularSwap
from pquantlib.instruments.irregular_swaption import IrregularSwaption
from pquantlib.instruments.swap import SwapType
from pquantlib.pricingengines.swaption.hagan_irregular_swaption_engine import (
    HaganIrregularSwaptionEngine,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import (
    SwaptionVolatilityMatrix,
)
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

_CASES: dict[str, Any] = {
    c["name"]: c["expected"]
    for c in load("java/pricingengines/swaption/hagan/irregular/swaption")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DC = Actual365Fixed()
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_FIVE = Date.from_ymd(20, Month.September, 2021)
_HALF = Date.from_ymd(20, Month.March, 2019)


def _surface(
    years: int = 6, kind: VolatilityType = VolatilityType.Normal
) -> SwaptionVolatilityMatrix:
    return SwaptionVolatilityMatrix(
        option_tenors=[
            Period(6, TimeUnit.Months),
            Period(1, TimeUnit.Years),
            Period(2, TimeUnit.Years),
        ],
        swap_tenors=[Period(j + 1, TimeUnit.Years) for j in range(years)],
        volatilities=[
            [0.0060 + 0.0005 * i + 0.0011 * j for j in range(years)] for i in range(3)
        ],
        calendar=TARGET(),
        business_day_convention=_MODIFIED,
        day_counter=_DC,
        reference_date=_TODAY,
        volatility_type=kind,
    )


def _schedule(end: Date, months: int) -> Schedule:
    return Schedule.from_rule(
        Date.from_ymd(20, Month.September, 2016),
        end,
        Period(months, TimeUnit.Months),
        TARGET(),
        _MODIFIED,
        _MODIFIED,
        DateGeneration.Backward,
        False,
    )


def _option(kind: SwapType, end: Date, spread: float) -> IrregularSwaption:
    fixed, floating = _schedule(end, 12), _schedule(end, 6)
    notionals = [1.0e6 - 1.5e5 * i for i in range(len(fixed) - 1)]
    floating_notionals = [
        notionals[next(j for j, d in enumerate(fixed.dates[1:]) if d >= date)]
        for date in floating.dates[1:]
    ]
    index = Euribor.six_months(FlatForward.from_rate(_TODAY, 0.03, _DC))
    fixed_leg = (
        FixedRateLeg(fixed)
        .with_notionals(notionals)
        .with_coupon_rates(0.032, Thirty360(Convention.BondBasis))
        .with_payment_adjustment(_MODIFIED)
        .build()
    )
    floating_leg = (
        IborLeg(floating, index)
        .with_notionals(floating_notionals)
        .with_payment_day_counter(Actual360())
        .with_payment_adjustment(_MODIFIED)
        .with_spreads(spread)
        .build()
    )
    return IrregularSwaption(
        IrregularSwap(kind, fixed_leg, floating_leg),
        EuropeanExercise(Date.from_ymd(16, Month.September, 2016)),
    )


@pytest.mark.parametrize(
    ("name", "kind", "end", "spread"),
    [
        ("payer, 5 years", SwapType.Payer, _FIVE, 0.0),
        ("receiver, 5 years", SwapType.Receiver, _FIVE, 0.0),
        ("payer, 5 years, spread", SwapType.Payer, _FIVE, 0.004),
        ("receiver, 30 months", SwapType.Receiver, _HALF, 0.0),
        ("payer, 30 months, spread", SwapType.Payer, _HALF, -0.002),
    ],
)
def test_values(name: str, kind: SwapType, end: Date, spread: float) -> None:
    option = _option(kind, end, spread)
    curve = FlatForward.from_rate(_TODAY, 0.03, _DC)
    option.set_pricing_engine(HaganIrregularSwaptionEngine(_surface(), curve))
    tight(option.npv(), _CASES[name])


@pytest.mark.parametrize(
    ("name", "surface", "has_curve"),
    [
        ("swap longer than the volatilities", _surface(3), True),
        ("lognormal volatility", _surface(kind=VolatilityType.ShiftedLognormal), True),
        ("no curve", _surface(), False),
        ("no volatility", None, True),
    ],
)
def test_refusals(name: str, surface: SwaptionVolatilityMatrix | None, has_curve: bool) -> None:
    option = _option(SwapType.Payer, _FIVE, 0.0)
    curve = FlatForward.from_rate(_TODAY, 0.03, _DC) if has_curve else None
    option.set_pricing_engine(HaganIrregularSwaptionEngine(surface, curve))
    with pytest.raises(LibraryException) as refusal:
        option.npv()
    assert str(refusal.value) == _CASES[name]
