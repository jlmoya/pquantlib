"""Duration and convexity of a callable bond with accrued interest, and rights close to a coupon, against C++.

# Reference: migration-harness/cpp/probes/java/experimental/callablebonds/callable_bond_risk_probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.callability import Callability, CallabilityType
from pquantlib.instruments.callable_bond import (
    CallableBond,
    CallableFixedRateBond,
    CallableZeroCouponBond,
)
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.tree_callable_bond_engine import TreeCallableFixedRateBondEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"]
    for c in reference_reader.load("java/experimental/callablebonds/callable/bond/risk")["cases"]
}
_TODAY = Date.from_ymd(3, Month.June, 2004)
_ISSUE = Date.from_ymd(24, Month.February, 2004)
_MATURITY = Date.from_ymd(24, Month.February, 2009)
_ACT365 = Actual365Fixed()
_BOND_BASIS = Thirty360(Convention.BondBasis)
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_CLEAN, _DIRTY = BondPriceType.Clean, BondPriceType.Dirty
_CALL, _PUT = CallabilityType.Call, CallabilityType.Put


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _curve() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.04, _ACT365)


def _engine() -> TreeCallableFixedRateBondEngine:
    curve = _curve()
    return TreeCallableFixedRateBondEngine(HullWhite(curve, 0.05, 0.01), 60, curve)


def _schedule() -> Schedule:
    return Schedule.from_rule(
        _ISSUE,
        _MATURITY,
        Period(6, TimeUnit.Months),
        TARGET(),
        _MODIFIED,
        _MODIFIED,
        DateGeneration.Backward,
        False,
    )


_COUPON = _schedule().date(4)


def _right(price: float, quote: BondPriceType, kind: CallabilityType, date: Date) -> Callability:
    return Callability(BondPrice(price, quote), kind, date)


def _fixed(
    rights: Sequence[Callability],
    face: float = 100.0,
    rate: float = 0.05,
    redemption: float = 100.0,
    ex_coupon_period: Period | None = None,
) -> CallableFixedRateBond:
    return CallableFixedRateBond(
        3,
        face,
        _schedule(),
        [rate],
        _BOND_BASIS,
        _MODIFIED,
        redemption,
        _ISSUE,
        rights,
        ex_coupon_period,
        NullCalendar(),
    )


def _zero() -> CallableZeroCouponBond:
    return CallableZeroCouponBond(
        3,
        100.0,
        TARGET(),
        _MATURITY,
        _BOND_BASIS,
        _MODIFIED,
        100.0,
        _ISSUE,
        [_right(90.0, _CLEAN, _CALL, _COUPON)],
    )


_BONDS: dict[str, Callable[[], CallableBond]] = {
    "callable/face 100": lambda: _fixed([_right(100.0, _CLEAN, _CALL, _COUPON)]),
    "puttable/face 100": lambda: _fixed([_right(100.0, _CLEAN, _PUT, _COUPON)]),
    "callable/face 25": lambda: _fixed([_right(100.0, _CLEAN, _CALL, _COUPON)], 25.0),
    "puttable/face 25": lambda: _fixed([_right(100.0, _CLEAN, _PUT, _COUPON)], 25.0),
    "ex-coupon period": lambda: _fixed(
        [_right(100.0, _CLEAN, _CALL, _COUPON)], ex_coupon_period=Period(14, TimeUnit.Days)
    ),
    "zero coupon": _zero,
    "worthless": lambda: _fixed([], rate=0.0, redemption=0.0),
}


@pytest.mark.parametrize("name", _BONDS)
def test_duration_and_convexity(name: str) -> None:
    bond = _BONDS[name]()
    bond.set_pricing_engine(_engine())
    expected = _CASES[f"risk/{name}"]
    tolerance.tight(bond.accrued_amount(), expected["accrued"])
    values = iter(expected["values"])
    curve = _curve()
    conventions = (curve, _ACT365, Compounding.Compounded, Frequency.Semiannual)
    for oas in (-0.01, 0.0, 0.02):
        for bump in (2.0e-4, 1.0e-3):
            price, duration, convexity = next(values)
            tolerance.exact(bond.clean_price_oas(oas, *conventions), price)
            tolerance.exact(bond.effective_duration(oas, *conventions, bump), duration)
            tolerance.exact(bond.effective_convexity(oas, *conventions, bump), convexity)


def _price(rights: Sequence[Callability], face: float = 100.0) -> float:
    bond = _fixed(rights, face)
    bond.set_pricing_engine(_engine())
    return bond.clean_price()


@pytest.mark.parametrize("quote", [_CLEAN, _DIRTY])
@pytest.mark.parametrize("kind", [_CALL, _PUT])
def test_rights_before_a_coupon(kind: CallabilityType, quote: BondPriceType) -> None:
    call = kind == _CALL
    expected = _CASES[f"rights/{'call' if call else 'put'}/{'clean' if quote == _CLEAN else 'dirty'}"]
    on_the_day = _right(100.5, quote, kind, _COUPON)
    tolerance.tight(_price([on_the_day]), expected["on the day"])
    for i, days in enumerate((0, 1, 2, 5, 7, 8, 30)):
        early = _right(101.0 if call else 100.0, quote, kind, _COUPON - days)
        unreachable = _right(200.0 if call else 0.0, quote, kind, _COUPON - days)
        second = _right(100.75 if call else 100.25, quote, kind, _COUPON - 3)
        tolerance.tight(_price([early]), expected["early"][i])
        tolerance.tight(_price([unreachable, on_the_day]), expected["unreachable"][i])
        tolerance.tight(_price([early, on_the_day], 1000.0), expected["both"][i])
        tolerance.tight(_price([on_the_day, early], 1000.0), expected["reversed"][i])
        tolerance.tight(_price([early, second, on_the_day]), expected["two before"][i])


def test_rights_around_each_coupon() -> None:
    schedule = _schedule()
    rights: list[Callability] = []
    for i in range(2, 9):
        rights.append(_right(101.0, _CLEAN, _CALL, schedule.date(i) - 2 * (i % 3)))
        rights.append(_right(99.0, _CLEAN, _PUT, schedule.date(i)))
    tolerance.tight(_price(rights), _CASES["rights/around each coupon"])
