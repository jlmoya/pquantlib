"""Duration and convexity of a callable bond with accrued interest, and rights close to a coupon, against C++.

# Reference: migration-harness/cpp/probes/java/experimental/callablebonds/callable_bond_risk_probe.cpp.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.callability import Callability, CallabilityType
from pquantlib.instruments.callable_bond import (
    CallableBond,
    CallableBondArguments,
    CallableFixedRateBond,
    CallableZeroCouponBond,
)
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.tree_callable_bond_engine import (
    TreeCallableFixedRateBondEngine,
    TreeCallableZeroCouponBondEngine,
)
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


def _one_year_zero(redemption: float = 100.0) -> tuple[CallableZeroCouponBond, FlatForward]:
    today = Date.from_ymd(2, Month.January, 2025)
    ObservableSettings().evaluation_date = today
    curve = FlatForward.from_rate(today, 0.03, _ACT365)
    bond = CallableZeroCouponBond(
        0, 100.0, NullCalendar(), today + 365, _ACT365, redemption=redemption, issue_date=today
    )
    bond.set_pricing_engine(TreeCallableZeroCouponBondEngine(HullWhite(curve), 5))
    return bond, curve


@pytest.mark.parametrize(("redemption", "expected"), [(100.0, math.inf), (0.0, 0.0)])
@pytest.mark.parametrize(("days_after_maturity", "price"), [(0, 99.0), (1, 0.0)])
def test_oas_zero_settlement_notional(
    days_after_maturity: int, price: float, redemption: float, expected: float
) -> None:
    bond, curve = _one_year_zero(redemption)
    settlement = bond.maturity_date() + days_after_maturity
    tolerance.exact(bond.notional(settlement), 0.0)
    spread = bond.oas(price, curve, _ACT365, Compounding.Continuous, Frequency.Annual, settlement)
    tolerance.exact(spread, expected)


def test_oas_zero_notional_still_requires_positive_accuracy() -> None:
    bond, curve = _one_year_zero()
    settlement = bond.maturity_date() + 1
    with pytest.raises(LibraryException, match=r"^accuracy \(0\) must be positive$"):
        bond.oas(0.0, curve, _ACT365, Compounding.Continuous, Frequency.Annual, settlement, accuracy=0.0)


@pytest.mark.parametrize("days_after_maturity", [0, 1])
def test_clean_price_oas_zero_settlement_notional(days_after_maturity: int) -> None:
    bond, curve = _one_year_zero()
    settlement = bond.maturity_date() + days_after_maturity
    conventions = (curve, _ACT365, Compounding.Continuous, Frequency.Annual)
    tolerance.exact(bond.notional(settlement), 0.0)
    tolerance.exact(bond.clean_price_oas(0.0, *conventions, settlement), math.inf)


def test_clean_price_oas_zero_value_and_zero_notional() -> None:
    bond, curve = _one_year_zero(redemption=0.0)
    settlement = bond.maturity_date() + 1
    price = bond.clean_price_oas(0.0, curve, _ACT365, Compounding.Continuous, Frequency.Annual, settlement)
    assert math.isnan(price)


def test_clean_price_oas_validates_spread_before_zero_notional() -> None:
    bond, curve = _one_year_zero()
    settlement = bond.maturity_date() + 1
    with pytest.raises(LibraryException, match=r"^positive compound factor required$"):
        bond.clean_price_oas(-2.0, curve, _ACT365, Compounding.Simple, Frequency.Annual, settlement)


def test_duration_zero_bump() -> None:
    bond, curve = _one_year_zero()
    tolerance.tight(bond.dirty_price(), 97.044553354850819)
    duration = bond.effective_duration(0.0, curve, _ACT365, Compounding.Continuous, Frequency.Annual, 0.0)
    assert math.isnan(duration)


@pytest.mark.parametrize("bump", [0.0, 1e-200], ids=["zero", "square-underflow"])
def test_convexity_zero_squared_bump(bump: float) -> None:
    bond, curve = _one_year_zero()
    convexity = bond.effective_convexity(0.0, curve, _ACT365, Compounding.Continuous, Frequency.Annual, bump)
    assert math.isnan(convexity)


def test_zero_dirty_price_takes_precedence_over_zero_bump() -> None:
    bond, curve = _one_year_zero(redemption=0.0)
    conventions = (curve, _ACT365, Compounding.Continuous, Frequency.Annual)
    tolerance.exact(bond.dirty_price(), 0.0)
    tolerance.exact(bond.effective_duration(0.0, *conventions, 0.0), 0.0)
    tolerance.exact(bond.effective_convexity(0.0, *conventions, 1e-200), 0.0)


def test_risk_requires_positive_compound_factor_even_with_zero_bump() -> None:
    bond, curve = _one_year_zero()
    conventions = (curve, _ACT365, Compounding.Simple, Frequency.Annual)
    with pytest.raises(LibraryException, match=r"^positive compound factor required$"):
        bond.effective_duration(-2.0, *conventions, 0.0)
    with pytest.raises(LibraryException, match=r"^positive compound factor required$"):
        bond.effective_convexity(-2.0, *conventions, 1e-200)


def _price(rights: Sequence[Callability], face: float = 100.0) -> float:
    bond = _fixed(rights, face)
    bond.set_pricing_engine(_engine())
    return bond.clean_price()


@pytest.mark.parametrize("quote", [_CLEAN, _DIRTY])
def test_call_price_zero_notional(quote: BondPriceType) -> None:
    bond = _fixed([_right(100.0, quote, _CALL, _COUPON)], face=0.0)
    tolerance.exact(bond.notional(_COUPON), 0.0)
    args = CallableBondArguments()
    bond.setup_arguments(args)
    args.validate()
    (price,) = args.callability_prices
    if quote == _CLEAN:
        assert math.isnan(price)
    else:
        tolerance.exact(price, 100.0)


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
