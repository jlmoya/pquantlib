"""Yields and prices of a bond through its own methods, and what a bond makes of its coupons.

References: ``migration-harness/cpp/probes/java/instruments/bond_yields_probe.cpp``. The yields that are asked for with
a coarse accuracy tell one solver from another.
"""

from __future__ import annotations

from typing import Any, Final

import pytest

from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.instruments.bond import Bond, BondPrice, BondPriceType
from pquantlib.instruments.bonds.amortizing_fixed_rate_bond import AmortizingFixedRateBond
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.math.constants import QL_EPSILON
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: Final[list[dict[str, Any]]] = load("java/instruments/bond/yields")["cases"]
_THIRTY: Final = Thirty360(Convention.BondBasis)
_ISMA: Final = ActualActual(ActualActualConvention.ISMA)
_LATER: Final = Date.from_ymd(7, Month.April, 2016)
_KINDS: Final = (BondPriceType.Clean, BondPriceType.Dirty)


def _cases(prefix: str) -> list[Any]:
    return [pytest.param(c, id=c["name"]) for c in _CASES if c["name"].startswith(prefix)]


def _bond(name: str) -> Bond:
    schedule = Schedule.from_rule(
        Date.from_ymd(20, Month.March, 2014), Date.from_ymd(7, Month.October, 2020), Period(6, TimeUnit.Months), TARGET(),
        BusinessDayConvention.Unadjusted, BusinessDayConvention.Unadjusted, DateGeneration.Backward, False,
    )
    match name:
        case "fixed":
            bond: Bond = FixedRateBond(2, 1000.0, schedule, [0.03, 0.04], _THIRTY)
        case "amortizing":
            bond = AmortizingFixedRateBond(2, [100.0, 100.0, 70.0, 70.0, 30.0], schedule, [0.05], _THIRTY)
        case _:
            bond = ZeroCouponBond(
                3, TARGET(), 100.0, Date.from_ymd(15, Month.June, 2023), BusinessDayConvention.Following, 101.0,
                Date.from_ymd(15, Month.June, 2014),
            )
    curve = FlatForward.from_rate(Date.from_ymd(16, Month.September, 2015), 0.03, Actual365Fixed())
    bond.set_pricing_engine(DiscountingBondEngine(curve))
    return bond


@pytest.mark.parametrize("case", _cases("yield/"))
def test_yields(case: dict[str, Any]) -> None:
    bond = _bond(case["name"].split("/")[1])
    terms = _ISMA, Compounding(case["inputs"]["compounding"]), Frequency.Semiannual
    seen: dict[str, Any] = {}
    for kind in _KINDS:
        price, name = BondPrice(95.0, kind), kind.name.lower()
        seen[name] = bond.yield_from_price(price, *terms)
        seen[name + " later"] = bond.yield_from_price(price, *terms, _LATER)
        seen[name + " coarse"] = [
            bond.yield_from_price(price, *terms, None, accuracy, 100, 0.12) for accuracy in (1.0e-1, 1.0e-2, 1.0e-3)
        ]
        seen[name + " theoretical"] = bond.yield_rate(*terms, 1.0e-3, 100, 0.12, kind)
    assert seen.keys() == case["expected"].keys()
    check(seen, case["expected"], case["name"])


@pytest.mark.parametrize("case", _cases("settlement/"))
def test_settlement_dates(case: dict[str, Any]) -> None:
    bond = _bond(case["name"].split("/")[1])
    offset: int = case["inputs"]["settlement"]
    day = Date(offset) if offset else None
    terms = _ISMA, Compounding.Compounded, Frequency.Annual

    def solved(price: BondPrice, evaluations: int = 100, guess: float = 0.05) -> Any:
        return outcome(lambda: bond.yield_from_price(price, *terms, day, 1.0e-8, evaluations, guess))

    clean = BondPrice(95.0, BondPriceType.Clean)
    seen = {
        "clean": outcome(lambda: bond.clean_price_from_yield(0.05, *terms, day)),
        "dirty": outcome(lambda: bond.dirty_price_from_yield(0.05, *terms, day)),
        "accrued": bond.accrued_amount(day),
        "next rate": outcome(lambda: bond.next_coupon_rate(day)),
        "previous rate": outcome(lambda: bond.previous_coupon_rate(day)),
        "yield": solved(clean),
        "no price": solved(BondPrice()),
        "negative price": solved(BondPrice(-95.0, BondPriceType.Dirty)),
        "few evaluations": solved(clean, 3, 0.5),
        "negative guess": solved(clean, 100, -0.9),
    }
    assert seen.keys() == case["expected"].keys()
    check(seen, case["expected"], case["name"])


def _coupon(first_year: int, nominal: float) -> FixedRateCoupon:
    start, end = (Date.from_ymd(20, Month.March, year) for year in (first_year, first_year + 1))
    return FixedRateCoupon.from_rate(end, nominal, 0.03, _THIRTY, start, end)


def test_the_maturity_is_the_date_of_the_last_coupon_given() -> None:
    bond = Bond(2, TARGET(), None, [_coupon(year, 100.0) for year in (2016, 2017, 2015)])
    seen = {
        "flows": [[flow.date().serial_number(), flow.amount()] for flow in bond.cashflows()],
        "notionals": bond.notionals(),
        "start": bond.start_date().serial_number(),
        "maturity": bond.maturity_date().serial_number(),
    }
    (expected,) = [c["expected"] for c in _CASES if c["name"] == "coupons in another order"]
    check(seen, expected)


@pytest.mark.parametrize("case", _cases("close notionals/"))
def test_notionals_that_are_close_are_the_same(case: dict[str, Any]) -> None:
    other = 100.0 * (1.0 + case["inputs"]["units"] * QL_EPSILON)
    assert len(Bond(2, TARGET(), None, [_coupon(2015, 100.0), _coupon(2016, other)]).notionals()) == case["expected"]
