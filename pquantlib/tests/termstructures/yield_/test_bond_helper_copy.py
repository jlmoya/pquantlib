"""A bond helper copies its bond: the original keeps its engine, and the copy hears of the same changes, as in C++.

Reference: ``migration-harness/cpp/probes/java/termstructures/yield/bond_helper_copy_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.bond import Bond, BondPrice, BondPriceType
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.floating_rate_bond import FloatingRateBond
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.instruments.callability import Callability, CallabilityType
from pquantlib.instruments.callable_bond import CallableFixedRateBond
from pquantlib.math.interpolations.log_interpolation import LogLinearInterpolation
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.bond.tree_callable_bond_engine import TreeCallableFixedRateBondEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.bond_helper import BondHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/termstructures/yield/bond/helper/copy")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_THIRTY360 = Thirty360(Convention.BondBasis)
_FOLLOWING = BusinessDayConvention.Following


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _schedule(years: int) -> Schedule:
    start, end = Date.from_ymd(18, Month.September, 2015), Date.from_ymd(18, Month.September, 2015 + years)
    return Schedule.from_rule(
        start, end, Period(1, TimeUnit.Years), TARGET(), _FOLLOWING, _FOLLOWING, DateGeneration.Forward, False
    )


def _fixed(years: int, coupon: float) -> FixedRateBond:
    return FixedRateBond(2, 100.0, _schedule(years), [coupon], _THIRTY360)


class _Curve:
    def __init__(self, rate: float) -> None:
        self.rate = SimpleQuote(rate)
        self.curve = FlatForward(_TODAY, self.rate, Actual365Fixed())

    def engine(self) -> DiscountingBondEngine:
        return DiscountingBondEngine(self.curve)


class _Counter:
    count = 0

    def update(self) -> None:
        self.count += 1


def _compare(name: str, f: Callable[[], object]) -> None:
    check(outcome(f), _CASES[name], name)


def test_bootstrap() -> None:
    own = _Curve(0.05)
    bonds: list[Bond] = [
        _fixed(2, 0.02),
        _fixed(5, 0.03),
        ZeroCouponBond(2, TARGET(), 100.0, Date.from_ymd(18, Month.September, 2023)),
    ]
    result: list[float] = []
    helpers: list[BondHelper] = []
    for bond, price in zip(bonds, [101.0, 102.5, 80.0], strict=True):
        bond.set_pricing_engine(own.engine())
        result.append(bond.npv())
        helpers.append(BondHelper(SimpleQuote(price), bond))
    curve = PiecewiseYieldCurve(Discount, _TODAY, helpers, Actual365Fixed(), None, LogLinearInterpolation)
    result += [curve.discount(d) for d in curve.dates()]
    for bond, helper in zip(bonds, helpers, strict=True):
        result += [bond.clean_price(), helper.bond().clean_price()]
    own.rate.set_value(0.04)
    for bond, helper in zip(bonds, helpers, strict=True):
        result += [bond.npv(), helper.bond().npv()]
    _compare("bootstrap", lambda: result)


def test_two_helpers_of_one_bond() -> None:
    bond = _fixed(5, 0.03)
    first = BondHelper(SimpleQuote(100.0), bond)
    second = BondHelper(SimpleQuote(100.0), bond, BondPriceType.Dirty)
    low, high, own = _Curve(0.01), _Curve(0.06), _Curve(0.03)
    first.set_term_structure(low.curve)
    second.set_term_structure(high.curve)
    result = [first.implied_quote(), second.implied_quote(), first.implied_quote()]
    bond.set_pricing_engine(own.engine())
    first.bond().set_pricing_engine(own.engine())
    result += [bond.clean_price(), first.implied_quote(), second.implied_quote()]
    first.set_term_structure(high.curve)  # the engine that replaced its own does not follow
    result.append(first.implied_quote())
    _compare("two helpers", lambda: result)


def test_a_frozen_bond_has_a_frozen_copy() -> None:
    bond = _fixed(5, 0.03)
    bond.set_pricing_engine(_Curve(0.05).engine())
    result = [bond.npv()]
    bond.freeze()
    helper = BondHelper(SimpleQuote(100.0), bond)
    result.append(helper.bond().npv())
    helper.set_term_structure(_Curve(0.01).curve)
    result += [helper.bond().npv(), helper.implied_quote(), helper.bond().npv()]
    helper.set_term_structure(_Curve(0.06).curve)
    result += [helper.bond().npv(), helper.implied_quote()]
    _compare("frozen", lambda: result)


def test_without_a_curve() -> None:
    bond = _fixed(5, 0.03)
    _compare("without a curve", BondHelper(SimpleQuote(100.0), bond).implied_quote)
    bond.set_pricing_engine(_Curve(0.05).engine())
    bond.npv()
    _compare("bond without a curve", BondHelper(SimpleQuote(100.0), bond).bond().npv)


def test_a_callable_bond_is_priced_without_its_rights() -> None:
    dates = _schedule(5)
    rights = [Callability(BondPrice(100.0, BondPriceType.Clean), CallabilityType.Call, dates.dates[2])]
    bond = CallableFixedRateBond(2, 100.0, dates, [0.05], _THIRTY360, _FOLLOWING, 100.0, None, rights)
    bond.set_pricing_engine(TreeCallableFixedRateBondEngine(HullWhite(_Curve(0.03).curve), 20))
    result = [bond.npv()]
    helper = BondHelper(SimpleQuote(100.0), bond)
    helper.set_term_structure(_Curve(0.02).curve)
    assert type(helper.bond()) is Bond
    result += [helper.implied_quote(), helper.bond().npv(), bond.npv()]
    _compare("callable bond", lambda: result)


def test_notifications_of_the_copy() -> None:
    own, forwarding, other = _Curve(0.05), _Curve(0.02), _Curve(0.03)
    index = Euribor(Period(1, TimeUnit.Years), forwarding.curve)
    bond = FloatingRateBond(2, 100.0, _schedule(5), index, Actual365Fixed())
    index.add_fixing(_TODAY, 0.02)
    bond.set_pricing_engine(own.engine())
    bond.npv()
    helper = BondHelper(SimpleQuote(100.0), bond)
    of_bond, of_copy = _Counter(), _Counter()
    bond.register_with(of_bond)
    helper.bond().register_with(of_copy)
    steps: list[list[int]] = []

    def step(change: Callable[[], object]) -> None:
        bond.npv()
        if not steps:
            helper.set_term_structure(other.curve)
        helper.implied_quote()
        before, before_copy = of_bond.count, of_copy.count
        change()
        steps.append([of_bond.count - before, of_copy.count - before_copy])

    def tomorrow() -> None:
        ObservableSettings().evaluation_date = _TODAY + 1

    step(lambda: own.rate.set_value(0.051))
    step(lambda: forwarding.rate.set_value(0.021))
    step(lambda: other.rate.set_value(0.031))
    step(lambda: index.add_fixing(_TODAY - 1, 0.02))
    step(lambda: helper.set_term_structure(own.curve))
    step(lambda: helper.set_term_structure(own.curve))
    step(lambda: bond.set_pricing_engine(other.engine()))
    step(tomorrow)
    _compare("notifications", lambda: steps)
