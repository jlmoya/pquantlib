"""The tests that C++ QuantLib v1.44.1 has of its callable bonds.

# C++ parity: test-suite/callablebonds.cpp.

Besides the checks of C++ the numbers themselves are compared with those of C++, from
migration-harness/cpp/probes/java/experimental/callablebonds/callable_bond_cases_probe.cpp.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from tests.outcomes import check

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.instruments.bond import Bond, BondPrice, BondPriceType
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.instruments.callability import Callability, CallabilityType
from pquantlib.instruments.callable_bond import CallableFixedRateBond, CallableZeroCouponBond
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.black_callable_bond_engine import (
    BlackCallableFixedRateBondEngine,
    BlackCallableZeroCouponBondEngine,
)
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.bond.tree_callable_bond_engine import (
    TreeCallableFixedRateBondEngine,
    TreeCallableZeroCouponBondEngine,
)
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

_CPP: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/experimental/callablebonds/callable/bond/cases")["cases"]
}
_BOND_BASIS = Thirty360(Convention.BondBasis)
_ROLLING = BusinessDayConvention.ModifiedFollowing


def _right(price: float, kind: CallabilityType, date: Date) -> Callability:
    return Callability(BondPrice(price, BondPriceType.Clean), kind, date)


class _Globals:
    """The fixture of the C++ tests. Where they run on the date of the day, these run on 16 September 2015."""

    def __init__(
        self,
        rate: Quote | float,
        today: Date | None = None,
        settlement_days: int = 2,
    ) -> None:
        self.today = today or Date.from_ymd(16, Month.September, 2015)
        ObservableSettings().evaluation_date = self.today
        self.calendar = TARGET()
        settlement = self.calendar.advance(self.today, settlement_days, TimeUnit.Days)
        quote = rate if isinstance(rate, Quote) else SimpleQuote(rate)
        self.curve = FlatForward(settlement, quote, Actual365Fixed())
        # in the middle of a coupon
        self.issue_date = self.calendar.adjust(self.today - 100)
        self.maturity_date = self.year(10)

    def year(self, n: int) -> Date:
        return self.calendar.advance(self.issue_date, n, TimeUnit.Years)

    def schedule(self) -> Schedule:
        return (
            MakeSchedule()
            .from_date(self.issue_date)
            .to(self.maturity_date)
            .with_calendar(self.calendar)
            .with_frequency(Frequency.Semiannual)
            .with_convention(_ROLLING)
            .with_rule(DateGeneration.Backward)
            .build()
        )

    def even_years(self, price: float) -> list[Callability]:
        return [_right(price, CallabilityType.Call, self.year(i)) for i in range(2, 10, 2)]

    def odd_years(self, price: float) -> list[Callability]:
        return [_right(price, CallabilityType.Put, self.year(i)) for i in range(1, 10, 2)]

    def tree(self) -> TreeCallableFixedRateBondEngine:
        return TreeCallableFixedRateBondEngine(HullWhite(self.curve), 240, self.curve)

    def zero(self, rights: Sequence[Callability], face: float = 100.0) -> CallableZeroCouponBond:
        return CallableZeroCouponBond(
            3, face, self.calendar, self.maturity_date, _BOND_BASIS, _ROLLING, 100.0, self.issue_date, rights
        )

    def fixed(self, rights: Sequence[Callability], coupon: float = 0.05, face: float = 100.0) -> CallableFixedRateBond:
        return CallableFixedRateBond(
            3, face, self.schedule(), [coupon], _BOND_BASIS, _ROLLING, 100.0, self.issue_date, rights
        )


def _clean(bond: Bond, engine: PricingEngine) -> float:
    bond.set_pricing_engine(engine)
    return bond.clean_price()


def test_interplay() -> None:
    v = _Globals(0.03)
    call, put = CallabilityType.Call, CallabilityType.Put
    engine = TreeCallableZeroCouponBondEngine(HullWhite(v.curve), 240, v.curve)
    # an earlier out-of-the-money call prevents a later in-the-money put, and an earlier put a later call
    called = [_right(100.0, call, v.year(4)), _right(1000.0, put, v.year(6))]
    put_back = [_right(100.0, put, v.year(4)), _right(10.0, call, v.year(6))]
    cases = [
        called,
        [*called, _right(100.0, call, v.year(8))],
        put_back,
        [*put_back, _right(100.0, put, v.year(8))],
    ]
    for rights, cpp in zip(cases, _CPP["interplay"], strict=True):
        bond = v.zero(rights)
        bond.set_pricing_engine(engine)
        value = bond.settlement_value()
        expected = 100.0 * v.curve.discount(v.year(4)) / v.curve.discount(bond.settlement_date())
        assert __import__('tolspy3').under((value), (expected), (1e-2), False, 'pquantlib/tests/experimental/callablebonds/test_callable_bonds_cpp.py:142')
        tolerance.tight(value, cpp)


def test_consistency() -> None:
    v = _Globals(0.032)
    plain = _clean(FixedRateBond(3, 100.0, v.schedule(), [0.05], _BOND_BASIS), DiscountingBondEngine(v.curve))
    callable_ = _clean(v.fixed(v.even_years(110.0)), v.tree())
    puttable = _clean(v.fixed(v.odd_years(90.0)), v.tree())
    assert callable_ < plain < puttable
    check({"plain": plain, "callable": callable_, "puttable": puttable}, _CPP["consistency"])


def test_observability() -> None:
    rate = SimpleQuote(0.03)
    v = _Globals(rate)
    bond = v.zero([*v.even_years(110.0), *v.odd_years(90.0)])
    bond.set_pricing_engine(v.tree())
    before = bond.npv()
    rate.set_value(0.04)
    assert bond.npv() != before
    check({"before": before, "after": bond.npv()}, _CPP["observability"])


def test_degenerate() -> None:
    v = _Globals(0.034)
    discounting = DiscountingBondEngine(v.curve)
    zero = _clean(ZeroCouponBond(3, v.calendar, 100.0, v.maturity_date, _ROLLING), discounting)
    fixed = _clean(FixedRateBond(3, 100.0, v.schedule(), [0.05], _BOND_BASIS), discounting)
    prices = {"zero": zero, "fixed": fixed}
    out_of_the_money = [*v.even_years(10000.0), *v.odd_years(0.0)]
    for name, rights in (("without rights", []), ("out of the money", out_of_the_money)):
        prices[f"zero {name}"] = _clean(v.zero(rights), v.tree())
        prices[f"fixed {name}"] = _clean(v.fixed(rights), v.tree())
        assert __import__('tolspy3').under((prices[f"zero {name}"]), (zero), (1e-4), False, 'pquantlib/tests/experimental/callablebonds/test_callable_bonds_cpp.py:176')
        assert __import__('tolspy3').under((prices[f"fixed {name}"]), (fixed), (1e-4), False, 'pquantlib/tests/experimental/callablebonds/test_callable_bonds_cpp.py:177')
    check(prices, _CPP["degenerate"])


def test_cached() -> None:
    v = _Globals(0.032, Date.from_ymd(3, Month.June, 2004), 3)
    calls, puts = v.even_years(110.0), v.odd_years(100.0)
    prices = {
        name: _clean(v.fixed(rights, face=10000.0), v.tree())
        for name, rights in (("callable", calls), ("puttable", puts), ("both", [*calls, *puts]))
    }
    for name, stored in (("callable", 110.60975477), ("puttable", 115.16559362), ("both", 110.97509625)):
        assert __import__('tolspy3').under((prices[name]), (stored), (1e-8), False, 'pquantlib/tests/experimental/callablebonds/test_callable_bonds_cpp.py:189'), name
    check(prices, _CPP["cached"])


def test_snapping_exercise_date_2_closest_coupon_date() -> None:
    today = Date.from_ymd(18, Month.May, 2021)
    ObservableSettings().evaluation_date = today
    calendar = UnitedStates(UnitedStates.Market.FederalReserve)
    accrual = Thirty360(Convention.USA)
    following, unadjusted = BusinessDayConvention.Following, BusinessDayConvention.Unadjusted
    curve = FlatForward.from_rate(today, 0.02, Actual365Fixed())
    issue_date = Date.from_ymd(20, Month.May, 2021) - 2 * 366
    schedule = (
        MakeSchedule()
        .from_date(issue_date)
        .to(Date.from_ymd(14, Month.February, 2026))
        .with_frequency(Frequency.Semiannual)
        .with_calendar(calendar)
        .with_convention(unadjusted)
        .with_termination_date_convention(unadjusted)
        .backwards()
        .with_end_of_month(False)
        .build()
    )
    coupons = [0.05] * (len(schedule) - 1)
    first_call_date = Date.from_ymd(14, Month.February, 2022)
    previous_oas = 0.0266
    rows: list[dict[str, float]] = []
    for days in range(-10, 11):
        call_date = first_call_date + days
        if not calendar.is_business_day(call_date):
            continue
        bond = CallableFixedRateBond(
            2, 100.0, schedule, coupons, accrual, following, 100.0, issue_date,
            [_right(100.0, CallabilityType.Call, call_date)],
        )  # fmt: skip
        bond.set_pricing_engine(TreeCallableFixedRateBondEngine(HullWhite(curve, 1e-12, 0.003), 40))
        plain = FixedRateBond(2, 100.0, schedule.until(call_date), coupons, accrual, following, 100.0, issue_date)
        plain.set_pricing_engine(DiscountingBondEngine(curve))
        assert __import__('tolspy3').under((bond.npv()), (plain.npv()), (1e-10), False, 'pquantlib/tests/experimental/callablebonds/test_callable_bonds_cpp.py:228'), call_date
        oas = bond.oas(bond.clean_price() - 2.0, curve, accrual, Compounding.Continuous, Frequency.Semiannual)
        assert previous_oas - oas >= 0.00005, call_date
        previous_oas = oas
        rows.append(
            {"date": call_date.serial_number(), "plain": plain.npv(), "callable": bond.npv(), "oas": oas}
        )
    check(rows, _CPP["snapping"])


def test_black_engine() -> None:
    v = _Globals(0.03, Date.from_ymd(20, Month.September, 2022), 3)
    bond = v.zero([_right(100.0, CallabilityType.Call, v.year(4))], face=10000.0)
    price = _clean(bond, BlackCallableZeroCouponBondEngine(SimpleQuote(0.3), v.curve))
    assert __import__('tolspy3').under((price), (74.54521578), (1e-4), False, 'pquantlib/tests/experimental/callablebonds/test_callable_bonds_cpp.py:242')
    tolerance.tight(price, _CPP["black engine"])


@pytest.mark.parametrize("kind", [BondPriceType.Dirty, BondPriceType.Clean])
def test_implied_vol(kind: BondPriceType) -> None:
    v = _Globals(0.03)
    bond = v.fixed([_right(100.0, CallabilityType.Call, v.schedule().at(8))], 0.01, 10000.0)
    volatility = bond.implied_volatility(BondPrice(78.50, kind), v.curve, 1e-8, 200, 1e-4, 1.0)
    bond.set_pricing_engine(BlackCallableFixedRateBondEngine(SimpleQuote(volatility), v.curve))
    price = bond.dirty_price() if kind == BondPriceType.Dirty else bond.clean_price()
    assert __import__('tolspy3').under((price), (78.50), (1e-4), False, 'pquantlib/tests/experimental/callablebonds/test_callable_bonds_cpp.py:253')
    check({"volatility": volatility, "price": price}, _CPP["implied volatility"][kind.name.lower()])


def test_black_engine_deep_in_the_money() -> None:
    v = _Globals(0.05, Date.from_ymd(20, Month.September, 2022), 3)
    call_date, strike = v.schedule().at(6), 50.0
    bond = v.fixed([_right(strike, CallabilityType.Call, call_date)], 0.0, 10000.0)
    price = _clean(bond, BlackCallableFixedRateBondEngine(SimpleQuote(1e-10), v.curve))
    expected = strike * v.curve.discount(call_date) / v.curve.discount(bond.settlement_date())
    assert __import__('tolspy3').under((price), (expected), (1e-8), False, 'pquantlib/tests/experimental/callablebonds/test_callable_bonds_cpp.py:263')
    tolerance.tight(price, _CPP["black engine, deep in the money"])


def test_callable_fixed_rate_bond_with_arbitrary_schedule() -> None:
    v = _Globals(0.03, Date.from_ymd(10, Month.January, 2020))
    dates = [
        Date.from_ymd(20, Month.February, 2020),
        Date.from_ymd(15, Month.August, 2020),
        Date.from_ymd(25, Month.September, 2021),
        Date.from_ymd(27, Month.January, 2022),
    ]
    bond = CallableFixedRateBond(
        2, 100.0, Schedule(dates, calendar=v.calendar, convention=BusinessDayConvention.Unadjusted), [0.06], Actual365Fixed(), _ROLLING,
        100.0, v.issue_date, [_right(100.0, CallabilityType.Call, dates[2])],
    )  # fmt: skip
    tolerance.tight(_clean(bond, v.tree()), _CPP["arbitrary schedule"])


def test_callable_bond_oas_with_different_notinals() -> None:
    v = _Globals(0.03, Date.from_ymd(10, Month.January, 2020))
    schedule = v.schedule()
    calls = [
        _right(100.0, CallabilityType.Call, d)
        for d in schedule.after(schedule.at(len(schedule) - 5)).until(schedule.at(len(schedule) - 2)).dates
    ]
    conventions = (v.curve, Actual365Fixed(), Compounding.Compounded, Frequency.Semiannual)
    results: list[dict[str, float]] = []
    for face in (100.0, 25.0):
        bond = CallableFixedRateBond(
            2, face, schedule, [0.055], Actual365Fixed(), _ROLLING, 100.0, v.issue_date, calls
        )
        bond.set_pricing_engine(v.tree())
        results.append(
            {"oas": bond.oas(96.0, *conventions), "clean price": bond.clean_price_oas(0.03, *conventions)}
        )
    assert results[0] == results[1]
    check(results, _CPP["different notionals"])


def test_oas_continuity_through_ex_coupon_window() -> None:
    today = Date.from_ymd(31, Month.January, 2024)
    ObservableSettings().evaluation_date = today
    unadjusted = BusinessDayConvention.Unadjusted
    curve = FlatForward.from_rate(today, 0.04, _BOND_BASIS)
    model = HullWhite(curve)
    schedule = (
        MakeSchedule()
        .from_date(today)
        .to(Date.from_ymd(31, Month.January, 2029))
        .with_frequency(Frequency.Quarterly)
        .with_calendar(UnitedStates(UnitedStates.Market.NYSE))
        .with_convention(unadjusted)
        .with_termination_date_convention(unadjusted)
        .backwards()
        .with_end_of_month(True)
        .build()
    )
    first_payment_date = schedule[1]
    ex_coupon_period = Period(14, TimeUnit.Days)
    rows: list[dict[str, float]] = []
    # from a week before the ex-coupon date to a week after the payment
    for days in range(-21, 8):
        call_date = first_payment_date + days
        bond = CallableFixedRateBond(
            0, 100.0, schedule, [0.06], _BOND_BASIS, unadjusted, 100.0, today,
            [_right(100.0, CallabilityType.Call, call_date)], ex_coupon_period, NullCalendar(),
        )  # fmt: skip
        bond.set_pricing_engine(TreeCallableFixedRateBondEngine(model, 100, curve))
        oas = bond.oas(100.0, curve, _BOND_BASIS, Compounding.Compounded, Frequency.Quarterly)
        rows.append({"date": call_date.serial_number(), "oas": oas})
    in_basis_points = [row["oas"] * 10000.0 for row in rows]
    assert max(in_basis_points) - min(in_basis_points) <= 50.0
    check(rows, _CPP["ex-coupon window"])


@pytest.mark.parametrize("kind", [CallabilityType.Call, CallabilityType.Put])
def test_unexercisable_callability(kind: CallabilityType) -> None:
    calendar = TARGET()
    today = Date.from_ymd(3, Month.June, 2004)
    ObservableSettings().evaluation_date = today
    curve = FlatForward.from_rate(calendar.advance(today, 3, TimeUnit.Days), 0.032, Actual365Fixed())
    issue_date = calendar.adjust(today - 100)
    rolling = BusinessDayConvention.ModifiedFollowing
    schedule = (
        MakeSchedule()
        .from_date(issue_date)
        .to(calendar.advance(issue_date, 10, TimeUnit.Years))
        .with_calendar(calendar)
        .with_frequency(Frequency.Semiannual)
        .with_convention(rolling)
        .with_rule(DateGeneration.Backward)
        .build()
    )
    engine = TreeCallableFixedRateBondEngine(HullWhite(curve), 240, curve)

    def price(exercises: Sequence[Callability]) -> float:
        bond = CallableFixedRateBond(
            3,
            10000.0,
            schedule,
            [0.05],
            Thirty360(Convention.BondBasis),
            rolling,
            100.0,
            issue_date,
            exercises,
        )
        bond.set_pricing_engine(engine)
        return bond.clean_price()

    coupon_date = schedule.date(8)
    call = kind == CallabilityType.Call
    strike = 100.0 if call else 110.0
    unreachable = 200.0 if call else 0.0
    on_coupon_date = Callability(BondPrice(strike, BondPriceType.Clean), kind, coupon_date)
    expected = price([on_coupon_date])
    for days in range(1, 8):
        early = Callability(BondPrice(unreachable, BondPriceType.Dirty), kind, coupon_date - days)
        assert __import__('tolspy3').under((price([early, on_coupon_date])), (expected), (1e-10), False, 'pquantlib/tests/experimental/callablebonds/test_callable_bonds_cpp.py:382'), days


def test_effective_duration_and_convexity() -> None:
    settlement_date = Date.from_ymd(30, Month.November, 2023)
    ObservableSettings().evaluation_date = settlement_date
    effective_date = Date.from_ymd(20, Month.May, 2021)
    maturity_date = Date.from_ymd(1, Month.June, 2029)
    calendar = UnitedStates(UnitedStates.Market.GovernmentBond)
    day_count = Thirty360(Convention.ISDA)
    unadjusted = BusinessDayConvention.Unadjusted
    schedule = Schedule.from_rule(
        effective_date,
        maturity_date,
        Period(6, TimeUnit.Months),
        calendar,
        unadjusted,
        unadjusted,
        DateGeneration.Backward,
        True,
        Date.from_ymd(1, Month.December, 2021),
    )
    calls = [
        Callability(
            BondPrice(price, BondPriceType.Clean), CallabilityType.Call, Date.from_ymd(1, Month.June, year)
        )
        for price, year in ((102.438, 2024), (101.219, 2025), (100.0, 2026), (100.0, 2029))
    ]
    settlement_days = 2
    bond = CallableFixedRateBond(
        settlement_days, 100.0, schedule, [0.04875], day_count, unadjusted, 100.0, effective_date, calls
    )
    curve = FlatForward.from_rate(None, 0.05, day_count, settlement_days=settlement_days, calendar=calendar)
    grid_steps = (maturity_date - settlement_date) // 30
    bond.set_pricing_engine(TreeCallableFixedRateBondEngine(HullWhite(curve, 0.03, 0.012), grid_steps))

    conventions = (curve, day_count, Compounding.Compounded, Frequency.Semiannual)
    oas = bond.oas(70.926, *conventions, settlement_date)
    shift = 0.001
    duration = bond.effective_duration(oas, *conventions, shift)
    convexity = bond.effective_convexity(oas, *conventions, shift)

    accrued = bond.accrued_amount(settlement_date)
    p0 = bond.clean_price_oas(oas, *conventions, settlement_date) + accrued
    p_up = bond.clean_price_oas(oas + shift, *conventions, settlement_date) + accrued
    p_down = bond.clean_price_oas(oas - shift, *conventions, settlement_date) + accrued
    tolerance.tight(duration, (p_down - p_up) / (2.0 * p0 * shift))
    tolerance.tight(convexity, (p_down + p_up - 2.0 * p0) / (p0 * shift * shift))
    with_clean_price = (p_down - p_up) / (2.0 * (p0 - accrued) * shift)
    assert abs(duration - with_clean_price) > 0.01
