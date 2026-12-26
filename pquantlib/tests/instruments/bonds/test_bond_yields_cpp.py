"""Yields and risk measures of bonds: the tests of test-suite/bonds.cpp that v1.44.1 added or changed.

Bonds with a single period left, and with a long first coupon, tell apart the yields that are simple in the first
period from those that are simple in the last one.
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.duration import Duration
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.simple_cash_flow import Redemption
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention as Thirty360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.instruments.bond import Bond, BondPrice, BondPriceType
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.bond_functions import BondFunctions
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule

_UNADJUSTED = BusinessDayConvention.Unadjusted
_SEMIANNUAL = Frequency.Semiannual
_SIMPLE_THEN_COMPOUNDED = Compounding.SimpleThenCompounded
_COMPOUNDED_THEN_SIMPLE = Compounding.CompoundedThenSimple


def _close(calculated: float, expected: float, tolerance: float) -> None:
    """``ASSERT_CLOSE`` of bonds.cpp."""
    assert __import__('tolspy3').under((calculated), (expected), (tolerance), False, 'pquantlib/tests/instruments/bonds/test_bond_yields_cpp.py:43'), f"{calculated} != {expected}"


def _clean(amount: float) -> BondPrice:
    return BondPrice(amount, BondPriceType.Clean)


def test_basis_point_value() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(29, Month.January, 2024)
    face_amount = 1000000.0
    dc, compounding = Thirty360(Thirty360Convention.USA), Compounding.Compounded
    schedule = Schedule.from_rule(
        Date.from_ymd(15, Month.November, 2023),
        Date.from_ymd(15, Month.August, 2033),
        Period.from_frequency(_SEMIANNUAL),
        UnitedStates(UnitedStates.Market.GovernmentBond),
        _UNADJUSTED,
        _UNADJUSTED,
        DateGeneration.Forward,
        False,
    )
    bond = FixedRateBond(1, face_amount, schedule, [0.045], dc, _UNADJUSTED, 100.0)

    tolerance, bpv_tolerance = 1e-6, 1e-3
    y = BondFunctions.bond_yield(bond, _clean(102.890625), dc, compounding, _SEMIANNUAL)
    _close(y, 0.041301, tolerance)

    cases = [
        (None, -795.098043, -0.0012571287),
        (bond.settlement_date(), -795.098043, -0.0012571287),
        (Date.from_ymd(12, Month.February, 2024), -792.789400, -0.0012607913),
    ]
    for settlement, bpv, yvbp in cases:
        conventions = dc, compounding, _SEMIANNUAL, settlement
        rate = InterestRate(y, dc, compounding, _SEMIANNUAL)
        value = BondFunctions.basis_point_value_from_rate(bond, y, *conventions)
        _close(value, bpv, tolerance)
        _close(BondFunctions.basis_point_value_from_yield(bond, rate, settlement), bpv, tolerance)

        price = BondFunctions.clean_price_from_rate(bond, y, *conventions)
        shifted_price = BondFunctions.clean_price_from_rate(bond, y + 0.0001, *conventions)
        _close(value, (shifted_price - price) * face_amount / 100.0, bpv_tolerance)

        yield_value = BondFunctions.yield_value_basis_point_from_rate(bond, y, *conventions)
        _close(yield_value * face_amount, yvbp, tolerance)
        yield_value = BondFunctions.yield_value_basis_point_from_yield(bond, rate, settlement)
        _close(yield_value * face_amount, yvbp, tolerance)


def _check_sensitivities(
    bond: Bond, dc: DayCounter, settlement: Date, rate: float, compounding: Compounding
) -> None:
    """The risk measures against central finite differences of the dirty price."""
    shift = 1.0e-4

    def dirty_price(y: float) -> float:
        return BondFunctions.dirty_price_from_yield(
            bond, InterestRate(y, dc, compounding, _SEMIANNUAL), settlement
        )

    price, up, down = dirty_price(rate), dirty_price(rate + shift), dirty_price(rate - shift)
    y = InterestRate(rate, dc, compounding, _SEMIANNUAL)
    _close(
        BondFunctions.duration_from_yield(bond, y, Duration.Modified, settlement),
        -(up - down) / (2.0 * shift * price),
        1e-7,
    )
    _close(
        BondFunctions.convexity_from_yield(bond, y, settlement),
        (up - 2.0 * price + down) / (shift * shift * price),
        1e-5,
    )


# A ten-year 2.125% semiannual bond whose last coupon falls on June 1st 2026.
_ISSUE = Date.from_ymd(1, Month.June, 2016)
_MATURITY = Date.from_ymd(1, Month.June, 2026)
_SETTLEMENT = Date.from_ymd(5, Month.March, 2026)
_COUPON_RATE = 0.02125
_ISMA = ActualActual(ActualActualConvention.ISMA)
_CLEAN_PRICE = 100.185


def _final_coupon_schedule() -> Schedule:
    return Schedule.from_rule(
        _ISSUE,
        _MATURITY,
        Period.from_frequency(_SEMIANNUAL),
        NullCalendar(),
        _UNADJUSTED,
        _UNADJUSTED,
        DateGeneration.Backward,
        False,
    )


def test_yield_in_final_coupon_period() -> None:
    """With one period left it is both the first and the last: both conventions give the same simple yield."""
    bond = FixedRateBond(
        0, 100.0, _final_coupon_schedule(), [_COUPON_RATE], _ISMA, _UNADJUSTED, 100.0, _ISSUE
    )
    for compounding in (_SIMPLE_THEN_COMPOUNDED, _COMPOUNDED_THEN_SIMPLE):
        y = BondFunctions.bond_yield(bond, _clean(_CLEAN_PRICE), _ISMA, compounding, _SEMIANNUAL, _SETTLEMENT)
        _close(y, 0.013498678862, 1e-9)


def test_yield_in_final_coupon_period_with_late_redemption() -> None:
    """The bond of the previous test, redeemed three days after the final coupon."""
    leg = (
        FixedRateLeg(_final_coupon_schedule())
        .with_notionals(100.0)
        .with_coupon_rates(_COUPON_RATE, _ISMA)
        .with_payment_adjustment(_UNADJUSTED)
        .build()
    )
    redemption_date = _MATURITY + 3
    leg.append(Redemption(100.0, redemption_date))
    bond = Bond.with_face_amount(0, NullCalendar(), 100.0, redemption_date, _ISSUE, leg)

    # Simple up to the final coupon and compounded over the three days after it, or the reverse.
    for compounding, expected in (
        (_SIMPLE_THEN_COMPOUNDED, 0.013059382713),
        (_COMPOUNDED_THEN_SIMPLE, 0.013079316928),
    ):
        y = BondFunctions.bond_yield(bond, _clean(_CLEAN_PRICE), _ISMA, compounding, _SEMIANNUAL, _SETTLEMENT)
        _close(y, expected, 1e-9)
        # The last interval is no whole period, so the simple and the compounded rule differ there.
        _check_sensitivities(bond, _ISMA, _SETTLEMENT, y, compounding)

    # After the final coupon only the redemption is left, and both conventions are simple:
    # 365/2 * 0.01/99.99, with the year that C++ assumes to end on the redemption date.
    after_final_coupon = Date.from_ymd(2, Month.June, 2026)
    late = [
        BondFunctions.bond_yield(bond, _clean(99.99), _ISMA, compounding, _SEMIANNUAL, after_final_coupon)
        for compounding in (_SIMPLE_THEN_COMPOUNDED, _COMPOUNDED_THEN_SIMPLE)
    ]
    _close(late[0], 0.018251825183, 1e-9)
    _close(late[1], late[0], 1e-12)


def _long_first_coupon_dates() -> list[Date]:
    """A first coupon over the whole of 2026, then semiannual ones."""
    january, july = Month.January, Month.July
    return [
        Date.from_ymd(1, january, 2026),
        Date.from_ymd(1, january, 2027),
        Date.from_ymd(1, july, 2027),
        Date.from_ymd(1, january, 2028),
        Date.from_ymd(1, july, 2028),
        Date.from_ymd(1, january, 2029),
    ]


def _check_long_first_coupon_bond(
    bond: Bond, dc: DayCounter, settlement: Date, accrued: float, prices: tuple[float, float]
) -> None:
    """Accrued interest, prices for a yield of 5%, the way back to that yield, and the risk measures."""
    _close(BondFunctions.accrued_amount(bond, settlement), accrued, 1e-8)
    for compounding, expected in zip(
        (_SIMPLE_THEN_COMPOUNDED, _COMPOUNDED_THEN_SIMPLE), prices, strict=True
    ):
        rate = InterestRate(0.05, dc, compounding, _SEMIANNUAL)
        _close(BondFunctions.clean_price_from_yield(bond, rate, settlement), expected, 1e-8)
        # The guess is not the solution, so that the solver has to iterate to it.
        y = BondFunctions.bond_yield(
            bond, _clean(expected), dc, compounding, _SEMIANNUAL, settlement, 1e-10, 100, 0.02
        )
        _close(y, 0.05, 1e-9)
        _check_sensitivities(bond, dc, settlement, 0.05, compounding)


@pytest.mark.parametrize(
    ("settlement", "accrued", "prices"),
    [
        # On the first day the flows after the first coupon are worth 105 at its date, so the prices
        # are 105 / (1 + 2 * 0.025) and 105 * 1.025^(-2).
        (Date.from_ymd(1, Month.January, 2026), 0.0, (100.0, 99.9405116002)),
        # After 90 days there are 2 * 275/365 periods left: the schedule has no reference periods for
        # the long coupon, so the fractions are those of Actual/365.
        (Date.from_ymd(1, Month.April, 2026), 1.2328767123, (99.9552420996, 99.9320683103)),
    ],
)
def test_yield_with_long_first_coupon(settlement: Date, accrued: float, prices: tuple[float, float]) -> None:
    dates = _long_first_coupon_dates()
    bond = FixedRateBond(0, 100.0, Schedule(dates), [0.05], _ISMA, _UNADJUSTED, 100.0, dates[0])
    _check_long_first_coupon_bond(bond, _ISMA, settlement, accrued, prices)


def test_yield_with_long_first_coupon_and_quasi_periods() -> None:
    """The first period is known to be irregular, so 2 * (1 - 90/362) periods are left after 90 days."""
    dates = _long_first_coupon_dates()
    schedule = Schedule(
        dates,
        calendar=NullCalendar(),
        convention=_UNADJUSTED,
        termination_date_convention=_UNADJUSTED,
        tenor=Period.from_frequency(_SEMIANNUAL),
        rule=DateGeneration.Backward,
        end_of_month=False,
        is_regular=[False, True, True, True, True],
    )
    dc = ActualActual(ActualActualConvention.ISMA, schedule)
    bond = FixedRateBond(0, 100.0, schedule, [0.05], dc, _UNADJUSTED, 100.0, dates[0])
    _check_long_first_coupon_bond(
        bond, dc, Date.from_ymd(1, Month.April, 2026), 1.2430939227, (99.9549891444, 99.9320607612)
    )
